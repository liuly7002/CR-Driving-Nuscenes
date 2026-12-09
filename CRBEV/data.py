import json
import os
from PIL import Image
import numpy as np
import torch 
from torch.utils.data import Dataset
from torchvision import transforms as T

from CRBEV.augment import hard as augmenter

class CR_Data(Dataset):
	def __init__(self, root, data_folders, img_aug=False, pred_len=6):
		self.root = root
		self.img_aug = img_aug
		self.pred_len = pred_len
		self._batch_read_number = 0

		self.front_img = []
		self.graph = []
		self.graph_seg = []  # seg (optional)
		self.graph_occ = []  # occ (optional)
		self.x = []
		self.y = []
		self.command = []
		self.target_command = []
		self.target_gps = []
		self.theta = []
		self.speed = []

		self.future_x = []
		self.future_y = []
		self.future_theta = []

		self.x_command = []
		self.y_command = []
		self.command = []

		for sub_root in data_folders:
			packed_path = os.path.join(sub_root, "packed_data_normal.npy")
			data = np.load(packed_path, allow_pickle=True).item()
			# Only real nuScenes supervision is required. No Roach teacher fields.
			n = len(data['front_img_5'])
			required = ('x_target', 'y_target', 'target_command', 'risk_map_18x18_6',
			            'input_x', 'input_y', 'input_theta', 'speed',
			            'future_x', 'future_y', 'future_theta')
			for key in required:
				if len(data[key]) != n:
					raise ValueError(f"Inconsistent field {key} in {packed_path}")
			for key in ('future_x', 'future_y', 'future_theta'):
				if any(len(v) != self.pred_len for v in data[key]):
					raise ValueError(f"{packed_path}: {key} must have {self.pred_len} real future keyframes. Regenerate packed data.")

			self.x_command += data['x_target']
			self.y_command += data['y_target']
			self.command += data['target_command']

			self.front_img += data['front_img_5']
			self.graph += data['risk_map_18x18_6']

			# seg / occ: retain support when provided; do not require them for CR-BEV.
			for key, dest in (('bev_seg_label', self.graph_seg), ('bev_occ_label', self.graph_occ)):
				values = data.get(key, [None] * n)
				if len(values) != n:
					raise ValueError(f"Inconsistent field {key} in {packed_path}")
				dest.extend(values)

			self.x += data['input_x']
			self.y += data['input_y']
			self.theta += data['input_theta']
			self.speed += data['speed']

			self.future_x += data['future_x']
			self.future_y += data['future_y']
			self.future_theta += data['future_theta']

		if not self.front_img:
			raise ValueError('Empty dataset: ' + str(data_folders))
		# Keep optional keys uniform across batches (default collation requires it).
		for values in (self.graph_seg, self.graph_occ):
			if any(v is not None for v in values) and not all(v is not None for v in values):
				raise ValueError('Optional BEV label must be provided for all samples or none')
		self._im_transform = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])

	def __len__(self):
		"""Returns the length of the dataset. """
		return len(self.front_img)

	def _path(self, relative_path):
		return os.path.join(self.root, relative_path.lstrip('/'))

	def _read_image(self, path):
		with Image.open(self._path(path)) as src:
			image = src.convert('RGB')
			# Graph_Pred expects a 16 x 57 layer3 feature map: 256 x 900 image.
			# Match the previous nuScenes loader: center crop to aspect ratio then resize.
			w, h = image.size
			tw, th = 900, 256
			if w * th < h * tw:
				nh = max(1, round(w * th / tw))
				y = (h - nh) // 2
				image = image.crop((0, y, w, y + nh))
			elif w * th > h * tw:
				nw = max(1, round(h * tw / th))
				x = (w - nw) // 2
				image = image.crop((x, 0, x + nw, h))
			image = np.array(image.resize((tw, th), getattr(Image, 'Resampling', Image).BILINEAR))
		if self.img_aug:
			image = augmenter(self._batch_read_number).augment_image(image)
		return self._im_transform(image)

	def __getitem__(self, index):
		"""Returns the item at index idx. """
		data = dict()
		# The model only consumes frame 0. Never expose future images as inputs.
		num = 1
		data['front_img'] = torch.stack([
			self._read_image(self.front_img[index][i]) for i in range(num)
		])

		# CR-BEV
		data['risk_map_18x18_6'] = []
		for i in range(num):
			with open(self._path(self.graph[index][i])) as jfile:
				label = np.asarray(json.load(jfile))
				if label.shape != (18, 18) or label.dtype.kind not in 'iu' or np.any((label < 0) | (label > 5)):
					raise ValueError(f"Invalid CR-BEV label: {self.graph[index][i]}")
				data['risk_map_18x18_6'].append(label)
		data['risk_map_18x18_6'] = torch.tensor(
			np.stack(data['risk_map_18x18_6']), dtype=torch.long
		)

		# Segmentation BEV / Occupancy BEV (optional ablation data)
		for key, values in (('bev_seg_label', self.graph_seg), ('bev_occ_label', self.graph_occ)):
			if values[index] is not None:
				labels = []
				for i in range(num):
					with open(self._path(values[index][i])) as jfile:
						labels.append(json.load(jfile))
				data[key] = torch.tensor(labels, dtype=torch.long)

		ego_x = self.x[index][0]
		ego_y = self.y[index][0]
		ego_theta = self.theta[index][0]
		if np.isnan(ego_theta):
			ego_theta = 0.

		waypoints = []
		for i in range(self.pred_len):
			R = np.array([
			[np.cos(np.pi/2+ego_theta), -np.sin(np.pi/2+ego_theta)],
			[np.sin(np.pi/2+ego_theta),  np.cos(np.pi/2+ego_theta)]
			])
			local_command_point = np.array([self.future_y[index][i]-ego_y, self.future_x[index][i]-ego_x])
			local_command_point = R.T.dot(local_command_point)
			waypoints.append(local_command_point)
		data['waypoints'] = np.array(waypoints, dtype=np.float32)

		R = np.array([
			[np.cos(np.pi/2+ego_theta), -np.sin(np.pi/2+ego_theta)],
			[np.sin(np.pi/2+ego_theta),  np.cos(np.pi/2+ego_theta)]
			])
		local_command_point = np.array([-1*(self.x_command[index]-ego_x), self.y_command[index]-ego_y])
		local_command_point = R.T.dot(local_command_point)
		data['target_point'] = local_command_point[:2]

		local_command_point_aim = np.array([(self.y_command[index]-ego_y), self.x_command[index]-ego_x] )
		local_command_point_aim = R.T.dot(local_command_point_aim)
		data['target_point_aim'] = local_command_point_aim[:2].astype(np.float32)

		data['target_point'] = data['target_point_aim']

		data['speed'] = np.asarray(self.speed[index], dtype=np.float32).reshape(1)
		command = self.command[index]

		if command < 0:
			command = 4
		command -= 1
		assert command in [0, 1, 2, 3, 4, 5]
		cmd_one_hot = [0] * 6
		cmd_one_hot[command] = 1
		data['target_command'] = torch.tensor(cmd_one_hot, dtype=torch.float32)

		self._batch_read_number += 1
		return data


def scale_and_crop_image(image, scale=1, crop_w=256, crop_h=256):
	"""
	Scale and crop a PIL image
	"""
	(width, height) = (int(image.width // scale), int(image.height // scale))
	im_resized = image.resize((width, height))
	start_x = height//2 - crop_h//2
	start_y = width//2 - crop_w//2
	cropped_image = im_resized.crop((start_y, start_x, start_y+crop_w, start_x+crop_h))

	return cropped_image


def transform_2d_points(xyz, r1, t1_x, t1_y, r2, t2_x, t2_y):
	"""
	Build a rotation matrix and take the dot product.
	"""
	# z value to 1 for rotation
	xy1 = xyz.copy()
	xy1[:,2] = 1

	c, s = np.cos(r1), np.sin(r1)
	r1_to_world = np.matrix([[c, s, t1_x], [-s, c, t1_y], [0, 0, 1]])
	# np.dot converts to a matrix, so we explicitly change it back to an array
	world = np.asarray(r1_to_world @ xy1.T)

	c, s = np.cos(r2), np.sin(r2)
	r2_to_world = np.matrix([[c, s, t2_x], [-s, c, t2_y], [0, 0, 1]])
	world_to_r2 = np.linalg.inv(r2_to_world)
	out = np.asarray(world_to_r2 @ world).T
	
	# reset z-coordinate
	out[:,2] = xyz[:,2]

	return out

def rot_to_mat(roll, pitch, yaw):
	roll = np.deg2rad(roll)
	pitch = np.deg2rad(pitch)
	yaw = np.deg2rad(yaw)

	yaw_matrix = np.array([
		[np.cos(yaw), -np.sin(yaw), 0],
		[np.sin(yaw), np.cos(yaw), 0],
		[0, 0, 1]
		])
	pitch_matrix = np.array([
		[np.cos(pitch), 0, -np.sin(pitch)],
		[0, 1, 0],
		[np.sin(pitch), 0, np.cos(pitch)]
		])
	roll_matrix = np.array([
		[1, 0, 0],
		[0, np.cos(roll), np.sin(roll)],
		[0, -np.sin(roll), np.cos(roll)]
		])

	rotation_matrix = yaw_matrix.dot(pitch_matrix).dot(roll_matrix)
	return rotation_matrix


def vec_global_to_ref(target_vec_in_global, ref_rot_in_global):
	R = rot_to_mat(ref_rot_in_global['roll'], ref_rot_in_global['pitch'], ref_rot_in_global['yaw'])
	np_vec_in_global = np.array([[target_vec_in_global[0]],
								 [target_vec_in_global[1]],
								 [target_vec_in_global[2]]])
	np_vec_in_ref = R.T.dot(np_vec_in_global)
	return np_vec_in_ref[:,0]

def get_action_beta(alpha, beta):
		x = torch.zeros_like(alpha)
		x[:, 1] += 0.5
		mask1 = (alpha > 1) & (beta > 1)
		x[mask1] = (alpha[mask1]-1)/(alpha[mask1]+beta[mask1]-2)

		mask2 = (alpha <= 1) & (beta > 1)
		x[mask2] = 0.0

		mask3 = (alpha > 1) & (beta <= 1)
		x[mask3] = 1.0

		# mean
		mask4 = (alpha <= 1) & (beta <= 1)
		x[mask4] = alpha[mask4]/(alpha[mask4]+beta[mask4])

		x = x * 2 - 1

		return x
