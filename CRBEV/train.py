import argparse
import os
from collections import OrderedDict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.plugins import DDPPlugin

from CRBEV.model import CRPlan
from CRBEV.data import CR_Data
from CRBEV.config import GlobalConfig
from CRBEV.metric import Gragh_Metric, Cal_IoU

from CRBEV.graph_loss import CombinedLoss

import math

import time

import logging
logger = logging.getLogger(__name__)
class CR_planner(pl.LightningModule):
	def __init__(self, config, lr, checkpoint_path=None):
		super().__init__()
		self.lr = lr
		self.config = config
		self.model = CRPlan(config)
		# No Roach action/value/feature supervision on nuScenes.
		# Keep optional TCP initialization, but do not require an RL teacher checkpoint.
		if checkpoint_path is None:
			self.load_ckpt()
		self.val_counter = -1

		if checkpoint_path is not None:
			checkpoint = torch.load(checkpoint_path, map_location='cpu')
			self.load_state_dict(checkpoint['state_dict'])
			print(f"Successfully loaded model from checkpoint: {checkpoint_path}")
			if 'val_counter' in checkpoint:
				self.val_counter = checkpoint['val_counter']
			else:
				import re
				match = re.search(r'epoch=(\d+)', checkpoint_path)
				if match:
					self.val_counter = int(match.group(1))

	def load_ckpt(self):
		# load the pre-train weight(TCP), if available
		path = self.config.pretrain_ckpt
		if not path:
			return
		if not os.path.isfile(path):
			if path == './pretrain_weight.ckpt':
				print(f"[Init] {path} not found; use the backbone initialization.")
				return
			raise FileNotFoundError(path)
		ckpt = torch.load(path, map_location='cpu')
		ckpt = ckpt["state_dict"]
		new_state_dict = OrderedDict()
		model_state = self.model.state_dict()
		for key, value in ckpt.items():
			new_key = key.replace("model.", "", 1) if key.startswith("model.") else key
			if new_key in model_state and model_state[new_key].shape == value.shape:
				new_state_dict[new_key] = value
		if not new_state_dict:
			raise ValueError(f"No compatible model weights in {path}")
		self.model.load_state_dict(new_state_dict, strict=False)
		print(f"[Init] Loaded {len(new_state_dict)} compatible tensors from {path}")
	
	def forward(self, batch):
		front_img = batch['front_img']
		speed = batch['speed'].to(dtype=torch.float32).view(-1, 1) / 12.
		target_point = batch['target_point'].to(dtype=torch.float32)
		command = batch['target_command'].to(dtype=torch.float32)
		state = torch.cat([speed, target_point, command], 1)
		return self.model(front_img, state, target_point, 1, detach_graph_grad=self.config.detach_graph_grad)

	def build_graph_loss(self, device, gamma):

		if self.config.graph_num_classes == 4:

			class_weights = [
				3.0,
				8.0,
				5.2,
				5.5
			]

			alpha = [
				0.7,
				1.7,
				1.1,
				1.1
			]

		else:

			class_weights = [
				3.0, 7.8, 8.2, 8.0, 5.2, 5.5
			]

			alpha = [
				0.7, 1.6, 1.8, 1.7, 1.1, 1.1
			]

		class_weights = torch.tensor(
			class_weights,
			dtype=torch.float32,
			device=device
		)

		alpha = torch.tensor(
			alpha,
			dtype=torch.float32,
			device=device
		)

		return CombinedLoss(
			alpha=alpha,
			gamma=gamma,
			weight=class_weights,
			smooth=0.1
		).to(device)

	def prepare_graph_target(self, gt_graph):

		gt_graph = gt_graph.long()

		if self.config.graph_num_classes == 4:

			# Original: 0, 1, 2, 3, 4, 5
			# Merged:   0, 1, 1, 1, 2, 3

			mapping = torch.tensor(
				[0, 1, 1, 1, 2, 3],
				dtype=torch.long,
				device=gt_graph.device
			)

			gt_graph = mapping[gt_graph]

		return gt_graph

	def training_step(self, batch, batch_idx):
		front_img = batch['front_img']

		speed = batch['speed'].to(dtype=torch.float32).view(-1, 1) / 12.
		target_point = batch['target_point'].to(dtype=torch.float32)
		command = batch['target_command'].to(dtype=torch.float32)

		state = torch.cat([speed, target_point, command], 1)

		gt_waypoints = batch['waypoints'].to(dtype=torch.float32)
		gt_graph = batch['risk_map_18x18_6'][:, 0, :, :]
		gt_graph = self.prepare_graph_target(gt_graph)

		lambda_t = 1

		pred = self.model(front_img,state,target_point,lambda_t,detach_graph_grad=self.config.detach_graph_grad)

		# class_weights = [3.0, 7.8, 8.2, 8.0, 5.2, 5.5]
		# class_weights = torch.FloatTensor(class_weights).cuda()
		# alpha = [0.7, 1.6, 1.8, 1.7, 1.1, 1.1]
		# alpha = torch.FloatTensor(alpha).cuda()
		# loss_fn = CombinedLoss(alpha=alpha, gamma=2.7, weight=class_weights, smooth=0.1)
		# graph_loss = torch.abs(loss_fn(pred['graph'], gt_graph) * self.config.graph_weight)
		loss_fn = self.build_graph_loss(device=pred['graph'].device,gamma=2.7)
		graph_loss = torch.abs(loss_fn(pred['graph'], gt_graph) * self.config.graph_weight)

		speed_loss = F.l1_loss(pred['pred_speed'], speed) * self.config.speed_weight

		if pred['pred_wp'].shape != gt_waypoints.shape:
			raise ValueError(f"Waypoint shape mismatch: {pred['pred_wp'].shape} vs {gt_waypoints.shape}")
		wp_loss = F.l1_loss(pred['pred_wp'], gt_waypoints, reduction='none').mean()

		# Only the three supervised tasks are optimized on nuScenes.
		loss = speed_loss + wp_loss + graph_loss

		self.log('train_graph_loss', graph_loss.item())
		self.log('train_speed_loss', speed_loss.item())
		self.log('train_wp_loss_loss', wp_loss.item())
		self.log('train_loss', loss.item())

		return loss

	def configure_optimizers(self):
		# Keep the original parameter group for checkpoint compatibility; frozen
		# legacy branches have no gradients and AdamW will not update them.
		optimizer = optim.AdamW(
			self.parameters(), 
			lr=self.lr, 
			weight_decay=5e-4,
			betas=(0.9, 0.999)
		)
		lr_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
			optimizer, 
			T_0=20,
			T_mult=2,
			eta_min=self.lr * 0.01
		)
		
		return [optimizer], [lr_scheduler]

	def validation_step(self, batch, batch_idx):
		front_img = batch['front_img']

		speed = batch['speed'].to(dtype=torch.float32).view(-1,1) / 12.
		target_point = batch['target_point'].to(dtype=torch.float32)
		command = batch['target_command'].to(dtype=torch.float32)
		state = torch.cat([speed, target_point, command], 1)

		gt_waypoints = batch['waypoints'].to(dtype=torch.float32)

		gt_graph = batch['risk_map_18x18_6'][:, 0, :, :]
		gt_graph = self.prepare_graph_target(gt_graph)

		lambda_t = 1

		if front_img.is_cuda:
			torch.cuda.synchronize(front_img.device)
		start_time = time.time()
		pred = self.model(front_img, state, target_point, lambda_t, detach_graph_grad=self.config.detach_graph_grad)
		# 推理后记录时间
		if front_img.is_cuda:
			torch.cuda.synchronize(front_img.device)
		end_time = time.time()
		inference_time = end_time - start_time  # 单次 batch 推理耗时（秒）

		B = front_img.shape[0]  # batch size
		fps = B / max(inference_time, 1e-9)  # 估算 FPS
		print(f"[Validation] Batch size: {B}, Inference time: {inference_time:.4f}s, FPS: {fps:.2f}")

		# class_weights = [3.0, 7.8, 8.2, 8.0, 5.2, 5.5]
		# class_weights = torch.FloatTensor(class_weights).cuda()
		# alpha = [0.7, 1.6, 1.8, 1.7, 1.1, 1.1]
		# alpha = torch.FloatTensor(alpha).cuda()
		# loss_fn = CombinedLoss(alpha=alpha, gamma=2, weight=class_weights, smooth=0.1)
		# graph_loss = torch.abs(loss_fn(pred['graph'], gt_graph) * self.config.graph_weight)
		loss_fn = self.build_graph_loss(device=pred['graph'].device,gamma=2.0)
		graph_loss = torch.abs(loss_fn(pred['graph'], gt_graph) * self.config.graph_weight)

		speed_loss = F.l1_loss(pred['pred_speed'], speed) * self.config.speed_weight
		if pred['pred_wp'].shape != gt_waypoints.shape:
			raise ValueError(f"Waypoint shape mismatch: {pred['pred_wp'].shape} vs {gt_waypoints.shape}")
		wp_loss = F.l1_loss(pred['pred_wp'], gt_waypoints, reduction='none').mean()

		val_loss = wp_loss + speed_loss + graph_loss
		# Six-waypoint displacement metrics in meters (not additional losses).
		distance = torch.norm(pred['pred_wp'] - gt_waypoints, dim=-1)
		ade = distance.mean()
		fde = distance[:, -1].mean()
		speed_mae = F.l1_loss(pred['pred_speed'] * 12., speed * 12.)

		self.log("val_graph_loss", graph_loss, sync_dist=True, batch_size=B)
		self.log('val_speed_loss', speed_loss, sync_dist=True, batch_size=B)
		self.log('val_wp_loss_loss', wp_loss, sync_dist=True, batch_size=B)
		self.log('val_loss', val_loss, sync_dist=True, batch_size=B)
		self.log('val_ADE', ade, sync_dist=True, batch_size=B)
		self.log('val_FDE', fde, sync_dist=True, batch_size=B)
		self.log('val_speed_mae_mps', speed_mae, sync_dist=True, batch_size=B)

		return speed_loss.detach(), wp_loss.detach(), val_loss.detach(), \
			graph_loss.detach(), gt_graph.detach(), pred['graph'].detach(), B, ade.detach(), fde.detach(), speed_mae.detach()

	def validation_epoch_end(self, outputs):
		if not outputs:
			return
		total_gt_graph = []
		total_pred_graph = []
		# Weighted sums, then reduce across DDP ranks before reporting means.
		totals = torch.zeros(8, dtype=torch.float64, device=outputs[0][0].device)
		for speed_loss, wp_loss, val_loss, graph_loss, gt_graph, pred_graph, B, ade, fde, speed_mae in outputs:
			totals[:7] += torch.stack([speed_loss, wp_loss, val_loss, graph_loss, ade, fde, speed_mae]).double() * B
			totals[7] += B
			total_gt_graph.append(gt_graph)
			total_pred_graph.append(pred_graph)
		if torch.distributed.is_available() and torch.distributed.is_initialized():
			torch.distributed.all_reduce(totals)
		total_speed_loss, total_wp_loss, total_val_loss, total_graph_loss, total_ade, total_fde, total_speed_mae = (totals[:7] / totals[7]).tolist()

		iou_graph = Cal_IoU(total_gt_graph, total_pred_graph)
		f1_graph_overall, f1_graph_cate, f1_graph_mean = Gragh_Metric(total_gt_graph, total_pred_graph, confmat=iou_graph)

		val_info = """
		epoch {0}
		-----------------------
		val_total_loss: {1}
		val_graph_loss: {2}
		
		graph_category: \n{3}
		graph_overall: {4}
		graph_mean: {5}
		\ngraph_iou: \n{6}
		val_wp_loss: {7}
		val_speed_loss: {8}
		val_ADE (m): {9}
		val_FDE (m): {10}
		val_speed_MAE (m/s): {11}
		
				""".format(self.val_counter,
							total_val_loss, total_graph_loss,
							f1_graph_cate, f1_graph_overall, f1_graph_mean, iou_graph,
							total_wp_loss, total_speed_loss, total_ade, total_fde, total_speed_mae
							)
		if self.global_rank == 0:
			print(val_info)
			result_file = './log.txt'
			with open(result_file, 'a') as f:
				f.write(val_info)
		self.val_counter += 2


if __name__ == "__main__":

	parser = argparse.ArgumentParser()
	parser.add_argument('--id', type=str, default='weight_file', help='Unique experiment identifier.')
	parser.add_argument('--epochs', type=int, default=60, help='Number of train epochs.')
	parser.add_argument('--lr', type=float, default=0.00001, help='Learning rate.')
	parser.add_argument('--val_every', type=int, default=2, help='Validation frequency (epochs).')
	parser.add_argument('--batch_size', type=int, default=12, help='Batch size')
	parser.add_argument('--logdir', type=str, default='log', help='Directory to log data to.')
	parser.add_argument('--gpus', type=int, default=4, help='number of gpus')

	parser.add_argument('--accumulate_grad_batches', type=int, default=4, help='Gradient accumulation steps')
	parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint for resuming training')
	parser.add_argument('--resume_epoch', type=int, default=None, help='Resume training from this epoch')
	parser.add_argument('--lr_factor', type=float, default=0.5, help='Factor to reduce learning rate when resuming training')
	parser.add_argument('--pretrain', type=str, default=None, help='Optional model initialization checkpoint (not optimizer resume)')

	parser.add_argument(
		'--detach_graph_grad',
		action='store_true',
		help='Detach CR-BEV input feature to prevent graph loss from updating the shared backbone.'
	)

	parser.add_argument(
		'--graph_num_classes',
		type=int,
		choices=[4, 6],
		default=6,
		help='Number of CR-BEV semantic classes.'
	)

	args = parser.parse_args()
	args.logdir = os.path.join(args.logdir, args.id)

	config = GlobalConfig()
	config.detach_graph_grad = args.detach_graph_grad
	config.graph_num_classes = args.graph_num_classes
	if args.pretrain is not None:
		config.pretrain_ckpt = args.pretrain

	train_set = CR_Data(root=config.root_dir_all, data_folders=config.train_data, img_aug=config.img_aug, pred_len=config.pred_len)
	val_set = CR_Data(root=config.root_dir_all, data_folders=config.val_data, pred_len=config.pred_len)
	dataloader_train = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=8)
	dataloader_val = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=8)

	if args.checkpoint is not None and args.lr_factor < 1.0:
		args.lr = args.lr * args.lr_factor
		print(f"Resuming training with reduced learning rate: {args.lr}")

	model = CR_planner(config, args.lr, args.checkpoint)

	checkpoint_callback = ModelCheckpoint(save_weights_only=False, mode="min", monitor="val_loss", save_top_k=-1, save_last=True,
											dirpath=args.logdir, filename="{epoch:02d}-{val_loss:.3f}")
	checkpoint_callback.CHECKPOINT_NAME_LAST = "{epoch}-last"

	trainer_kwargs = {
		'default_root_dir': args.logdir,
		'gpus': args.gpus,
		'accelerator': 'ddp',
		'sync_batchnorm': True,
		'plugins': DDPPlugin(find_unused_parameters=False),
		'profiler': 'simple',
		'benchmark': True,
		'log_every_n_steps': 1,
		'flush_logs_every_n_steps': 5,
		'callbacks': [checkpoint_callback],
		'check_val_every_n_epoch': args.val_every,
		'max_epochs': args.epochs,
		'accumulate_grad_batches': args.accumulate_grad_batches,
		'gradient_clip_val': 1.0
	}

	if args.checkpoint is not None:
		trainer_kwargs['resume_from_checkpoint'] = args.checkpoint

	trainer = pl.Trainer.from_argparse_args(args, **trainer_kwargs)

	trainer.fit(model, dataloader_train, dataloader_val)
