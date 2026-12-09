from sklearn.metrics import f1_score, classification_report
import torch
import numpy as np
import json


def List2List(List):
	Arr1 = np.array(List[:-1]).reshape(-1, List[0].shape[1])
	Arr2 = np.array(List[-1]).reshape(-1, List[0].shape[1])
	Arr = np.vstack((Arr1, Arr2))

	return [i for item in Arr for i in item]

def Gragh_Metric_3(total_gt_graph, total_pred_graph):
	graph_num = len(total_gt_graph)
	gt_graph_list = []    # 所有图像的真实标签
	pred_graph_list = []  # 所有图像的预测标签

	for idx in range(graph_num):
		gt_graph = total_gt_graph[idx].cpu().numpy()   # 将真实标签的图像从 GPU 转移到 CPU，并转换为 NumPy 数组。
		pred_graph = torch.argmax(total_pred_graph[idx], dim=1)  # 预测的图像通常是一个多类概率分布（例如 softmax 输出）。torch.argmax 会沿着类别维度（dim=1）选择具有最大概率的类别，这样得到每个像素的预测标签。
		pred_graph = pred_graph.cpu().numpy()  # 将预测标签从 GPU 转移到 CPU，并转换为 NumPy 数组。
		gt_graph_list.append(gt_graph)
		pred_graph_list.append(pred_graph)


	gt_graph_list = List2List(gt_graph_list)
	pred_graph_list = List2List(pred_graph_list)

	# 打印出 gt_graph_list 和 pred_graph_list 中唯一的值
	# print("Unique values in gt_graph_list:", np.unique(gt_graph_list))
	# print("Unique values in pred_graph_list:", np.unique(pred_graph_list))

	# Overall F1 for graph  在微平均下计算 F1 分数。这意味着在计算 F1 分数时，首先对所有类别的真实值和预测值进行累加，然后基于整体的 TP（True Positive）、FP（False Positive）、FN（False Negative）等指标计算 F1 分数。
	f1_graph_overall = f1_score(gt_graph_list, pred_graph_list, average='micro')
	# Mean F1 for graph  在宏平均下计算 F1 分数。这意味着先计算每个类别的 F1 分数，然后取平均。这个方法不会考虑类别不平衡的影响。
	f1_graph_mean = f1_score(gt_graph_list, pred_graph_list, average='macro')

	return f1_graph_overall, classification_report(gt_graph_list, pred_graph_list), f1_graph_mean


def Cal_IoU_3(total_gt_bev, total_pred_bev):

	confmat = ConfusionMatrix(3)

	for idx in range(len(total_gt_bev)):
		confmat.update(total_gt_bev[idx].flatten(), total_pred_bev[idx].argmax(1).flatten())
	confmat.reduce_from_all_processes()

	return confmat


def compute_region_iou(gt, pred):
    pred_labels = pred  # 预测的类别标签
    # print("pred_labels.size:", pred_labels.shape)  # torch.Size([4, 5, 18]) torch.Size([4, 5, 18]) torch.Size([4, 8, 18])
    # print("gt.size:", gt.shape)                    # torch.Size([4, 5, 18]) torch.Size([4, 5, 18]) torch.Size([4, 8, 18])

    # **计算交集**（每个 batch）
    batch_intersection = (pred_labels == gt).sum(dim=[1, 2])  # 计算每个 batch 的交集
    # print("batch_intersection:", batch_intersection)

    # **计算并集**（每个 batch）
    batch_pixels = pred_labels.shape[1] * pred_labels.shape[2]  # 计算 H * W
    batch_union = 2 * batch_pixels - batch_intersection  # 并集计算公式
    batch_union = torch.clamp(batch_union, min=1)  # 避免除零

    # **计算 IoU**
    batch_iou = batch_intersection / batch_union
    # print("batch IoU:", batch_iou)

    return batch_iou  # 形状为 (batch_size,)

def compute_average_iou(iou_list):
    if len(iou_list) == 0:
        return 0.0  # 如果列表为空，返回 0

    # **将所有 Tensor 拼接成一个大 Tensor**
    iou_tensor = torch.cat(iou_list)  # 形状：(N,)
    
    # **计算均值并转换为百分比**
    avg_iou = torch.mean(iou_tensor) * 100

    # **转换为 Python 标量**
    return round(avg_iou.item(), 2)  

def Cal_IoU_region_3(total_gt_bev, total_pred_bev):
    # 初始化存储每个区域IoU的列表
    iou_1_5_list = []
    iou_6_10_list = []
    iou_11_18_list = []

    # print("len(total_gt_bev): ",len(total_gt_bev))  # 2

    # 遍历每个样本
    for idx in range(len(total_gt_bev)):
        gt = total_gt_bev[idx]
        pred = total_pred_bev[idx].argmax(1)

        # print("gt:",gt.shape)              # torch.Size([4, 18, 18])
        # print("pred:",pred.shape)          # torch.Size([4, 18, 18])
        # print("1:",gt[:, 0:5, :].shape)    # torch.Size([4, 5, 18])
        # print("2:",pred[:, 0:5, :].shape)  # torch.Size([4, 5, 18])
        # print("3:",gt[:, 5:10, :].shape)   # torch.Size([4, 5, 18])
        # print("4:",pred[:, 5:10, :].shape) # torch.Size([4, 5, 18])
        # print("5:",gt[:, 10:18, :].shape)  # torch.Size([4, 8, 18])
        # print("6:",pred[:, 10:18, :].shape)# torch.Size([4, 8, 18])

        # 计算第一区域（1-5行）的IoU
        iou_1_5_list.append(compute_region_iou(gt[:, 0:5, :], pred[:, 0:5, :]))

        # 计算第二区域（6-10行）的IoU
        iou_6_10_list.append(compute_region_iou(gt[:, 5:10, :], pred[:, 5:10, :]))

        # 计算第三区域（11-18行）的IoU
        iou_11_18_list.append(compute_region_iou(gt[:, 10:18, :], pred[:, 10:18, :]))
        

    # print("iou_1_5_list:", iou_1_5_list)  # [tensor([0.0286, 0.0286, 0.0405, 0.0227], device='cuda:0'), tensor([0.0056, 0.0112, 0.0227, 0.0112], device='cuda:0')]
    # print("iou_6_10_list:", iou_6_10_list)
    # print("iou_11_18_list:", iou_11_18_list)
    
    iou_list = [
    compute_average_iou(iou_1_5_list),   # 计算第一区域（1-5行）IoU均值
    compute_average_iou(iou_6_10_list),  # 计算第二区域（6-10行）IoU均值
    compute_average_iou(iou_11_18_list)  # 计算第三区域（11-18行）IoU均值
    ]

    # print("平均 IoU (百分比):", iou_list)  # 例如 [3.42, 5.67, 8.92]
    return iou_list

class ConfusionMatrix(object):
	def __init__(self, num_classes):
		self.num_classes = num_classes
		self.mat = None

	def update(self, a, b): # 更新混淆矩阵
		n = self.num_classes
		if self.mat is None:
			self.mat = torch.zeros((n, n), dtype=torch.int64, device=a.device)
		with torch.no_grad(): # 禁用梯度计算（在更新混淆矩阵时不需要计算梯度）
			k = (a >= 0) & (a < n) # 过滤掉无效的像素（标签范围在 0 到 n-1 之间）
			inds = n * a[k].to(torch.int64) + b[k]  # 将真实标签和预测标签映射到一个一维数组
			self.mat += torch.bincount(inds, minlength=n**2).reshape(n, n)  # 计算并更新混淆矩阵

	def reset(self):
		if self.mat is not None:
			self.mat.zero_()

	def compute(self):
		h = self.mat.float()
		acc_global = torch.diag(h).sum() / h.sum()
		acc = torch.diag(h) / h.sum(1)
		iu = torch.diag(h) / (h.sum(1) + h.sum(0) - torch.diag(h))
		return acc_global, acc, iu

	def reduce_from_all_processes(self):
		if not torch.distributed.is_available():
			return
		if not torch.distributed.is_initialized():
			return
		torch.distributed.barrier()
		torch.distributed.all_reduce(self.mat)

	def __str__(self):
		acc_global, acc, iu = self.compute()
		return (
			'global correct: {:.1f}\n'
			'average row correct: {}\n'
			'IoU: {}\n'
			'mean IoU: {:.1f}').format(
				acc_global.item() * 100,
				['{:.1f}'.format(i) for i in (acc * 100).tolist()],
				['{:.1f}'.format(i) for i in (iu * 100).tolist()],
				iu.mean().item() * 100)
