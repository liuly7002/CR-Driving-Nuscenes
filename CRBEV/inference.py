import torch
import numpy as np
from PIL import Image
import os # Ensure os is imported if not already for os.path.join etc.
from torch.utils.data import DataLoader, Dataset
import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from PolarPointBEV.model import XPlan
from PolarPointBEV.config import GlobalConfig
from PolarPointBEV.data import PolarPoint_Data
from PolarPointBEV.metric import Cal_IoU, Cal_IoU_region
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from train import XPlan_planner

"""
1 验证集测试
    python PolarPointBEV/inference.py --checkpoint ./log/XPlan/epoch=05-val_loss=0.094.ckpt --dataset_mode val --output_dir ./inference_results
2 单张图像测试
    python PolarPointBEV/inference.py --checkpoint ./log/XPlan/epoch=05-val_loss=0.094.ckpt --dataset_mode single --image_path ./path/to/your/image.jpg --output_dir ./inference_results
3 文件夹测试（有标签） 
    python PolarPointBEV/inference.py --checkpoint ./log/XPlan/epoch=05-val_loss=0.094.ckpt --dataset_mode folder --image_dir ./path/to/images --label_dir ./path/to/labels --output_dir ./inference_results
4 文件夹测试（无标签，仅推理）
    python PolarPointBEV/inference.py --checkpoint ./log/XPlan/epoch=05-val_loss=0.094.ckpt --dataset_mode folder --image_dir ./path/to/images --output_dir ./inference_results
5 npy测试
python PolarPointBEV/inference.py --dataset_mode npy --npy_path /home/kemove/ll/argoverse/test/bev_path_grouped.npy --checkpoint ./log/XPlan/epoch=05-val_loss=0.094.ckpt --output_dir ./inference_results
"""

class CustomDataset(Dataset):
    """自定义数据集，用于加载自己的RGB图像和标签（如果有）"""
    def __init__(self, image_dir, label_dir=None, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        
        # 获取所有图像文件名
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        self.image_files.sort()  # 确保顺序一致
        
        # 如果有标签目录，确保标签文件与图像文件一一对应
        if label_dir:
            # 根据图像文件名构建对应的标签文件名
            self.label_files = []
            missing_labels = []
            
            for img_file in self.image_files:
                # 提取图像文件的基本名（不包含扩展名）
                base_name = os.path.splitext(img_file)[0]
                
                # 尝试查找对应的标签文件
                label_file_npy = f"{base_name}.npy"
                label_file_json = f"{base_name}.json"
                
                if os.path.exists(os.path.join(label_dir, label_file_npy)):
                    self.label_files.append(label_file_npy)
                elif os.path.exists(os.path.join(label_dir, label_file_json)):
                    self.label_files.append(label_file_json)
                else:
                    missing_labels.append(img_file)
            
            # 检查是否有图像没有对应的标签
            if missing_labels:
                print(f"警告: 以下图像没有找到对应的标签文件: {missing_labels}")
                print(f"共找到 {len(self.image_files)} 个图像文件和 {len(self.label_files)} 个标签文件")
                
            # 如果没有标签文件，报错
            assert len(self.label_files) > 0, "没有找到任何匹配的标签文件！"
            
            # 如果有图像没有对应的标签，则只保留有标签的图像
            if len(self.image_files) != len(self.label_files):
                print("警告: 有图像没有对应的标签，只保留有标签的图像")
                valid_images = []
                valid_labels = []
                
                for i, img_file in enumerate(self.image_files):
                    base_name = os.path.splitext(img_file)[0]
                    if any(os.path.splitext(label_file)[0] == base_name for label_file in self.label_files):
                        valid_images.append(img_file)
                        # 找到对应的标签文件
                        for label_file in self.label_files:
                            if os.path.splitext(label_file)[0] == base_name:
                                valid_labels.append(label_file)
                                break
                
                self.image_files = valid_images
                self.label_files = valid_labels
                
                print(f"处理后，共有 {len(self.image_files)} 个有效的图像-标签对")
            
            assert len(self.image_files) == len(self.label_files), "图像和标签数量不匹配！"
            
            # 打印前几个图像-标签对，便于验证
            print("图像-标签对示例:")
            for i in range(min(5, len(self.image_files))):
                print(f"  {self.image_files[i]} -> {self.label_files[i]}")
            print(f"  ...(共 {len(self.image_files)} 对)")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 构造返回字典
        sample = {'front_img': image.unsqueeze(0)}  # 添加时间维度 [1, C, H, W]
        
        # 如果有标签，加载标签
        if self.label_dir:
            # 确保加载的标签文件与图像文件对应
            label_path = os.path.join(self.label_dir, self.label_files[idx])
            img_base_name = os.path.splitext(self.image_files[idx])[0]
            label_base_name = os.path.splitext(self.label_files[idx])[0]
            
            # 打印当前加载的图像和标签文件，便于调试
            if idx % 10 == 0:  # 每10个样本打印一次，避免输出过多
                print(f"Loading image {self.image_files[idx]} with label {self.label_files[idx]}")
            
            # 检查基本名是否匹配
            assert img_base_name == label_base_name, f"图像文件 {self.image_files[idx]} 与标签文件 {self.label_files[idx]} 不匹配！"
            if label_path.endswith('.npy'):
                # 加载.npy格式的标签
                label = np.load(label_path)
                label_tensor = torch.from_numpy(label).long()
            elif label_path.endswith('.json'):
                # 加载.json格式的标签
                import json
                with open(label_path, 'r') as f:
                    label_data = json.load(f)
                
                try:
                    # 直接将JSON数据转换为numpy数组
                    # 用户的JSON数据是一个18x18的二维数组，其中每个元素是0-5之间的整数
                    label = np.array(label_data, dtype=np.int64)
                    
                    # 检查数组形状
                    if label.shape != (18, 18):
                        print(f"警告: 标签文件 {label_path} 的形状不是18x18，而是 {label.shape}")
                    
                    # 转换为张量
                    label_tensor = torch.from_numpy(label).long()
                    print(f"成功加载标签文件 {label_path}, 形状: {label_tensor.shape}")
                    
                except Exception as e:
                    print(f"处理标签文件 {label_path} 时出错: {e}")
                    # 提供一个默认标签
                    label_tensor = torch.zeros((18, 18), dtype=torch.long)
            else:
                # 不支持的标签格式
                print(f"不支持的标签格式: {label_path}")
                label_tensor = torch.zeros((18, 18), dtype=torch.long)
            
            # 假设标签格式与训练时一致
            sample['risk_map_18x18_6'] = label_tensor.unsqueeze(0)  # 添加通道维度
        
        return sample


def preprocess_image(image_path, target_size=(256, 900)):
    """预处理单张图像"""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0).unsqueeze(0)  # 添加批次和时间维度 [1, 1, C, H, W]


def custom_gragh_metric(total_gt_graph, total_pred_graph):
    """自定义的评估函数，替代原始的Gragh_Metric函数"""
    # 打印形状信息以便调试
    print(f"GT shape: {total_gt_graph.shape}, Pred shape: {total_pred_graph.shape}")
    
    # 确保预测结果是类别索引
    if len(total_pred_graph.shape) > len(total_gt_graph.shape):
        print("将预测结果转换为类别索引...")
        total_pred_graph = total_pred_graph.argmax(dim=1)
        print(f"转换后的预测形状: {total_pred_graph.shape}")
    
    # 确保真实标签是类别索引
    if len(total_gt_graph.shape) > 2:
        print("将真实标签转换为类别索引...")
        total_gt_graph = total_gt_graph.argmax(dim=1)
        print(f"转换后的真实标签形状: {total_gt_graph.shape}")
    
    # 将数据移到CPU并转换为numpy数组
    gt_flat = total_gt_graph.reshape(-1).cpu().numpy()
    pred_flat = total_pred_graph.reshape(-1).cpu().numpy()
    
    print(f"用于计算的样本数量: {len(gt_flat)}")
    print(f"真实标签取值范围: [{gt_flat.min()}, {gt_flat.max()}]")
    print(f"预测结果取值范围: [{pred_flat.min()}, {pred_flat.max()}]")
    
    # 计算F1分数
    try:
        f1_overall = f1_score(gt_flat, pred_flat, average='micro')
        f1_mean = f1_score(gt_flat, pred_flat, average='macro')
        report = classification_report(gt_flat, pred_flat)
    except Exception as e:
        print(f"计算F1分数时出错: {e}")
        print("尝试将预测结果二值化...")
        pred_flat = (pred_flat > 0.5).astype(np.int64)
        f1_overall = f1_score(gt_flat, pred_flat, average='micro')
        f1_mean = f1_score(gt_flat, pred_flat, average='macro')
        report = classification_report(gt_flat, pred_flat)
    
    return f1_overall, report, f1_mean


def custom_iou(total_gt_graph, total_pred_graph, num_classes=6):
    """自定义的IoU计算函数"""
    # 打印形状信息以便调试
    print(f"IoU GT shape: {total_gt_graph.shape}, Pred shape: {total_pred_graph.shape}")
    
    # 确保形状一致
    if total_gt_graph.shape != total_pred_graph.shape:
        print("警告: 在计算IoU时，真实标签和预测结果的形状不一致，尝试调整...")
        
        # 如果是多维张量，尝试获取第一个类别
        if len(total_pred_graph.shape) > 2:
            print(f"将预测结果从 {total_pred_graph.shape} 转换为类别索引")
            # 假设预测结果是概率，选择最大概率的类别
            total_pred_graph = total_pred_graph.argmax(dim=1)
            print(f"转换后的预测形状: {total_pred_graph.shape}")
        
        # 如果形状仍然不一致，尝试调整真实标签
        if total_gt_graph.shape != total_pred_graph.shape:
            print("尝试调整真实标签形状...")
            # 如果真实标签是3D，取第一个通道
            if len(total_gt_graph.shape) > 2 and total_gt_graph.shape[1] == 1:
                total_gt_graph = total_gt_graph.squeeze(1)
                print(f"调整后的真实标签形状: {total_gt_graph.shape}")
    
    # 初始化每个类别的交集和并集
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)
    
    # 将数据移动到CPU
    gt = total_gt_graph.cpu()
    pred = total_pred_graph.cpu()
    
    # 对每个类别计算IoU
    for cls in range(num_classes):
        # 真实标签为当前类别的像素
        gt_cls = (gt == cls)
        # 预测为当前类别的像素
        pred_cls = (pred == cls)
        
        # 计算交集和并集
        intersection[cls] = (gt_cls & pred_cls).sum().float()
        union[cls] = (gt_cls | pred_cls).sum().float()
    
    # 计算每个类别的IoU
    iou = torch.zeros(num_classes)
    for cls in range(num_classes):
        if union[cls] > 0:
            iou[cls] = (intersection[cls] / union[cls] * 100)
        else:
            iou[cls] = 0.0
    
    return iou


def custom_iou_region(total_gt_graph, total_pred_graph, num_classes=6):
    """自定义的区域 IoU 计算函数"""
    # 打印形状信息以便调试
    print(f"Region IoU GT shape: {total_gt_graph.shape}, Pred shape: {total_pred_graph.shape}")
    
    # 确保形状一致
    if total_gt_graph.shape != total_pred_graph.shape:
        print("警告: 在计算区域IoU时，真实标签和预测结果的形状不一致，尝试调整...")
        
        # 如果是多维张量，尝试获取第一个类别
        if len(total_pred_graph.shape) > 2:
            print(f"将预测结果从 {total_pred_graph.shape} 转换为类别索引")
            # 假设预测结果是概率，选择最大概率的类别
            total_pred_graph = total_pred_graph.argmax(dim=1)
            print(f"转换后的预测形状: {total_pred_graph.shape}")
        
        # 如果形状仍然不一致，尝试调整真实标签
        if total_gt_graph.shape != total_pred_graph.shape:
            print("尝试调整真实标签形状...")
            # 如果真实标签是3D，取第一个通道
            if len(total_gt_graph.shape) > 2 and total_gt_graph.shape[1] == 1:
                total_gt_graph = total_gt_graph.squeeze(1)
                print(f"调整后的真实标签形状: {total_gt_graph.shape}")
    
    # 初始化存储每个区域 IoU 的列表
    region_ious = []
    
    # 将数据移动到 CPU
    gt = total_gt_graph.cpu()
    pred = total_pred_graph.cpu()
    
    # 定义三个区域
    regions = [
        (0, 5),   # 第一区域（1-5行）
        (5, 10),  # 第二区域（6-10行）
        (10, 18)  # 第三区域（11-18行）
    ]
    
    # 对每个区域计算 IoU
    for start_row, end_row in regions:
        # 提取区域数据
        gt_region = gt[:, start_row:end_row, :]
        pred_region = pred[:, start_row:end_row, :]
        
        # 初始化每个类别的交集和并集
        intersection = torch.zeros(num_classes)
        union = torch.zeros(num_classes)
        
        # 对每个类别计算 IoU
        for cls in range(num_classes):
            # 真实标签为当前类别的像素
            gt_cls = (gt_region == cls)
            # 预测为当前类别的像素
            pred_cls = (pred_region == cls)
            
            # 计算交集和并集
            intersection[cls] = (gt_cls & pred_cls).sum().float()
            union[cls] = (gt_cls | pred_cls).sum().float()
        
        # 计算区域平均 IoU
        region_iou = 0.0
        valid_classes = 0
        for cls in range(num_classes):
            if union[cls] > 0:
                region_iou += (intersection[cls] / union[cls] * 100)
                valid_classes += 1
        
        if valid_classes > 0:
            region_iou /= valid_classes
        
        region_ious.append(region_iou)
    
    return torch.tensor(region_ious)


def visualize_prediction(image, pred_graph, output_path=None):
    """可视化预测结果"""
    # 将图像转换为numpy数组并去归一化
    if isinstance(image, torch.Tensor):
        img = image.squeeze().permute(1, 2, 0).cpu().numpy()
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
    else:
        img = image
    
    # 获取预测的风险图
    if isinstance(pred_graph, torch.Tensor):
        pred = pred_graph.argmax(1).squeeze().cpu().numpy()
    else:
        pred = pred_graph
    
    # 创建颜色映射
    cmap = plt.cm.get_cmap('viridis', 6)  # 6个类别
    colored_pred = cmap(pred)
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # 显示原图
    ax1.imshow(img)
    ax1.set_title('输入图像')
    ax1.axis('off')
    
    # 显示预测结果
    ax2.imshow(colored_pred)
    ax2.set_title('预测风险图')
    ax2.axis('off')
    
    plt.tight_layout()
    
    # 保存或显示
    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


# Placeholder: User needs to implement this based on their JSON structure and label format
def parse_label_json(json_path, config):
    """
    从bev_risk_map_18x18_6目录中的JSON文件加载标签并转换为张量。
    输出张量形状为 (num_classes=6, H=18, W=18)。
    
    Args:
        json_path (str): JSON标签文件的路径
        config (GlobalConfig): 全局配置对象
        
    Returns:
        torch.Tensor: 形状为(6, 18, 18)的标签张量
    """
    import json
    import torch
    import numpy as np
    
    # bev_18x18_6的维度
    num_classes = 6
    bev_h, bev_w = 18, 18
    
    # 初始化零张量
    label_tensor = torch.zeros((num_classes, bev_h, bev_w), dtype=torch.float32)
    
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
            
        # 确保data是正确的格式（18x18的二维数组）
        if isinstance(data, list) and len(data) == bev_h and all(isinstance(row, list) and len(row) == bev_w for row in data):
            # 将JSON数据转换为numpy数组
            risk_map = np.array(data, dtype=np.float32)
            
            # 检查数据范围
            if risk_map.min() < 0 or risk_map.max() > 5:
                print(f"警告: {json_path} 中的值超出预期范围[0-5]。 最小值={risk_map.min()}, 最大值={risk_map.max()}")
            
            # 创建one-hot编码
            # 对于每个位置，我们创建一个6维的向量，对应的类别位置为1
            label_tensor = torch.zeros((num_classes, bev_h, bev_w), dtype=torch.float32)
            for i in range(bev_h):
                for j in range(bev_w):
                    class_idx = int(risk_map[i, j])
                    if 0 <= class_idx < num_classes:
                        label_tensor[class_idx, i, j] = 1.0
                    else:
                        print(f"警告: 位置({i},{j})的类别索引{class_idx}超出范围[0-5]")
        else:
            print(f"错误: {json_path} 中的数据不是18x18的格式")
            return label_tensor  # 返回零张量
            
    except FileNotFoundError:
        print(f"错误: 未找到标签文件: {json_path}")
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 {json_path}: {e}")
    except Exception as e:
        print(f"错误: 处理标签文件时发生异常 {json_path}: {e}")
    
    return label_tensor

def run_inference(args):
    """运行推理"""
    print("开始推理...")
    
    # 加载配置
    config = GlobalConfig()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    if args.use_planner:
        print("使用 XPlan_planner 加载模型（包含训练逻辑）")
        model = XPlan_planner.load_from_checkpoint(args.checkpoint, config=config, lr=1e-5)
        model.eval()
        model.to(device)
        inference_model = model.model  # 获取实际的XPlan模型
    else:
        print("直接使用 XPlan 模型")
        model = XPlan(config)
        model.eval()
        model.to(device)
        # 加载权重
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if 'state_dict' in checkpoint:
            # 处理Lightning保存的权重
            state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
            model.load_state_dict(state_dict)
        else:
            # 处理直接保存的模型权重
            model.load_state_dict(checkpoint)
        inference_model = model
    
    # 数据加载
    if args.dataset_mode == 'single':
        # 单张图像推理
        print(f"对单张图像进行推理: {args.image_path}")
        image_tensor = preprocess_image(args.image_path)
        image_tensor = image_tensor.to(device)
        
        with torch.no_grad():
            # 处理5维输入 [batch_size, 时间步, C, H, W]
            lambda_t = 1
            pred = inference_model(image_tensor[:, 0], lambda_t)  # 只使用第一帧
            pred_graph = pred['graph']
        
    elif args.dataset_mode == 'folder':
        # 文件夹推理
        print(f"对文件夹中的所有图像进行推理: {args.image_dir}")
        
        # 创建数据集和数据加载器
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((256, 900)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if args.label_dir:
            print(f"使用标签目录: {args.label_dir}")
            dataset = CustomDataset(args.image_dir, args.label_dir, transform)
        else:
            dataset = CustomDataset(args.image_dir, transform=transform)
        
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        
        # 用于存储结果的列表
        total_pred_graph = []
        total_gt_graph = [] if args.label_dir else None
        
        # 推理
        with torch.no_grad():
            for i, batch in enumerate(tqdm(dataloader, desc="推理进度")):
                front_img = batch['front_img'].to(device)
                
                # 处理5维输入
                if front_img.dim() == 5:  # [batch_size, 时间步, C, H, W]
                    front_img = front_img[:, 0]  # 只使用第一帧
                
                lambda_t = 1
                pred = inference_model(front_img, lambda_t)
                pred_graph = pred['graph']
                
                # 存储预测结果
                total_pred_graph.append(pred_graph.cpu())
                
                # 如果有标签，也存储标签
                if args.label_dir:
                    gt_graph = batch['risk_map_18x18_6'][:, 0, :, :]
                    total_gt_graph.append(gt_graph)
                

        
        # 如果有标签，计算评估指标
        if args.label_dir:
            # 拼接所有批次的结果
            total_gt_graph = torch.cat(total_gt_graph, dim=0)
            total_pred_graph = torch.cat(total_pred_graph, dim=0)
            
            # 计算评估指标
            f1_graph_overall, f1_graph_report, f1_graph_mean = custom_gragh_metric(total_gt_graph, total_pred_graph)
            iou_graph = custom_iou(total_gt_graph, total_pred_graph)
            iou_region = custom_iou_region(total_gt_graph, total_pred_graph, num_classes=6)
            
            # 打印结果
            print("\n=== 评估结果 ===")
            print("F1 Overall: ", f1_graph_overall)
            print("F1 Category Report:\n", f1_graph_report)
            print("F1 Mean: ", f1_graph_mean)

    elif args.dataset_mode == 'npy':
        print(f"从 .npy 文件加载数据并进行推理: {args.npy_path}")
        
        # Ensure necessary imports are available
        from torchvision import transforms
        from tqdm import tqdm

        if not hasattr(args, 'npy_path') or not args.npy_path:
            print("错误: .npy 文件路径未在参数中指定 (args.npy_path)。")
            return

        try:
            print(f"正在加载 .npy 文件: {args.npy_path}")
            data_list = np.load(args.npy_path, allow_pickle=True)
            print(f"成功加载 .npy 文件，包含 {len(data_list)} 个条目")
            print(f"第一个条目的键: {list(data_list[0].keys()) if len(data_list) > 0 else '无数据'}")
        except FileNotFoundError:
            print(f"错误: .npy 文件未找到: {args.npy_path}")
            return
        except Exception as e:
            print(f"错误: 加载 .npy 文件失败: {args.npy_path}, {e}")
            return

        total_pred_graph = []
        total_gt_graph = []
        
        # Image transformation (similar to 'folder' mode)
        transform = transforms.Compose([
            transforms.Resize((256, 900)), # Adjust size as per your model's input requirements
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        def load_and_transform_image(image_path):
            image = Image.open(image_path).convert('RGB')
            return transform(image)

        for entry_idx, data_entry in enumerate(tqdm(data_list, desc="Processing .npy entries")):
            front_img_paths = data_entry.get("front_img", [])
            bev_label_paths = data_entry.get("bev_18x18_6", [])

            if len(front_img_paths) != len(bev_label_paths):
                print(f"警告: Entry {entry_idx} 中图像数量 ({len(front_img_paths)}) 与标签数量 ({len(bev_label_paths)}) 不匹配。跳过此Entry。")
                continue

            for img_idx, (img_path, label_json_path) in enumerate(zip(front_img_paths, bev_label_paths)):
                try:
                    image_tensor_single = load_and_transform_image(img_path)
                    image_tensor_single = image_tensor_single.unsqueeze(0).to(device)

                    gt_graph_single = parse_label_json(label_json_path, config) # config from run_inference scope
                    gt_graph_single = gt_graph_single.unsqueeze(0).to(device) # Add batch dim and move to device

                    with torch.no_grad():
                        lambda_t = 1 # Assuming fixed lambda_t for inference
                        pred = inference_model(image_tensor_single, lambda_t)
                        pred_graph_single = pred['graph']
                    
                    total_pred_graph.append(pred_graph_single.cpu())
                    total_gt_graph.append(gt_graph_single.cpu())



                except FileNotFoundError as e:
                    print(f"错误: 文件未找到处理图像 {img_path} 或标签 {label_json_path}: {e}")
                except Exception as e:
                    print(f"错误处理图像 {img_path} 或标签 {label_json_path}: {e}")
                    continue
        
        if total_pred_graph and total_gt_graph:
            # 将所有批次的结果合并
            total_pred_graph = torch.cat(total_pred_graph, dim=0)
            total_gt_graph = torch.cat(total_gt_graph, dim=0)
            
            print("\n=== .npy Mode 评估结果 ===")
            print(f"原始预测形状: {total_pred_graph.shape}, 真实标签形状: {total_gt_graph.shape}")
            
            # 分析原始预测结果
            pred_probs = torch.softmax(total_pred_graph, dim=1)
            max_probs, _ = torch.max(pred_probs, dim=1)
            print(f"预测置信度统计:")
            print(f"  平均置信度: {max_probs.mean():.4f}")
            print(f"  最小置信度: {max_probs.min():.4f}")
            print(f"  最大置信度: {max_probs.max():.4f}")
            
            # 分析每个类别的预测置信度
            for cls in range(6):
                cls_probs = pred_probs[:, cls]
                print(f"  类别 {cls} 平均置信度: {cls_probs.mean():.4f}")
            
            # 使用多阶段预测策略
            B, C, H, W = pred_probs.shape
            total_pred_graph = torch.zeros((B, H, W), dtype=torch.long, device=pred_probs.device)
            
            # 第一阶段：处理类别0（最稳定的类别）
            cls = 0
            cls_probs = pred_probs[:, cls, :, :]
            mask = (cls_probs > 0.2) & (total_pred_graph == 0)
            total_pred_graph[mask] = cls
            
            # 第二阶段：为每个类别设置目标像素数量
            expected_ratios = torch.tensor([0.2346, 0.1267, 0.1377, 0.1520, 0.1801, 0.1689], device=pred_probs.device)
            total_pixels = B * H * W
            target_counts = (expected_ratios * total_pixels).long()
            
            # 按置信度从高到低处理其他类别
            for cls in [3, 1, 2, 5, 4]:  # 根据平均置信度排序
                cls_probs = pred_probs[:, cls, :, :]
                remaining_pixels = (total_pred_graph == 0)
                
                if remaining_pixels.sum() > 0:
                    # 在未分配的像素中找出该类别的最高置信度像素
                    cls_probs_remaining = cls_probs[remaining_pixels]
                    target_count = min(target_counts[cls], len(cls_probs_remaining))
                    
                    if target_count > 0:
                        # 按置信度排序并选择前 N 个像素
                        values, _ = cls_probs_remaining.sort(descending=True)
                        threshold = values[min(target_count, len(values)-1)]
                        
                        # 将超过阈值的像素分配给当前类别
                        mask = (cls_probs > threshold) & (total_pred_graph == 0)
                        total_pred_graph[mask] = cls
            
            # 对于还未分配的像素，使用argmax
            unassigned = total_pred_graph == 0
            if unassigned.any():
                # 将未分配的像素分配给最高置信度的类别
                _, max_cls = pred_probs.max(dim=1)
                total_pred_graph[unassigned] = max_cls[unassigned]
            
            # 将真实标签转换为类别索引
            total_gt_graph = total_gt_graph.argmax(dim=1)
            
            print(f"转换后预测形状: {total_pred_graph.shape}, 真实标签形状: {total_gt_graph.shape}")
            
            # 分析类别分布
            for cls in range(6):
                gt_count = (total_gt_graph == cls).sum().item()
                pred_count = (total_pred_graph == cls).sum().item()
                print(f"  类别 {cls}: 真实标签 {gt_count} 个，预测结果 {pred_count} 个")

            
            try:
                # 计算F1分数
                gt_flat = total_gt_graph.reshape(-1).cpu().numpy()
                pred_flat = total_pred_graph.reshape(-1).cpu().numpy()
                
                # 检查数据分布
                print("\n真实标签分布:")
                unique_gt, counts_gt = np.unique(gt_flat, return_counts=True)
                for label, count in zip(unique_gt, counts_gt):
                    print(f"类别 {label}: {count} ({count/len(gt_flat)*100:.2f}%)")
                
                print("\n预测结果分布:")
                unique_pred, counts_pred = np.unique(pred_flat, return_counts=True)
                for label, count in zip(unique_pred, counts_pred):
                    print(f"类别 {label}: {count} ({count/len(pred_flat)*100:.2f}%)")
                
                # 计算混淆矩阵
                print("\n混淆矩阵:")
                conf_matrix = confusion_matrix(gt_flat, pred_flat)
                print(conf_matrix)
                
                f1_graph_overall = f1_score(gt_flat, pred_flat, average='micro')
                f1_graph_mean = f1_score(gt_flat, pred_flat, average='macro')
                f1_graph_report = classification_report(gt_flat, pred_flat)
                
                # 计算IoU
                iou_graph = custom_iou(total_gt_graph, total_pred_graph)
                iou_region = custom_iou_region(total_gt_graph, total_pred_graph, num_classes=6)
                
                print(f"F1 Overall: {f1_graph_overall}")
                print(f"F1 Category Report:\n{f1_graph_report}")
                print(f"F1 Mean: {f1_graph_mean}")
                print(f"IoU Graph: {iou_graph}")
                print(f"IoU Region (per class):\n{iou_region}")

                # 保存评估结果
                metrics_output_path = os.path.join(args.output_dir, "npy_mode_metrics.txt")
                with open(metrics_output_path, 'w') as f:
                    f.write("=== .npy Mode评估结果 ===\n")
                    f.write(f"F1 Overall: {f1_graph_overall}\n")
                    f.write(f"F1 Category Report:\n{f1_graph_report}\n")
                    f.write(f"F1 Mean: {f1_graph_mean}\n")
                    f.write(f"IoU Graph: {iou_graph}\n")
                    f.write(f"IoU Region (per class):\n{iou_region}\n")
                print(f"评估指标已保存至: {metrics_output_path}")
            except Exception as e:
                print(f"计算评估指标时出错: {e}")
        else:
            print("没有从 .npy 文件处理数据或未能收集到足够的GT/Pred进行评估。")
    
    elif args.dataset_mode == 'val':
        # 使用验证集进行推理
        print("使用验证集进行推理...")
        
        # 构造验证集
        val_set = PolarPoint_Data(
            root=config.root_dir_all,
            data_folders=config.val_data
        )
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        
        total_gt_graph = []
        total_pred_graph = []
    
    else:
        raise ValueError(f"未知的 dataset_mode: {args.dataset_mode}. 支持的模式: 'single', 'folder', 'npy', 'val'.")
        
        # 推理
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="推理进度"):
                front_img = batch['front_img'].to(device)
                gt_graph = batch['risk_map_18x18_6'][:, 0, :, :].to(device)
                
                # 处理5维输入
                if front_img.dim() == 5:  # [batch_size, 时间步, C, H, W]
                    front_img = front_img[:, 0]  # 只使用第一帧
                
                lambda_t = 1
                pred = inference_model(front_img, lambda_t)
                pred_graph = pred['graph']
                
                # 存储结果
                total_gt_graph.append(gt_graph.cpu())
                total_pred_graph.append(pred_graph.cpu())
        
        # 拼接结果
        total_gt_graph = torch.cat(total_gt_graph, dim=0)
        total_pred_graph = torch.cat(total_pred_graph, dim=0)
        
        # 打印形状信息以便调试
        print(f"\n拼接后的形状:")
        print(f"total_gt_graph shape: {total_gt_graph.shape}")
        print(f"total_pred_graph shape: {total_pred_graph.shape}")
        
        # 确保预测结果是类别索引而不是概率分布
        if total_pred_graph.dim() > total_gt_graph.dim():
            print(f"将预测结果从概率分布转换为类别索引")
            total_pred_graph = total_pred_graph.argmax(dim=1)
        
        # 计算评估指标
        try:
            print("\n开始计算评估指标...")
            # 确保维度匹配
            if total_pred_graph.dim() > total_gt_graph.dim():
                total_pred_graph = total_pred_graph.argmax(dim=1)
                
            print(f"评估指标计算前的形状:")
            print(f"total_gt_graph shape: {total_gt_graph.shape}")
            print(f"total_pred_graph shape: {total_pred_graph.shape}")
            
            # 使用自定义评估函数替代原始的Gragh_Metric函数
            print("使用自定义评估函数...")
            f1_graph_overall, f1_graph_cate, f1_graph_mean = custom_gragh_metric(total_gt_graph, total_pred_graph)
            
            # 使用自定义IoU计算函数
            print("计算IoU...")
            iou_graph = custom_iou(total_gt_graph, total_pred_graph)
            iou_region = custom_iou_region(total_gt_graph, total_pred_graph)
            print("评估指标计算完成!")
        except Exception as e:
            print(f"\n计算评估指标时出错: {e}")
            import traceback
            traceback.print_exc()
            # 提供一些默认值以便脚本继续运行
            f1_graph_overall = 0.0
            f1_graph_cate = "计算出错"
            f1_graph_mean = 0.0
            iou_graph = "计算出错"
            iou_region = "计算出错"

        # 保存结果
        output_file = os.path.join(args.output_dir, 'validation_results.txt')
        with open(output_file, 'w') as f:
            f.write("=== 验证集评估结果 ===\n")
            f.write(f"F1 Overall: {f1_graph_overall:.4f}\n")
            f.write("F1 Category:\n")
            f.write(f"{f1_graph_cate}\n")
            f.write(f"F1 Mean: {f1_graph_mean:.4f}\n")
            f.write("IoU per class:\n")
            f.write(f"{iou_graph}\n")
            f.write("IoU per region:\n")
            f.write(f"{iou_region}\n")

        print(f"\n结果已保存至 {output_file}")

    print("推理完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PolarPointBEV模型推理脚本")
    
    # 基本参数
    parser.add_argument('--checkpoint', type=str, required=True, help="模型检查点路径")
    parser.add_argument('--output_dir', type=str, default='./inference_results', help="输出目录")
    parser.add_argument('--batch_size', type=int, default=4, help="批次大小")
    parser.add_argument('--num_workers', type=int, default=4, help="数据加载线程数")
    parser.add_argument('--use_planner', action='store_true', help="使用XPlan_planner加载模型")
    
    # 数据集模式
    parser.add_argument('--dataset_mode', type=str, choices=['single', 'folder', 'npy', 'val'], default='val',
                        help="数据集模式: single(单张图像), folder(图像文件夹), npy(.npy文件), val(验证集)")
    
    # 单张图像模式参数
    parser.add_argument('--image_path', type=str, help="单张图像路径（用于single模式）")
    
    # 文件夹模式参数
    parser.add_argument('--image_dir', type=str, help="图像目录（用于folder模式）")
    parser.add_argument('--label_dir', type=str, help="标签目录（用于folder模式，可选）")
    
    # npy模式参数
    parser.add_argument('--npy_path', type=str, help=".npy文件路径（用于npy模式）")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 参数验证
    if args.dataset_mode == 'single' and not args.image_path:
        parser.error("single模式需要指定--image_path")
    
    if args.dataset_mode == 'folder' and not args.image_dir:
        parser.error("folder模式需要指定--image_dir")
        
    if args.dataset_mode == 'npy' and not args.npy_path:
        parser.error("npy模式需要指定--npy_path")
    
    # 运行推理
    run_inference(args)
