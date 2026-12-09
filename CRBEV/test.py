import torch
from torch.utils.data import DataLoader
import argparse
from PolarPointBEV.model import XPlan
from PolarPointBEV.config import GlobalConfig
from PolarPointBEV.data import PolarPoint_Data
from PolarPointBEV.metric import Gragh_Metric, Cal_IoU, Cal_IoU_region

from train import XPlan_planner
from PolarPointBEV.model import XPlan  # 模型

config = GlobalConfig()
pred_model = XPlan(config)
def run_test(checkpoint_path, batch_size=4, num_workers=8):
    print("Run test...")
    # 加载配置
    config = GlobalConfig()

    # 构造验证集或测试集
    val_set = PolarPoint_Data(
        root=config.root_dir_all,
        data_folders=config.val_data
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    # 加载模型
    model = XPlan_planner.load_from_checkpoint(checkpoint_path, config=config, lr=1e-5)
    model.eval()
    model.cuda()

    total_gt_graph = []
    total_pred_graph = []

    num = 1
    with torch.no_grad():
        for batch in val_loader:
            front_img = batch['front_img'].cuda()
            gt_graph = batch['risk_map_18x18_6'][:, 0, :, :].cuda()
            # front_img = batch['front_img']
            # gt_graph = batch['risk_map_18x18_6'][:, 0, :, :]
            # 处理5维输入
            if front_img.dim() == 5:  # [batch_size, 包含的张数, C, H, W]
                # 选择第一张图片进行处理
                front_img = front_img[:, 0]  # 变成 [batch_size, C, H, W]
            lambda_t = 1
            # pred = model.model(front_img, lambda_t)
            pred = pred_model.forward(front_img, lambda_t)
            pred_graph = pred['graph']
            print("pred -> ",num)
            num += 1

            total_gt_graph.append(gt_graph.cpu())
            total_pred_graph.append(pred_graph.cpu())
            # total_gt_graph.append(gt_graph)
            # total_pred_graph.append(pred_graph)

    # 拼接预测结果
    total_gt_graph = torch.cat(total_gt_graph, dim=0)
    total_pred_graph = torch.cat(total_pred_graph, dim=0)

    # 评估指标
    f1_graph_overall, f1_graph_cate, f1_graph_mean = Gragh_Metric(total_gt_graph, total_pred_graph)
    iou_graph = Cal_IoU(total_gt_graph, total_pred_graph)
    iou_region = Cal_IoU_region(total_gt_graph, total_pred_graph)

    print("\n=== Test Results ===")
    print("F1 Overall: ", f1_graph_overall)
    print("F1 Category:\n", f1_graph_cate)
    print("F1 Mean: ", f1_graph_mean)
    print("IoU per class:\n", iou_graph)
    print("IoU per region:\n", iou_region)

    output_file = args.out
    with open(output_file, 'w') as f:
        f.write("=== Test Results ===\n")
        f.write(f"F1 Overall: {f1_graph_overall:.4f}\n")
        f.write("F1 Category:\n")
        f.write(f"{f1_graph_cate.cpu().numpy()}\n")
        f.write(f"F1 Mean: {f1_graph_mean:.4f}\n")
        f.write("IoU per class:\n")
        f.write(f"{iou_graph.cpu().numpy()}\n")
        f.write("IoU per region:\n")
        f.write(f"{iou_region.cpu().numpy()}\n")

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    print("Start...")
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./log/XPlan/epoch=05-val_loss=0.094.ckpt', help="Path to model checkpoint")
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--out', type=str, default='./test_liulei/test_results.txt', help="Output file path for test results")

    args = parser.parse_args()

    run_test(args.checkpoint, batch_size=args.batch_size)
