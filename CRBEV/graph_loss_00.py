import torch
import torch.nn.functional as F


class CombinedLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2, weight=None, smooth=0.1):
        super(CombinedLoss, self).__init__()

        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(weight=weight)
        self.ordinal_loss = OrdinalRegressionLoss(weight=weight)
        self.dice_loss = DiceLoss(weight=weight)

        # 用于自适应权重调整的参数
        self.register_buffer('running_ce_loss', torch.tensor(0.0))
        self.register_buffer('running_focal_loss', torch.tensor(0.0))
        self.register_buffer('running_ord_loss', torch.tensor(0.0))
        self.register_buffer('running_dice_loss', torch.tensor(0.0))
        self.momentum = 0.9

        self.ce_weight = 0.25     # 降低交叉熵损失权重
        self.focal_weight = 0.4   # 保持Focal Loss权重不变
        self.ord_weight = 0.1     # 保持序数回归损失权重不变
        self.dice_weight = 0.25   # 增加Dice Loss权重

    def forward(self, inputs, targets):
        # 计算各种损失，并确保它们是非负的
        ce_loss = self.cross_entropy_loss(inputs, targets)

        try:
            focal_loss = self.focal_loss(inputs, targets)
        except Exception as e:
            print(f"Warning: Failed to compute focal loss: {e}")
            focal_loss = torch.tensor(0.0, device=inputs.device)
            
        try:
            ord_loss = self.ordinal_loss(inputs, targets)
        except Exception as e:
            print(f"Warning: Failed to compute ordinal loss: {e}")
            ord_loss = torch.tensor(0.0, device=inputs.device)
            
        try:
            dice_loss = self.dice_loss(inputs, targets)
        except Exception as e:
            print(f"Warning: Failed to compute dice loss: {e}")
            dice_loss = torch.tensor(0.0, device=inputs.device)
        
        # 更新运行平均值
        self.running_ce_loss = self.momentum * self.running_ce_loss + (1 - self.momentum) * ce_loss.detach()
        self.running_focal_loss = self.momentum * self.running_focal_loss + (1 - self.momentum) * focal_loss.detach()
        self.running_ord_loss = self.momentum * self.running_ord_loss + (1 - self.momentum) * ord_loss.detach()
        self.running_dice_loss = self.momentum * self.running_dice_loss + (1 - self.momentum) * dice_loss.detach()
        
        # 组合损失函数，确保结果为非负
        total_loss = (
            self.ce_weight * ce_loss + 
            self.focal_weight * focal_loss + 
            self.ord_weight * ord_loss + 
            self.dice_weight * dice_loss
        )
        
        # 确保总损失为非负
        return torch.abs(total_loss)


# Focal Loss
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha   # 类别权重
        self.gamma = gamma   # 调节因子
        self.reduction = reduction # "mean"返回均值损失，"sum"返回总损失

    def forward(self, inputs, targets):
        # 使用log_softmax和nll_loss计算交叉熵，这样更稳定
        log_probs = F.log_softmax(inputs, dim=1)   # 第一步：计算log(softmax(x))
        CE_loss = F.nll_loss(log_probs, targets, reduction='none')  # 第二步：计算负对数似然损失  -log(y_i)
        
        # 计算focal loss
        pt = torch.exp(-CE_loss)  # 第三步：计算正确类别的预测概率：
        focal_loss = (1 - pt) ** self.gamma * CE_loss  # 第四步：Focal Loss 计算公式

        if self.alpha is not None:
            alpha_weight = self.alpha[targets]
            focal_loss = alpha_weight * focal_loss

        # 确保损失为非负
        focal_loss = torch.abs(focal_loss)

        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()


# Ordinal Regression Loss
class OrdinalRegressionLoss(torch.nn.Module):
    def __init__(self, weight=None, smooth_factor=0.1):
        super(OrdinalRegressionLoss, self).__init__()
        self.weight = weight
        self.smooth_factor = smooth_factor

    def forward(self, inputs, targets):
        # 基本交叉熵损失
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight)
        
        # 计算类别之间的平滑性惩罚
        # 使用softmax获取概率分布
        probs = F.softmax(inputs, dim=1)
        
        # 计算相邻类别之间的差异  值越大 说明模型的预测在类别之间的跳变越剧烈，序列信息约束越差
        ord_penalty = torch.abs(probs[:, 1:] - probs[:, :-1]).mean()
        
        # 处理4D输入的情况
        if len(inputs.shape) == 4:  # (B, C, H, W)
            # 对于4D输入，我们跳过KL散度计算，只使用交叉熵和序数惩罚
            return ce_loss + 0.3 * ord_penalty
        else:
            # 对于2D输入，添加额外的KL散度惩罚
            targets_one_hot = F.one_hot(targets, inputs.size(1)).float()
            target_probs = targets_one_hot * (1 - self.smooth_factor) + self.smooth_factor / inputs.size(1)
            kl_div = F.kl_div(F.log_softmax(inputs, dim=1), target_probs, reduction='batchmean')
            
            # 确保kl_div为非负
            kl_div = torch.abs(kl_div)
            
            # 返回非负损失
            return ce_loss + 0.3 * ord_penalty + 0.2 * kl_div


# Dice Loss
class DiceLoss(torch.nn.Module):
    def __init__(self, weight=None, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.weight = weight
        self.smooth = smooth
        
    def forward(self, inputs, targets):
        # 将输入转换为概率
        probs = F.softmax(inputs, dim=1)
        
        num_classes = inputs.size(1)  # input.size = [B, C, H, W]
        
        # 处理输入维度
        if len(inputs.shape) == 4:  # (B, C, H, W)
            # 2D数据（图像）
            # 确保targets是长整型
            targets = targets.long()
            
            # 简化处理方式，直接计算每个类别的预测和真实掩码
            dice_scores = []
            for cls in range(num_classes):  # 0 1 2 3 4
                # 创建当前类别的真实掩码
                target_mask = (targets == cls).float()
                # 获取当前类别的预测概率
                pred_mask = probs[:, cls]
                
                # 计算交集和并集
                intersection = (pred_mask * target_mask).sum()
                union = (pred_mask * pred_mask).sum() + (target_mask * target_mask).sum()
                
                # 计算Dice系数
                dice = (2. * intersection + self.smooth) / (union + self.smooth)
                dice_scores.append(dice)
            
            # 计算所有类别的平均Dice系数
            dice = torch.stack(dice_scores).mean()
        else:  # (B, C)
            # 1D数据
            targets_one_hot = F.one_hot(targets, num_classes).float()
            
            # 计算每个类别的Dice系数
            intersection = torch.sum(probs * targets_one_hot, dim=0)
            cardinality = torch.sum(probs * probs + targets_one_hot * targets_one_hot, dim=0)
            dice = (2. * intersection + self.smooth) / (cardinality + self.smooth)
            dice = dice.mean()
        
        # 确保dice系数在0-1之间
        dice = torch.clamp(dice, 0.0, 1.0)
        
        # 应用权重（对于4D情况，我们已经计算了平均值，所以这里不需要应用权重）
        if self.weight is not None and len(inputs.shape) != 4:
            weight = self.weight.to(inputs.device)
            dice = (dice * weight).mean() / weight.mean()
            
        # 返回1-dice作为损失，确保非负
        return (1.0 - dice).abs()
