import torch
import torch.nn.functional as F


class CombinedLoss_3(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2, weight=None, smooth=0.1):
        super(CombinedLoss_3, self).__init__()
            
        # 增加难样本的关注度
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')  # 增加gamma以更关注难样本
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(weight=weight)

        # 用于自适应权重调整的参数
        self.register_buffer('running_ce_loss', torch.tensor(0.0))
        self.register_buffer('running_focal_loss', torch.tensor(0.0))
        self.momentum = 0.95  # 增加动量以提供更稳定的权重

        # 损失权重
        self.ce_weight = 0.4     # 交叉熵权重
        self.focal_weight = 0.6   # Focal Loss权重

    def forward(self, inputs, targets):
        # 计算各种损失
        ce_loss = self.cross_entropy_loss(inputs, targets)
        
        try:
            focal_loss = self.focal_loss(inputs, targets)
        except Exception as e:
            print(f"Warning: Failed to compute focal loss: {e}")
            focal_loss = torch.tensor(0.0, device=inputs.device)

        # 更新运行平均值
        self.running_ce_loss = self.momentum * self.running_ce_loss + (1 - self.momentum) * ce_loss.detach()
        self.running_focal_loss = self.momentum * self.running_focal_loss + (1 - self.momentum) * focal_loss.detach()

        total_running_loss = self.running_ce_loss + self.running_focal_loss

        if total_running_loss > 0:
            dynamic_ce_weight = self.ce_weight * (self.running_ce_loss / total_running_loss).clamp(0.1, 0.4)
            dynamic_focal_weight = self.focal_weight * (self.running_focal_loss / total_running_loss).clamp(0.4, 0.6)
        else:
            dynamic_ce_weight = self.ce_weight
            dynamic_focal_weight = self.focal_weight
        
        # 组合损失函数
        total_loss = (
            dynamic_ce_weight * ce_loss + 
            dynamic_focal_weight * focal_loss
        )
        
        return torch.abs(total_loss)


# Focal Loss
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.5, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):  # inputs: torch.Size([4, 6, 18, 18]), targets: torch.Size([4, 18, 18])
        num_classes = inputs.size(1)
        
        # 处理4D输入 (B, C, H, W)
        if len(inputs.shape) == 4:
            B, C, H, W = inputs.shape
            # 使用reshape代替view，处理非连续内存
            inputs = inputs.reshape(B, C, -1)  # (B, C, H*W)
            inputs = inputs.transpose(1, 2)    # (B, H*W, C)
            inputs = inputs.reshape(-1, C)     # (B*H*W, C)
            targets = targets.reshape(-1)      # (B*H*W,)
        
        # 创建one-hot编码
        targets_one_hot = F.one_hot(targets, num_classes).float()
        
        # 应用label smoothing
        smooth_factor = 0.1
        targets_smooth = (1 - smooth_factor) * targets_one_hot + smooth_factor / num_classes
        
        # 计算log概率
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)
        
        # 计算focal loss时特别关注类别4
        class_weights = torch.ones_like(probs)
        class_weights[:, 1] = 1.2  # 增加类别1的权重
        
        # 计算focal weight
        focal_weight = (1 - probs) ** self.gamma
        focal_weight = focal_weight * class_weights
        
        # 计算损失
        loss = -(targets_smooth * log_probs * focal_weight).sum(dim=1)
        
        # 应用alpha权重（如果提供）
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            alpha_weight = alpha[targets]
            loss = alpha_weight * loss
        
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()
