import torch
import torch.nn as nn
import torch.nn.functional as F

class QuantRegressionLoss(nn.Module):
    def __init__(self, lambda_ic=2.0, lambda_rank=1.0, margin=0.005):
        super().__init__()
        self.huber = nn.HuberLoss(delta=0.02) 
        self.lambda_ic = lambda_ic
        self.lambda_rank = lambda_rank
        self.margin = margin

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        
        loss_huber = self.huber(pred, target)

        if pred.size(0) > 1:
            pred_mean = pred.mean()
            target_mean = target.mean()
            pred_diff = pred - pred_mean
            target_diff = target - target_mean
            
            num = torch.sum(pred_diff * target_diff)
            den = torch.sqrt(torch.sum(pred_diff ** 2) * torch.sum(target_diff ** 2) + 1e-8)
            loss_ic = - (num / den)  
            
            half = pred.size(0) // 2
            pred1, pred2 = pred[:half], pred[half:2*half]
            target1, target2 = target[:half], target[half:2*half]
            
            y_sign = torch.sign(target1 - target2)
            valid_mask = (y_sign != 0)
            if valid_mask.any():
                loss_rank = F.margin_ranking_loss(
                    pred1[valid_mask], pred2[valid_mask], y_sign[valid_mask], margin=self.margin
                )
            else:
                loss_rank = 0.0
        else:
            loss_ic = 0.0
            loss_rank = 0.0

        return loss_huber + self.lambda_ic * loss_ic + self.lambda_rank * loss_rank
