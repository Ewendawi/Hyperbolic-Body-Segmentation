import torch

@torch.no_grad()
def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    # pred/target: (N,H,W) int64
    k = (target >= 0) & (target < num_classes)
    idx = num_classes * target[k].view(-1) + pred[k].view(-1)
    cm = torch.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)
    return cm

@torch.no_grad()
def miou_from_cm(cm: torch.Tensor) -> float:
    # cm: (C,C)
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = torch.where(denom > 0, tp.float() / denom.float(), torch.zeros_like(denom).float())
    return float(iou.mean().item())