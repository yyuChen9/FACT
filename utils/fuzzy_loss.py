import torch
import torch.nn as nn


def t_norm(a, b, mode="product"):
    if mode == "min":
        return torch.min(a, b)
    if mode == "product":
        return a * b
    if mode == "lukasiewicz":
        return torch.clamp(a + b - 1.0, min=0.0)
    raise ValueError(f"Unknown t-norm mode: {mode}")


def t_conorm(a, b, mode="product"):
    if mode == "min":
        # The t-conorm corresponding to the Goedel t-norm is maximum.
        return torch.max(a, b)
    if mode == "product":
        # Probabilistic sum.
        return a + b - a * b
    if mode == "lukasiewicz":
        return torch.clamp(a + b, max=1.0)
    raise ValueError(f"Unknown t-conorm mode: {mode}")


class SetLoss(nn.Module):
    """Fuzzy Jaccard loss over multi-label membership vectors."""

    def __init__(self, t_mode="product", eps=1e-8, reduction="mean"):
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum', or 'none'")
        self.t_mode = t_mode
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred, target):
        """Compute loss between predicted and target memberships of shape [B, C]."""
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)

        intersection = t_norm(pred, target, mode=self.t_mode).sum(dim=1)
        union = t_conorm(pred, target, mode=self.t_mode).sum(dim=1)
        loss = 1.0 - intersection / (union + self.eps)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def point_loss(y_pred, y_true, eps=1e-7):
    """Compute the point-level multi-label categorical loss."""
    y_pred = torch.clamp(y_pred, eps, 1 - eps)

    # Ratios for negative and positive target classes, respectively.
    neg_ratio = y_pred / (1 - y_pred)
    pos_ratio = (1 - y_pred) / y_pred
    neg_sum = torch.sum(neg_ratio * (1 - y_true), dim=-1)
    pos_sum = torch.sum(pos_ratio * y_true, dim=-1)

    loss = torch.log(1 + neg_sum) + torch.log(1 + pos_sum)
    return torch.mean(loss)


# Backward-compatible aliases for earlier experiment code.
FuzzyJaccardLoss = SetLoss
multilabel_categorical_crossentropy = point_loss
