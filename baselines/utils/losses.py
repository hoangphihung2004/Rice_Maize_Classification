import torch
import torch.nn as nn


class VarietyCELoss(nn.Module):
    """Standard Multi-class Cross Entropy Loss for Rice (93-class) & Maize (224-class) variety classification."""

    def __init__(self) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() > 1:
            targets = targets.argmax(dim=1)
        return self.criterion(logits, targets.long())
