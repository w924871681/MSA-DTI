from dataclasses import dataclass
import torch
@dataclass
class StatSpec:
    Z: torch.Tensor
    beta: torch.Tensor
    y: torch.Tensor | None = None
