"""Recommendation module (128-64-32-4) with output clamp and optional rate limiter."""
import torch
from torch import nn


class Recommender(nn.Module):
    def __init__(self, lower, upper, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 4))
        self.register_buffer("lower", torch.tensor(lower, dtype=torch.float32))
        self.register_buffer("upper", torch.tensor(upper, dtype=torch.float32))

    def forward(self, x):
        return torch.clamp(self.net(x), self.lower, self.upper)


def rate_limit(u_new, u_prev, max_step):
    """For deployment only; not used in the reported evaluation."""
    step = torch.as_tensor(max_step, dtype=u_new.dtype)
    return u_prev + torch.clamp(u_new - u_prev, -step, step)
