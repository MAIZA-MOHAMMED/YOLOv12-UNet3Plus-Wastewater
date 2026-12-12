"""Bidirectional bridge, Eqs. (2)-(5) of the manuscript."""
import torch
from torch import nn


def roi_map(boxes, scores, height, width):
    """M_roi (Eq. 2). boxes: (N, 4) xyxy in segmentation-input pixels."""
    ys = torch.arange(height, device=boxes.device).view(1, -1, 1) + 0.5
    xs = torch.arange(width, device=boxes.device).view(1, 1, -1) + 0.5
    x1, y1, x2, y2 = (boxes[:, i].view(-1, 1, 1) for i in range(4))
    inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    return (inside * scores.view(-1, 1, 1)).sum(0, keepdim=True)  # (1, H, W)


class Bridge(nn.Module):
    def __init__(self, num_seg_classes=5, gamma=0.1, beta=0.1):
        super().__init__()
        self.conv = nn.Conv2d(num_seg_classes, 1, 1)
        nn.init.normal_(self.conv.weight, std=0.01)
        self.gamma = nn.Parameter(torch.tensor(gamma))
        self.beta = beta

    @staticmethod
    def forward_path(f_seg, m_roi):
        """Eq. (4). f_seg: (B, C, H, W); m_roi: (B, 1, H, W)."""
        return f_seg * (1.0 + m_roi)

    def reverse_path(self, seg_output, scale, tau):
        """Eqs. (3) and (5): one scalar per image gates box scale and threshold."""
        a = torch.sigmoid(self.conv(seg_output)).mean(dim=(1, 2, 3))
        return scale * (1 + self.gamma * a), tau * (1 - self.beta * a)
