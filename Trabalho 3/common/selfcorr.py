import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfCorrelation(nn.Module):
    """Copy-move cue: how similar each position is to the rest of the image (cf. BusterNet, Wu et al., ECCV 2018).

    The k highest cosine similarities, ignoring the neighbourhood, are projected and added to the features.
    shortcut: not flip/rotation invariant, compare with flipped features if mirrored copies are missed.
    """

    def __init__(self, dim, k=32, radius=3):
        super().__init__()
        self.k, self.radius = k, radius
        self.embed = nn.Conv2d(dim, 128, 1)
        self.out = nn.Sequential(nn.Conv2d(k, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, dim, 1))
        nn.init.zeros_(self.out[-1].weight)  # starts identical to the model without it
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, f):
        b, _, h, w = f.shape
        q = F.normalize(self.embed(f).flatten(2), dim=1)
        s = q.transpose(1, 2) @ q
        y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
        y, x = y.flatten(), x.flatten()
        near = ((y[:, None] - y).abs() <= self.radius) & ((x[:, None] - x).abs() <= self.radius)
        top = s.masked_fill(near, -1).topk(self.k, dim=-1).values
        return f + self.out(top.transpose(1, 2).reshape(b, self.k, h, w))
