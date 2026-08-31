import torch, torch.nn as nn, torch.nn.functional as F


class TumourCNN(nn.Module):
    """Compact residual CNN for 3-class tumour typing (trained from scratch:
    no ImageNet weights, so the comparison is not confounded by pretraining data)."""
    def __init__(self, n_cls=3, width=32):
        super().__init__()
        w = width
        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, w), blk(w, 2*w), blk(2*w, 4*w), blk(4*w, 4*w))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(4*w, n_cls))
    def forward(self, x):
        return self.head(self.f(x))


class UNet(nn.Module):
    """Small U-Net for tumour delineation (the segmentation surrogate for RT contouring)."""
    def __init__(self, base=16):
        super().__init__()
        b = base
        def cb(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.e1, self.e2, self.e3, self.e4 = cb(1, b), cb(b, 2*b), cb(2*b, 4*b), cb(4*b, 8*b)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2); self.d3 = cb(8*b, 4*b)
        self.u2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2); self.d2 = cb(4*b, 2*b)
        self.u1 = nn.ConvTranspose2d(2*b, b, 2, 2);   self.d1 = cb(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()


def bce_dice(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)
