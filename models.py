"""The two networks. Both map (B, 31, H, W) -> (B, 31, H, W) and predict a residual.
NAFNet takes the 31 bands as input channels; DnCNN denoises each band separately."""
import torch
import torch.nn as nn

C = 31


class DnCNN(nn.Module):
    """Zhang et al. 2017, 17 layers, width 64, applied band by band (each band is a grayscale image).

    The 31-bands-as-channels variant does not train: in tests it collapsed to the identity map
    (0.0 dB gain after thousands of steps, for any init, learning rate or width up to 192), while the
    same network on single bands gains 7+ dB within 600 steps. Band-wise DnCNN is also the usual
    per-band 2D baseline in the HSI literature: it ignores spectral correlation, which NAFNet uses.
    """
    bandwise = True

    def __init__(self, depth=17, width=64):
        super().__init__()
        layers = [nn.Conv2d(1, width, 3, padding=1), nn.ReLU(True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(True)]
        layers += [nn.Conv2d(width, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # (B, bands, H, W), any number of bands
        b, c, h, w = x.shape
        x = x.reshape(b * c, 1, h, w)
        chunk = len(x) if self.training else 8  # full 512x512 cubes: 8 bands at a time keeps VRAM < 1.5 GB
        return torch.cat([s - self.net(s) for s in x.split(chunk)]).reshape(b, c, h, w)


class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, c, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        m = x.mean(1, keepdim=True)
        v = (x - m).pow(2).mean(1, keepdim=True)
        return (x - m) / (v + 1e-6).sqrt() * self.weight + self.bias


class NAFBlock(nn.Module):
    """Chen et al. 2022: depthwise conv + SimpleGate + simplified channel attention, no nonlinear activations."""
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv3 = nn.Conv2d(c, c, 1)
        self.ffn1 = nn.Conv2d(c, 2 * c, 1)
        self.ffn2 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        a, b = self.conv2(self.conv1(self.norm1(x))).chunk(2, 1)
        y = a * b
        x = x + self.conv3(y * self.sca(y)) * self.beta
        a, b = self.ffn1(self.norm2(x)).chunk(2, 1)
        return x + self.ffn2(a * b) * self.gamma


class NAFNet(nn.Module):
    """Compact U-shaped NAFNet: width 32, one block per level (4.5 M params)."""
    def __init__(self, width=32, enc=(1, 1, 1, 1), mid=1, dec=(1, 1, 1, 1)):
        super().__init__()
        self.intro = nn.Conv2d(C, width, 3, padding=1)
        self.end = nn.Conv2d(width, C, 3, padding=1)
        self.encs, self.downs, self.ups, self.decs = (nn.ModuleList() for _ in range(4))
        c = width
        for n in enc:
            self.encs.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.mid = nn.Sequential(*[NAFBlock(c) for _ in range(mid)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decs.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        self.pad_to = 2 ** len(enc)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        ph, pw = -h % self.pad_to, -w % self.pad_to
        x = nn.functional.pad(inp, (0, pw, 0, ph), mode='reflect') if ph or pw else inp
        res = x
        x = self.intro(x)
        skips = []
        for enc, down in zip(self.encs, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.mid(x)
        for up, dec, s in zip(self.ups, self.decs, reversed(skips)):
            x = dec(up(x) + s)
        return (res + self.end(x))[..., :h, :w]


MODELS = {'dncnn': DnCNN, 'nafnet': NAFNet}
