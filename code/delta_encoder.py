"""The Delta-Encoder of CoPE-VideoLM (paper Sec. 3.2 and Appendix B), in PyTorch.

Input:   one fused P-frame = motion vectors (H, W, 2) + residual (H, W, 3)
Output:  N = 8 tokens of width d, the same width as the vision encoder's tokens

The weights here are random. This shows the mechanism and the shapes, not results.

Not stated in the paper, so these are our choices: the feed-forward size, learned
position embeddings, and the strides that give ResNet-18 an H/16 grid.
"""
import torch
from torch import nn


class QueryPooler(nn.Module):
    """Compress a grid of features into K tokens.

    K learned query tokens are put in front of the grid features. Ordinary
    self-attention runs over everything, so the queries can read the whole grid.
    We then keep only the K query positions.
    """

    def __init__(self, d, k, grid, layers=4, heads=9, ff_mult=4):
        super().__init__()
        self.k = k
        self.queries = nn.Parameter(torch.randn(1, k, d) * 0.02)
        self.position = nn.Parameter(torch.zeros(1, grid, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff_mult * d, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, features):                                   # (B, grid, d)
        q = self.queries.expand(len(features), -1, -1)
        x = torch.cat([q, features + self.position], dim=1)        # (B, K + grid, d)
        return self.blocks(x)[:, :self.k]                          # (B, K, d)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        same = c_in == c_out and stride == 1
        self.skip = nn.Identity() if same else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


def resnet18_stride16():
    """ResNet-18 without its pooling and classifier. The last stage keeps its
    resolution, so the grid is H/16 x W/16 and matches the motion branch."""
    blocks, c = [], 64
    for width, stride in ((64, 1), (128, 2), (256, 2), (512, 1)):
        blocks += [ResBlock(c, width, stride), ResBlock(width, width, 1)]
        c = width
    return nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                         nn.MaxPool2d(3, 2, 1), *blocks)


class DeltaEncoder(nn.Module):
    def __init__(self, size=224, d=1152, k_motion=4, k_residual=4, layers=4, heads=9, patch=16):
        super().__init__()
        self.patch, grid = patch, (size // patch) ** 2
        self.mlp = nn.Sequential(nn.Linear(patch * patch * 2, d), nn.GELU(), nn.Linear(d, d))
        self.motion = QueryPooler(d, k_motion, grid, layers, heads)
        self.resnet, self.widen = resnet18_stride16(), nn.Linear(512, d)
        self.residual = QueryPooler(d, k_residual, grid, layers, heads)

    def forward(self, tau, delta):
        """tau: (B, H, W, 2) motion vectors.  delta: (B, H, W, 3) residual."""
        B, H, W, _ = tau.shape
        p = self.patch

        # motion branch (Eq. 5): scale to [-1, 1], cut into 16x16 patches, MLP, pool
        lo, hi = tau.amin((1, 2, 3), keepdim=True), tau.amax((1, 2, 3), keepdim=True)
        t = 2 * (tau - lo) / (hi - lo).clamp(min=1e-6) - 1
        t = t.reshape(B, H // p, p, W // p, p, 2).transpose(2, 3).flatten(1, 2).flatten(2)
        tau_tok = self.motion(self.mlp(t))                         # (B, 4, d)

        # residual branch (Eq. 6): small CNN to the same grid, pool
        f = self.resnet(delta.permute(0, 3, 1, 2))                 # (B, 512, H/16, W/16)
        delta_tok = self.residual(self.widen(f.flatten(2).transpose(1, 2)))

        return torch.cat([tau_tok, delta_tok], dim=1)              # (B, 8, d)


def build_visual_sequence(frames, vision_encoder, delta_encoder):
    """The interleaved stream the LLM reads, in time order.

    frames: list of ("I", image) or ("P", tau, delta)
    Only I-frames touch the expensive vision encoder. The LLM itself is unchanged.
    """
    out = []
    for kind, *data in frames:
        out.append(vision_encoder(*data) if kind == "I" else delta_encoder(*data))
    return torch.cat(out, dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    d = 144                                                        # small, so it runs quickly
    enc = DeltaEncoder(d=d).eval()
    image = torch.rand(1, 224, 224, 3)
    tau, delta = torch.randint(-8, 9, (1, 224, 224, 2)).float(), torch.randn(1, 224, 224, 3)
    fake_vision_encoder = lambda im: torch.zeros(1, 196, d)        # stands in for SigLIP

    with torch.no_grad():
        print("one P-frame ->", tuple(enc(tau, delta).shape))
        group = [("I", image)] + [("P", tau, delta)] * 7           # one 8-second group
        print("one 8-second group ->", tuple(build_visual_sequence(group, fake_vision_encoder, enc).shape))

    size = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    with torch.device("meta"):                                     # count only, no memory
        full = DeltaEncoder(d=1152)
    print(f"parameters at d = 1152: ResNet {size(full.resnet):.1f}M, MLP {size(full.mlp):.1f}M, "
          f"two transformers {size(full.motion) + size(full.residual):.1f}M")
