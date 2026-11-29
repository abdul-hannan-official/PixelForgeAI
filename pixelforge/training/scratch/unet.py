"""A compact, readable UNet for learning how diffusion models work.

What is this network for?
-------------------------
A diffusion model learns to *remove noise* from images. During training we take
a clean image ``x0``, add a random amount of Gaussian noise to get ``x_t`` (the
amount is controlled by the "timestep" ``t``), and ask the network:

    "Given the noisy image x_t and the timestep t, what noise was added?"

The network therefore takes an image and outputs a tensor of the *same shape*
(the predicted noise, usually called epsilon). A UNet is perfect for this:

    input image ──► [down] ─► [down] ─► [middle] ─► [up] ─► [up] ──► output
                      │          │                    ▲       ▲
                      └──────────┼──── skip ──────────┼───────┘
                                 └──── skip ──────────┘

* The **down path** shrinks the image (64→32→16…) while increasing channels, so
  deeper layers see "the big picture".
* The **up path** grows it back to full size.
* **Skip connections** copy fine details from the down path to the up path so
  the network doesn't lose sharp edges.

Extra ingredients used by diffusion UNets (all explained below):
* sinusoidal **timestep embedding** – tells every layer how noisy the input is;
* **ResBlocks** with GroupNorm + SiLU – the main building block;
* **self-attention** at low resolution – lets distant pixels "talk";
* optional **class conditioning** – "draw a circle" vs "draw a square", with a
  special *null class* so we can use classifier-free guidance (CFG).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Timestep embedding
# --------------------------------------------------------------------------- #
def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Turn integer timesteps ``t`` (shape [B]) into vectors (shape [B, dim]).

    A single number like ``t=537`` is hard for a network to use directly. The
    Transformer paper's trick: describe it with many sine/cosine waves of
    different frequencies. Low-frequency waves change slowly with t (coarse
    information), high-frequency waves change quickly (fine information).
    Nearby timesteps get similar vectors, distant ones get different vectors.
    """
    half = dim // 2
    # Frequencies spaced geometrically from 1 down to 1/max_period.
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]          # [B, half]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, 2*half]
    if dim % 2 == 1:  # pad if dim is odd
        emb = F.pad(emb, (0, 1))
    return emb


def norm_layer(channels: int) -> nn.GroupNorm:
    """GroupNorm: normalises groups of channels; works well with tiny batches
    (unlike BatchNorm), which matters on a 4 GB GPU."""
    groups = 32 if channels % 32 == 0 else 8 if channels % 8 == 0 else 1
    return nn.GroupNorm(groups, channels)


# --------------------------------------------------------------------------- #
# 2. Building blocks
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    """Residual block: two 3x3 convolutions + the timestep information.

        x ─► GN ─► SiLU ─► conv ─► (+ time/class embedding) ─► GN ─► SiLU ─► dropout ─► conv ─► (+ x) ─►

    "Residual" means the input is added back at the end (``x + f(x)``); this
    makes deep networks much easier to train. If the channel count changes we
    use a 1x1 conv on the shortcut so the shapes match.
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = norm_layer(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        # Projects the embedding vector to one value per channel, which is
        # *added* to every pixel of that channel ("this is a very noisy image").
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.norm2 = norm_layer(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        # Start the last conv at zero so each block begins as the identity
        # function — a common trick that stabilises early training.
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]  # broadcast over H, W
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttentionBlock(nn.Module):
    """Multi-head self-attention over all pixels of a feature map.

    Convolutions only see a small neighbourhood (3x3). Attention lets *every*
    pixel look at *every other* pixel, which helps global structure (e.g. both
    sides of a circle agreeing on its size). Cost grows with (H*W)^2, so we only
    use it at low resolutions such as 8x8 or 16x16.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm = norm_layer(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)  # queries, keys, values
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)  # start as identity (see ResBlock)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))                       # [B, 3C, H, W]
        # Reshape to [B, heads, H*W, C/heads] for each of q, k, v.
        qkv = qkv.reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)     # each [B, heads, HW, d]
        # softmax(q·kᵀ / sqrt(d)) · v  — PyTorch's fused implementation does
        # exactly this, but with less memory than writing it out by hand.
        out = F.scaled_dot_product_attention(q, k, v)       # [B, heads, HW, d]
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)                          # residual again


class Downsample(nn.Module):
    """Halve the resolution with a stride-2 convolution (learned downsampling)."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Double the resolution: nearest-neighbour resize, then a 3x3 conv to smooth."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


# --------------------------------------------------------------------------- #
# 3. The UNet
# --------------------------------------------------------------------------- #
class UNet(nn.Module):
    """Noise-prediction UNet.

    Args:
        image_size: training resolution (only used to decide where attention goes).
        in_channels: 3 for RGB.
        base_channels: channel count at full resolution.
        channel_mults: one multiplier per resolution level, e.g. (1, 2, 2) gives
            levels with base*1, base*2, base*2 channels; every level except the
            last halves the resolution.
        num_res_blocks: ResBlocks per level on the down path.
        attn_resolutions: feature-map sizes that get self-attention (e.g. (8,)).
        dropout: dropout inside ResBlocks (helps with tiny datasets).
        num_classes: None → unconditional model. An int N → class-conditional;
            label N (one extra) is the *null class* meaning "no class given",
            used for classifier-free guidance.
        num_heads: attention heads.
    """

    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (8,),
        dropout: float = 0.1,
        num_classes: int | None = None,
        num_heads: int = 4,
    ):
        super().__init__()
        # Store the constructor arguments so checkpoints can rebuild the model.
        self.config = dict(
            image_size=image_size, in_channels=in_channels, base_channels=base_channels,
            channel_mults=list(channel_mults), num_res_blocks=num_res_blocks,
            attn_resolutions=list(attn_resolutions), dropout=dropout,
            num_classes=num_classes, num_heads=num_heads,
        )
        self.num_classes = num_classes
        emb_dim = base_channels * 4

        # Timestep embedding MLP: sinusoidal vector → richer learned vector.
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        # Class embedding: a learned vector per class (+1 for the null class).
        # It is simply ADDED to the time embedding, so every ResBlock knows
        # both "how noisy" and "what to draw".
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim) if num_classes else None

        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ---- Down path -------------------------------------------------------
        self.down = nn.ModuleList()
        skip_channels = [base_channels]  # channel counts of saved skip tensors
        ch, res = base_channels, image_size
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                layers = nn.ModuleList([ResBlock(ch, out_ch, emb_dim, dropout)])
                ch = out_ch
                if res in attn_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))
                self.down.append(layers)
                skip_channels.append(ch)
            if level != len(channel_mults) - 1:  # no downsample after the last level
                self.down.append(nn.ModuleList([Downsample(ch)]))
                skip_channels.append(ch)
                res //= 2

        # ---- Middle (lowest resolution) -------------------------------------
        self.mid = nn.ModuleList([
            ResBlock(ch, ch, emb_dim, dropout),
            AttentionBlock(ch, num_heads),
            ResBlock(ch, ch, emb_dim, dropout),
        ])

        # ---- Up path ---------------------------------------------------------
        # Mirror of the down path, with one extra block per level; every block
        # concatenates one skip tensor from the down path.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                layers = nn.ModuleList([
                    ResBlock(ch + skip_channels.pop(), out_ch, emb_dim, dropout)
                ])
                ch = out_ch
                if res in attn_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(ch))
                    res *= 2
                self.up.append(layers)

        # ---- Output: back to 3 channels (the predicted noise) ---------------
        self.out = nn.Sequential(norm_layer(ch), nn.SiLU(), nn.Conv2d(ch, in_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @property
    def null_class(self) -> int | None:
        """Label index meaning "unconditional" (only for class-conditional models)."""
        return self.num_classes

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """x: noisy images [B,3,H,W]; t: timesteps [B]; y: class labels [B] or None."""
        emb = self.time_mlp(timestep_embedding(t, self.config["base_channels"]))
        if self.class_emb is not None:
            if y is None:  # no label given → use the null class
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            emb = emb + self.class_emb(y)

        h = self.in_conv(x)
        skips = [h]
        for layers in self.down:
            for layer in layers:
                h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
            skips.append(h)

        for layer in self.mid:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        for layers in self.up:
            h = torch.cat([h, skips.pop()], dim=1)  # skip connection
            for layer in layers:
                h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        return self.out(h)


# --------------------------------------------------------------------------- #
# 4. Presets
# --------------------------------------------------------------------------- #
PRESETS: dict[str, dict] = {
    # ~3.6 M parameters, 32x32 images. Trains in minutes on a GTX 1050.
    "tiny": dict(image_size=32, base_channels=48, channel_mults=(1, 2, 2),
                 num_res_blocks=2, attn_resolutions=(8,), dropout=0.1, num_heads=4),
    # ~ 25 M parameters, 64x64 images. Hours on a GTX 1050.
    "small": dict(image_size=64, base_channels=64, channel_mults=(1, 2, 2, 4),
                  num_res_blocks=2, attn_resolutions=(16, 8), dropout=0.1, num_heads=4),
}


def build_unet(preset: str = "tiny", num_classes: int | None = None, **overrides) -> UNet:
    """Create a UNet from a named preset; any keyword overrides a preset value."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = {**PRESETS[preset], **overrides}
    return UNet(num_classes=num_classes, **cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
