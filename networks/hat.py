"""Hybrid Attention Transformer (HAT) for multispectral Sentinel-2 super-resolution.

This module is a from-scratch implementation of the HAT architecture
(Chen et al., "Activating More Pixels in Image Super-Resolution Transformer")
adapted to the two-input / eight-output-channel interface used by the existing
Sentinel-2 / VENuS training pipeline.

Interface (drop-in replacement for the previous GLEAN generator):
    netG(lq, rgb) -> hq
where
    lq  : Sentinel-2 20 m stack   [B, 4,  64,  64]
    rgb : Sentinel-2 10 m stack   [B, 4, 128, 128]
    hq  : reconstructed VENuS-res [B, 8, 256, 256]

The two inputs are fused at the 128x128 base resolution (``lq`` is
interpolated 64->128 and concatenated with ``rgb`` to form an 8-channel input),
the Residual-in-Residual (RIR) HAT body operates at that base resolution, and a
pixel-shuffle reconstruction module performs the learned x2 upsampling to
256x256.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

from networks.utils import CALayer


def to_2tuple(x):
    if isinstance(x, (tuple, list)):
        return tuple(x)
    return (x, x)


def meshgrid_ij(*tensors):
    """torch.meshgrid with 'ij' indexing, compatible across torch versions.

    The ``indexing`` keyword only exists in torch >= 1.10; older versions
    default to 'ij' behaviour, so we fall back gracefully.
    """
    try:
        return torch.meshgrid(*tensors, indexing='ij')
    except TypeError:
        return torch.meshgrid(*tensors)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Stochastic depth per sample (drops residual branches)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CAB(nn.Module):
    """Channel Attention Block (Fig. 5f).

    Two 3x3 convolutions squeezed by ``compress_ratio`` (beta) with a GELU in
    between, followed by a standard channel-attention (CA) module.
    """

    def __init__(self, num_feat, compress_ratio=3, squeeze_factor=30):
        super().__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            CALayer(num_feat, reduction=squeeze_factor),
        )

    def forward(self, x):
        return self.cab(x)


def window_partition(x, window_size):
    """(B, H, W, C) -> (num_windows*B, window_size, window_size, C)."""
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """(num_windows*B, window_size, window_size, C) -> (B, H, W, C)."""
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    """Window based multi-head self attention with relative position bias.

    Implements Eq. (11): SoftMax(Q K^T / sqrt(d) + B) V.
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(meshgrid_ij(coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index', relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class HAB(nn.Module):
    """Hybrid Attention Block (Fig. 5d), Eq. (10).

    X_M = (S)W-MSA(LN(X)) + alpha * CAB(LN(X)) + X
    Y   = MLP(LN(X_M)) + X_M
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=16, shift_size=0,
                 compress_ratio=3, squeeze_factor=30, conv_scale=0.01, mlp_ratio=2.0,
                 qkv_bias=True, qk_scale=None, drop=0.0, attn_drop=0.0, drop_path=0.0,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.conv_scale = conv_scale

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.conv_block = CAB(num_feat=dim, compress_ratio=compress_ratio,
                              squeeze_factor=squeeze_factor)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)

    def forward(self, x, x_size, attn_mask):
        h, w = x_size
        b, _, c = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(b, h, w, c)

        # channel attention branch (computed on the normalised feature)
        conv_x = self.conv_block(x.permute(0, 3, 1, 2).contiguous())
        conv_x = conv_x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

        # cyclic shift for shifted-window attention
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            current_mask = attn_mask
        else:
            shifted_x = x
            current_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        attn_windows = self.attn(x_windows, mask=current_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)

        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        attn_x = attn_x.view(b, h * w, c)

        x = shortcut + self.drop_path(attn_x) + conv_x * self.conv_scale
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class OCAB(nn.Module):
    """Overlapping Cross-Attention Block (Sec. IV-C, Fig. 6).

    Query uses non-overlapping M x M windows; key/value use overlapping
    M_o x M_o windows with M_o = (1 + gamma) * M.
    """

    def __init__(self, dim, input_resolution, window_size, overlap_ratio, num_heads,
                 qkv_bias=True, qk_scale=None, mlp_ratio=2.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.overlap_win_size = int(window_size * overlap_ratio) + window_size

        self.norm1 = norm_layer(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.unfold = nn.Unfold(
            kernel_size=(self.overlap_win_size, self.overlap_win_size),
            stride=window_size,
            padding=(self.overlap_win_size - window_size) // 2)

        # relative position bias, B in R^{M x M_o}
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((window_size + self.overlap_win_size - 1) *
                        (window_size + self.overlap_win_size - 1), num_heads))
        trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(meshgrid_ij(coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)

        coords_h_ol = torch.arange(self.overlap_win_size)
        coords_w_ol = torch.arange(self.overlap_win_size)
        coords_ol = torch.stack(meshgrid_ij(coords_h_ol, coords_w_ol))
        coords_ol_flatten = torch.flatten(coords_ol, 1)

        relative_coords = coords_flatten[:, :, None] - coords_ol_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.overlap_win_size - 1
        relative_coords[:, :, 1] += self.overlap_win_size - 1
        relative_coords[:, :, 0] *= self.window_size + self.overlap_win_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index', relative_position_index)

        self.proj = nn.Linear(dim, dim)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, x_size):
        h, w = x_size
        b, _, c = x.shape
        shortcut = x

        x = self.norm1(x)
        x = x.view(b, h, w, c)

        qkv = self.qkv(x).reshape(b, h, w, 3, c).permute(3, 0, 4, 1, 2)  # 3, b, c, h, w
        q = qkv[0].permute(0, 2, 3, 1)                                   # b, h, w, c
        kv = torch.cat((qkv[1], qkv[2]), dim=1)                          # b, 2c, h, w

        # partition query into non-overlapping windows
        q_windows = window_partition(q, self.window_size)
        q_windows = q_windows.view(-1, self.window_size * self.window_size, c)

        # partition key/value into overlapping windows via unfold
        kv_windows = self.unfold(kv)                                     # b, 2c*ows*ows, nw
        nw = kv_windows.shape[-1]
        ows = self.overlap_win_size
        kv_windows = kv_windows.view(b, 2, c, ows, ows, nw)
        kv_windows = kv_windows.permute(1, 0, 5, 3, 4, 2).contiguous()   # 2, b, nw, ows, ows, c
        kv_windows = kv_windows.view(2, b * nw, ows * ows, c)
        k_windows, v_windows = kv_windows[0], kv_windows[1]

        b_nw = q_windows.shape[0]
        nq = self.window_size * self.window_size
        n_kv = ows * ows
        d = c // self.num_heads

        q = q_windows.reshape(b_nw, nq, self.num_heads, d).permute(0, 2, 1, 3)
        k = k_windows.reshape(b_nw, n_kv, self.num_heads, d).permute(0, 2, 1, 3)
        v = v_windows.reshape(b_nw, n_kv, self.num_heads, d).permute(0, 2, 1, 3)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(nq, n_kv, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = self.softmax(attn)
        attn_windows = (attn @ v).transpose(1, 2).reshape(b_nw, nq, c)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        x = window_reverse(attn_windows, self.window_size, h, w)
        x = x.view(b, h * w, c)

        x = self.proj(x) + shortcut
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """(B, C, H, W) -> (B, H*W, C)."""

    def __init__(self, embed_dim=180, norm_layer=None):
        super().__init__()
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    """(B, H*W, C) -> (B, C, H, W)."""

    def __init__(self, embed_dim=180):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        b, _, c = x.shape
        x = x.transpose(1, 2).contiguous().view(b, self.embed_dim, x_size[0], x_size[1])
        return x


class AttenBlocks(nn.Module):
    """A sequence of HABs followed by a single OCAB (the core of an RHAG)."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 compress_ratio, squeeze_factor, conv_scale, overlap_ratio,
                 mlp_ratio=2.0, qkv_bias=True, qk_scale=None, drop=0.0, attn_drop=0.0,
                 drop_path=0.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        self.blocks = nn.ModuleList([
            HAB(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                conv_scale=conv_scale,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, (list, tuple)) else drop_path,
                norm_layer=norm_layer,
            ) for i in range(depth)
        ])

        self.overlap_attn = OCAB(
            dim=dim,
            input_resolution=input_resolution,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
        )

    def forward(self, x, x_size, attn_mask):
        for blk in self.blocks:
            x = blk(x, x_size, attn_mask)
        x = self.overlap_attn(x, x_size)
        return x


class RHAG(nn.Module):
    """Residual Hybrid Attention Group (Fig. 5c)."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 compress_ratio, squeeze_factor, conv_scale, overlap_ratio,
                 mlp_ratio=2.0, qkv_bias=True, qk_scale=None, drop=0.0, attn_drop=0.0,
                 drop_path=0.0, norm_layer=nn.LayerNorm, embed_dim=180):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = AttenBlocks(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            compress_ratio=compress_ratio,
            squeeze_factor=squeeze_factor,
            conv_scale=conv_scale,
            overlap_ratio=overlap_ratio,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
        )

        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        self.patch_embed = PatchEmbed(embed_dim=embed_dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(embed_dim=embed_dim)

    def forward(self, x, x_size, attn_mask):
        residual = self.residual_group(x, x_size, attn_mask)
        residual = self.patch_unembed(residual, x_size)
        residual = self.conv(residual)
        residual = self.patch_embed(residual)
        return residual + x


class Upsample(nn.Sequential):
    """Pixel-shuffle upsampling module (supports powers of two and x3)."""

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # power of two
            for _ in range(int(math.log2(scale))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported: 2^n and 3.')
        super().__init__(*m)


class HATSen(nn.Module):
    """HAT generator for the Sentinel-2 / VENuS super-resolution pipeline.

    Args:
        in_chans: number of channels of the fused input (lq_up + rgb). Default 8.
        out_chans: number of reconstructed output channels. Default 8.
        embed_dim: intermediate feature channels C. Default 180.
        depths: number of HABs (N2) in each RHAG.
        num_heads: attention heads per RHAG.
        window_size: (S)W-MSA / OCA window size M. Default 16.
        compress_ratio: CAB squeeze factor beta. Default 3.
        squeeze_factor: CA reduction inside CAB. Default 30.
        conv_scale: CAB weighting factor alpha. Default 0.01.
        overlap_ratio: OCA overlapping ratio gamma. Default 0.5.
        mlp_ratio: MLP expansion ratio. Default 2.
        upscale: learned upsampling factor from the fused base resolution. Default 2.
    """

    def __init__(self,
                 in_chans=8,
                 out_chans=8,
                 embed_dim=180,
                 depths=(6, 6, 6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6, 6, 6),
                 window_size=16,
                 compress_ratio=3,
                 squeeze_factor=30,
                 conv_scale=0.01,
                 overlap_ratio=0.5,
                 mlp_ratio=2.0,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 upscale=2,
                 num_feat=64,
                 img_range=1.0,
                 resi_connection='1conv'):
        super().__init__()
        self.window_size = window_size
        self.upscale = upscale
        self.img_range = img_range
        self.embed_dim = embed_dim
        self.num_layers = len(depths)
        self.mlp_ratio = mlp_ratio

        # 1. Shallow feature extraction H_SF (Eq. 6)
        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # 2. Deep feature extraction H_DF (Eq. 7-8)
        self.patch_embed = PatchEmbed(embed_dim=embed_dim, norm_layer=norm_layer)
        self.patch_unembed = PatchUnEmbed(embed_dim=embed_dim)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RHAG(
                dim=embed_dim,
                input_resolution=None,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                conv_scale=conv_scale,
                overlap_ratio=overlap_ratio,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                embed_dim=embed_dim,
            )
            self.layers.append(layer)

        self.norm = norm_layer(embed_dim)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        else:  # '3conv' lighter aggregation
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # 3. Reconstruction module H_rec (Eq. 9) -- pixel shuffle upsampling
        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
            nn.LeakyReLU(inplace=True))
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, out_chans, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def calculate_mask(self, x_size):
        """Attention mask for the shifted-window (SW-MSA) partitioning."""
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))
        shift = self.window_size // 2
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -shift),
                    slice(-shift, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -shift),
                    slice(-shift, None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod = self.window_size
        pad_h = (mod - h % mod) % mod
        pad_w = (mod - w % mod) % mod
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        return x

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        attn_mask = self.calculate_mask(x_size).to(x.device)

        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size, attn_mask)
        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, lq, rgb):
        # Fuse the two inputs at the base (rgb) resolution.
        lq_up = F.interpolate(lq, size=rgb.shape[-2:], mode='bicubic', align_corners=False)
        x = torch.cat([lq_up, rgb], dim=1)

        h_in, w_in = x.shape[2], x.shape[3]
        x = self.check_image_size(x)

        # Shallow feature (F0), deep feature (F_DF), global residual (Eq. 9).
        f0 = self.conv_first(x)
        f_df = self.conv_after_body(self.forward_features(f0)) + f0

        # Reconstruction with learned pixel-shuffle upsampling.
        out = self.conv_before_upsample(f_df)
        out = self.conv_last(self.upsample(out))

        return out[:, :, :h_in * self.upscale, :w_in * self.upscale]
