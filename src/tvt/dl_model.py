"""1D dilated-CNN sequence model that predicts a per-MD residual/drift.

A modest Temporal-Convolutional stack over the MD axis. Dilations grow the
receptive field geometrically so a far eval row can see many feet of context
(and the heel) while the model stays small (a few hundred k params for 773
wells). Output is a single per-MD scalar: the residual added to the flat
persistence baseline.

KEY GUARD -- the output head is ZERO-INITIALIZED. At init the model predicts
residual == 0 everywhere, i.e. EXACTLY persistence. Training only moves away
from persistence where the loss says it helps, so the model starts at the
persistence floor and the smoke-train loss curve measures learned drift.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2   # 'same' length for odd kernel
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: [B, C, L]
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class SeqResidualModel(nn.Module):
    def __init__(self, in_dim: int, channels: int = 64, n_blocks: int = 5,
                 kernel: int = 3, dropout: float = 0.1,
                 dilations: tuple | None = None):
        super().__init__()
        if dilations is None:
            dilations = tuple(2 ** i for i in range(n_blocks))
        else:
            n_blocks = len(dilations)
        self.in_proj = nn.Conv1d(in_dim, channels, 1)
        self.blocks = nn.ModuleList(
            [ResidualBlock(channels, kernel, d, dropout) for d in dilations])
        self.head = nn.Conv1d(channels, 1, 1)
        # zero-init the head -> initial residual is 0 everywhere (== persistence)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, F: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """F: [B, L, D] -> residual [B, L]. ``pad_mask`` (1=real) zeros padding."""
        x = F.transpose(1, 2)                      # [B, D, L]
        if pad_mask is not None:
            x = x * pad_mask.unsqueeze(1)
        x = self.in_proj(x)
        for blk in self.blocks:
            x = blk(x)
            if pad_mask is not None:
                x = x * pad_mask.unsqueeze(1)
        r = self.head(x).squeeze(1)                # [B, L]
        if pad_mask is not None:
            r = r * pad_mask
        return r

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# Cross-attention variant: align the lateral GR to the typewell GR(TVT) log.   #
#                                                                              #
# Instead of a hand-crafted pointwise value-cost, each lateral MD row ATTENDS  #
# over the typewell's (TVT, GR) tokens to find where its local GR pattern      #
# matches, and the attended context feeds the same base+residual head. A       #
# per-row TVT window (base +/- attn_window_ft) BOUNDS the attention -- a masked #
# cross-attention, never the full L x T -- for both efficiency and a physical  #
# prior (a lateral row's true TVT is near its persistence base).               #
# --------------------------------------------------------------------------- #
class _TVTPositionalEncoding(nn.Module):
    """Sinusoidal encoding of a continuous (possibly negative) TVT-rel in FEET.

    Standard transformer sinusoids but with ``position`` = signed feet rather
    than an integer index, so it encodes the token's stratigraphic offset from
    base directly. Wavelengths span ~1 ft to ~``max_ft`` * 2*pi ft.
    """
    def __init__(self, d_model: int, max_ft: float = 500.0):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sinusoidal PE"
        half = d_model // 2
        # geometric wavelengths from ~1 ft up to ~max_ft
        div = torch.exp(torch.arange(half, dtype=torch.float32)
                        * (-math.log(max_ft) / max(1, half - 1)))
        self.register_buffer("div", div)  # [half]

    def forward(self, pos_ft: torch.Tensor) -> torch.Tensor:  # [B, T] -> [B, T, d]
        ang = pos_ft.unsqueeze(-1) * self.div  # [B, T, half]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [B, T, d]


class TypewellEncoder(nn.Module):
    """Encode typewell (TVT_rel, GR_z) tokens -> per-token memory [B, T, d].

    A linear on the two raw channels + a sinusoidal TVT-rel positional encoding,
    followed by a small depthwise-friendly 1D conv along T for local context (so
    a token 'sees' its GR neighborhood, like a short GR motif). Pad tokens are
    zeroed before the conv so padding never bleeds into real tokens.
    """
    def __init__(self, d_model: int, conv_kernel: int = 5, max_ft: float = 500.0):
        super().__init__()
        self.in_proj = nn.Linear(2, d_model)
        self.pos = _TVTPositionalEncoding(d_model, max_ft=max_ft)
        pad = conv_kernel // 2
        self.conv = nn.Conv1d(d_model, d_model, conv_kernel, padding=pad)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()

    def forward(self, tokens: torch.Tensor, tw_mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, 2] (col0 = tvt_rel ft, col1 = gr_z); tw_mask: [B, T] 1=real
        pos_ft = tokens[..., 0]
        h = self.in_proj(tokens) + self.pos(pos_ft)        # [B, T, d]
        h = h * tw_mask.unsqueeze(-1)                        # zero pad tokens
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)    # local context along T
        h = self.act(self.norm(h))
        return h * tw_mask.unsqueeze(-1)


class CrossAttnLayer(nn.Module):
    """One multi-head cross-attention layer (lateral queries -> typewell memory).

    Pre-norm attention + FFN. ``valid`` [B, L, T] is the boolean attend-mask
    (window AND token-pad); masked scores are filled with a large negative so
    softmax ignores them, and rows with NO valid token get a zeroed context
    (never a NaN from an all-masked softmax).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must divide by n_heads"
        self.h = n_heads
        self.dh = d_model // n_heads
        self.nq = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.nf = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model))

    def forward(self, x, mem, valid):
        # x:[B,L,d]  mem:[B,T,d]  valid:[B,L,T] bool
        B, L, d = x.shape
        T = mem.shape[1]
        xn = self.nq(x)
        q = self.q(xn).view(B, L, self.h, self.dh).transpose(1, 2)   # [B,H,L,dh]
        k = self.k(mem).view(B, T, self.h, self.dh).transpose(1, 2)  # [B,H,T,dh]
        v = self.v(mem).view(B, T, self.h, self.dh).transpose(1, 2)  # [B,H,T,dh]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)      # [B,H,L,T]
        m = valid.unsqueeze(1)                                       # [B,1,L,T]
        scores = scores.masked_fill(~m, -1e9)
        w = torch.softmax(scores, dim=-1)                            # all-masked -> ~uniform tiny
        w = self.drop(w)
        ctx = (w @ v).transpose(1, 2).reshape(B, L, d)               # [B,L,d]
        any_valid = valid.any(dim=-1, keepdim=True)                  # [B,L,1]
        ctx = torch.where(any_valid, ctx, torch.zeros_like(ctx))     # kill all-masked rows
        x = x + self.drop(self.o(ctx))
        x = x + self.drop(self.ff(self.nf(x)))
        return x


class XAttnResidualModel(nn.Module):
    """Cross-attention residual model: learned lateral-GR <-> typewell-GR(TVT) alignment.

    Query path: a small dilated-CNN encodes the per-MD lateral feature matrix
    (calibrated GR + trajectory + base-relative context + the value-cost block if
    present) into per-row queries. Memory path: ``TypewellEncoder`` embeds the
    well's typewell tokens. Then ``n_layers`` bounded cross-attention layers let
    each row attend to typewell tokens within ``+/- window_ft`` of its base TVT.
    The final per-row state feeds a ZERO-INIT residual head, so epoch-0 residual
    is 0 everywhere (== persistence), exactly like the CNN model.
    """
    def __init__(self, in_dim: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, window_ft: float = 120.0,
                 q_blocks: int = 3, kernel: int = 3, dropout: float = 0.1,
                 tok_conv_kernel: int = 5, max_pe_ft: float = 500.0):
        super().__init__()
        self.window_ft = float(window_ft)
        # query encoder: in_proj + a few dilated residual blocks (local GR motif)
        self.in_proj = nn.Conv1d(in_dim, d_model, 1)
        dils = tuple(2 ** i for i in range(q_blocks))
        self.q_blocks = nn.ModuleList(
            [ResidualBlock(d_model, kernel, d, dropout) for d in dils])
        self.tw_encoder = TypewellEncoder(d_model, conv_kernel=tok_conv_kernel, max_ft=max_pe_ft)
        self.layers = nn.ModuleList(
            [CrossAttnLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def attend_mask(self, tw_tokens: torch.Tensor, tw_mask: torch.Tensor,
                    base: torch.Tensor) -> torch.Tensor:
        """Boolean attend-mask [B, L, T]: True where row r may attend to token t.

        A row attends to token t iff the token's TVT-rel is within +/- window_ft of
        the row's base-relative center AND the token is a real (non-pad) token.
        ``base`` is the flat persistence baseline; center_rel = base - base_const
        (= 0 for a flat base) using the first row as base_const.
        """
        tok_rel = tw_tokens[..., 0]                          # [B, T]
        base_const = base[:, :1]                             # [B, 1] (row 0 is real)
        center_rel = base - base_const                       # [B, L]
        diff = tok_rel.unsqueeze(1) - center_rel.unsqueeze(-1)   # [B, L, T]
        return (diff.abs() <= self.window_ft) & (tw_mask.unsqueeze(1) > 0)

    def forward(self, F: torch.Tensor, tw_tokens: torch.Tensor, tw_mask: torch.Tensor,
                base: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """F:[B,L,D]  tw_tokens:[B,T,2]  tw_mask:[B,T]  base:[B,L] -> residual [B,L].

        ``base`` is the flat persistence baseline; the per-row window is centered
        at ``base - base_const`` (= 0 for a flat base) and token positions are
        already relative to the same ``base_const``, so the window mask is
        ``|tok_tvt_rel - center_rel| <= window_ft``.
        """
        B, L, _ = F.shape
        T = tw_tokens.shape[1]
        # --- query path (CNN over MD) ---
        x = F.transpose(1, 2)                                # [B, D, L]
        if pad_mask is not None:
            x = x * pad_mask.unsqueeze(1)
        x = self.in_proj(x)
        for blk in self.q_blocks:
            x = blk(x)
            if pad_mask is not None:
                x = x * pad_mask.unsqueeze(1)
        x = x.transpose(1, 2)                                # [B, L, d]

        # --- memory path (typewell tokens) ---
        mem = self.tw_encoder(tw_tokens, tw_mask)            # [B, T, d]

        # --- bounded attend-mask: |tok_rel - center_rel| <= window AND real token ---
        valid = self.attend_mask(tw_tokens, tw_mask, base)   # [B, L, T]

        for layer in self.layers:
            x = layer(x, mem, valid)
        r = self.head(x).squeeze(-1)                         # [B, L]
        if pad_mask is not None:
            r = r * pad_mask
        return r

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
