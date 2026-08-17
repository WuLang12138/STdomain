"""SiDMGF with only its dual GCN encoders replaced by sparse APPNP."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

from .appnp_encoder import SparseAPPNPEncoder

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor" / "SIDMGF"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from model.decoders import CosineDecoder, OmicsDecoder  # noqa: E402
from model.layers import Attention  # noqa: E402


class APPNPSiDMGF(nn.Module):
    """Encoder-only SiDMGF variant with graph-specific APPNP parameters."""

    def __init__(
        self,
        nfeat: int,
        nhid1: int,
        nhid2: int,
        dropout: float,
        *,
        K_spatial: int,
        alpha_spatial: float,
        K_signal: int,
        alpha_signal: float,
        propagation_dropout: float = 0.0,
        linear_style: str = "frozen",
    ) -> None:
        super().__init__()
        self.APPNP_S = SparseAPPNPEncoder(
            nfeat, nhid1, nhid2, dropout, K_spatial, alpha_spatial, propagation_dropout,
            linear_style=linear_style,
        )
        self.APPNP_F = SparseAPPNPEncoder(
            nfeat, nhid1, nhid2, dropout, K_signal, alpha_signal, propagation_dropout,
            linear_style=linear_style,
        )
        # Everything below is identical to vendor/model/SiDMGF.py.
        self.ATT = Attention(nhid2)
        self.MLP = nn.Sequential(nn.Linear(nhid2, nhid2))
        self.omics_decoder = OmicsDecoder(nfeat, nhid1, nhid2)
        self.structure_decoder = CosineDecoder()
        self.dropout = nn.Dropout(p=dropout)
        self.last_h_spatial: torch.Tensor | None = None
        self.last_h_signal: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, adj_s: torch.Tensor, adj_f: torch.Tensor):
        h_s = self.APPNP_S(x, adj_s)
        h_f = self.APPNP_F(x, adj_f)
        self.last_h_spatial = h_s
        self.last_h_signal = h_f
        h = torch.stack((h_s, h_f), dim=1)
        h, attention = self.ATT(h)
        h = self.dropout(h)
        h = self.MLP(h)
        reconstructed = self.structure_decoder(h)
        pi, disp, mean = self.omics_decoder(h, adj_s)
        return h, reconstructed, pi, disp, mean, attention
