"""Sparse-first APPNP predictor and propagation layers.

The caller supplies the same row-normalized, self-looped sparse adjacency used
by the frozen SiDMGF GCN.  No formal-data path densifies an adjacency matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PropagationStep:
    step: int
    mean_l2_norm: float
    mean_cosine_to_h0: float
    mean_cosine_to_previous: float


class FrozenStyleLinear(nn.Module):
    """Linear map with the exact parameter shape/initializer of vendor GCN."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.weight.shape[1])
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = torch.mm(inputs, self.weight)
        return output if self.bias is None else output + self.bias


def require_sparse_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    """Validate and coalesce a sparse COO/CSR adjacency without densification."""

    if adjacency.layout == torch.sparse_coo:
        return adjacency.coalesce()
    if adjacency.layout == torch.sparse_csr:
        return adjacency
    raise TypeError(f"APPNP requires sparse COO/CSR adjacency, got {adjacency.layout}")


class SparseAPPNPPropagation(nn.Module):
    """Personalized PageRank propagation using only sparse matrix products."""

    def __init__(self, K: int, alpha: float, propagation_dropout: float = 0.0) -> None:
        super().__init__()
        if K < 0:
            raise ValueError("K must be non-negative")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= propagation_dropout < 1.0:
            raise ValueError("propagation_dropout must be in [0, 1)")
        self.K = int(K)
        self.alpha = float(alpha)
        self.propagation_dropout = float(propagation_dropout)
        self.last_diagnostics: list[PropagationStep] = []

    def _drop_sparse_values(self, adjacency: torch.Tensor) -> torch.Tensor:
        if not self.training or self.propagation_dropout == 0.0:
            return adjacency
        if adjacency.layout != torch.sparse_coo:
            adjacency = adjacency.to_sparse_coo().coalesce()
        values = F.dropout(
            adjacency.values(), p=self.propagation_dropout, training=True
        )
        return torch.sparse_coo_tensor(
            adjacency.indices(), values, adjacency.shape, device=adjacency.device
        ).coalesce()

    @staticmethod
    def _diagnostic(step: int, current: torch.Tensor, h0: torch.Tensor, previous: torch.Tensor) -> PropagationStep:
        with torch.no_grad():
            return PropagationStep(
                step=step,
                mean_l2_norm=float(torch.linalg.vector_norm(current, dim=1).mean().detach().cpu()),
                mean_cosine_to_h0=float(F.cosine_similarity(current, h0, dim=1).mean().detach().cpu()),
                mean_cosine_to_previous=float(
                    F.cosine_similarity(current, previous, dim=1).mean().detach().cpu()
                ),
            )

    def forward(self, h0: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        adjacency = require_sparse_adjacency(adjacency)
        h = h0
        diagnostics = [self._diagnostic(0, h0, h0, h0)]
        for step in range(1, self.K + 1):
            previous = h
            dropped = self._drop_sparse_values(adjacency)
            h = (1.0 - self.alpha) * torch.sparse.mm(dropped, h) + self.alpha * h0
            diagnostics.append(self._diagnostic(step, h, h0, previous))
        self.last_diagnostics = diagnostics
        return h


class SparseAPPNPEncoder(nn.Module):
    """Two-layer SiDMGF-style predictor followed by sparse APPNP propagation."""

    def __init__(
        self,
        nfeat: int,
        nhid: int,
        nout: int,
        predictor_dropout: float,
        K: int,
        alpha: float,
        propagation_dropout: float = 0.0,
        linear_style: str = "frozen",
    ) -> None:
        super().__init__()
        if linear_style == "frozen":
            linear = FrozenStyleLinear
        elif linear_style == "torch":
            # This is the exact predictor used by SRT_di/model_Propagation:
            # PyTorch parameter layout and default Kaiming-uniform initialization.
            linear = nn.Linear
        else:
            raise ValueError("linear_style must be 'frozen' or 'torch'")
        self.linear_style = linear_style
        self.fc1 = linear(nfeat, nhid)
        self.fc2 = linear(nhid, nout)
        self.predictor_dropout = nn.Dropout(p=predictor_dropout)
        self.propagation = SparseAPPNPPropagation(K, alpha, propagation_dropout)
        self.last_h0: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        h0 = self.fc2(self.predictor_dropout(torch.relu(self.fc1(x))))
        self.last_h0 = h0
        return self.propagation(h0, adjacency)
