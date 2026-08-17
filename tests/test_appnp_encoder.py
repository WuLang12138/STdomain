from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.innovation_appnp.appnp_encoder import SparseAPPNPEncoder, SparseAPPNPPropagation


def sparse(matrix: list[list[float]]) -> torch.Tensor:
    dense = torch.tensor(matrix, dtype=torch.float32)
    indices = dense.nonzero(as_tuple=False).T
    return torch.sparse_coo_tensor(indices, dense[tuple(indices)], dense.shape).coalesce()


class TestSparseAPPNP(unittest.TestCase):
    def setUp(self) -> None:
        self.adj = sparse([[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [0.0, 0.5, 0.5]])
        self.h0 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)

    def test_toy_numerical_correctness_k_and_alpha(self) -> None:
        layer = SparseAPPNPPropagation(K=2, alpha=0.2)
        actual = layer(self.h0, self.adj)
        dense = self.adj.to_dense()
        expected1 = 0.8 * (dense @ self.h0) + 0.2 * self.h0
        expected2 = 0.8 * (dense @ expected1) + 0.2 * self.h0
        torch.testing.assert_close(actual, expected2)
        self.assertEqual(len(layer.last_diagnostics), 3)
        torch.testing.assert_close(SparseAPPNPPropagation(0, 0.2)(self.h0, self.adj), self.h0)
        torch.testing.assert_close(SparseAPPNPPropagation(4, 1.0)(self.h0, self.adj), self.h0)

    def test_self_loop_changes_result(self) -> None:
        without = sparse([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]])
        with_loop = self.adj
        layer = SparseAPPNPPropagation(2, 0.1)
        self.assertFalse(torch.allclose(layer(self.h0, without), layer(self.h0, with_loop)))

    def test_normalized_rows_preserve_constant_signal(self) -> None:
        ones = torch.ones((3, 2))
        output = SparseAPPNPPropagation(5, 0.1)(ones, self.adj)
        torch.testing.assert_close(output, ones)

    def test_weighted_and_unweighted_outputs_differ(self) -> None:
        weighted = sparse([[0.8, 0.2, 0], [0.1, 0.5, 0.4], [0, 0.3, 0.7]])
        unweighted = sparse([[0.5, 0.5, 0], [1 / 3, 1 / 3, 1 / 3], [0, 0.5, 0.5]])
        layer = SparseAPPNPPropagation(3, 0.15)
        self.assertFalse(torch.allclose(layer(self.h0, weighted), layer(self.h0, unweighted)))

    def test_gradient_backward(self) -> None:
        output = SparseAPPNPPropagation(3, 0.1)(self.h0, self.adj)
        output.square().mean().backward()
        self.assertIsNotNone(self.h0.grad)
        self.assertTrue(torch.isfinite(self.h0.grad).all())

    def test_encoder_deterministic_in_eval(self) -> None:
        torch.manual_seed(42)
        encoder = SparseAPPNPEncoder(2, 4, 3, 0.2, 4, 0.1).eval()
        first = encoder(self.h0.detach(), self.adj)
        second = encoder(self.h0.detach(), self.adj)
        torch.testing.assert_close(first, second)

    def test_srt_torch_linear_predictor_matches_direct_formula(self) -> None:
        torch.manual_seed(7)
        encoder = SparseAPPNPEncoder(2, 4, 3, 0.0, 2, 0.15, linear_style="torch").eval()
        h0 = encoder.fc2(torch.relu(encoder.fc1(self.h0.detach())))
        expected = h0
        for _ in range(2):
            expected = 0.85 * torch.sparse.mm(self.adj, expected) + 0.15 * h0
        actual = encoder(self.h0.detach(), self.adj)
        torch.testing.assert_close(actual, expected)
        self.assertIsInstance(encoder.fc1, torch.nn.Linear)
        self.assertEqual(encoder.linear_style, "torch")

    def test_unknown_linear_style_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SparseAPPNPEncoder(2, 4, 3, 0.0, 2, 0.1, linear_style="unknown")

    def test_sparse_required_and_no_densification(self) -> None:
        with self.assertRaises(TypeError):
            SparseAPPNPPropagation(2, 0.1)(self.h0, self.adj.to_dense())
        original = torch.Tensor.to_dense
        with patch.object(torch.Tensor, "to_dense", side_effect=AssertionError("densification forbidden")):
            output = SparseAPPNPPropagation(2, 0.1)(self.h0, self.adj)
        self.assertEqual(tuple(output.shape), (3, 2))
        self.assertIsNotNone(original)


if __name__ == "__main__":
    unittest.main()
