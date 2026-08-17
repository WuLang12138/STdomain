from __future__ import annotations

import unittest

import torch

from src.innovation_appnp.srt_aligned import SRTAlignedSiDMGF


def sparse(matrix: list[list[float]]) -> torch.Tensor:
    dense = torch.tensor(matrix, dtype=torch.float32)
    indices = dense.nonzero(as_tuple=False).T
    return torch.sparse_coo_tensor(indices, dense[tuple(indices)], dense.shape).coalesce()


class TestSRTAlignedModel(unittest.TestCase):
    def setUp(self) -> None:
        self.x = torch.rand((4, 6), generator=torch.Generator().manual_seed(3))
        self.adj = sparse(
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.25, 0.5, 0.25, 0.0],
                [0.0, 0.25, 0.5, 0.25],
                [0.0, 0.0, 0.5, 0.5],
            ]
        )

    def test_appnp_uses_torch_linear_and_sparse_forward(self) -> None:
        model = SRTAlignedSiDMGF(
            6,
            5,
            3,
            0.0,
            encoder_type="appnp",
            K_spatial=1,
            alpha_spatial=0.05,
            K_signal=3,
            alpha_signal=0.1,
        )
        output = model(self.x, self.adj, self.adj)
        self.assertEqual(tuple(output[0].shape), (4, 3))
        self.assertIsInstance(model.encoder_spatial.fc1, torch.nn.Linear)
        self.assertEqual(model.encoder_spatial.propagation.K, 1)
        self.assertEqual(model.encoder_signal.propagation.K, 3)

    def test_same_runner_gcn_forward(self) -> None:
        model = SRTAlignedSiDMGF(6, 5, 3, 0.0, encoder_type="gcn")
        output = model(self.x, self.adj, self.adj)
        self.assertEqual(tuple(output[0].shape), (4, 3))


if __name__ == "__main__":
    unittest.main()

