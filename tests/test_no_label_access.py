from __future__ import annotations

import inspect
import unittest

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController
from src.innovation_appnp.training import train_appnp


class TestNoLabelAccess(unittest.TestCase):
    FORBIDDEN = {"label", "labels", "annotation", "annotations", "ari", "ground_truth", "truth"}

    def test_controller_public_api_has_no_label_parameter(self) -> None:
        names = {name.lower() for name in inspect.signature(AdaptivePropagationController.select).parameters}
        self.assertTrue(names.isdisjoint(self.FORBIDDEN), names & self.FORBIDDEN)

    def test_training_api_has_no_label_parameter(self) -> None:
        names = {name.lower() for name in inspect.signature(train_appnp).parameters}
        self.assertTrue(names.isdisjoint(self.FORBIDDEN), names & self.FORBIDDEN)


if __name__ == "__main__":
    unittest.main()
