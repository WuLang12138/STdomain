"""Label-free propagation parameter controller interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PropagationParameters:
    K_spatial: int
    alpha_spatial: float
    K_signal: int
    alpha_signal: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class AdaptivePropagationController:
    """Initial frozen, label-free controller scaffold.

    Coefficients are deliberately not fitted here.  Oracle development results
    will fit/freeze them before any held-out invocation.  The public API only
    accepts a quality profile and can never receive labels or ARI.
    """

    REQUIRED_FEATURES = (
        "gene_detection_rate",
        "zero_fraction",
        "counts_cv",
        "genes_per_cell_cv",
        "HVG_fraction",
        "pathway_gene_coverage",
        "degree_cv_spatial",
        "degree_cv_signal",
        "isolated_fraction_spatial",
        "isolated_fraction_signal",
        "graph_density_spatial",
        "graph_density_signal",
        "neighbor_distance_cv",
        "std_edge_weight_signal",
    )

    def __init__(
        self,
        default: PropagationParameters | None = None,
        *,
        feature_names: Sequence[str] | None = None,
        feature_center: Sequence[float] | None = None,
        feature_scale: Sequence[float] | None = None,
        development_records: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.default = default or PropagationParameters(10, 0.1, 10, 0.1)
        self.feature_names = tuple(feature_names or self.REQUIRED_FEATURES)
        self.feature_center = None if feature_center is None else np.asarray(feature_center, dtype=float)
        self.feature_scale = None if feature_scale is None else np.asarray(feature_scale, dtype=float)
        self.development_records = [dict(item) for item in (development_records or [])]
        self.frozen = True

    def select(self, quality_profile: Mapping[str, float | int | str]) -> PropagationParameters:
        missing = [name for name in self.feature_names if name not in quality_profile]
        if missing:
            raise ValueError(f"quality profile missing required fields: {missing}")
        if not self.development_records:
            return self.default
        values = np.asarray([float(quality_profile[name]) for name in self.feature_names], dtype=float)
        standardized = (values - self.feature_center) / self.feature_scale
        distances = []
        for record in self.development_records:
            vector = np.asarray(record["standardized_features"], dtype=float)
            distances.append(float(np.linalg.norm(standardized - vector)))
        selected = self.development_records[int(np.argmin(distances))]
        parameters = selected["parameters"]
        return PropagationParameters(
            int(parameters["K_spatial"]), float(parameters["alpha_spatial"]),
            int(parameters["K_signal"]), float(parameters["alpha_signal"]),
        )

    def explain(self, quality_profile: Mapping[str, float | int | str]) -> dict[str, Any]:
        parameters = self.select(quality_profile)
        if not self.development_records:
            return {"rule": "global_default", "parameters": parameters.to_dict()}
        values = np.asarray([float(quality_profile[name]) for name in self.feature_names], dtype=float)
        standardized = (values - self.feature_center) / self.feature_scale
        distances = [
            float(np.linalg.norm(standardized - np.asarray(record["standardized_features"], dtype=float)))
            for record in self.development_records
        ]
        index = int(np.argmin(distances))
        record = self.development_records[index]
        return {
            "rule": "nearest_standardized_label_free_quality_profile",
            "matched_development_dataset": record["dataset"],
            "matched_development_sample": record["sample"],
            "distance": distances[index],
            "parameters": parameters.to_dict(),
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "controller_class": type(self).__name__, "frozen": self.frozen,
            "default": self.default.to_dict(), "feature_names": list(self.feature_names),
            "feature_center": self.feature_center.tolist() if self.feature_center is not None else None,
            "feature_scale": self.feature_scale.tolist() if self.feature_scale is not None else None,
            "development_records": self.development_records,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "AdaptivePropagationController":
        return cls(
            default=PropagationParameters(**state["default"]),
            feature_names=state["feature_names"], feature_center=state["feature_center"],
            feature_scale=state["feature_scale"], development_records=state["development_records"],
        )
