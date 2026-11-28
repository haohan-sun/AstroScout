"""Reference-embedding neighborhood distances for open-set triage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class AnomalyScore:
    index: int
    distance: float
    unknown: bool


@dataclass(frozen=True)
class ReferenceAnomaly:
    center: NDArray[np.float64]
    scale: NDArray[np.float64]
    tree: cKDTree
    neighbors: int

    @classmethod
    def fit(cls, known_embeddings: ArrayLike, neighbors: int = 5) -> ReferenceAnomaly:
        """Fit on curated reference embeddings, separate from the query set."""
        samples = np.asarray(known_embeddings, dtype=np.float64)
        if samples.ndim != 2 or not samples.shape[1] or not np.isfinite(samples).all():
            raise ValueError("Reference embeddings must form a finite 2D matrix")
        if not 1 <= neighbors <= len(samples):
            raise ValueError("The reference set must contain at least neighbors rows")
        center = np.mean(samples, axis=0)
        scale = np.std(samples, axis=0)
        scale[scale < 1e-6] = 1.0
        return cls(center, scale, cKDTree((samples - center) / scale), neighbors)

    def score(self, embeddings: ArrayLike, *, threshold: float) -> list[AnomalyScore]:
        """Threshold distances only after choosing a cutoff on separate data."""
        samples = np.asarray(embeddings, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != len(self.center) or not np.isfinite(samples).all():
            raise ValueError("Expected finite query embeddings with the trained feature width")
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Distance threshold must be positive and finite")
        distances, _ = self.tree.query((samples - self.center) / self.scale, k=self.neighbors)
        if self.neighbors > 1:
            distances = distances.mean(axis=-1)
        return [
            AnomalyScore(index, float(distance), bool(distance >= threshold))
            for index, distance in enumerate(distances)
        ]

    def prioritize(
        self, embeddings: ArrayLike, physical_support: ArrayLike, *, threshold: float,
        minimum_support: float,
    ) -> list[AnomalyScore]:
        """Rank unknowns for human inspection after an external evidence cut."""
        scores = self.score(embeddings, threshold=threshold)
        evidence = np.asarray(physical_support, dtype=float)
        if evidence.shape != (len(scores),) or not np.isfinite(evidence).all():
            raise ValueError("Provide one finite physical support value for each embedding")
        eligible = (s for s in scores if s.unknown and evidence[s.index] >= minimum_support)
        return sorted(eligible, key=lambda s: s.distance, reverse=True)
