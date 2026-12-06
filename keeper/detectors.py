"""Out-of-distribution and uncertainty signals.

Every detector maps a batch of inputs to a scalar score per input where
HIGHER = MORE ANOMALOUS. Keeper never thresholds raw scores directly; the
OperatingEnvelope converts them into percentiles of a calibration
distribution first, so policies are written in calibrated, unit-free terms.

Implemented signals (all standard, published techniques — the novelty in
Keeper is the assurance system built around them, not the detectors):

  * MahalanobisDetector — class-conditional Gaussian distance in feature
    space with a shared covariance (Lee et al., 2018).
  * KNNDetector — distance to the k-th nearest calibration feature
    (Sun et al., 2022). Non-parametric complement to Mahalanobis.
  * EnergyDetector — negative log-sum-exp of logits (Liu et al., 2020).
  * MSPDetector — 1 - max softmax probability (Hendrycks & Gimpel, 2017).
    Weak alone, but cheap and catches ambiguous in-distribution inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp  # scipy ships with scikit-learn
from sklearn.neighbors import NearestNeighbors


class MahalanobisDetector:
    """Minimum class-conditional Mahalanobis distance in feature space."""

    name = "mahalanobis"

    def __init__(self, shrinkage: float = 1e-3) -> None:
        self.shrinkage = shrinkage
        self.means_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "MahalanobisDetector":
        classes = np.unique(labels)
        d = features.shape[1]
        means, centered = [], []
        for c in classes:
            fc = features[labels == c]
            mu = fc.mean(axis=0)
            means.append(mu)
            centered.append(fc - mu)
        self.means_ = np.stack(means)
        pooled = np.concatenate(centered, axis=0)
        cov = (pooled.T @ pooled) / max(len(pooled) - len(classes), 1)
        cov += self.shrinkage * np.trace(cov) / d * np.eye(d)
        self.precision_ = np.linalg.inv(cov)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.means_ is None:
            raise RuntimeError("Detector not fitted.")
        # distances to every class mean; keep the minimum
        dists = []
        for mu in self.means_:
            diff = features - mu
            d2 = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
            dists.append(d2)
        return np.sqrt(np.maximum(np.min(np.stack(dists, axis=1), axis=1), 0.0))


class KNNDetector:
    """Distance to the k-th nearest in-distribution feature vector."""

    name = "knn"

    def __init__(self, k: int = 10, max_bank: int = 5000, seed: int = 0) -> None:
        self.k = k
        self.max_bank = max_bank
        self.seed = seed
        self._nn: NearestNeighbors | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray | None = None) -> "KNNDetector":
        bank = features
        if len(bank) > self.max_bank:
            rng = np.random.default_rng(self.seed)
            bank = bank[rng.choice(len(bank), self.max_bank, replace=False)]
        # L2-normalise: makes the distance scale-invariant (Sun et al., 2022)
        norms = np.linalg.norm(bank, axis=1, keepdims=True)
        self._bank_normed = bank / np.maximum(norms, 1e-12)
        self._nn = NearestNeighbors(n_neighbors=self.k).fit(self._bank_normed)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self._nn is None:
            raise RuntimeError("Detector not fitted.")
        normed = features / np.maximum(
            np.linalg.norm(features, axis=1, keepdims=True), 1e-12
        )
        dists, _ = self._nn.kneighbors(normed)
        return dists[:, -1]


class EnergyDetector:
    """Energy score: -logsumexp(logits). High energy = low ID evidence."""

    name = "energy"

    def fit(self, logits: np.ndarray, labels: np.ndarray | None = None) -> "EnergyDetector":
        return self  # stateless

    def score(self, logits: np.ndarray) -> np.ndarray:
        return -logsumexp(logits, axis=1)


class MSPDetector:
    """1 - maximum softmax probability. Cheap ambiguity signal."""

    name = "msp"

    def fit(self, logits: np.ndarray, labels: np.ndarray | None = None) -> "MSPDetector":
        return self  # stateless

    def score(self, logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        return 1.0 - p.max(axis=1)
