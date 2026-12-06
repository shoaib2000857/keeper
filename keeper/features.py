"""Feature extraction from trained models.

Internal-signal OOD detection needs access to a model's representation space,
not just its output probabilities. For scikit-learn's MLPClassifier the hidden
activations are not exposed publicly, so we re-run the forward pass manually
from the fitted weights. The extractor returns:

  * penultimate(X): activations of the last hidden layer (the "feature space")
  * logits(X):      pre-softmax outputs

Any framework can be plugged into Keeper by implementing this two-method
protocol (e.g. a PyTorch hook that captures the penultimate layer).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class FeatureExtractor(Protocol):
    """Protocol every model adapter must satisfy."""

    def penultimate(self, X: np.ndarray) -> np.ndarray: ...

    def logits(self, X: np.ndarray) -> np.ndarray: ...


_ACTIVATIONS = {
    "relu": lambda z: np.maximum(z, 0.0),
    "tanh": np.tanh,
    "logistic": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "identity": lambda z: z,
}


class MLPFeatureExtractor:
    """Expose hidden features and logits of a fitted sklearn MLPClassifier."""

    def __init__(self, mlp) -> None:
        if not hasattr(mlp, "coefs_"):
            raise ValueError("MLPClassifier must be fitted before wrapping.")
        if mlp.activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {mlp.activation}")
        self.mlp = mlp
        self._act = _ACTIVATIONS[mlp.activation]

    def penultimate(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, dtype=np.float64)
        # Forward through all hidden layers; stop before the output layer.
        for W, b in zip(self.mlp.coefs_[:-1], self.mlp.intercepts_[:-1]):
            h = self._act(h @ W + b)
        return h

    def logits(self, X: np.ndarray) -> np.ndarray:
        h = self.penultimate(X)
        return h @ self.mlp.coefs_[-1] + self.mlp.intercepts_[-1]

    def predict_from_logits(self, logits: np.ndarray) -> np.ndarray:
        return self.mlp.classes_[np.argmax(logits, axis=1)]

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
