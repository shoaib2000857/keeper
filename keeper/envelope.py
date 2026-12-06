"""The safe operating envelope.

Raw OOD scores are not comparable across detectors, models, or datasets, so
thresholding them directly is fragile. Keeper instead calibrates every signal
on a held-out in-distribution set and converts new scores to *percentiles* of
that calibration distribution:

    percentile 50  -> a perfectly typical in-distribution input
    percentile 99  -> more anomalous than 99% of trusted traffic
    percentile 100 -> beyond anything seen during calibration

The envelope is the region where all signals stay below their configured
percentile limits. Policies are then written in these calibrated units
("abort if mahalanobis >= 99.7 AND knn >= 99.7"), which transfer across
deployments without retuning raw thresholds.

The fitted envelope is serialisable so it can be versioned, hashed, and
referenced from assurance reports (a certification artifact).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class SignalReading:
    signal: str
    raw: float
    percentile: float
    limit: float
    violated: bool


@dataclass
class EnvelopeReport:
    """Envelope evaluation for one input."""

    readings: dict[str, SignalReading]
    n_violations: int
    inside: bool

    def as_dict(self) -> dict:
        return {
            "n_violations": self.n_violations,
            "inside": self.inside,
            "signals": {
                s: {
                    "raw": round(r.raw, 6),
                    "percentile": round(r.percentile, 3),
                    "limit": r.limit,
                    "violated": r.violated,
                }
                for s, r in self.readings.items()
            },
        }


@dataclass
class OperatingEnvelope:
    """Percentile calibration for a set of named signals.

    Besides base signals, the envelope supports *derived* signals: the mean of
    several base signals' percentiles, re-calibrated as a signal of its own.
    Fusing in percentile space is scale-free, so heterogeneous detectors can
    be combined without normalisation hacks. Fuse only signals that agree in
    direction under the shifts you care about — averaging feature-space and
    output-space signals is unsafe because confidence-based scores can INVERT
    under covariate shift (measured in the demo: energy AUROC 0.05 on
    corrupted inputs) and would veto the signals that are working.
    """

    limits: dict[str, float] = field(default_factory=dict)  # signal -> pctl limit
    derived: dict[str, list[str]] = field(default_factory=dict)  # name -> components
    _calibration: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def fit(self, calibration_scores: dict[str, np.ndarray]) -> "OperatingEnvelope":
        """Calibrate on scores computed over a trusted in-distribution set."""
        lengths = set()
        for signal, scores in calibration_scores.items():
            scores = np.asarray(scores, dtype=np.float64)
            if scores.ndim != 1 or len(scores) < 50:
                raise ValueError(
                    f"Signal '{signal}' needs a 1-D calibration array with "
                    f">= 50 samples; got shape {scores.shape}. Small calibration "
                    "sets make tail percentiles meaningless."
                )
            lengths.add(len(scores))
            self._calibration[signal] = np.sort(scores)
            self.limits.setdefault(signal, 99.0)

        for name, components in self.derived.items():
            missing = [c for c in components if c not in calibration_scores]
            if missing:
                raise ValueError(f"Derived signal '{name}' references "
                                 f"uncalibrated components: {missing}")
            if len(lengths) != 1:
                raise ValueError("Derived signals need aligned calibration "
                                 "arrays of equal length.")
            n = lengths.pop(); lengths.add(n)
            fused = np.zeros(n)
            for c in components:
                raw = np.asarray(calibration_scores[c], dtype=np.float64)
                fused += np.array([self.percentile(c, v) for v in raw])
            fused /= len(components)
            self._calibration[name] = np.sort(fused)
            self.limits.setdefault(name, 99.0)
        return self

    def percentile(self, signal: str, raw: float) -> float:
        cal = self._calibration.get(signal)
        if cal is None:
            raise KeyError(f"Signal '{signal}' was never calibrated.")
        # Fail-closed on non-finite raw scores.
        if not np.isfinite(raw):
            return 100.0
        idx = np.searchsorted(cal, raw, side="right")
        return 100.0 * idx / len(cal)

    def evaluate(self, raw_scores: dict[str, float]) -> EnvelopeReport:
        readings: dict[str, SignalReading] = {}
        for signal, raw in raw_scores.items():
            pctl = self.percentile(signal, float(raw))
            limit = self.limits.get(signal, 99.0)
            readings[signal] = SignalReading(
                signal=signal,
                raw=float(raw),
                percentile=float(pctl),
                limit=float(limit),
                violated=bool(pctl >= limit),
            )
        for name, components in self.derived.items():
            missing = [c for c in components if c not in readings]
            if missing:
                raise KeyError(f"Derived signal '{name}' missing components "
                               f"{missing} at evaluation time.")
            fused_raw = float(np.mean([readings[c].percentile for c in components]))
            pctl = self.percentile(name, fused_raw)
            limit = self.limits.get(name, 99.0)
            readings[name] = SignalReading(
                signal=name,
                raw=fused_raw,
                percentile=float(pctl),
                limit=float(limit),
                violated=bool(pctl >= limit),
            )
        n_viol = int(sum(r.violated for r in readings.values()))
        return EnvelopeReport(readings=readings, n_violations=n_viol, inside=n_viol == 0)

    # ------------------------------------------------------------------ #
    # Serialisation — envelopes are certification artifacts and must be   #
    # versionable and hashable.                                            #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        return {
            "limits": self.limits,
            "derived": self.derived,
            "calibration": {s: c.tolist() for s, c in self._calibration.items()},
        }

    def save(self, path: str | Path) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        Path(path).write_text(payload)
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "OperatingEnvelope":
        data = json.loads(Path(path).read_text())
        env = cls(limits={k: float(v) for k, v in data["limits"].items()},
                  derived=data.get("derived", {}))
        env._calibration = {
            s: np.asarray(c, dtype=np.float64) for s, c in data["calibration"].items()
        }
        return env

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode()
        ).hexdigest()[:16]
