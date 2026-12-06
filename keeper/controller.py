"""The abort/fallback controller.

KeeperGuard is the runtime component operators actually deploy. It owns the
full guarded-inference pipeline for a single wrapped model:

    1. input integrity  — NaN/Inf/shape checks. Malformed input is an
                          immediate ABORT (fail closed), before the model or
                          any detector ever sees it.
    2. signals          — feature extraction + every registered detector.
    3. envelope         — raw scores -> calibrated percentiles -> violations.
    4. policy           — declarative rules -> ALLOW / WARN / FALLBACK / ABORT.
    5. actuation        — serve, flag, divert to fallback, or block.
    6. evidence         — one hash-chained audit entry per request, pinned to
                          the policy fingerprint and envelope fingerprint.

If ANY stage raises unexpectedly, the guard converts the failure into an
ABORT rather than letting an unguarded prediction escape. A safety layer
whose own bugs fail open is worse than no safety layer.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from keeper.audit import AuditLog
from keeper.envelope import EnvelopeReport, OperatingEnvelope
from keeper.features import MLPFeatureExtractor
from keeper.policy import Action, Decision, PolicyEngine


@dataclass
class GuardResult:
    """Outcome of one guarded inference."""

    action: Action
    prediction: Any            # None unless action is ALLOW or WARN
    fallback_output: Any       # populated only on FALLBACK
    decision: Decision
    envelope: EnvelopeReport | None
    latency_ms: float
    audit_seq: int
    shadow_prediction: Any = None  # what the model WOULD have said (never served)
    meta: dict = field(default_factory=dict)

    @property
    def served(self) -> bool:
        return self.action in (Action.ALLOW, Action.WARN)


def _default_fallback(x: np.ndarray, result_ctx: dict) -> dict:
    """Safe default: defer. Real deployments register a domain fallback —
    a rule-based controller, last-known-good value, or human review queue."""
    return {"status": "DEFERRED_TO_REVIEW", "detail": "No domain fallback registered."}


class KeeperGuard:
    """Wrap a fitted classifier in a safety envelope with abort semantics."""

    def __init__(
        self,
        extractor: MLPFeatureExtractor,
        detectors_features: list,       # detectors scoring penultimate features
        detectors_logits: list,         # detectors scoring logits
        envelope: OperatingEnvelope,
        policy: PolicyEngine,
        audit: AuditLog,
        fallback: Callable[[np.ndarray, dict], Any] | None = None,
        expected_dim: int | None = None,
    ) -> None:
        self.extractor = extractor
        self.detectors_features = detectors_features
        self.detectors_logits = detectors_logits
        self.envelope = envelope
        self.policy = policy
        self.audit = audit
        self.fallback = fallback or _default_fallback
        self.expected_dim = expected_dim
        self._policy_fp = policy.fingerprint()
        self._envelope_fp = envelope.fingerprint()

    # ------------------------------------------------------------------ #

    def _integrity(self, x: np.ndarray) -> str | None:
        if x.ndim != 1:
            return f"expected 1-D input, got shape {x.shape}"
        if self.expected_dim is not None and x.shape[0] != self.expected_dim:
            return f"expected dim {self.expected_dim}, got {x.shape[0]}"
        if not np.all(np.isfinite(x)):
            return "non-finite values (NaN/Inf) in input"
        return None

    def _signals(self, x2d: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        feats = self.extractor.penultimate(x2d)
        logits = self.extractor.logits(x2d)
        scores: dict[str, float] = {}
        for det in self.detectors_features:
            scores[det.name] = float(det.score(feats)[0])
        for det in self.detectors_logits:
            scores[det.name] = float(det.score(logits)[0])
        return scores, logits

    # ------------------------------------------------------------------ #

    def predict(self, x: np.ndarray, request_id: str | None = None) -> GuardResult:
        t0 = time.perf_counter()
        x = np.asarray(x, dtype=np.float64)

        # Stage 1: integrity — abort before the model touches the input.
        fault = self._integrity(x)
        if fault is not None:
            decision = Decision(action=Action.ABORT, rule="input-integrity",
                                reasons=[fault])
            return self._finish(x, decision, None, None, None, t0, request_id)

        try:
            # Stages 2-3: signals + envelope.
            scores, logits = self._signals(x.reshape(1, -1))
            report = self.envelope.evaluate(scores)
            # Stage 4: policy.
            decision = self.policy.decide(report)
            shadow = self.extractor.predict_from_logits(logits)[0]
        except Exception:
            # Stage failure => fail closed.
            decision = Decision(
                action=Action.ABORT,
                rule="guard-internal-fault",
                reasons=[traceback.format_exc(limit=1).strip().splitlines()[-1]],
            )
            return self._finish(x, decision, None, None, None, t0, request_id)

        return self._finish(x, decision, report, shadow, logits, t0, request_id)

    # ------------------------------------------------------------------ #

    def _finish(self, x, decision, report, shadow, logits, t0, request_id) -> GuardResult:
        prediction = None
        fallback_output = None

        if decision.action in (Action.ALLOW, Action.WARN):
            prediction = shadow
        elif decision.action == Action.FALLBACK:
            fallback_output = self.fallback(x, {"decision": decision.as_dict()})
        # ABORT: nothing is served, by design.

        latency_ms = (time.perf_counter() - t0) * 1000.0

        entry = self.audit.append(
            event="inference",
            payload={
                "request_id": request_id,
                "decision": decision.as_dict(),
                "envelope": report.as_dict() if report else None,
                "served": decision.action in (Action.ALLOW, Action.WARN),
                "prediction": None if prediction is None else str(prediction),
                "shadow_prediction": None if shadow is None else str(shadow),
                "latency_ms": round(latency_ms, 3),
                "policy_fp": self._policy_fp,
                "envelope_fp": self._envelope_fp,
            },
        )

        return GuardResult(
            action=decision.action,
            prediction=prediction,
            fallback_output=fallback_output,
            decision=decision,
            envelope=report,
            latency_ms=latency_ms,
            audit_seq=entry["seq"],
            shadow_prediction=shadow,
        )
