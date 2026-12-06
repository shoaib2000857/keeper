"""Declarative safety policy engine.

A policy is an ordered list of rules loaded from YAML. Rules are evaluated
top to bottom; the FIRST matching rule decides the action. If nothing
matches, the configured default applies. Conditions are structured data —
never eval()'d strings — so a policy file cannot execute code.

Actions, in decreasing severity:

  ABORT     block inference entirely; the caller receives no prediction.
  FALLBACK  suppress the model output and invoke the registered fallback
            (rule-based system, human review queue, safe default).
  WARN      serve the prediction but flag it for review.
  ALLOW     serve normally.

Example policy (configs/policy.yaml):

    default: ALLOW
    rules:
      - name: hard-ood-abort
        action: ABORT
        when_all:
          - {signal: mahalanobis, percentile_gte: 99.7}
          - {signal: knn,         percentile_gte: 99.7}
      - name: envelope-exit-fallback
        action: FALLBACK
        when_any:
          - {metric: n_violations, gte: 2}
      - name: single-signal-warn
        action: WARN
        when_any:
          - {metric: n_violations, gte: 1}
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import yaml

from keeper.envelope import EnvelopeReport


class Action(IntEnum):
    ALLOW = 0
    WARN = 1
    FALLBACK = 2
    ABORT = 3


@dataclass
class Decision:
    action: Action
    rule: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"action": self.action.name, "rule": self.rule, "reasons": self.reasons}


# --------------------------------------------------------------------------- #
# Conditions                                                                   #
# --------------------------------------------------------------------------- #

def _check_condition(cond: dict, report: EnvelopeReport) -> tuple[bool, str]:
    """Evaluate one structured condition against an envelope report."""
    if "signal" in cond:
        name = cond["signal"]
        reading = report.readings.get(name)
        if reading is None:
            # Fail closed: a policy referencing a missing signal is a
            # configuration fault and must not silently pass.
            return True, f"signal '{name}' missing from envelope (fail-closed)"
        if "percentile_gte" in cond:
            hit = reading.percentile >= float(cond["percentile_gte"])
            return hit, (
                f"{name} percentile {reading.percentile:.2f} "
                f">= {cond['percentile_gte']}" if hit else ""
            )
        if "raw_gte" in cond:
            hit = reading.raw >= float(cond["raw_gte"])
            return hit, f"{name} raw {reading.raw:.4f} >= {cond['raw_gte']}" if hit else (hit, "")
        raise ValueError(f"Signal condition needs percentile_gte or raw_gte: {cond}")

    if "metric" in cond:
        if cond["metric"] != "n_violations":
            raise ValueError(f"Unknown metric: {cond['metric']}")
        val = report.n_violations
        if "gte" in cond:
            hit = val >= int(cond["gte"])
            return hit, f"n_violations {val} >= {cond['gte']}" if hit else ""
        raise ValueError(f"Metric condition needs gte: {cond}")

    raise ValueError(f"Condition must contain 'signal' or 'metric': {cond}")


@dataclass
class Rule:
    name: str
    action: Action
    when_all: list[dict] = field(default_factory=list)
    when_any: list[dict] = field(default_factory=list)

    def matches(self, report: EnvelopeReport) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if self.when_all:
            results = [_check_condition(c, report) for c in self.when_all]
            if not all(hit for hit, _ in results):
                return False, []
            reasons += [r for _, r in results if r]
        if self.when_any:
            results = [_check_condition(c, report) for c in self.when_any]
            hits = [r for hit, r in results if hit]
            if not hits:
                return False, []
            reasons += [r for r in hits if r]
        if not self.when_all and not self.when_any:
            raise ValueError(f"Rule '{self.name}' has no conditions.")
        return True, reasons


class PolicyEngine:
    """Ordered first-match rule evaluation with a configurable default."""

    def __init__(self, rules: list[Rule], default: Action = Action.ALLOW,
                 source_text: str = "") -> None:
        self.rules = rules
        self.default = default
        self._source_text = source_text

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PolicyEngine":
        text = Path(path).read_text()
        data = yaml.safe_load(text)
        rules = [
            Rule(
                name=r["name"],
                action=Action[r["action"]],
                when_all=r.get("when_all", []),
                when_any=r.get("when_any", []),
            )
            for r in data.get("rules", [])
        ]
        default = Action[data.get("default", "ALLOW")]
        return cls(rules=rules, default=default, source_text=text)

    def decide(self, report: EnvelopeReport) -> Decision:
        for rule in self.rules:
            matched, reasons = rule.matches(report)
            if matched:
                return Decision(action=rule.action, rule=rule.name, reasons=reasons)
        return Decision(action=self.default, rule="default", reasons=[])

    def fingerprint(self) -> str:
        """Hash of the policy source — pinned in every audit entry so a
        report can prove which policy version produced each decision."""
        return hashlib.sha256(self._source_text.encode()).hexdigest()[:16]
