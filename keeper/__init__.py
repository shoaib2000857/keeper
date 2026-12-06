"""Keeper — a safety-envelope assurance and abort layer for deployed ML models.

Keeper wraps any classifier behind a guarded inference pipeline:

    input -> integrity checks -> feature extraction -> OOD/uncertainty signals
          -> operating-envelope evaluation -> policy decision
          -> ALLOW | WARN | FALLBACK | ABORT
          -> tamper-evident audit log

Design goals (borrowed from safety-critical engineering):
  * Fail closed: anything the envelope was not calibrated for is treated as unsafe.
  * Deterministic, declarative policy: decisions come from a reviewable config,
    not from code paths scattered through the app.
  * Evidence: every decision is written to a hash-chained audit log and can be
    compiled into an assurance report.
"""

from keeper.features import MLPFeatureExtractor
from keeper.detectors import (
    MahalanobisDetector,
    KNNDetector,
    EnergyDetector,
    MSPDetector,
)
from keeper.envelope import OperatingEnvelope
from keeper.policy import PolicyEngine, Decision, Action
from keeper.controller import KeeperGuard, GuardResult
from keeper.audit import AuditLog

__version__ = "0.1.0"

__all__ = [
    "MLPFeatureExtractor",
    "MahalanobisDetector",
    "KNNDetector",
    "EnergyDetector",
    "MSPDetector",
    "OperatingEnvelope",
    "PolicyEngine",
    "Decision",
    "Action",
    "KeeperGuard",
    "GuardResult",
    "AuditLog",
]
