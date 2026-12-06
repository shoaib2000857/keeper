"""Keeper test suite.

Focus is on the safety-critical properties, not line coverage:
  * the audit chain detects every class of tamper (edit, delete, reorder)
  * envelope percentiles are correct and fail closed on non-finite scores
  * the policy engine is first-match, fail-closed on missing signals
  * the guard aborts on malformed input and on internal faults
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keeper.audit import AuditLog
from keeper.envelope import OperatingEnvelope
from keeper.policy import Action, PolicyEngine, Rule


# --------------------------------------------------------------------- #
# Audit chain                                                            #
# --------------------------------------------------------------------- #

def make_log(tmp_path, n=5):
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(n):
        log.append("inference", {"i": i})
    return log


def test_chain_verifies_clean(tmp_path):
    log = make_log(tmp_path)
    ok, bad = log.verify()
    assert ok and bad is None


def test_chain_detects_payload_edit(tmp_path):
    log = make_log(tmp_path)
    lines = log.path.read_text().splitlines()
    e = json.loads(lines[2])
    e["payload"]["i"] = 999  # silent record falsification
    lines[2] = json.dumps(e, sort_keys=True, separators=(",", ":"))
    log.path.write_text("\n".join(lines) + "\n")
    ok, bad = AuditLog(log.path).verify()
    assert not ok and bad == 2


def test_chain_detects_deletion(tmp_path):
    log = make_log(tmp_path)
    lines = log.path.read_text().splitlines()
    del lines[1]
    log.path.write_text("\n".join(lines) + "\n")
    ok, bad = AuditLog(log.path).verify()
    assert not ok and bad == 1


def test_chain_detects_reorder(tmp_path):
    log = make_log(tmp_path)
    lines = log.path.read_text().splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    log.path.write_text("\n".join(lines) + "\n")
    ok, bad = AuditLog(log.path).verify()
    assert not ok and bad == 1


def test_chain_survives_reopen(tmp_path):
    log = make_log(tmp_path)
    head = log.head()
    log2 = AuditLog(log.path)  # recover state from disk
    log2.append("inference", {"i": "later"})
    ok, _ = log2.verify()
    assert ok
    assert log2.entries()[-1]["prev_hash"] == head


# --------------------------------------------------------------------- #
# Operating envelope                                                     #
# --------------------------------------------------------------------- #

def fitted_envelope():
    rng = np.random.default_rng(0)
    cal = rng.normal(0, 1, 1000)
    return OperatingEnvelope(limits={"s": 99.0}).fit({"s": cal}), cal


def test_percentile_monotone_and_bounded():
    env, cal = fitted_envelope()
    vals = [env.percentile("s", v) for v in [-10, 0, 1, 3, 10]]
    assert vals == sorted(vals)
    assert vals[0] >= 0.0 and vals[-1] == 100.0


def test_percentile_fails_closed_on_nonfinite():
    env, _ = fitted_envelope()
    assert env.percentile("s", float("nan")) == 100.0
    assert env.percentile("s", float("inf")) == 100.0


def test_small_calibration_rejected():
    with pytest.raises(ValueError):
        OperatingEnvelope().fit({"s": np.zeros(10)})


def test_derived_signal_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    cal = {"a": rng.normal(size=200), "b": rng.normal(size=200)}
    env = OperatingEnvelope(limits={"fused": 97.0},
                            derived={"fused": ["a", "b"]}).fit(cal)
    rep = env.evaluate({"a": 10.0, "b": 10.0})  # both deep OOD
    assert rep.readings["fused"].percentile == 100.0
    assert rep.readings["fused"].violated
    env.save(tmp_path / "env.json")
    env2 = OperatingEnvelope.load(tmp_path / "env.json")
    rep2 = env2.evaluate({"a": 10.0, "b": 10.0})
    assert rep2.readings["fused"].percentile == 100.0
    assert env.fingerprint() == env2.fingerprint()


# --------------------------------------------------------------------- #
# Policy engine                                                          #
# --------------------------------------------------------------------- #

def report_with(pctls: dict):
    rng = np.random.default_rng(2)
    cal = {k: rng.normal(size=100) for k in pctls}
    env = OperatingEnvelope(limits={k: 99.0 for k in pctls}).fit(cal)
    # craft raw values hitting the requested percentiles via the calibration
    raw = {}
    for k, p in pctls.items():
        srt = np.sort(cal[k])
        idx = min(int(p / 100 * len(srt)), len(srt) - 1)
        raw[k] = float(srt[idx]) + (1e9 if p >= 100 else 0)
    return env.evaluate(raw)


def test_first_match_wins():
    rules = [
        Rule("abort", Action.ABORT, when_any=[{"metric": "n_violations", "gte": 1}]),
        Rule("warn", Action.WARN, when_any=[{"metric": "n_violations", "gte": 1}]),
    ]
    engine = PolicyEngine(rules)
    d = engine.decide(report_with({"s": 100}))
    assert d.action == Action.ABORT and d.rule == "abort"


def test_default_when_nothing_matches():
    engine = PolicyEngine([Rule("abort", Action.ABORT,
                                when_any=[{"metric": "n_violations", "gte": 5}])])
    d = engine.decide(report_with({"s": 10}))
    assert d.action == Action.ALLOW and d.rule == "default"


def test_missing_signal_fails_closed():
    engine = PolicyEngine([Rule("abort", Action.ABORT,
                                when_any=[{"signal": "ghost", "percentile_gte": 99}])])
    d = engine.decide(report_with({"s": 10}))
    assert d.action == Action.ABORT
    assert "fail-closed" in d.reasons[0]


def test_yaml_policy_loads_and_fingerprints(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("default: ALLOW\nrules:\n  - name: r\n    action: WARN\n"
                 "    when_any:\n      - {metric: n_violations, gte: 1}\n")
    e1, e2 = PolicyEngine.from_yaml(p), PolicyEngine.from_yaml(p)
    assert e1.fingerprint() == e2.fingerprint()
    assert e1.decide(report_with({"s": 100})).action == Action.WARN


# --------------------------------------------------------------------- #
# Guard (end to end on a tiny model)                                     #
# --------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def guard(tmp_path_factory):
    from sklearn.datasets import load_digits
    from sklearn.neural_network import MLPClassifier
    from keeper import (KeeperGuard, KNNDetector, MahalanobisDetector,
                        MLPFeatureExtractor, MSPDetector)
    X, y = load_digits(return_X_y=True)
    mask = y <= 3
    X, y = X[mask], y[mask]
    mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                        random_state=0).fit(X[:400], y[:400])
    ex = MLPFeatureExtractor(mlp)
    feats = ex.penultimate(X[:400])
    maha = MahalanobisDetector().fit(feats, y[:400])
    knn = KNNDetector(k=5).fit(feats)
    msp = MSPDetector()
    cal_f, cal_l = ex.penultimate(X[400:600]), ex.logits(X[400:600])
    env = OperatingEnvelope(limits={"mahalanobis": 99.0, "knn": 99.0,
                                    "msp": 99.0}).fit({
        "mahalanobis": maha.score(cal_f), "knn": knn.score(cal_f),
        "msp": msp.score(cal_l)})
    policy = PolicyEngine([
        Rule("fallback", Action.FALLBACK,
             when_any=[{"metric": "n_violations", "gte": 2}]),
        Rule("warn", Action.WARN,
             when_any=[{"metric": "n_violations", "gte": 1}]),
    ])
    audit = AuditLog(tmp_path_factory.mktemp("g") / "audit.jsonl")
    g = KeeperGuard(ex, [maha, knn], [msp], env, policy, audit, expected_dim=64)
    return g, X[600:]


def test_guard_serves_trusted(guard):
    g, X = guard
    r = g.predict(X[0])
    assert r.action in (Action.ALLOW, Action.WARN)
    assert r.prediction is not None
    ok, _ = g.audit.verify()
    assert ok


def test_guard_aborts_on_nan(guard):
    g, _ = guard
    r = g.predict(np.full(64, np.nan))
    assert r.action == Action.ABORT and r.decision.rule == "input-integrity"
    assert r.prediction is None and r.shadow_prediction is None


def test_guard_aborts_on_wrong_dim(guard):
    g, _ = guard
    r = g.predict(np.zeros(10))
    assert r.action == Action.ABORT and r.decision.rule == "input-integrity"


def test_guard_fails_closed_on_internal_fault(guard):
    g, X = guard
    broken = lambda f: (_ for _ in ()).throw(RuntimeError("detector crashed"))
    original = g.detectors_features[0].score
    g.detectors_features[0].score = broken
    try:
        r = g.predict(X[0])
        assert r.action == Action.ABORT
        assert r.decision.rule == "guard-internal-fault"
    finally:
        g.detectors_features[0].score = original


def test_guard_every_call_audited(guard):
    g, X = guard
    before = len(g.audit.entries())
    g.predict(X[1]); g.predict(np.full(64, np.nan))
    assert len(g.audit.entries()) == before + 2
