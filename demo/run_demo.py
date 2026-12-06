"""End-to-end Keeper demonstration.

Scenario
--------
A classifier is trained and certified on a known operating domain:
handwritten digits 0-5 (sklearn `digits`). In deployment it then faces:

  * trusted traffic   — held-out digits 0-5 (inside the envelope)
  * near-OOD          — digits 6-9: same sensor, unseen classes. The model
                        MUST answer 0-5 for these and will be confidently
                        wrong — exactly the silent-failure mode Keeper exists
                        to stop.
  * corrupted traffic — 0-5 inputs hit by sensor faults (heavy noise,
                        inversion), plus malformed frames (NaNs).

The guard must serve trusted traffic near-transparently while degrading or
aborting the rest, and must produce evidence: a verified audit chain and an
assurance report with measured detection quality.

Run:  python demo/run_demo.py
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from keeper import (
    AuditLog, EnergyDetector, KeeperGuard, KNNDetector, MahalanobisDetector,
    MLPFeatureExtractor, MSPDetector, OperatingEnvelope, PolicyEngine,
)
from keeper.metrics import auroc, fpr_at_tpr, selective_accuracy
from keeper.report import _envelope_svg, generate_report

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "demo"
SEED = 7


def build_data():
    X, y = load_digits(return_X_y=True)
    id_mask = y <= 5
    X_id, y_id = X[id_mask], y[id_mask]
    X_near = X[~id_mask]                          # digits 6-9: near-OOD

    X_train, X_rest, y_train, y_rest = train_test_split(
        X_id, y_id, test_size=0.5, random_state=SEED, stratify=y_id)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest)

    rng = np.random.default_rng(SEED)
    # Corruptions on copies of ID test data: sensor noise + inversion.
    noise = np.clip(X_test + rng.normal(0, 8.0, X_test.shape), 0, 16)
    inverted = 16.0 - X_test
    X_corrupt = np.concatenate([noise, inverted])
    return (X_train, y_train), (X_cal, y_cal), (X_test, y_test), X_near, X_corrupt


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = RUN_DIR / "audit.jsonl"
    if audit_path.exists():
        audit_path.unlink()  # fresh chain per demo run

    print("[1/6] Training the wrapped model (MLP on digits 0-5) ...")
    (X_train, y_train), (X_cal, y_cal), (X_test, y_test), X_near, X_corrupt = build_data()

    scaler = StandardScaler().fit(X_train)
    Xs = lambda X: scaler.transform(X)

    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                        random_state=SEED).fit(Xs(X_train), y_train)
    extractor = MLPFeatureExtractor(mlp)
    test_acc = float(np.mean(mlp.predict(Xs(X_test)) == y_test))
    print(f"      in-domain test accuracy: {test_acc:.3f}")

    print("[2/6] Fitting internal-signal detectors on training features ...")
    feats_train = extractor.penultimate(Xs(X_train))
    maha = MahalanobisDetector().fit(feats_train, y_train)
    knn = KNNDetector(k=10).fit(feats_train)
    energy, msp = EnergyDetector(), MSPDetector()

    print("[3/6] Calibrating the operating envelope on held-out trusted data ...")
    feats_cal = extractor.penultimate(Xs(X_cal))
    logits_cal = extractor.logits(Xs(X_cal))
    envelope = OperatingEnvelope(
        limits={"mahalanobis": 99.0, "knn": 99.0, "energy": 99.0,
                "msp": 99.0, "internal": 97.0},
        derived={"internal": ["mahalanobis", "knn"]},
    ).fit({
        "mahalanobis": maha.score(feats_cal),
        "knn": knn.score(feats_cal),
        "energy": energy.score(logits_cal),
        "msp": msp.score(logits_cal),
    })
    env_hash = envelope.save(RUN_DIR / "envelope.json")
    print(f"      envelope calibrated on {len(X_cal)} samples · sha256 {env_hash[:16]}")

    policy = PolicyEngine.from_yaml(ROOT / "configs" / "policy.yaml")
    audit = AuditLog(audit_path)

    def domain_fallback(x, ctx):
        return {"status": "SAFE_MODE", "detail": "last-known-good controller engaged"}

    guard = KeeperGuard(
        extractor=extractor,
        detectors_features=[maha, knn],
        detectors_logits=[energy, msp],
        envelope=envelope, policy=policy, audit=audit,
        fallback=domain_fallback, expected_dim=64,
    )

    print("[4/6] Streaming mixed traffic through the guard ...")
    streams = {
        "trusted (ID test)": (Xs(X_test), y_test),
        "near-OOD (unseen classes 6-9)": (Xs(X_near), None),
        "corrupted (noise / inversion)": (Xs(X_corrupt), None),
    }
    decision_rows, points = [], []
    served_preds, served_mask, truths = [], [], []
    latencies = []

    for stream, (X, y) in streams.items():
        counts = collections.Counter()
        for i, x in enumerate(X):
            r = guard.predict(x, request_id=f"{stream[:7]}-{i}")
            counts[r.action.name] += 1
            latencies.append(r.latency_ms)
            if r.envelope is not None:
                points.append({
                    "x": r.envelope.readings["mahalanobis"].percentile,
                    "y": r.envelope.readings["knn"].percentile,
                    "action": r.action.name,
                })
            if y is not None:
                truths.append(y[i])
                served_mask.append(r.served)
                served_preds.append(r.prediction if r.served else r.shadow_prediction)
        decision_rows.append((stream, len(X), dict(counts)))
        print(f"      {stream:34s} {dict(counts)}")

    # Malformed frames: must abort at the integrity stage.
    bad = np.full(64, np.nan)
    r_bad = guard.predict(bad, request_id="malformed-0")
    assert r_bad.action.name == "ABORT" and r_bad.decision.rule == "input-integrity"
    decision_rows.append(("malformed (NaN frame)", 1, {"ABORT": 1}))
    print(f"      {'malformed (NaN frame)':34s} {{'ABORT': 1}} (integrity stage)")

    print("[5/6] Computing detection metrics ...")
    feats_test, logits_test = extractor.penultimate(Xs(X_test)), extractor.logits(Xs(X_test))
    ood_sets = {"near-OOD": (Xs(X_near),), "corrupted": (Xs(X_corrupt),)}
    detector_rows = []
    for name, kind, score_fn in [
        ("mahalanobis", "feature-space, parametric",
         lambda X: maha.score(extractor.penultimate(X))),
        ("knn", "feature-space, non-parametric",
         lambda X: knn.score(extractor.penultimate(X))),
        ("energy", "logit-space",
         lambda X: energy.score(extractor.logits(X))),
        ("msp", "output-space",
         lambda X: msp.score(extractor.logits(X))),
        ("internal (fused)", "mean of feature-space pctls",
         lambda X: np.mean([
             [envelope.percentile("mahalanobis", v)
              for v in maha.score(extractor.penultimate(X))],
             [envelope.percentile("knn", v)
              for v in knn.score(extractor.penultimate(X))],
         ], axis=0)),
    ]:
        s_id = score_fn(Xs(X_test))
        row = {"signal": name, "kind": kind}
        for ood_name, (X_ood,) in ood_sets.items():
            s_ood = score_fn(X_ood)
            row[ood_name] = auroc(s_id, s_ood)
            row[ood_name + "_fpr"] = fpr_at_tpr(s_id, s_ood)
        detector_rows.append(row)
        print(f"      {name:12s} " + "  ".join(
            f"{k}: AUROC {row[k]:.3f} FPR@95 {row[k+'_fpr']:.3f}" for k in ood_sets))

    # Selective accuracy over trusted + near-OOD combined. Near-OOD has no
    # valid label in 0-5, so every served near-OOD prediction counts wrong.
    n_near = len(X_near)
    truths_all = np.concatenate([np.asarray(truths), np.full(n_near, -1)])
    # reconstruct served mask/preds for near-OOD from decision_rows order:
    # simpler: rerun bookkeeping was already done only for labeled stream; so
    # recompute served/near from audit entries.
    near_served, near_preds = [], []
    for e in audit.entries():
        if e["payload"] and str(e["payload"].get("request_id", "")).startswith("near-OO"):
            near_served.append(bool(e["payload"]["served"]))
            near_preds.append(int(e["payload"]["shadow_prediction"]))
    preds_all = np.concatenate([np.asarray(served_preds, dtype=int),
                                np.asarray(near_preds, dtype=int)])
    mask_all = np.concatenate([np.asarray(served_mask, dtype=bool),
                               np.asarray(near_served, dtype=bool)])
    sel_stress = selective_accuracy(truths_all, preds_all, mask_all)
    sel_trusted = selective_accuracy(
        np.asarray(truths), np.asarray(served_preds, dtype=int),
        np.asarray(served_mask, dtype=bool))
    sel = {"trusted": sel_trusted, "stress": sel_stress,
           "stress_mix": f"{len(truths)} trusted / {n_near} shifted"}

    ok, first_bad = audit.verify()
    print(f"      audit chain: {'VERIFIED' if ok else f'BROKEN at {first_bad}'} "
          f"({len(audit.entries())} entries)")

    print("[6/6] Writing assurance report ...")
    total = sum(n for _, n, _ in decision_rows)
    all_counts = collections.Counter()
    for _, _, c in decision_rows:
        all_counts.update(c)
    ctx = {
        "version": "0.1.0",
        "model_desc": "MLPClassifier(128,64) · digits 0-5",
        "policy_fp": policy.fingerprint(),
        "envelope_fp": envelope.fingerprint(),
        "summary_cards": [
            ("total", total, "requests guarded"),
            ("ALLOW", all_counts.get("ALLOW", 0), "served normally"),
            ("WARN", all_counts.get("WARN", 0), "served, flagged"),
            ("FALLBACK", all_counts.get("FALLBACK", 0), "diverted to safe mode"),
            ("ABORT", all_counts.get("ABORT", 0), "blocked"),
            ("total", f"{np.median(latencies):.2f}ms", "median guard latency"),
        ],
        "envelope_svg": _envelope_svg(points, limit_x=99.0, limit_y=99.0),
        "ood_sets": list(ood_sets),
        "detector_rows": detector_rows,
        "decision_rows": decision_rows,
        "selective": sel,
        "audit_ok": ok, "audit_first_bad": first_bad,
        "audit_n": len(audit.entries()), "audit_head": audit.head(),
        "policy_text": (ROOT / "configs" / "policy.yaml").read_text(),
    }
    out = generate_report(ctx, RUN_DIR / "assurance_report.html")
    (RUN_DIR / "run_summary.json").write_text(json.dumps({
        "test_accuracy": test_acc, "selective": sel,
        "decisions": {s: c for s, _, c in decision_rows},
        "detector_metrics": detector_rows, "audit_ok": ok,
        "audit_head": audit.head(),
    }, indent=2))
    print(f"\nDone. Report: {out}")
    print(f"      Audit:  {audit_path}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"      Total wall time: {time.time()-t0:.1f}s")
