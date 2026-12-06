# Keeper

**A safety-envelope assurance and abort layer for deployed ML models.**

Safety-critical engineering has envelopes, aborts, voting logic, and evidence
trails. Deployed ML mostly has a `model.predict()` call and hope. Keeper wraps
any classifier in the missing discipline: it continuously checks whether each
input lies inside the model's *calibrated safe operating envelope*, applies a
declarative safety policy, and **serves, flags, diverts to a fallback, or
aborts** — writing every decision to a tamper-evident audit chain and
compiling the evidence into an assurance report.

```
            ┌─────────────────────────── KeeperGuard ────────────────────────────┐
 request →  │ 1 integrity   2 signals              3 envelope      4 policy      │
            │  NaN/shape →  Mahalanobis · kNN   →  raw scores  →   first-match   │
            │  fail closed  energy · MSP · fused    → calibrated    YAML rules    │
            │                (internal features)     percentiles                  │
            │                          5 actuation: ALLOW / WARN / FALLBACK / ABORT
            │                          6 evidence: hash-chained audit entry       │
            └─────────────────────────────────────────────────────────────────────┘
                                              ↓
                          assurance report (HTML) + verifiable audit log
```

## Why this exists

A classifier trained on operating conditions A will still answer, confidently,
under conditions B. On the demo deployment below, the wrapped model is
**99.6% accurate in-domain and 0% accurate on unseen classes — with high
confidence in both cases**. Nothing in the model's API distinguishes the two.
Keeper's job is to make that distinction explicit, enforceable, and auditable.

## Design decisions that matter

1. **Percentile calibration, not raw thresholds.** Raw OOD scores are not
   comparable across detectors or deployments. Every signal is converted to a
   percentile of a held-out trusted calibration set, so policy files say
   "beyond the 99.7th percentile of trusted traffic" — a unit that transfers.
2. **Fail closed, everywhere.** Malformed input (NaN/Inf/wrong shape) aborts
   before the model runs. A crash inside any detector aborts the request. A
   policy referencing a missing signal matches (fires) rather than silently
   passing. Non-finite scores map to the 100th percentile.
3. **Two-of-two voting before irreversible action.** ABORT requires two
   *independent* internal signals (parametric Mahalanobis and non-parametric
   kNN) to agree — the avionics pattern for actions you cannot take back.
4. **Fusion within a signal family only.** The `internal` signal is the mean
   of Mahalanobis and kNN *percentiles*, re-calibrated. Output-space signals
   are deliberately excluded from the fusion — see "measured findings" below
   for why averaging across families is unsafe.
5. **Declarative, hashed policy.** Rules are structured YAML (never `eval`'d
   strings), evaluated first-match, and the policy file's fingerprint is
   pinned inside every audit entry — a report can prove which policy version
   produced each decision.
6. **Evidence, not logs.** Audit entries are hash-chained (each entry commits
   to the previous entry's SHA-256). Editing, deleting, or reordering any
   historical decision breaks verification at exactly that entry
   (`demo/tamper_demo.py` shows this on the real log).

## Measured results (demo deployment)

Wrapped model: `MLPClassifier(128, 64)` trained on sklearn digits **0–5**.
Envelope calibrated on 271 held-out trusted samples. Traffic: trusted
held-out digits 0–5, near-OOD digits 6–9 (unseen classes, same sensor),
corrupted frames (heavy noise / inversion), malformed frames (NaN).

| Traffic stream | n | ALLOW | WARN | FALLBACK | ABORT | Served |
|---|---|---|---|---|---|---|
| Trusted | 271 | 258 | 0 | 13 | 0 | **95.2%** |
| Near-OOD (classes 6–9) | 714 | 138 | 26 | 550 | 0 | 23.0% |
| Corrupted | 966 | 1 | 0 | 483 | 58 | 0.1% |
| Malformed (NaN) | 1 | 0 | 0 | 0 | 1 | 0% |

Selective prediction: on trusted traffic, unguarded accuracy 99.6% →
**100.0% on served traffic** (every trusted-stream misclassification was
diverted, at a 4.8% coverage cost). Median guard overhead ≈ 1 ms per request
on CPU.

Detection quality (AUROC / FPR@95TPR):

| Signal | Space | Near-OOD | Corrupted |
|---|---|---|---|
| Mahalanobis | feature | 0.892 / 0.273 | **1.000 / 0.000** |
| kNN | feature | 0.961 / 0.162 | 0.996 / 0.007 |
| Energy | logit | 0.963 / 0.177 | 0.046 / 1.000 |
| MSP | output | **0.971 / 0.137** | 0.194 / 1.000 |
| Internal (fused) | feature | 0.948 / 0.173 | 0.998 / 0.004 |

### Measured findings worth knowing

* **Confidence-based monitoring inverts under covariate shift.** Energy and
  MSP score corrupted inputs as *more* in-distribution than trusted traffic
  (AUROC 0.05 / 0.19): inverted images drive the network to extreme,
  confident activations. Any safety monitor built on "abort when confidence
  is low" fails open on exactly this class of sensor fault.
* **Naive score fusion is dangerous.** Averaging all four signals' percentiles
  produced a fused signal that served 98% of corrupted traffic — the inverted
  output-space percentiles vetoed the feature-space signals that were at the
  100th percentile. Keeper therefore fuses only within the internal-signal
  family, and keeps MSP as an independent trigger for semantic novelty.
* **The honest limit:** ~23% of near-OOD inputs are still served. That is a
  property of this model's feature space (unseen digits partially overlap ID
  clusters in a 64-unit embedding), not of the envelope logic — and it is
  exactly the number an assurance report must surface rather than hide.

## Quickstart

```bash
pip install -e .                      # numpy, scikit-learn, pyyaml
python demo/run_demo.py               # full pipeline -> runs/demo/assurance_report.html
python demo/tamper_demo.py            # falsify one decision, watch the chain break
pytest tests/ -q                      # 18 tests: tamper, fail-closed, policy, e2e

pip install -e ".[dashboard]"         # fastapi, uvicorn
uvicorn dashboard.app:app --port 8000 # live traffic-injection console
```

## Live console
![Keeper live console](docs/console.png)

Send trusted, unseen-class, corrupted or malformed frames at the guarded classifier and watch
each one land on the **envelope tape**: one column per request, one row per detector signal,
shaded by calibrated percentile against its limit. The action counts, the decision log and the
hash-chained audit log's verification state update live.

`uvicorn dashboard.app:app` serves the console from `web/dist`; without a build it falls back to
the single-file page inside `dashboard/app.py`.

| Layer | Library |
|---|---|
| App | React 19, TypeScript, Vite |
| Styling and components | Tailwind CSS v4, shadcn/ui (Base UI) |
| Decision log | TanStack Table |
| Data fetching and polling | TanStack Query |
| Command palette | cmdk |
| Motion, icons | Motion, lucide-react |

```bash
cd web && npm ci && npm run build   # once; or `npm run dev` on :5173 (proxies /api to :8000)
```

## Wrapping your own model

```python
from keeper import (KeeperGuard, MahalanobisDetector, KNNDetector,
                    MSPDetector, OperatingEnvelope, PolicyEngine, AuditLog,
                    MLPFeatureExtractor)

ex   = MLPFeatureExtractor(fitted_mlp)          # or any object with
feats = ex.penultimate(X_train)                 # .penultimate(X) / .logits(X)
maha = MahalanobisDetector().fit(feats, y_train)
knn  = KNNDetector(k=10).fit(feats)

envelope = OperatingEnvelope(
    limits={"mahalanobis": 99.0, "knn": 99.0, "msp": 99.0, "internal": 97.0},
    derived={"internal": ["mahalanobis", "knn"]},
).fit({...})                                    # scores on held-out trusted data

guard = KeeperGuard(ex, [maha, knn], [MSPDetector()], envelope,
                    PolicyEngine.from_yaml("configs/policy.yaml"),
                    AuditLog("audit.jsonl"),
                    fallback=my_safe_mode, expected_dim=64)

result = guard.predict(x)      # .action, .prediction, .envelope, .audit_seq
```

Any framework plugs in by implementing the two-method extractor protocol
(`penultimate(X)`, `logits(X)`) — for PyTorch, a forward hook on the
penultimate layer.

## Threat model & honest limitations

* **Tamper *evidence*, not tamper *proof*.** An attacker with write access can
  rewrite the whole chain from the edit point onward. Upgrade path: anchor the
  rolling head hash to an external write-once store (WORM bucket, transparency
  log, regulator endpoint) at fixed intervals; the hooks (`AuditLog.head()`)
  exist.
* **The envelope detects distribution exit, not adversarial inputs crafted to
  stay inside it.** Feature-space detectors raise the bar but are not a
  defense against a white-box adversary.
* **Calibration is only as good as the calibration set.** If trusted data is
  contaminated or the domain drifts slowly, percentiles silently degrade.
  Production needs periodic re-calibration with change control (the envelope
  is hashable and versioned for exactly this).
* The demo uses a small tabular-image dataset so the full pipeline runs in
  ~2 s on CPU and every number is reproducible. The architecture is
  model-agnostic; the measured thresholds are not — they must be re-derived
  per deployment.

## Repository layout

```
keeper/            library: features, detectors, envelope, policy,
                   controller, audit, metrics, report
configs/           declarative safety policies (YAML)
demo/run_demo.py   end-to-end pipeline -> assurance report + audit log
demo/tamper_demo.py  falsification detection on the real chain
dashboard/app.py   FastAPI live traffic-injection API (+ fallback page)
web/               React console for the dashboard
tests/             18 tests focused on the safety properties
```

## References

Lee et al., *A Simple Unified Framework for Detecting OOD Samples and
Adversarial Attacks* (NeurIPS 2018) · Sun et al., *Out-of-Distribution
Detection with Deep Nearest Neighbors* (ICML 2022) · Liu et al., *Energy-based
OOD Detection* (NeurIPS 2020) · Hendrycks & Gimpel, *A Baseline for Detecting
Misclassified and OOD Examples* (ICLR 2017). The detectors are standard
published techniques; Keeper's contribution is the assurance *system* around
them: calibrated envelopes, fail-closed policy actuation, and verifiable
evidence.
