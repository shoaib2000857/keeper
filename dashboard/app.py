"""Keeper live dashboard.

A small FastAPI app that stands up the full guarded pipeline (same
configuration as demo/run_demo.py) and lets you fire individual requests at
it from a browser: trusted traffic, near-OOD, corrupted frames, malformed
frames. Decisions, envelope readings, and audit-chain state update live.

Run:   uvicorn dashboard.app:app --port 8000
Open:  http://localhost:8000

Serves the React console from web/dist when it has been built
(cd web && npm ci && npm run build); otherwise the single-file PAGE below.
"""

from __future__ import annotations

import collections
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from keeper import (AuditLog, EnergyDetector, KeeperGuard, KNNDetector,
                    MahalanobisDetector, MLPFeatureExtractor, MSPDetector,
                    OperatingEnvelope, PolicyEngine)

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "web" / "dist"             # React console
SEED = 7

app = FastAPI(title="Keeper Live")
STATE: dict = {"events": collections.deque(maxlen=40),
               "counts": collections.Counter()}


@app.on_event("startup")
def build_pipeline() -> None:
    X, y = load_digits(return_X_y=True)
    id_mask = y <= 5
    X_id, y_id = X[id_mask], y[id_mask]
    X_near = X[~id_mask]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X_id, y_id, test_size=0.5, random_state=SEED, stratify=y_id)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest)

    scaler = StandardScaler().fit(X_train)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                        random_state=SEED).fit(scaler.transform(X_train), y_train)
    ex = MLPFeatureExtractor(mlp)
    feats = ex.penultimate(scaler.transform(X_train))
    maha = MahalanobisDetector().fit(feats, y_train)
    knn = KNNDetector(k=10).fit(feats)
    energy, msp = EnergyDetector(), MSPDetector()

    cal_f = ex.penultimate(scaler.transform(X_cal))
    cal_l = ex.logits(scaler.transform(X_cal))
    envelope = OperatingEnvelope(
        limits={"mahalanobis": 99.0, "knn": 99.0, "energy": 99.0,
                "msp": 99.0, "internal": 97.0},
        derived={"internal": ["mahalanobis", "knn"]},
    ).fit({"mahalanobis": maha.score(cal_f), "knn": knn.score(cal_f),
           "energy": energy.score(cal_l), "msp": msp.score(cal_l)})

    policy = PolicyEngine.from_yaml(ROOT / "configs" / "policy.yaml")
    audit = AuditLog(Path(tempfile.mkdtemp()) / "audit.jsonl")
    guard = KeeperGuard(
        ex, [maha, knn], [energy, msp], envelope, policy, audit,
        fallback=lambda x, ctx: {"status": "SAFE_MODE"}, expected_dim=64)

    rng = np.random.default_rng(SEED)
    STATE.update({
        "guard": guard, "audit": audit, "scaler": scaler, "rng": rng,
        "pools": {"trusted": X_test, "near_ood": X_near},
    })


def _sample(stream: str) -> np.ndarray:
    rng, scaler = STATE["rng"], STATE["scaler"]
    if stream == "malformed":
        x = np.full(64, np.nan)
        return x
    if stream == "corrupted":
        base = STATE["pools"]["trusted"]
        x = base[rng.integers(len(base))].astype(float)
        x = 16.0 - x if rng.random() < 0.5 else np.clip(
            x + rng.normal(0, 8.0, x.shape), 0, 16)
        return scaler.transform(x.reshape(1, -1))[0]
    pool = STATE["pools"][stream]
    return scaler.transform(pool[rng.integers(len(pool))].reshape(1, -1))[0]


@app.post("/api/traffic/{stream}")
def inject(stream: str):
    if stream not in ("trusted", "near_ood", "corrupted", "malformed"):
        return JSONResponse({"error": "unknown stream"}, status_code=400)
    r = STATE["guard"].predict(_sample(stream), request_id=stream)
    STATE["counts"][r.action.name] += 1
    event = {
        "stream": stream, "action": r.action.name, "rule": r.decision.rule,
        "reasons": r.decision.reasons,
        "prediction": None if r.prediction is None else str(r.prediction),
        "latency_ms": round(r.latency_ms, 2), "seq": r.audit_seq,
        "signals": ({s: round(rd.percentile, 1)
                     for s, rd in r.envelope.readings.items()}
                    if r.envelope else None),
    }
    STATE["events"].appendleft(event)
    return event


@app.get("/api/stats")
def stats():
    audit: AuditLog = STATE["audit"]
    ok, bad = audit.verify()
    return {"counts": dict(STATE["counts"]),
            "events": list(STATE["events"]),
            "audit": {"n": len(audit.entries()), "ok": ok,
                      "first_bad": bad, "head": audit.head()[:24]}}


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Keeper Live</title><style>
:root{--paper:#FBFBFC;--panel:#fff;--ink:#1B2A3A;--muted:#5C6B7A;
--line:#D7DCE2;--blue:#1D5FBF;--allow:#1E7A46;--warn:#B57E10;
--fallback:#B14E00;--abort:#B3261E}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--paper);color:var(--ink);
font:15px/1.5 "Avenir Next","Segoe UI",system-ui,sans-serif;padding:28px 16px}
.doc{max-width:920px;margin:0 auto}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace}
h1{font-size:22px;border:2px solid var(--ink);padding:12px 16px}
h1 span{display:block;font-size:11px;letter-spacing:.18em;color:var(--blue);
text-transform:uppercase}
h2{font-size:12px;letter-spacing:.16em;text-transform:uppercase;
color:var(--muted);margin:26px 0 10px;border-bottom:1px solid var(--line);
padding-bottom:5px}
.btns{display:flex;gap:10px;flex-wrap:wrap}
button{font:600 14px/1 inherit;padding:12px 16px;border:1px solid var(--ink);
background:var(--panel);cursor:pointer}
button:hover{background:var(--ink);color:#fff}
button:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));
gap:10px}
.card{background:var(--panel);border:1px solid var(--line);padding:10px 14px}
.card b{display:block;font-size:22px}.card span{font-size:11px;color:var(--muted)}
#feed{list-style:none}#feed li{background:var(--panel);
border:1px solid var(--line);border-left:5px solid var(--muted);
padding:8px 12px;margin-bottom:6px;font-size:13px}
.pill{color:#fff;padding:1px 8px;font-size:11px;font-weight:700;
border-radius:2px;margin-right:8px}
#audit{padding:10px 14px;border:2px solid var(--allow);background:#F2F8F4}
#audit.bad{border-color:var(--abort);background:#FBF1F0}
</style></head><body><div class="doc">
<h1><span>Keeper · Continuous Assurance</span>Live guarded inference</h1>
<h2>Inject traffic</h2>
<div class="btns">
<button onclick="fire('trusted')">Trusted frame</button>
<button onclick="fire('near_ood')">Near-OOD (unseen class)</button>
<button onclick="fire('corrupted')">Corrupted frame</button>
<button onclick="fire('malformed')">Malformed (NaN) frame</button>
<button onclick="burst()">Burst ×25 mixed</button>
</div>
<h2>Decisions</h2><div class="cards" id="counts"></div>
<h2>Audit chain</h2><div id="audit" class="mono">—</div>
<h2>Event feed</h2><ul id="feed"></ul>
</div><script>
const C={ALLOW:"#1E7A46",WARN:"#B57E10",FALLBACK:"#B14E00",ABORT:"#B3261E"};
async function fire(s){await fetch("/api/traffic/"+s,{method:"POST"});refresh();}
async function burst(){
 const pool=["trusted","trusted","trusted","near_ood","corrupted","malformed"];
 for(let i=0;i<25;i++){await fetch("/api/traffic/"+
   pool[Math.floor(Math.random()*pool.length)],{method:"POST"});}
 refresh();}
async function refresh(){
 const d=await(await fetch("/api/stats")).json();
 document.getElementById("counts").innerHTML=
  ["ALLOW","WARN","FALLBACK","ABORT"].map(a=>
   `<div class="card"><b style="color:${C[a]}">${d.counts[a]||0}</b>`+
   `<span>${a}</span></div>`).join("");
 const au=document.getElementById("audit");
 au.className=d.audit.ok?"":"bad";
 au.textContent=(d.audit.ok?"CHAIN VERIFIED":"CHAIN BROKEN @ "+d.audit.first_bad)
   +" · "+d.audit.n+" entries · head "+d.audit.head+"…";
 document.getElementById("feed").innerHTML=d.events.map(e=>
  `<li style="border-left-color:${C[e.action]}">`+
  `<span class="pill" style="background:${C[e.action]}">${e.action}</span>`+
  `<b>${e.stream}</b> · rule <span class="mono">${e.rule}</span>`+
  (e.prediction!==null?` · served prediction <b>${e.prediction}</b>`:"")+
  ` · ${e.latency_ms} ms · audit seq ${e.seq}`+
  (e.reasons&&e.reasons.length?`<br><span style="color:#5C6B7A">${e.reasons.join("; ")}</span>`:"")+
  `</li>`).join("");}
refresh();setInterval(refresh,4000);
</script></body></html>"""


# ------------------------------------------------------------------ console
if (DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
else:
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE
