"""Assurance report generation.

Compiles a run of guarded traffic into a single self-contained HTML document
an auditor can read without running any code: envelope chart, detection
metrics, decision breakdown, policy text, and audit-chain verification with
the evidence hashes needed to reproduce the run.
"""

from __future__ import annotations

import datetime
import html
from pathlib import Path

ACTION_COLORS = {
    "ALLOW": "#1E7A46",
    "WARN": "#B57E10",
    "FALLBACK": "#B14E00",
    "ABORT": "#B3261E",
}

CSS = """
:root{
  --paper:#FBFBFC; --panel:#FFFFFF; --ink:#1B2A3A; --muted:#5C6B7A;
  --line:#D7DCE2; --blue:#1D5FBF;
  --allow:#1E7A46; --warn:#B57E10; --fallback:#B14E00; --abort:#B3261E;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--paper);color:var(--ink);
  font:15px/1.55 "Avenir Next","Segoe UI",system-ui,sans-serif;padding:32px 16px}
.doc{max-width:960px;margin:0 auto}
.mono{font-family:ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace}
/* Engineering-drawing title block */
.titleblock{display:grid;grid-template-columns:2fr 1fr 1fr;border:2px solid var(--ink)}
.titleblock>div{padding:14px 16px;border-left:1px solid var(--ink)}
.titleblock>div:first-child{border-left:none}
.tb-label{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
.tb-value{font-size:15px;margin-top:2px;word-break:break-all}
h1{font-size:26px;font-weight:600;letter-spacing:.02em}
h1 .sub{display:block;font-size:12px;font-weight:500;letter-spacing:.18em;
  text-transform:uppercase;color:var(--blue);margin-bottom:6px}
h2{font-size:13px;letter-spacing:.16em;text-transform:uppercase;
  color:var(--muted);margin:40px 0 12px;padding-bottom:6px;
  border-bottom:1px solid var(--line)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);padding:14px 16px}
.card b{display:block;font-size:24px;font-weight:600}
.card span{font-size:12px;color:var(--muted)}
table{width:100%;border-collapse:collapse;background:var(--panel);
  border:1px solid var(--line);font-size:14px}
th{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);
  text-align:left;padding:8px 12px;border-bottom:2px solid var(--ink)}
td{padding:8px 12px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:none}
.pill{display:inline-block;padding:1px 10px;border-radius:2px;color:#fff;
  font-size:12px;font-weight:600;letter-spacing:.05em}
.chartwrap{background:var(--panel);border:1px solid var(--line);padding:16px}
.caption{font-size:12px;color:var(--muted);margin-top:8px}
.verify{border:2px solid var(--allow);background:#F2F8F4;padding:14px 16px}
.verify.bad{border-color:var(--abort);background:#FBF1F0}
pre.policy{background:var(--panel);border:1px solid var(--line);padding:16px;
  font-size:12.5px;overflow-x:auto}
footer{margin-top:48px;font-size:11px;color:var(--muted);
  border-top:1px solid var(--line);padding-top:10px}
@media (max-width:640px){.titleblock{grid-template-columns:1fr}}
"""


def _envelope_svg(points: list[dict], limit_x: float, limit_y: float) -> str:
    """Flight-envelope-style scatter: mahalanobis pctl (x) vs knn pctl (y).

    The shaded region is the calibrated safe envelope; each point is one
    request coloured by the action taken. Percentiles are compressed above 95
    so the operational tail (where all the action happens) is readable.
    """
    W, H, PAD = 640, 420, 46

    def squish(p: float) -> float:
        # 0-95 occupies 55% of the axis, 95-100 the rest.
        return (p / 95.0) * 0.55 if p <= 95 else 0.55 + ((p - 95) / 5.0) * 0.45

    def sx(p): return PAD + squish(p) * (W - 2 * PAD)
    def sy(p): return H - PAD - squish(p) * (H - 2 * PAD)

    ticks = [0, 50, 90, 95, 99, 100]
    grid = "".join(
        f'<line x1="{sx(t):.1f}" y1="{PAD}" x2="{sx(t):.1f}" y2="{H-PAD}" '
        f'stroke="#E4E8ED" stroke-width="1"/>'
        f'<text x="{sx(t):.1f}" y="{H-PAD+18}" font-size="11" fill="#5C6B7A" '
        f'text-anchor="middle">{t}</text>'
        f'<line x1="{PAD}" y1="{sy(t):.1f}" x2="{W-PAD}" y2="{sy(t):.1f}" '
        f'stroke="#E4E8ED" stroke-width="1"/>'
        f'<text x="{PAD-8}" y="{sy(t)+4:.1f}" font-size="11" fill="#5C6B7A" '
        f'text-anchor="end">{t}</text>'
        for t in ticks
    )
    # Safe envelope = region below both limits.
    env = (
        f'<rect x="{PAD}" y="{sy(limit_y):.1f}" width="{sx(limit_x)-PAD:.1f}" '
        f'height="{H-PAD-sy(limit_y):.1f}" fill="#1D5FBF" fill-opacity="0.07" '
        f'stroke="#1D5FBF" stroke-dasharray="6 4" stroke-width="1.5"/>'
        f'<text x="{PAD+10}" y="{sy(limit_y)+20:.1f}" font-size="11" fill="#1D5FBF" '
        f'font-weight="600">SAFE OPERATING ENVELOPE (&lt; {limit_x:g} pctl)</text>'
    )
    dots = "".join(
        f'<circle cx="{sx(p["x"]):.1f}" cy="{sy(p["y"]):.1f}" r="3.2" '
        f'fill="{ACTION_COLORS[p["action"]]}" fill-opacity="0.65"/>'
        for p in points
    )
    legend = "".join(
        f'<circle cx="{PAD+i*130}" cy="{PAD-24}" r="4" fill="{c}"/>'
        f'<text x="{PAD+i*130+10}" y="{PAD-20}" font-size="11" fill="#1B2A3A">{a}</text>'
        for i, (a, c) in enumerate(ACTION_COLORS.items())
    )
    return (
        f'<svg viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Operating envelope scatter of request percentiles" '
        f'style="width:100%;height:auto">'
        f'{grid}{env}{dots}{legend}'
        f'<text x="{W/2}" y="{H-8}" font-size="12" fill="#1B2A3A" text-anchor="middle">'
        f'Mahalanobis percentile (axis compressed above 95)</text>'
        f'<text x="14" y="{H/2}" font-size="12" fill="#1B2A3A" '
        f'transform="rotate(-90 14 {H/2})" text-anchor="middle">kNN percentile</text>'
        f'</svg>'
    )


def generate_report(ctx: dict, out_path: str | Path) -> Path:
    e = html.escape
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cards = "".join(
        f'<div class="card"><b style="color:{ACTION_COLORS.get(k, "var(--ink)")}">'
        f'{v}</b><span>{e(label)}</span></div>'
        for k, v, label in ctx["summary_cards"]
    )

    det_rows = "".join(
        f'<tr><td class="mono">{e(r["signal"])}</td>'
        f'<td>{e(r["kind"])}</td>'
        + "".join(
            f'<td class="mono">{r[c]:.3f} / {r[c + "_fpr"]:.3f}</td>'
            for c in ctx["ood_sets"]
        )
        + "</tr>"
        for r in ctx["detector_rows"]
    )
    det_head = "".join(f"<th>{e(s)}<br>AUROC / FPR@95</th>" for s in ctx["ood_sets"])

    dec_rows = "".join(
        f'<tr><td>{e(stream)}</td><td class="mono">{n}</td>'
        + "".join(
            f'<td><span class="pill" style="background:{ACTION_COLORS[a]}">'
            f'{counts.get(a, 0)}</span></td>'
            for a in ("ALLOW", "WARN", "FALLBACK", "ABORT")
        )
        + "</tr>"
        for stream, n, counts in ctx["decision_rows"]
    )

    sel = ctx["selective"]
    ok, bad = ctx["audit_ok"], ctx["audit_first_bad"]
    verify_cls, verify_txt = ("", "CHAIN VERIFIED") if ok else ("bad", f"CHAIN BROKEN AT SEQ {bad}")

    html_doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Keeper Assurance Report</title><style>{CSS}</style></head><body>
<div class="doc">

<div class="titleblock">
  <div><h1><span class="sub">Keeper · Continuous Assurance</span>
    Safety-Envelope Assurance Report</h1></div>
  <div><div class="tb-label">Generated</div><div class="tb-value mono">{now}</div>
       <div class="tb-label" style="margin-top:8px">Model</div>
       <div class="tb-value">{e(ctx["model_desc"])}</div></div>
  <div><div class="tb-label">Policy fingerprint</div>
       <div class="tb-value mono">{e(ctx["policy_fp"])}</div>
       <div class="tb-label" style="margin-top:8px">Envelope fingerprint</div>
       <div class="tb-value mono">{e(ctx["envelope_fp"])}</div></div>
</div>

<h2>1 · Traffic summary</h2>
<div class="cards">{cards}</div>

<h2>2 · Operating envelope</h2>
<div class="chartwrap">{ctx["envelope_svg"]}
<p class="caption">Each point is one request, positioned by its two primary
internal signals as calibrated percentiles of trusted traffic. Requests
leaving the shaded envelope were degraded to WARN / FALLBACK / ABORT by the
policy engine. Both axes are compressed above the 95th percentile.</p></div>

<h2>3 · Detection quality</h2>
<table><tr><th>Signal</th><th>Kind</th>{det_head}</tr>{det_rows}</table>
<p class="caption">AUROC: probability an out-of-distribution request scores
above an in-distribution one (1.0 = perfect). FPR@95TPR: fraction of trusted
traffic falsely flagged when catching 95% of OOD — the nuisance-abort rate.</p>

<h2>4 · Decisions by traffic stream</h2>
<table><tr><th>Stream</th><th>N</th><th>Allow</th><th>Warn</th>
<th>Fallback</th><th>Abort</th></tr>{dec_rows}</table>

<h2>5 · Selective prediction</h2>
<table>
<tr><th>Traffic mix</th><th>Coverage</th><th>Accuracy, unguarded</th>
<th>Accuracy on served</th></tr>
<tr><td>Trusted traffic only</td>
<td class="mono">{sel["trusted"]["coverage"]*100:.1f}%</td>
<td class="mono">{sel["trusted"]["accuracy_unguarded"]*100:.1f}%</td>
<td class="mono" style="color:var(--allow);font-weight:600">{sel["trusted"]["accuracy_served"]*100:.1f}%</td></tr>
<tr><td>Stress mix ({e(sel["stress_mix"])})</td>
<td class="mono">{sel["stress"]["coverage"]*100:.1f}%</td>
<td class="mono">{sel["stress"]["accuracy_unguarded"]*100:.1f}%</td>
<td class="mono" style="color:var(--allow);font-weight:600">{sel["stress"]["accuracy_served"]*100:.1f}%</td></tr>
</table>
<p class="caption">Shifted requests carry no valid label, so every one that
is served counts as an error. The stress mix deliberately over-represents
shifted traffic; the delta between the two accuracy columns is the value the
envelope adds under attack, at the coverage cost shown.</p>

<h2>6 · Evidence integrity</h2>
<div class="verify {verify_cls}"><b class="mono">{verify_txt}</b><br>
<span style="font-size:13px">{ctx["audit_n"]} hash-chained entries ·
head <span class="mono">{e(ctx["audit_head"][:32])}…</span> — anchor this
value externally (WORM store / transparency log) to upgrade tamper evidence
to tamper proof.</span></div>

<h2>7 · Active policy (verbatim)</h2>
<pre class="policy mono">{e(ctx["policy_text"])}</pre>

<footer>Keeper v{e(ctx["version"])} · This report documents observed behaviour
of the assurance layer on the traffic described above. It is evidence for a
safety case, not a certification of the wrapped model.</footer>
</div></body></html>"""

    out = Path(out_path)
    out.write_text(html_doc)
    return out
