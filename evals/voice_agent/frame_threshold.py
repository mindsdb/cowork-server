"""A separate bar for the frame re-ask, chosen offline from a frames run.

    python -m evals.voice_agent.frame_threshold <run.json from run.py --frames --out>

For each model it sweeps the second answer's threshold (``frame_threshold``)
over 0.6-0.95, picks it on dev only (the highest dev accuracy at >= 80% dev
coverage; ties go to the lower bar), and prints dev and held-out accuracy /
coverage with the held-out 95% interval. No requests are made.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from evals.voice_agent import metrics
from evals.voice_agent.run import held_out
from cowork.services import voice_tools

SWEEP = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
MIN_DEV_COVERAGE = 0.8


def choose(dev: list[metrics.Outcome], threshold: float) -> float:
    rows = [(t2, metrics.with_frame_threshold(dev, threshold=threshold, frame_threshold=t2)) for t2 in SWEEP]
    ok = [(t2, s) for t2, s in rows if (s["coverage"] or 0) >= MIN_DEV_COVERAGE] or rows
    return max(ok, key=lambda row: (row[1]["accuracy"] or 0, -row[0]))[0]


def report(run: dict) -> str:
    model = run["model"]
    threshold = voice_tools.threshold_for(voice_tools.VOICE_STEP, model)
    outcomes = [metrics.Outcome(**o) for o in run["outcomes"]]
    dev = [o for o in outcomes if not held_out(o.case_id)]
    test = [o for o in outcomes if held_out(o.case_id)]
    chosen = choose(dev, threshold)

    def cell(s):
        low, high = s["interval"] or (0, 0)
        return f"{s['accuracy']:.1%} / {s['coverage']:.1%} ({s['right']}/{s['covered']}; {low:.1%}-{high:.1%})"

    lines = [f"\n{model} (t={threshold}; frame_threshold chosen on dev: {chosen})",
             "| frame_threshold | dev acc / cov | held-out acc / cov (right/covered; 95% interval) |", "|---|---|---|"]
    for t2 in SWEEP:
        d = metrics.with_frame_threshold(dev, threshold=threshold, frame_threshold=t2)
        h = metrics.with_frame_threshold(test, threshold=threshold, frame_threshold=t2)
        mark = " (chosen)" if t2 == chosen else ""
        lines.append(f"| {t2}{mark} | {d['accuracy']:.1%} / {d['coverage']:.1%} | {cell(h)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print("\n".join(report(r) for r in data["runs"] if r["set"] == "steps"))
