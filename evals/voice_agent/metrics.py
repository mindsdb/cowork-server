"""The voice agent eval's metrics (ENG-5770 ARCHITECTURE.md, Eval)."""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

#: The frame rule: a step whose pick is below this, or with no labelled
#: control, would be re-asked with a frame.
FRAME_BELOW_P = 0.6


@dataclass
class Outcome:
    """One case's answer: the pick (``none`` included), its p, the
    arguments the model answered, whether it's right, and the call's time."""

    case_id: str
    expect: str
    chosen: str | None
    p: float | None
    arguments: dict[str, Any]
    correct: bool
    ms: int
    error: str = ""
    ambiguous: bool = False
    labelled: int | None = None
    usage: dict = field(default_factory=dict)
    app: str = ""
    #: Frames mode: re-asked with the step's frame; or it needed one and had none.
    framed: bool = False
    frame_missing: bool = False
    #: The re-ask's own time, and its input tokens over the first ask's (the image's).
    frame_ms: int | None = None
    frame_tokens: int | None = None
    #: A re-asked step's first (frameless) answer: right or not, and its p.
    first_correct: bool | None = None
    first_p: float | None = None
    #: Route: the router returned a call at the model's threshold with every
    #: required argument the model itself filled (no LLM fill in the eval).
    acted: bool | None = None


def is_correct(
    chosen: str | None, arguments: dict, *, accept: frozenset[str], expect_tool: str, expect_args: dict,
    also_right: tuple[dict, ...] = (),
) -> bool:
    """Right when the pick is acceptable and, for the expected tool, each
    graded argument (a choice or a yes/no; free text isn't graded) matches,
    an object expected as null isn't given and one expected as a dict is,
    with the fields the model answered matching;
    or when it is exactly one of *also_right*'s calls (``{name,
    arguments}``: the same tool and every one of its arguments)."""
    pick = chosen or "none"
    for call in also_right:
        if pick == call["name"] and all(arguments.get(k) == v for k, v in (call.get("arguments") or {}).items()):
            return True
    if pick not in accept:
        return False
    if pick != expect_tool:
        return True
    for name, want in expect_args.items():
        got = arguments.get(name)
        if want is None:
            # Must not be given (an optional object such as read_first).
            if got is not None:
                return False
        elif isinstance(want, dict):
            # Given, with each field the model answered matching (case aside).
            if not isinstance(got, dict):
                return False
            if any(k in got and str(got[k]).lower() != str(v).lower() for k, v in want.items()):
                return False
        elif isinstance(want, (bool, int)) or (isinstance(want, str) and name != "text"):
            if got != want:
                return False
    return True


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def calibration_error(outcomes: list[Outcome], bins: int = 10) -> float | None:
    """Expected calibration error of the pick's p against being right."""
    rated = [o for o in outcomes if o.p is not None and not o.error]
    if not rated:
        return None
    buckets: dict[int, list[Outcome]] = defaultdict(list)
    for o in rated:
        buckets[min(bins - 1, int(o.p * bins))].append(o)
    return sum(
        len(b) / len(rated) * abs(statistics.fmean(o.p for o in b) - statistics.fmean(o.correct for o in b))
        for b in buckets.values()
    )


def acts(o: Outcome, threshold: float) -> bool:
    """Whether the pick decides the case: at or above the threshold, ``none``
    included (a sure "nothing to do" is a decision too: the client then does
    nothing, as below the threshold, but rightly so)."""
    return not o.error and o.p is not None and o.p >= threshold


def summarize(outcomes: list[Outcome], *, threshold: float, steps: bool = False) -> dict[str, Any]:
    answered = [o for o in outcomes if not o.error]
    covered = [o for o in outcomes if acts(o, threshold)]
    latencies = [o.ms for o in answered]
    summary: dict[str, Any] = {
        "n": len(outcomes),
        "errors": len(outcomes) - len(answered),
        "accuracy": _ratio(sum(o.correct for o in outcomes), len(outcomes)),
        "accuracy_unambiguous": _ratio(
            sum(o.correct for o in outcomes if not o.ambiguous), sum(1 for o in outcomes if not o.ambiguous),
        ),
        "threshold": threshold,
        "coverage": _ratio(len(covered), len(outcomes)),
        "accuracy_at_threshold": _ratio(sum(o.correct for o in covered), len(covered)),
        "calibration_error": calibration_error(outcomes),
        "p50_ms": _percentile(latencies, 0.5),
        "p95_ms": _percentile(latencies, 0.95),
        "input_tokens_mean": _mean([o.usage.get("input_tokens") for o in answered]),
        "cost_per_100": _cost_per_100(answered),
    }
    routed = [o for o in outcomes if o.acted is not None]
    if routed:
        acted = [o for o in routed if o.acted]
        summary["acted_without_llm"] = _ratio(len(acted), len(routed))
        summary["acted_right"] = _ratio(sum(1 for o in acted if o.correct), len(acted))
    if steps:
        reasked = [o for o in outcomes if o.framed]
        if reasked or any(o.frame_missing for o in outcomes):
            summary["frame_rate"] = _ratio(len(reasked), len(outcomes))
            summary["reasked"] = len(reasked)
            summary["frame_fixed"] = sum(1 for o in reasked if o.correct and o.first_correct is False)
            summary["frame_broke"] = sum(1 for o in reasked if not o.correct and o.first_correct)
            summary["reasked_cleared"] = sum(1 for o in reasked if o.p is not None and o.p >= threshold)
            summary["frames_missing"] = sum(1 for o in outcomes if o.frame_missing)
            frame_times = [o.frame_ms for o in reasked if o.frame_ms is not None]
            summary["frame_p50_ms"] = _percentile(frame_times, 0.5)
            summary["frame_p95_ms"] = _percentile(frame_times, 0.95)
            summary["framed_step_p50_ms"] = _percentile([o.ms for o in reasked], 0.5)
            summary["framed_step_p95_ms"] = _percentile([o.ms for o in reasked], 0.95)
            summary["image_tokens_mean"] = _mean([o.frame_tokens for o in reasked])
        else:
            # Without frames: the share that would be re-asked with one.
            framed = [o for o in answered if (o.p or 0.0) < FRAME_BELOW_P or not o.labelled]
            summary["frame_rate"] = _ratio(len(framed), len(answered))
    return summary


def sweep(outcomes: list[Outcome], thresholds: tuple[float, ...]) -> list[dict]:
    rows = []
    for t in thresholds:
        covered = [o for o in outcomes if acts(o, t)]
        rows.append({
            "threshold": t, "coverage": _ratio(len(covered), len(outcomes)),
            "accuracy_at_threshold": _ratio(sum(o.correct for o in covered), len(covered)),
        })
    return rows


def per_class(outcomes: list[Outcome], key: str = "expect", threshold: float | None = None) -> dict[str, dict]:
    """Accuracy by *key* (the expected tool, or ``app``), and with a
    *threshold*, coverage and accuracy at it."""
    by: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        by[getattr(o, key) or "-"].append(o)
    rows = {}
    for k, v in sorted(by.items()):
        row = {"n": len(v), "accuracy": _ratio(sum(o.correct for o in v), len(v))}
        if threshold is not None:
            covered = [o for o in v if acts(o, threshold)]
            row["coverage"] = _ratio(len(covered), len(v))
            row["accuracy_at_threshold"] = _ratio(sum(o.correct for o in covered), len(covered))
        rows[k] = row
    return rows


def confusion(outcomes: list[Outcome]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter] = defaultdict(Counter)
    for o in outcomes:
        table[o.expect][o.chosen or ("error" if o.error else "none")] += 1
    return {k: dict(v) for k, v in sorted(table.items())}


def _cost_per_100(outcomes: list[Outcome]) -> float | None:
    """The provider's reported cost (Liquid's ``usage.cost``) per 100 decisions."""
    costs = [o.usage.get("cost") for o in outcomes]
    costs = [c for c in costs if isinstance(c, (int, float))]
    return round(sum(costs) / len(costs) * 100, 8) if costs else None


def best_threshold(outcomes: list[Outcome], thresholds: tuple[float, ...], *, accuracy: float = 0.95) -> float | None:
    """The lowest threshold whose accuracy at threshold reaches *accuracy*
    (the most coverage that keeps it), or None when none does."""
    for row in sweep(outcomes, thresholds):
        if row["accuracy_at_threshold"] is not None and row["accuracy_at_threshold"] >= accuracy:
            return row["threshold"]
    return None


def _ratio(a: int | float, b: int) -> float | None:
    return round(a / b, 4) if b else None


def _mean(values: list) -> float | None:
    numbers = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(numbers), 1) if numbers else None


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """The 95% (Wilson) interval for an accuracy of *right* out of *n*."""
    if not n:
        return None
    p = right / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def with_frame_threshold(outcomes: list[Outcome], *, threshold: float, frame_threshold: float) -> dict[str, Any]:
    """Accuracy and coverage when a step answered on its frame (re-asked) has
    to clear *frame_threshold* instead of *threshold*. Offline, from a frames run."""
    covered = [o for o in outcomes if acts(o, frame_threshold if o.framed else threshold)]
    right = sum(1 for o in covered if o.correct)
    return {
        "n": len(outcomes), "covered": len(covered), "right": right,
        "coverage": _ratio(len(covered), len(outcomes)), "accuracy": _ratio(right, len(covered)),
        "interval": wilson(right, len(covered)),
    }
