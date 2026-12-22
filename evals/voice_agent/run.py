"""Run the voice agent eval (ENG-5770) against a MindsHub decisions endpoint.

Each case is asked by its purpose (``voice_intent`` or ``voice_step``) the
way POST /decide asks it: the server's tools for that purpose built from the
case's state (``voice_tools.tools_for``), the purpose's threshold, and the
production router (``tool_router.route``), one decisions call per case, with
no LLM fill: free-text arguments are left unanswered and aren't graded. Prints a table per set and model, and writes the full results
as JSON.

Usage (from cowork-server/):

    MINDS_API_KEY=... uv run python -m evals.voice_agent.run
    MINDS_API_KEY=... MINDS_URL=$MINDSHUB_API_URL \\
        uv run python -m evals.voice_agent.run --set intent --models jev-latest,jev-preview --repeat 2 \\
        --out /tmp/voice_eval.json --record

``--provider liquid`` (eval only, until d1 is served through MindsHub) sends
the same compiled System One request straight to Liquid
(https://api.liquid.ai/decisions/v1/systemone) with LIQUID_API_KEY (from the
environment, else ~/.env); a transport swap, the compile and parse are the
router's. ``--split`` reports the deterministic 70/30 dev / held-out split
(by a hash of each case id): tune on dev, quote held-out.

The MindsHub key comes from MINDS_API_KEY (else MINDSHUB_API_KEY, else
ANTON_MINDS_API_KEY in --env-file, default ~/.anton/.env); the base URL from
MINDS_URL (a host or a /v1 URL; else ANTON_MINDS_URL there, else
https://api.mindshub.ai). To ask another environment's inference, put its
MindsHub API URL in MINDS_URL. The key is never printed.
``--record`` appends the run's summary to RESULTS.md.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values

from cowork.handlers import jev_route
from cowork.services import tool_router, voice_operator, voice_tools
from evals.voice_agent import datasets, metrics

SWEEP = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97)
LIQUID_URL = "https://api.liquid.ai/decisions/v1/systemone"
#: The share of each set held out from tuning, by a hash of the case id
#: (a step's episode).
HELD_OUT = 0.3
#: The accuracy at threshold each set aims for (ARCHITECTURE.md, Eval).
#: Route: no wrong pick on dev, since a pick acts without the LLM.
TARGET_ACCURACY = {"intent": 0.95, "steps": 0.90, "route": 1.0}
RESULTS = Path(__file__).parent / "RESULTS.md"


def _credentials(env_file: str) -> tuple[str, str]:
    env = dotenv_values(os.path.expanduser(env_file)) if os.path.exists(os.path.expanduser(env_file)) else {}
    key = os.environ.get("MINDS_API_KEY") or os.environ.get("MINDSHUB_API_KEY") or env.get("ANTON_MINDS_API_KEY") or ""
    url = os.environ.get("MINDS_URL") or env.get("ANTON_MINDS_URL") or "https://api.mindshub.ai"
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    if not key:
        raise SystemExit("No key: set MINDS_API_KEY (a MindsHub API key for the environment in MINDS_URL).")
    return url, key


def _liquid_key() -> str:
    key = os.environ.get("LIQUID_API_KEY") or dotenv_values(os.path.expanduser("~/.env")).get("LIQUID_API_KEY") or ""
    if not key:
        raise SystemExit("No key: set LIQUID_API_KEY (or put it in ~/.env).")
    return key


def target_for(provider: str, env_file: str) -> tuple[jev_route.JevTarget, str]:
    """Where to ask, and the URL to show (never the key)."""
    if provider == "liquid":
        return jev_route.JevTarget(url=LIQUID_URL, api_key=_liquid_key()), LIQUID_URL
    url, key = _credentials(env_file)
    return jev_route.JevTarget.mindshub(url, key), url


def held_out(case_id: str) -> bool:
    """Whether a case is in the held-out 30%: fixed by its id, not by order.
    A step (``<episode>#<n>``) goes by its episode, so an episode's steps
    are never split between dev and held-out."""
    unit = case_id.split("#", 1)[0]
    return int(hashlib.sha256(unit.encode()).hexdigest()[:8], 16) % 100 < HELD_OUT * 100


async def _inputs_filled(tool: dict, state: dict) -> dict | None:
    """The eval's stand-in for the server's LLM fill (``voice_operator.llm_filler``):
    operate_computer's required ``inputs`` as if filled, so a picked
    operate_computer counts as acted, as it does once the fill succeeds (and
    a read_first the model said is given, its fields). Any other argument
    the model can't answer stays unfilled, as before."""
    if tool["function"]["name"] != voice_operator.OPERATE_COMPUTER:
        return None
    # read_first, when the model said it is given: its fields as if filled.
    return {"inputs": {}, "read_first": {"app": "(filled)", "what": "(filled)"}}


async def ask(case, *, target, model, timeout, images: list[str] | None = None) -> tool_router.RouterResult:
    """One case, asked as POST /decide asks its purpose (with *images*, as a
    frame re-ask sends them)."""
    if case.purpose == voice_tools.VOICE_ROUTE:
        # As /voice/operate asks it: the operator's own tools, no LLM fill
        # (the pick and its p are graded; free text isn't).
        result = await voice_operator.decide(
            tool_router.Access(target=target, model=model),
            [voice_operator.OperatorMessage(**m) for m in case.messages()], case.screen,
            capabilities=list(datasets.CAPABILITY_SETS[case.capabilities]), task_state=case.task,
            fill=_inputs_filled, open_apps=list(case.open_apps),
        )
        return result or tool_router.RouterResult(tool_calls=[], model=model, ms=0, fast_path=True, error="not_asked")
    state = case.state()
    tools = voice_tools.tools_for(case.purpose, state, platform=getattr(case, "platform", "darwin"))
    return await tool_router.route(
        target=target, model=model, tools=tools,
        state=voice_tools.model_state(case.purpose, state), images=images,
        timeout_seconds=timeout, purpose=case.purpose, **voice_tools.router_options(case.purpose, model, tools),
    )


FRAME_SUFFIXES = (".jpg", ".jpeg", ".png")


def frame_url(frames: Path, case) -> str | None:
    """The step's frame as a data URL (``<frames>/<episode>/<n>.jpg``), or
    None when there's none. Never printed or written anywhere."""
    episode, _, n = case.id.partition("#")
    for suffix in FRAME_SUFFIXES:
        path = frames / episode / f"{n}{suffix}"
        if path.is_file():
            kind = "png" if suffix == ".png" else "jpeg"
            return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return None


def needs_frame(case, result: tool_router.RouterResult) -> bool:
    """As the client decides: no call cleared the model's threshold (below it,
    a confident ``none``, or an error), or no control is labelled."""
    return not result.tool_calls or not getattr(case, "candidates", True)


def _correct(case, result: tool_router.RouterResult) -> bool:
    return not result.error and metrics.is_correct(
        result.chosen, result.arguments, accept=case.accept, expect_tool=case.tool, expect_args=case.args,
        also_right=getattr(case, "also_right", ()),
    )


async def _one(case, *, target, model, timeout, semaphore, frames: Path | None = None,
               frame_first: bool = False) -> metrics.Outcome:
    framed = missing = False
    frame_ms = frame_tokens = first_correct = first_p = None
    async with semaphore:
        started = time.monotonic()
        first_images = None
        if frames is not None and frame_first:
            url = frame_url(frames, case)
            missing = url is None
            first_images = [url] if url else None
            del url
        result = await ask(case, target=target, model=model, timeout=timeout, images=first_images)
        first_images = None
        ms = int((time.monotonic() - started) * 1000)
        usage = dict(result.usage)
        if frames is not None and not frame_first and needs_frame(case, result):
            first_correct, first_p = _correct(case, result), result.p
            url = frame_url(frames, case)
            if url is None:
                missing = True
            else:
                again = time.monotonic()
                framed_result = await ask(case, target=target, model=model, timeout=timeout, images=[url])
                del url
                frame_ms = int((time.monotonic() - again) * 1000)
                ms += frame_ms
                framed = True
                if isinstance(framed_result.usage.get("input_tokens"), int) and isinstance(usage.get("input_tokens"), int):
                    frame_tokens = framed_result.usage["input_tokens"] - usage["input_tokens"]
                usage = {
                    k: (usage.get(k) or 0) + (framed_result.usage.get(k) or 0)
                    for k in ("input_tokens", "output_tokens", "cost") if k in usage or k in framed_result.usage
                }
                result = framed_result
    correct = _correct(case, result)
    return metrics.Outcome(
        case_id=case.id, expect=case.tool, chosen=result.chosen, p=result.p, arguments=result.arguments,
        correct=correct, ms=ms, error=result.error, ambiguous=getattr(case, "ambiguous", False),
        labelled=getattr(case, "labelled", None), usage=usage, app=getattr(case, "app", ""),
        framed=framed, frame_missing=missing, frame_ms=frame_ms, frame_tokens=frame_tokens,
        first_correct=first_correct, first_p=first_p,
        acted=bool(result.tool_calls) if case.purpose == voice_tools.VOICE_ROUTE else None,
    )


async def run_set(name, cases, *, target, model, timeout, concurrency, repeat, frames: Path | None = None,
                  frame_first: bool = False) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    outcomes: list[metrics.Outcome] = []
    for _ in range(repeat):
        outcomes += await asyncio.gather(*(
            _one(c, target=target, model=model, timeout=timeout, semaphore=semaphore, frames=frames,
                 frame_first=frame_first) for c in cases
        ))
    threshold = voice_tools.threshold_for(cases[0].purpose, model) if cases else 0.0
    steps = name == "steps"
    dev = [o for o in outcomes if not held_out(o.case_id)]
    test = [o for o in outcomes if held_out(o.case_id)]
    tuned = metrics.best_threshold(dev, SWEEP, accuracy=TARGET_ACCURACY[name if name in TARGET_ACCURACY else "route" if name.startswith("route") else "intent"])
    return {
        "set": name, "model": model,
        "summary": metrics.summarize(outcomes, threshold=threshold, steps=steps),
        "dev": metrics.summarize(dev, threshold=threshold, steps=steps),
        "held_out": metrics.summarize(test, threshold=threshold, steps=steps),
        "dev_threshold_for_95": tuned,
        "held_out_at_dev_threshold": metrics.summarize(test, threshold=tuned, steps=steps) if tuned is not None else None,
        "sweep": metrics.sweep(outcomes, SWEEP),
        "per_class": metrics.per_class(outcomes, threshold=threshold),
        "per_app": metrics.per_class(outcomes, "app", threshold=threshold) if steps or name.startswith("route") else None,
        "dev_per_class": metrics.per_class(dev, threshold=threshold),
        "dev_per_app": metrics.per_class(dev, "app", threshold=threshold) if steps or name.startswith("route") else None,
        "confusion": metrics.confusion(outcomes),
        "dev_confusion": metrics.confusion(dev),
        "outcomes": [asdict(o) for o in outcomes],
    }


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def table(runs: list[dict], part: str = "summary") -> str:
    lines = [
        "| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    slices = {"all": ["summary", "dev", "held_out", "held_out_at_dev_threshold"], "tuning": ["dev"]}.get(part, [part])
    for r in runs:
        for slice_ in slices:
            s = r.get(slice_)
            if not s:
                continue
            lines.append(_row(r, slice_, s))
    return "\n".join(lines)


def frames_table(runs: list[dict], part: str = "all") -> str:
    """The frame re-asks, per slice: how often, how long, how many image tokens."""
    slices = {"all": ["summary", "dev", "held_out"], "tuning": ["dev"]}.get(part, [part])
    lines = [
        "| set | model | slice | re-asked with a frame | fixed / broke | re-asked now clear threshold | frame missing | re-ask p50 / p95 ms | framed step p50 / p95 ms | image tokens (mean) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = 0
    for r in runs:
        for slice_ in slices:
            s = r.get(slice_) or {}
            if "frame_p50_ms" not in s:
                continue
            rows += 1
            name = {"summary": "all"}.get(slice_, slice_)
            lines.append(
                f"| {r['set']} | {r['model']} | {name} | {s['reasked']} ({_pct(s['frame_rate'])}) | "
                f"{s['frame_fixed']} / {s['frame_broke']} | {s['reasked_cleared']} | {s['frames_missing']} | "
                f"{s['frame_p50_ms']} / {s['frame_p95_ms']} | {s['framed_step_p50_ms']} / {s['framed_step_p95_ms']} | "
                f"{s['image_tokens_mean']} |"
            )
    return "\n".join(lines) if rows else ""


def _row(r: dict, slice_: str, s: dict) -> str:
    name = {"summary": "all", "held_out_at_dev_threshold": "held-out @dev t"}.get(slice_, slice_)
    cost = "n/a" if s.get("cost_per_100") is None else f"{s['cost_per_100']:.6f}"
    return (
            f"| {r['set']} | {r['model']} | {name} | {s['n']} | {s['errors']} | {_pct(s['accuracy'])} | "
            f"{_pct(s['coverage'])} (t={s['threshold']}) | {_pct(s['accuracy_at_threshold'])} | "
            f"{'n/a' if s['calibration_error'] is None else round(s['calibration_error'], 3)} | "
            f"{s['p50_ms']} | {s['p95_ms']} | {cost} | {_pct(s.get('frame_rate'))} |"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("intent", "steps", "route", "all"), default="all")
    parser.add_argument("--models", default="jev-latest", help="comma-separated decisions models")
    parser.add_argument("--provider", choices=("mindshub", "liquid"), default="mindshub",
                        help="liquid: straight to Liquid with LIQUID_API_KEY (eval only)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--route-file", help="another route set, e.g. datasets/route_fresh.jsonl (never tuned on)")
    parser.add_argument("--intent-file", help="another intent set, e.g. datasets/intent_fresh.jsonl (never tuned on)")
    parser.add_argument("--frames", help="steps: a directory of frames (<episode>/<n>.jpg); a step below the "
                        "model's threshold, or with no controls, is re-asked with its frame, as production does")
    parser.add_argument("--frame-first", action="store_true",
                        help="with --frames: send each step's frame with the first ask (no re-ask), for comparison")
    parser.add_argument("--held-out-only", action="store_true", help="steps: run the held-out slice only")
    parser.add_argument("--include-synthetic", action="store_true", help="also run hand-written step episodes")
    parser.add_argument("--env-file", default="~/.anton/.env")
    parser.add_argument("--out", help="write the full results here as JSON")
    parser.add_argument("--record", action="store_true", help="append the summary to RESULTS.md")
    parser.add_argument("--label", default="", help="what changed in this iteration, for RESULTS.md")
    parser.add_argument("--tuning", action="store_true",
                        help="show and record the dev slice only; held-out numbers stay unseen while tuning")
    args = parser.parse_args()

    target, url = target_for(args.provider, args.env_file)
    sets = []
    if args.set in ("intent", "all"):
        path = Path(args.intent_file) if args.intent_file else None
        sets.append((path.stem if path else "intent", datasets.load_intents(path)))
    if args.set in ("route", "all"):
        route_path = Path(args.route_file) if args.route_file else None
        sets.append((route_path.stem if route_path else "route", datasets.load_routes(route_path)))
    if args.set in ("steps", "all"):
        steps = datasets.load_steps(include_synthetic=args.include_synthetic)
        if args.held_out_only:
            steps = [c for c in steps if held_out(c.id)]
        if steps:
            sets.append(("steps", steps))
        else:
            print("No labelled step recordings yet (datasets/steps/*.jsonl); skipping the step set.")
    runs = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        for name, cases in sets:
            print(f"{name}: {len(cases)} cases x {args.repeat} on {model} at {url} ...", flush=True)
            runs.append(await run_set(
                name, cases, target=target, model=model, timeout=args.timeout,
                frames=Path(args.frames) if args.frames and name == "steps" else None, frame_first=args.frame_first,
                concurrency=args.concurrency, repeat=args.repeat,
            ))
    await jev_route.close_client()
    part = "tuning" if args.tuning else "all"
    print(table(runs, part))
    framing = frames_table(runs, part)
    if framing:
        print(framing)
    for r in runs:
        classes = r["dev_per_class"] if args.tuning else r["per_class"]
        print(f"\n{r['set']} on {r['model']}: per class {json.dumps(classes)}")
        apps = r["dev_per_app"] if args.tuning else r["per_app"]
        if apps:
            print(f"{r['set']} on {r['model']}: per app {json.dumps(apps)}")
        if args.tuning:
            continue
        print("threshold sweep: " + ", ".join(
            f"t={row['threshold']}: {_pct(row['coverage'])} covered, {_pct(row['accuracy_at_threshold'])} right"
            for row in r["sweep"]
        ))
    if args.out:
        Path(args.out).write_text(json.dumps({"url": url, "runs": runs}, indent=2))
    if args.record:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with RESULTS.open("a") as f:
            f.write(f"\n### {stamp}{' - ' + args.label if args.label else ''}\n\nEndpoint: {url}\n\n{table(runs, part)}\n{chr(10) + framing + chr(10) if framing else ''}")


if __name__ == "__main__":
    asyncio.run(main())
