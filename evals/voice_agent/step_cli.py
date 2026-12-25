"""Step-by-step voice's batch runner, offline (the client's eval runner): one reply line per request line.

    uv run python -m evals.voice_agent.step_cli pick [--rules-only | --model NAME] < requests.jsonl > replies.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from cowork.services import tool_router, voice_step


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.voice_agent.step_cli")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="one reply line per request line (stdin -> stdout)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--rules-only", action="store_true", help="the rules alone, offline (the default)")
    mode.add_argument("--model", default="", help="also ask this decisions model when the rules are unsure")
    p.add_argument("--provider", choices=("mindshub", "liquid"), default="mindshub")
    p.add_argument("--env-file", default="~/.anton/.env")
    args = parser.parse_args(argv)
    access = None
    if args.model:
        from evals.voice_agent.run import target_for

        target, _url = target_for(args.provider, args.env_file)
        access = tool_router.Access(target=target, model=args.model)

    async def run() -> None:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                req = json.loads(line)
            except ValueError:
                continue
            out = await voice_step.pick(str(req.get("say") or ""), req.get("context") or {}, access=access)
            sys.stdout.write(json.dumps({"id": req.get("id"), **out.as_reply(), "place": out.place or None},
                                        ensure_ascii=False) + "\n")
            sys.stdout.flush()

    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
