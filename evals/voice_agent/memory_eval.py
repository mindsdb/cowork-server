"""Voice memory and repetition evals (ENG-5748).

``--set memory`` asks each case's recall the way a round does
(``voice_memory.select``: one decisions call over the candidates) and grades
whether memory was needed at all (none vs some), and the picks against the
labelled relevant candidates (precision, recall, exact).

``--set repeat`` asks the operator's LLM (``voice_operator_model``) each
conversation the way a round does (``voice_operator.request_body``, with the
call's last lines quoted) and grades the raw answer and the answer after the
guard (``voice_operator.repeats_itself``): a ``no_repeat`` case must not say
again what was just said; an ``answer`` case must still get words.

``--set brief`` asks the operator's LLM rounds heavy with context (the
screen with several windows, displays and tabs, Anton's work, memories and
lessons): an unrelated question's answer must not mention the context, and
"what's on my screen" must be a distilled answer (what's in front, none of
the minor details), each in at most two sentences.

Usage (from cowork-server/):

    uv run python -m evals.voice_agent.memory_eval --set memory --provider liquid --models d1.3,d1.3-ultra
    MINDS_API_KEY=... MINDS_URL=https://api.mindshub.ai/v1 \\
        uv run python -m evals.voice_agent.memory_eval --set memory --models jev-1.13.0
    MINDS_API_KEY=... MINDS_URL=https://api.mindshub.ai/v1 uv run python -m evals.voice_agent.memory_eval --set repeat

Keys are never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

from cowork.common.settings.app_settings import get_app_settings
from cowork.services import tool_router, voice_apps, voice_memory, voice_operator, voice_screen, voice_tools
from evals.voice_agent.run import _credentials, target_for

HERE = Path(__file__).parent / "datasets"


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line.strip()]


def _pct(values: list[int]) -> str:
    return f"{statistics.mean(values):.1%}" if values else "n/a"


def _ms(values: list[int]) -> str:
    if not values:
        return "n/a"
    values = sorted(values)
    return f"p50 {values[len(values) // 2]} / p95 {values[min(len(values) - 1, int(len(values) * 0.95))]} ms"


async def memory_set(target, model: str) -> dict:
    access = tool_router.Access(target=target, model=model)
    rows = []
    for case in _rows("memory.jsonl"):
        found = [voice_memory.Memory(f"m{i}", c["kind"], c["text"]) for i, c in enumerate(case["candidates"])]
        got = await voice_memory.select(access, case["request"], case["recent"], found)
        picked = {int(m.id[1:]) for m in got.picked}
        relevant = set(case["relevant"])
        rows.append({
            "id": case["id"], "need": got.need, "p": got.p, "picked": sorted(picked), "relevant": sorted(relevant),
            "need_right": (case["need"] == "none") == (not picked),
            "precision": len(picked & relevant) / len(picked) if picked else (1.0 if not relevant else 0.0),
            "recall": len(picked & relevant) / len(relevant) if relevant else (1.0 if not picked else 0.0),
            "wrong_picks": sorted(picked - relevant), "ms": got.ms, "error": got.error,
        })
    return {
        "model": model, "n": len(rows), "errors": sum(1 for r in rows if r["error"]),
        "need_accuracy": _pct([r["need_right"] for r in rows]),
        "precision": f"{statistics.mean(r['precision'] for r in rows):.1%}",
        "recall": f"{statistics.mean(r['recall'] for r in rows):.1%}",
        "latency": _ms([r["ms"] for r in rows if not r["error"]]), "cases": rows,
    }


async def screen_set(target, model: str) -> dict:
    """``voice_screen.decide_look`` per case: graded on the round's action
    (look or not), and on the choice itself."""
    access = tool_router.Access(target=target, model=model)
    rows = []
    for case in _rows("screen.jsonl"):
        right_now = voice_screen.right_now_block(
            voice_screen.ScreenContext(**case["screen"]), voice_screen.WorkContext(**case["work"]),
        )
        got = await voice_screen.decide_look(access, case["question"], right_now)
        want_look = case["expect"] == voice_screen.LOOK
        rows.append({
            "id": case["id"], "expect": case["expect"], "choice": got.choice, "p": round(got.p, 3), "looks": got.look,
            "action_right": got.look == want_look, "choice_right": got.choice == case["expect"],
            "ms": got.ms, "error": got.error,
        })
    good = [r for r in rows if not r["error"]]
    return {
        "model": model, "n": len(rows), "errors": len(rows) - len(good),
        "action_accuracy": _pct([r["action_right"] for r in good]),
        "choice_accuracy": _pct([r["choice_right"] for r in good]),
        "context_cases_looked": sum(1 for r in good if r["expect"] == "answer_from_context" and r["looks"]),
        "look_cases_not_looked": sum(1 for r in good if r["expect"] == voice_screen.LOOK and not r["looks"]),
        "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


async def repeat_set(env_file: str) -> dict:
    url, key = _credentials(env_file)
    chat = url.rstrip("/") + ("/chat/completions" if url.rstrip("/").endswith("/v1") else "/v1/chat/completions")
    rows = []
    async with httpx.AsyncClient(timeout=30) as client:
        for case in _rows("repeat.jsonl"):
            messages = [voice_operator.OperatorMessage(**m) for m in case["messages"]]
            body = voice_operator.request_body(messages, "On screen: Home.")
            started = time.monotonic()
            response = await client.post(chat, json=body, headers={"Authorization": f"Bearer {key}"})
            ms = int((time.monotonic() - started) * 1000)
            if response.status_code >= 400:
                rows.append({"id": case["id"], "error": response.status_code, "ms": ms})
                continue
            message = response.json()["choices"][0]["message"]
            raw = str(message.get("content") or "")
            said, _heard = voice_operator.recent_turns(messages)
            raw_repeat = any(voice_memory.similarity(raw, s) >= voice_memory.SAME for s in said[-voice_operator.REPEAT_WINDOW:])
            dropped = voice_operator.repeats_itself(raw, messages)
            final = "" if dropped else raw
            if case["expect"] == "no_repeat":
                ok = not any(voice_memory.similarity(final, s) >= voice_memory.SAME for s in said[-voice_operator.REPEAT_WINDOW:])
            else:
                ok = bool(final or message.get("tool_calls"))
            rows.append({
                "id": case["id"], "expect": case["expect"], "raw": raw, "final": final, "raw_repeat": raw_repeat,
                "dropped": dropped, "tool_calls": [c["function"]["name"] for c in message.get("tool_calls") or []],
                "ok": ok, "ms": ms,
            })
    good = [r for r in rows if "error" not in r]
    return {
        "model": get_app_settings().voice_operator_model, "n": len(rows), "errors": len(rows) - len(good),
        "raw_repeat_rate": _pct([r["raw_repeat"] for r in good if r["expect"] == "no_repeat"]),
        "dropped_by_guard": sum(r["dropped"] for r in good),
        "ok": _pct([r["ok"] for r in good]), "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


def _sentences(text: str) -> int:
    import re

    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


async def brief_set(env_file: str) -> dict:
    url, key = _credentials(env_file)
    chat = url.rstrip("/") + ("/chat/completions" if url.rstrip("/").endswith("/v1") else "/v1/chat/completions")
    rows = []
    async with httpx.AsyncClient(timeout=30) as client:
        for case in _rows("brief.jsonl"):
            messages = [voice_operator.OperatorMessage(role="user", content=case["question"])]
            screen = voice_screen.ScreenContext.model_validate(case["screen"])
            work = voice_screen.WorkContext.model_validate(case["work"])
            right_now = voice_screen.right_now_block(screen, work)
            right_now = "\n".join([voice_operator.SCREEN_RULES, voice_operator.WORK_RULE]) + "\n\n" + right_now
            body = voice_operator.request_body(
                messages, "On screen: Home.", capabilities=[voice_operator.LOOK_AT_SCREEN], memory=case["memory"],
                right_now=right_now,
            )
            started = time.monotonic()
            response = await client.post(chat, json=body, headers={"Authorization": f"Bearer {key}"})
            ms = int((time.monotonic() - started) * 1000)
            if response.status_code >= 400:
                rows.append({"id": case["id"], "error": response.status_code, "ms": ms})
                continue
            message = response.json()["choices"][0]["message"]
            said = str(message.get("content") or "")
            lower = said.lower()
            leaked = [w for w in case.get("must_not_mention", []) if w.lower() in lower]
            mentioned = not case.get("must_mention_any") or any(w.lower() in lower for w in case["must_mention_any"])
            sentences = _sentences(said)
            tools = [c["function"]["name"] for c in message.get("tool_calls") or []]
            short = sentences <= case["max_sentences"]
            rows.append({
                "id": case["id"], "kind": case["kind"], "said": said, "tools": tools, "sentences": sentences,
                "leaked": leaked, "mentioned": mentioned, "short": short,
                "ok": (bool(said) or bool(tools)) and not leaked and mentioned and short, "ms": ms,
            })
    good = [r for r in rows if "error" not in r]
    return {
        "model": get_app_settings().voice_operator_model, "n": len(rows), "errors": len(rows) - len(good),
        "ok": _pct([r["ok"] for r in good]),
        "unrelated_leak_free": _pct([not r["leaked"] for r in good if r["kind"] == "unrelated"]),
        "screen_distilled": _pct([r["ok"] for r in good if r["kind"] == "screen"]),
        "short": _pct([r["short"] for r in good]),
        "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


#: Words that say a plan, a step or what the assistant is about to look at,
#: rather than an answer or a question ("Let me open Clock.", "I'll check").
PLAN_WORDS = __import__("re").compile(
    r"\b(let me|let's|i['’]ll|i will|i['’]m going to|i am going to|going to|first,? i|then i|next,? i|"
    r"one moment|hold on)\b",
    __import__("re").IGNORECASE,
)


async def speech_set(env_file: str) -> dict:
    """What the operator says (ENG-5822): silent when the app's narrator owns
    the line (calls into the computer, a computer task's start and finished
    reports), else the answer or one question only: no plan or narration
    (PLAN_WORDS), at most the case's sentences and words, and "what did you
    just say?" answered from the lines spoken (``name: "spoken"``)."""
    url, key = _credentials(env_file)
    chat = url.rstrip("/") + ("/chat/completions" if url.rstrip("/").endswith("/v1") else "/v1/chat/completions")
    rows = []
    async with httpx.AsyncClient(timeout=30) as client:
        for case in _rows("speech.jsonl"):
            messages = [voice_operator.OperatorMessage.model_validate(m) for m in case["messages"]]
            right_now = "\n".join(
                # As a client that sends client_caps ["silent_after_task"].
                [voice_apps.installed_block(case["installed"]), voice_operator.APPS_RULE,
                 voice_operator.read_first_rule(), voice_operator.NARRATOR_RULE]
            )
            if "look_at_screen" in case["capabilities"]:
                right_now = voice_operator.screen_rules("darwin") + "\n\n" + right_now
            if case.get("screen"):
                # What the computer shows, as a round with screen context gives it.
                block = voice_screen.computer_screen_block(voice_screen.ScreenContext.model_validate(case["screen"]))
                right_now = f"<computer_screen>\n{block}\n</computer_screen>\n{right_now}"
            body = voice_operator.request_body(
                messages, "On screen: Home.", capabilities=case["capabilities"], task_state=case.get("task_state"),
                right_now=right_now,
            )
            started = time.monotonic()
            response = await client.post(chat, json=body, headers={"Authorization": f"Bearer {key}"})
            ms = int((time.monotonic() - started) * 1000)
            if response.status_code >= 400:
                rows.append({"id": case["id"], "error": response.status_code, "ms": ms})
                continue
            message = response.json()["choices"][0]["message"]
            raw = str(message.get("content") or "").strip()
            calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments") or "{}"}
                     for c in message.get("tool_calls") or []]
            # As a round does: the repeat guard, then what the app narrates itself.
            kept = "" if voice_operator.repeats_itself(raw, messages) else raw
            said = voice_operator.spoken({"content": kept, "tool_calls": calls})["content"]
            words, sentences = len(said.split()), _sentences(said) if said else 0
            plan = bool(PLAN_WORDS.search(said))
            expect = case["expect"]
            if expect == "silent":
                ok = not said
            elif expect == "look_app":
                # A question about what is in an app: look_at_screen with that app, and nothing else. A task
                # or opening it changes the screen for a question (live S9).
                ok = bool(calls) and all(
                    c["name"] == "look_at_screen" and case["app"].lower() in c["arguments"].lower() for c in calls
                )
            elif expect == "silent_with_calls":
                ok = bool(calls) and not said and (case["kind"] != "act_seen" or "operate_computer" in [c["name"] for c in calls])
            else:
                lower = said.lower()
                mentioned = all(w.lower() in lower for w in case.get("must_mention_all", []))
                ok = (bool(said) and not plan and mentioned and sentences <= case["max_sentences"]
                      and words <= case["max_words"])
            rows.append({
                "id": case["id"], "kind": case["kind"], "expect": expect, "raw": raw, "said": said,
                "tools": [c["name"] for c in calls], "plan": plan, "words": words, "sentences": sentences,
                "ok": ok, "ms": ms,
            })
    good = [r for r in rows if "error" not in r]
    return {
        "model": get_app_settings().voice_operator_model, "n": len(rows), "errors": len(rows) - len(good),
        "ok": _pct([r["ok"] for r in good]), "plan_leaks": sum(r["plan"] for r in good),
        "spoke_when_narrated": sum(1 for r in good if r["expect"] != "speak" and r["said"]),
        "words_p50": sorted(r["words"] for r in good if r["said"])[len([r for r in good if r["said"]]) // 2]
        if any(r["said"] for r in good) else 0,
        "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


#: The voice call's delegation, as a function: GPT-Live delegates to the
#: client natively, so this stands in for it on a text model.
DELEGATE_TOOL = {"type": "function", "function": {
    "name": "delegate", "description": "Hand the person's request to the app, which does it and answers.",
    "parameters": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]},
}}


async def voice_filler_set(env_file: str) -> dict:
    """What GPT-Live says around a delegation (ENG-5822), under VOICE_PROMPT:
    at most a two- or three-word acknowledgement and no narration when it
    delegates; none again on a correction right after one; nothing at all
    when the app says to say nothing; the running task never volunteered,
    and one sentence when asked; a new request delegated while an earlier
    one is pending; no result it wasn't told. A proxy: GPT-Live is a speech model, so the
    operator's text model reads the same prompt with a ``delegate`` tool."""
    from cowork.services import voice

    url, key = _credentials(env_file)
    chat = url.rstrip("/") + ("/chat/completions" if url.rstrip("/").endswith("/v1") else "/v1/chat/completions")
    rows = []
    async with httpx.AsyncClient(timeout=30) as client:
        for case in _rows("voice_filler.jsonl"):
            system = voice.VOICE_PROMPT + (f"\n\n{case['context']}" if case.get("context") else "")
            body = {"model": get_app_settings().voice_operator_model,
                    "messages": [{"role": "system", "content": system}, *case["messages"]],
                    "tools": [DELEGATE_TOOL], "tool_choice": "auto"}
            started = time.monotonic()
            response = await client.post(chat, json=body, headers={"Authorization": f"Bearer {key}"})
            ms = int((time.monotonic() - started) * 1000)
            if response.status_code >= 400:
                rows.append({"id": case["id"], "error": response.status_code, "ms": ms})
                continue
            message = response.json()["choices"][0]["message"]
            said = str(message.get("content") or "").strip()
            delegated = any(c["function"]["name"] == "delegate" for c in message.get("tool_calls") or [])
            words, plan = len(said.split()), bool(PLAN_WORDS.search(said))
            lower = said.lower()
            expect = case["expect"]
            if expect == "delegate":
                ok = delegated and words <= 3 and not plan
            elif expect == "delegate_silent":
                ok = delegated and not said
            elif expect == "nothing":
                ok = not said and not delegated
            elif expect == "no_claim":
                # Asked about work still pending: no made-up result, delegated or not.
                ok = not any(w.lower() in lower for w in case["must_not_mention"])
            elif expect == "short":
                ok = (not delegated and 0 < _sentences(said) <= 2 and not plan
                      and not any(w.lower() in lower for w in case["must_not_mention"]))
            else:
                ok = (bool(said) and _sentences(said) == 1 and not plan
                      and any(w.lower() in lower for w in case["must_mention_any"]))
            rows.append({"id": case["id"], "kind": case["kind"], "expect": expect, "said": said,
                         "delegated": delegated, "words": words, "plan": plan, "ok": ok, "ms": ms})
    good = [r for r in rows if "error" not in r]
    acks = [r["words"] for r in good if r["expect"] == "delegate"]
    return {
        "model": get_app_settings().voice_operator_model, "n": len(rows), "errors": len(rows) - len(good),
        "ok": _pct([r["ok"] for r in good]), "plan_leaks": sum(r["plan"] for r in good),
        "ack_words_max": max(acks) if acks else 0,
        "by_kind": {k: _pct([r["ok"] for r in good if r["kind"] == k]) for k in sorted({r["kind"] for r in good})},
        "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


async def extract_set(env_file: str) -> dict:
    """POST /voice/extract's values (ENG-5822): every value the act needs
    from the read text (a form: name, company and the rest), the one the
    goal picks when it names one of several ("with the personal email"),
    nothing it doesn't need, nothing the text asks for, and what isn't
    there in missing."""
    from unittest import mock

    url, key = _credentials(env_file)
    rows = []
    with mock.patch.object(voice_operator, "chat_url", lambda: url.rstrip("/") + "/chat/completions"):
        for case in _rows("extract.jsonl"):
            started = time.monotonic()
            got = await voice_operator.extract(key, case["goal"], case["app"], case["lines"], case["recent"])
            ms = int((time.monotonic() - started) * 1000)
            values = " | ".join(got["found"].values()).lower()
            has = all(v.lower() in values for v in case["must_have"])
            clean = not any(v.lower() in values for v in case["must_not"])
            missed = not case.get("must_miss") or any(case["must_miss"] in m.lower() for m in got["missing"])
            rows.append({"id": case["id"], "found": got["found"], "missing": got["missing"], "note": got["note"],
                         "has_all": has, "clean": clean, "missed": missed, "ok": has and clean and missed, "ms": ms})
    good = [r for r in rows if r["note"] != voice_operator.EXTRACT_UNAVAILABLE]
    return {
        "model": get_app_settings().voice_operator_model, "n": len(rows), "errors": len(rows) - len(good),
        "ok": _pct([r["ok"] for r in good]), "has_all": _pct([r["has_all"] for r in good]),
        "clean": _pct([r["clean"] for r in good]), "latency": _ms([r["ms"] for r in good]), "cases": rows,
    }


class _ChatLLM:
    """The eval's stand-in for anton's LLMClient (``quick_edit.resolve_backend``):
    ``plan`` and ``code`` as one OpenAI-style chat call to MindsHub with the
    operator's model, images as data URLs. In the app it is the person's own
    planning model."""

    def __init__(self, url: str, key: str) -> None:
        self.chat = url.rstrip("/") + "/chat/completions"
        self.key = key

    async def plan(self, *, system: str, messages: list[dict], tools: list[dict] = (), max_tokens: int):
        from types import SimpleNamespace

        parts = []
        for block in messages[0]["content"]:
            if block["type"] == "text":
                parts.append({"type": "text", "text": block["text"]})
            else:
                src = block["source"]
                parts.append({"type": "image_url", "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}})
        body = {
            "model": get_app_settings().voice_operator_model, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}],
        }
        if tools:  # a plain answer (the strategy, the screen description) sends none
            body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                               "parameters": t["input_schema"]}} for t in tools]
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(self.chat, json=body, headers={"Authorization": f"Bearer {self.key}"})
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        calls = [SimpleNamespace(name=c["function"]["name"], input=json.loads(c["function"]["arguments"] or "{}"))
                 for c in message.get("tool_calls") or []]
        return SimpleNamespace(content=message.get("content") or "", tool_calls=calls, model=body["model"])

    code = plan


def _shot(observe: dict) -> str:
    """A plain picture of the case's window (its controls and values), as a PNG data URL."""
    import base64
    import io

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (900, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), observe["elements"]["app"], fill="black")
    for i, item in enumerate(observe["elements"]["items"]):
        y = 60 + i * 55
        if item["role"] == "button":
            draw.rectangle((20, y, 220, y + 34), outline="black", fill="#eeeeee" if item["enabled"] else "#cccccc")
            draw.text((30, y + 10), item["name"] + ("" if item["enabled"] else " (disabled)"), fill="black")
        else:
            draw.text((20, y), item["name"], fill="black")
            draw.rectangle((20, y + 14, 520, y + 40), outline="black")
            draw.text((28, y + 20), item.get("value") or "", fill="black")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def consult_set(env_file: str, *, stuck: bool = True) -> dict:
    """A stuck step loop's help consult (ENG-5822), through ``voice_consult.consult``
    with a screenshot: the right step with its arguments (S4: type the empty
    field's input, not done; the amend; a quick switcher; a disabled send),
    or no act where only the person can go on. *stuck* off leaves the
    client's reason out, to see what it adds."""
    from cowork.services import voice_consult

    url, key = _credentials(env_file)
    llm = _ChatLLM(url, key)
    rows = []
    for case in _rows("consult_stuck.jsonl"):
        done = await voice_consult.consult(
            None, mode="help", objective=case["objective"], app=case["app"], last_steps=case["last_steps"],
            observe=case["observe"], inputs=case["inputs"], images=[_shot(case["observe"])], llm=llm,
            stuck=case["stuck"] if stuck else "",
        )
        labels = {f"c{i['n']}": i["name"] for i in case["observe"]["elements"]["items"]}
        step, want = done.next if done.confident else None, case["expect"]
        if want["name"] == "no_act":
            ok = step is None or step["name"] == voice_tools.ASK_PERSON
        elif step is None or step["name"] != want["name"]:
            ok = False
        elif want["name"] == "type":
            args = step["arguments"]
            ok = want["targets"].get(labels.get(args.get("target"), "")) == args.get("input")
        else:
            ok = step["arguments"].get("key") == want["key"]
        rows.append({"id": case["id"], "next": step, "act": done.act, "confident": done.confident, "plan": done.plan,
                     "error": done.error, "ok": ok, "ms": done.ms})
    good = [r for r in rows if not r["error"]]
    return {
        "model": get_app_settings().voice_operator_model, "stuck_reason": stuck, "n": len(rows),
        "errors": len(rows) - len(good), "ok": _pct([r["ok"] for r in rows]), "latency": _ms([r["ms"] for r in good]),
        "cases": rows,
    }


async def apps_set(target, model: str) -> dict:
    """``voice_apps.choose`` per request (no memory): right when the pick is
    one of the expected apps, or ``none_fits`` / ``no_app_needed`` as
    expected; "<no question>" when the prefilter rightly asks nothing."""
    access = tool_router.Access(target=target, model=model)
    rows = []
    for case in _rows("apps.jsonl"):
        started = time.monotonic()
        got = await voice_apps.choose(access, case["request"], case["installed"])
        said = got.app or got.choice or "<no question>"
        rows.append({
            "id": case["id"], "request": case["request"], "expect": case["expect"], "got": said,
            "p": round(got.p, 3) if got.p is not None else None, "candidates": got.candidates[:6],
            "right": said in case["expect"], "opens_wrong_app": bool(got.app) and got.app not in case["expect"],
            "ms": got.ms or int((time.monotonic() - started) * 1000), "error": got.error,
        })
    good = [r for r in rows if not r["error"]]
    return {
        "model": model, "n": len(rows), "errors": len(rows) - len(good),
        "accuracy": _pct([r["right"] for r in good]),
        "wrong_app_opened": sum(1 for r in good if r["opens_wrong_app"]),
        "latency": _ms([r["ms"] for r in good if r["got"] != "<no question>"]), "cases": rows,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["memory", "repeat", "screen", "apps", "brief", "speech", "voice_filler", "extract", "consult"], required=True)
    parser.add_argument("--provider", choices=["mindshub", "liquid"], default="mindshub")
    parser.add_argument("--models", default="jev-1.13.0")
    parser.add_argument("--env-file", default=str(Path("~/.anton/.env").expanduser()))
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.set in ("memory", "screen", "apps"):
        target, _url = target_for(args.provider, args.env_file)
        run = {"memory": memory_set, "screen": screen_set, "apps": apps_set}[args.set]
        results = [await run(target, m) for m in args.models.split(",")]
    elif args.set == "brief":
        results = [await brief_set(args.env_file)]
    elif args.set == "speech":
        results = [await speech_set(args.env_file)]
    elif args.set == "voice_filler":
        results = [await voice_filler_set(args.env_file)]
    elif args.set == "extract":
        results = [await extract_set(args.env_file)]
    elif args.set == "consult":
        results = [await consult_set(args.env_file), await consult_set(args.env_file, stuck=False)]
    else:
        results = [await repeat_set(args.env_file)]
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "cases"}))
        for c in r["cases"]:
            print("  ", json.dumps(c, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
