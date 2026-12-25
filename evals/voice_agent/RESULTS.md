# Voice agent eval results (ENG-5770)

The eval's targets (ARCHITECTURE.md): step p50 at or under 1.2 s without a frame, intent accuracy at or above 95% at 85% coverage or more, and at least 8 of 10 live dry-run tasks succeeding. Each iteration adds its numbers below, newest last. `run.py --record --label "<what changed>"` appends them.

How to run (from cowork-server/), with a MindsHub API key for the environment named in MINDS_URL:

```
MINDS_API_KEY=... MINDS_URL=$MINDSHUB_API_URL \
  uv run python -m evals.voice_agent.run --set intent --models jev-latest,jev-preview --repeat 2 --record --label "baseline"
```

Each case is asked the way the app asks it: `POST /decide` by purpose (`voice_intent` or `voice_step`), with the server's tools built from the state and the purpose's threshold (0.85 for the intent, 0.6 for a step).

The desktop client records steps (`COWORK_VOICE_RECORD_DIR`, format `voice_agent.step/1`), and a person labels `expected`; the recordings go in `datasets/steps/`. The hand-written recording runs only with `--include-synthetic` and is never reported. The step split holds out whole episodes, so an episode's steps are never divided between dev and held-out. `--tuning` shows and records the dev slice only.

## Datasets

- **Intent:** 142 utterances, between 17 and 18 for each intent (`none` included). 14 are marked ambiguous, and those accept more than one answer. Every case has a running or waiting task (`datasets/tasks.json`, in the client's compact TaskState shape), because the client only asks the intent while a task is going.
- **Intent, fresh:** `intent_fresh.jsonl`, 40 utterances, 5 for each intent. They were written after the wording iteration and never tuned on.
- **Steps:** `steps/recorded_mac.jsonl` holds 199 labelled steps in 80 episodes, recorded by the cowork agent: System Settings 72, Browser 44, Finder 33, Calendar 22, Zoom 18, Notes 10. By expected tool: click 117, done 43, type 21, ask_person 11, press_key 6, none 1. On 2026-12-18 the Finder, System Settings, Zoom and four web episodes were recorded again with the client's ranked cut (cowork#2055): the controls offered changed, so the iterations below, which ran on the earlier 198 steps, are not comparable row for row. A step may carry a `note` (why it is labelled so) and `also_right` (other calls just as right, with arguments); the loader ignores both and grades alternatives through `accept`, which names tools only.

- **Route and operate_computer:** since `operate_computer.inputs` became required (ENG-5770, the quick-switcher change), the server fills a picked call's `inputs` with one LLM call. The eval doesn't make that call: it stands in an empty `inputs` (`run._inputs_filled`), so a picked operate_computer still counts as acted. The fill's own latency and failures aren't measured here.
- **Read first, then act (ENG-5822):** `operate_computer.read_first` (`{app, what}`) is asked as a yes/no plus a text question per field. `datasets/route_read_first.jsonl` has three read-then-act rows (Terminal to a browser form, Notes to Mail, Slack to Calendar), graded on read_first being given with its source app, and four plain read or act rows graded on read_first being absent. d1.3, 3 runs: 21/21. The fields it writes are rough (an act app such as "terminal, then help me fill a form…", or the source as the act app), so the server sends such a decided call to the LLM (`voice_operator._sound_read_first`); the eval grades the pick and the source app only. On route.jsonl, d1.3 stays at 100% accuracy at t=0.6 with 97.4% coverage; the one change is ask_06 ("look up the weather…"), which was below the threshold before (ask_anton 0.43 against none 0.40) and is now a near tie the other way (none 0.43 against ask_anton 0.36).
- **switch_app (ENG-5822):** a step may bring another app to the front (`switch_app`, a choice among the apps the client lists that the objective names or points at, never the one in front). `steps/synthetic_switch_app.jsonl` has Chrome to Terminal, Terminal to Chrome, the live test's amended "Open the Terminal app." in Chrome, a PC row, and two negatives (the app it needs is already in front). d1.3, 3 runs: 18/18. The "a task may move between apps" sentence is added to the step's instructions only when switch_app is offered: added to every step, it flipped 4 existing rows (2 net worse), so the steps without it read exactly as before. With it, every existing row scores as before: 87.2% on 219 rows, against 86.9% on 213.
- **Interruptions (ENG-5822):** `datasets/intent_interrupt.jsonl` has 39 mid-task utterances over every verdict ("wait, what are you doing?", "no, the other one", "go back to what I had before", "never mind", "Slack... no, Chrome"). It includes the new `switch_to` intent (`app`, `back`), offered only when the intent state lists the running apps. d1.3, 3 runs: 94.9% accuracy, 100% at t=0.7, 92.3% coverage, p50 158 ms, p95 409 ms. The one row below the threshold is "actually, forget that, show me my Chrome tabs": with the apps listed, stop_task says "and asks for nothing else", so it is no longer a confident stop. intent.jsonl without apps is the same prompt as before; with apps it is 97.9% accuracy, 100% at t, 92.2% coverage (93.7% without).

## Iterations

How to read the tables:
- **accuracy** is the raw pick, whatever its p.
- **coverage @t** is the share of cases decided at or above the threshold t. From iter1 on, that includes a sure `none`.
- **accuracy @t** is the accuracy among those decided cases.
- **ECE** is the expected calibration error.
- **$ / 100** is the cost per 100 decisions that Liquid reports in `usage.cost`.
- The **dev** and **held_out** rows split the set 70/30, deterministically, by a hash of each case id.
- The **held-out @dev t** row applies the lowest threshold that kept dev at 95% accuracy or more.

Latency is measured from a laptop to the provider, one call per case with 4 in flight.

The Liquid runs go straight to Liquid (`--provider liquid`), because d1 isn't served through MindsHub until auth#1007 reaches main. They use the same compiled request and the same parsing.

### 2026-12-17: harness only, no run yet

No MindsHub credential was available. The key in `~/.anton/.env` is empty, and staging, dev and production all answered 401 without one. Jev still needs the command above.

### Notes on the iterations below

- **baseline-liquid.** Both models were mostly right on the raw pick (d1.3 95.1%, d1.3-ultra 97.2%), but their probabilities were spread. At t=0.85 they decided only 49% and 59% of cases, although every decided case was right. Errors by model:
  - d1.3: `end_call` read as `stop_task` (4 cases); `none` read as `answer_question` or `new_objective` (2); "What are you waiting for?" read as `confirm`.
  - d1.3-ultra: an append read as an update; "Hold off on that." read as `stop_task`; "Okay, end the call." read as `stop_task`.
- **iter1** changes the metric only: a sure `none` (chit-chat, where the client correctly does nothing) now counts as decided. The prompts and answers are the same as the baseline.
- **iter2** changes the wording:
  - Intent-specific `__tool` instructions: an assistant on a voice call running a computer task for the person.
  - A `none` that means small talk or a question unrelated to the task.
  - Sharper tool descriptions:
    - `end_call` is ending this voice conversation, and `stop_task` stops the task while staying in the conversation.
    - `answer_question` is a question, not a yes or no.
    - `confirm` only applies when the task is waiting_confirm.
    - `new_objective` is separate from the running task even in the same app.
    - `update_objective` replaces part of the objective ("instead", "not X, Y").

  d1.3's intent threshold also goes to 0.7, which was right on every dev case it decided with 93% decided. Jev keeps 0.85 until it is measured.
  - Result at t=0.7: d1.3 decides 93.7% at 100%, and d1.3-ultra 94.4% at 100%.
  - Raw accuracy: d1.3 97.9%, d1.3-ultra 98.6%.
  - Remaining errors: "Okay, end the call." with a Zoom call task running, which is arguably ambiguous and was left as labelled; "What are you waiting for?"; and two items already marked ambiguous.
  - **Caveat:** the iter2 wording was written after reading the baseline's errors across the whole set, held-out cases included. Iter2's held-out row is therefore not a clean test, which is why the fresh set below exists.
- **Fresh set** (`datasets/intent_fresh.jsonl`): 40 new utterances, 5 per class, written after iter2 and never tuned on. Both models got all 40 right on the raw pick, and decided 97.5% of them at t=0.7 with 100% accuracy. This is the clean held-out number. It is small, though: 40 cases give a 95% lower bound of about 91% at 40 out of 40.

**Intent cost and latency:** each decision costs about $0.0013 per 100 on d1.3 and $0.0028 per 100 on d1.3-ultra, with p50 around 140 ms and p95 around 390 ms in these runs. The target of 95% accuracy or more at 85% coverage or more is met on both models, on the full set, on the held-out split, and on the fresh set.

### Steps: notes on the iterations

For a step, "accuracy" means the exact step: the tool and every chosen argument (target, input, key, direction). The threshold is 0.6. While tuning, I read only dev cases and dev numbers (`--tuning`, plus a dev-only analysis script). The held-out 30% of episodes was shown once, in the final run.

- **steps-baseline-liquid.** 41 of 198 calls failed with Liquid's 422 "A Choice needs at least 2 options". Every step whose objective has exactly one named input offers `type` with a one-value `input` enum, and the router asked that as a choice with one option. Among the calls that succeeded:
  - Accuracy at 0.6 was 84–85% on 69–72% coverage.
  - `type` was mostly answered `ask_person`: the model didn't believe the app holds the text.
  - `press_key` return after typing was missed.
  - Targets were wrong on about 10 steps where the tool was right.
- **iter1 (dev).** A router bug fix: an argument with one allowed value is filled with it and never asked. Dev accuracy rose to 77% (d1.3) and 80% (d1.3-ultra).
- **iter2 (dev).** A router change: a call's p is the lowest of the tool's and each picked argument's, so a sure "click" on an unsure target no longer passes the threshold. This cut wrong-target calls at threshold. The intent results are unchanged (re-run recorded below).
- **iter3 (dev).** Step wording and how the model reads the state:
  - `__tool` asks for the single next step toward the objective, given the steps so far and the controls on screen.
  - `none` means the control the objective needs isn't among those listed.
  - `click` covers sliders, fields and pop-ups.
  - `type` says the app holds every named input's text, so an empty field is typed into rather than asked about, and an input is never typed twice.
  - `press_key` says return comes right after typing into a search or form field.
  - `done` means every part of the objective is reached.
  - `ask_person` is for a decision or information no input holds.
  - The state goes to the model under names that say what each field is (`voice_tools.model_state`, on the server, from the client's unchanged shape): "controls on screen", "text the app can type, by name (the text itself is never shown)", "steps so far, oldest first".

  Dev accuracy rose to 85% (d1.3) and 84% (d1.3-ultra). At 0.6, d1.3 is 88.7% right on 83.5% coverage.
- **iter4 (dev, reverted).** A `done` rule for "see / show / check" objectives. It fixed nothing and broke 2–3 dev steps: d1.3 at 0.6 was 89.6% on 83.5%, and d1.3-ultra 85.9% on 83.5%.
- **iter5 (dev, reverted).** Toggle values said in words ("selected", "checked" instead of "(1)", "(true)"). There was no measurable change: d1.3 89.6% on 83.5%, d1.3-ultra 85.0% on 84.2%.
- **Final (iter3, threshold 0.6; held-out revealed once):**

  | model | dev, accuracy at 0.6 / coverage | held-out, accuracy at 0.6 / coverage | exact accuracy, all |
  |---|---|---|---|
  | d1.3 | 89.5% / 82.7% | 90.0% / 70.4% | 82.8% |
  | d1.3-ultra | 85.7% / 82.7% | 91.4% / 81.7% | 83.3% |

  Calibration error is 0.06–0.08. p50 is 160–180 ms and p95 270–470 ms. Cost per 100 steps is $0.0030 on d1.3 and $0.0063 on d1.3-ultra.

  The target of 90% or more at 80% or more coverage is met on held-out by d1.3-ultra only, and just missed on dev by both. On d1.3, 0.65 gives about 91% on 78% of dev.

  What remains:
  - The 6 steps whose expected answer is `none`, because the needed control was cut by the 25-candidate cap.
  - `ask_person` read as `click`.
  - About 10 wrong targets among similar controls: Zoom's Home tab before "Schedule", Lock Screen vs Screen Saver.
  - A few labels that could reasonably go either way: clicking a search suggestion vs pressing return; the gift-wrap checkbox vs typing the name first.


### 2026-12-18 04:36 UTC - baseline-liquid

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent | d1.3 | all | 142 | 0 | 95.1% | 48.6% (t=0.85) | 100.0% | 0.139 | 150 | 374 | 0.001097 | n/a |
| intent | d1.3 | dev | 99 | 0 | 98.0% | 50.5% (t=0.85) | 100.0% | 0.161 | 150 | 384 | 0.001096 | n/a |
| intent | d1.3 | held_out | 43 | 0 | 88.4% | 44.2% (t=0.85) | 100.0% | 0.111 | 150 | 366 | 0.001097 | n/a |
| intent | d1.3 | held-out @dev t | 43 | 0 | 88.4% | 86.1% (t=0.5) | 91.9% | 0.111 | 150 | 366 | 0.001097 | n/a |
| intent | d1.3-ultra | all | 142 | 0 | 97.2% | 59.2% (t=0.85) | 100.0% | 0.109 | 149 | 377 | 0.002303 | n/a |
| intent | d1.3-ultra | dev | 99 | 0 | 98.0% | 57.6% (t=0.85) | 100.0% | 0.121 | 150 | 370 | 0.002302 | n/a |
| intent | d1.3-ultra | held_out | 43 | 0 | 95.3% | 62.8% (t=0.85) | 100.0% | 0.079 | 143 | 377 | 0.002305 | n/a |
| intent | d1.3-ultra | held-out @dev t | 43 | 0 | 95.3% | 86.1% (t=0.5) | 94.6% | 0.079 | 143 | 377 | 0.002305 | n/a |

### 2026-12-18 04:37 UTC - iter1: coverage counts a sure none; same wording

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent | d1.3 | all | 142 | 0 | 95.1% | 50.7% (t=0.85) | 100.0% | 0.139 | 161 | 495 | 0.001097 | n/a |
| intent | d1.3 | dev | 99 | 0 | 98.0% | 53.5% (t=0.85) | 100.0% | 0.161 | 158 | 485 | 0.001096 | n/a |
| intent | d1.3 | held_out | 43 | 0 | 88.4% | 44.2% (t=0.85) | 100.0% | 0.112 | 186 | 495 | 0.001097 | n/a |
| intent | d1.3 | held-out @dev t | 43 | 0 | 88.4% | 93.0% (t=0.5) | 92.5% | 0.112 | 186 | 495 | 0.001097 | n/a |
| intent | d1.3-ultra | all | 142 | 0 | 97.2% | 66.9% (t=0.85) | 100.0% | 0.109 | 141 | 284 | 0.002303 | n/a |
| intent | d1.3-ultra | dev | 99 | 0 | 98.0% | 64.6% (t=0.85) | 100.0% | 0.122 | 140 | 284 | 0.002302 | n/a |
| intent | d1.3-ultra | held_out | 43 | 0 | 95.3% | 72.1% (t=0.85) | 100.0% | 0.079 | 147 | 276 | 0.002305 | n/a |
| intent | d1.3-ultra | held-out @dev t | 43 | 0 | 95.3% | 100.0% (t=0.5) | 95.3% | 0.079 | 147 | 276 | 0.002305 | n/a |

### 2026-12-18 04:39 UTC - iter2: intent wording (tools, __tool question, none), d1.3 threshold 0.7

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent | d1.3 | all | 142 | 0 | 97.9% | 93.7% (t=0.7) | 100.0% | 0.094 | 138 | 386 | 0.001327 | n/a |
| intent | d1.3 | dev | 99 | 0 | 98.0% | 92.9% (t=0.7) | 100.0% | 0.093 | 138 | 386 | 0.001326 | n/a |
| intent | d1.3 | held_out | 43 | 0 | 97.7% | 95.3% (t=0.7) | 100.0% | 0.111 | 139 | 381 | 0.001327 | n/a |
| intent | d1.3 | held-out @dev t | 43 | 0 | 97.7% | 97.7% (t=0.5) | 97.6% | 0.111 | 139 | 381 | 0.001327 | n/a |
| intent | d1.3-ultra | all | 142 | 0 | 98.6% | 94.4% (t=0.7) | 100.0% | 0.077 | 142 | 391 | 0.002786 | n/a |
| intent | d1.3-ultra | dev | 99 | 0 | 99.0% | 95.0% (t=0.7) | 100.0% | 0.079 | 142 | 389 | 0.002785 | n/a |
| intent | d1.3-ultra | held_out | 43 | 0 | 97.7% | 93.0% (t=0.7) | 100.0% | 0.095 | 139 | 406 | 0.002788 | n/a |
| intent | d1.3-ultra | held-out @dev t | 43 | 0 | 97.7% | 100.0% (t=0.5) | 97.7% | 0.095 | 139 | 406 | 0.002788 | n/a |

### 2026-12-18 04:39 UTC - fresh set: 40 new utterances written after iter2, never tuned on

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent_fresh | d1.3 | all | 40 | 0 | 100.0% | 97.5% (t=0.7) | 100.0% | 0.079 | 144 | 358 | 0.001326 | n/a |
| intent_fresh | d1.3 | dev | 30 | 0 | 100.0% | 96.7% (t=0.7) | 100.0% | 0.08 | 143 | 358 | 0.001327 | n/a |
| intent_fresh | d1.3 | held_out | 10 | 0 | 100.0% | 100.0% (t=0.7) | 100.0% | 0.078 | 146 | 385 | 0.001323 | n/a |
| intent_fresh | d1.3 | held-out @dev t | 10 | 0 | 100.0% | 100.0% (t=0.5) | 100.0% | 0.078 | 146 | 385 | 0.001323 | n/a |
| intent_fresh | d1.3-ultra | all | 40 | 0 | 100.0% | 97.5% (t=0.7) | 100.0% | 0.081 | 145 | 370 | 0.002784 | n/a |
| intent_fresh | d1.3-ultra | dev | 30 | 0 | 100.0% | 96.7% (t=0.7) | 100.0% | 0.084 | 145 | 368 | 0.002786 | n/a |
| intent_fresh | d1.3-ultra | held_out | 10 | 0 | 100.0% | 100.0% (t=0.7) | 100.0% | 0.073 | 136 | 388 | 0.002778 | n/a |
| intent_fresh | d1.3-ultra | held-out @dev t | 10 | 0 | 100.0% | 100.0% (t=0.5) | 100.0% | 0.073 | 136 | 388 | 0.002778 | n/a |

### 2026-12-18 05:05 UTC - steps-baseline-liquid

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | all | 198 | 41 | 63.1% | 68.7% (t=0.6) | 83.8% | 0.067 | 195 | 463 | 0.002466 | 13.4% |
| steps | d1.3 | dev | 127 | 14 | 67.7% | 75.6% (t=0.6) | 81.2% | 0.087 | 205 | 494 | 0.002475 | 15.0% |
| steps | d1.3 | held_out | 71 | 27 | 54.9% | 56.3% (t=0.6) | 90.0% | 0.098 | 190 | 368 | 0.002442 | 9.1% |
| steps | d1.3 | held-out @dev t | 71 | 27 | 54.9% | 42.2% (t=0.8) | 93.3% | 0.098 | 190 | 368 | 0.002442 | 9.1% |
| steps | d1.3-ultra | all | 198 | 41 | 65.7% | 71.7% (t=0.6) | 85.2% | 0.066 | 162 | 396 | 0.005179 | 9.6% |
| steps | d1.3-ultra | dev | 127 | 14 | 71.7% | 79.5% (t=0.6) | 83.2% | 0.086 | 165 | 347 | 0.005198 | 10.6% |
| steps | d1.3-ultra | held_out | 71 | 27 | 54.9% | 57.8% (t=0.6) | 90.2% | 0.066 | 156 | 450 | 0.005129 | 6.8% |
| steps | d1.3-ultra | held-out @dev t | 71 | 27 | 54.9% | 29.6% (t=0.95) | 95.2% | 0.066 | 156 | 450 | 0.005129 | 6.8% |

### 2026-12-18 05:06 UTC - steps iter1 (dev only): a one-value enum is used without a question (fixes Liquid's 422 on a single input name)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | dev | 127 | 0 | 77.2% | 83.5% (t=0.6) | 82.1% | 0.098 | 168 | 307 | 0.002651 | 16.5% |
| steps | d1.3-ultra | dev | 127 | 0 | 80.3% | 90.5% (t=0.6) | 82.6% | 0.089 | 163 | 277 | 0.005568 | 9.4% |

### 2026-12-18 05:08 UTC - steps iter2 (dev only): a call's p is the lowest of its tool's and its picked arguments'

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | dev | 127 | 0 | 77.2% | 82.7% (t=0.6) | 82.9% | 0.095 | 175 | 404 | 0.002651 | 17.3% |
| steps | d1.3-ultra | dev | 127 | 0 | 80.3% | 86.6% (t=0.6) | 84.5% | 0.064 | 161 | 410 | 0.005568 | 13.4% |

### 2026-12-18 05:09 UTC - steps iter3 (dev only): step wording (tools, __tool question, none) and the state as the model reads it (server-side model_state)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | dev | 127 | 0 | 85.0% | 83.5% (t=0.6) | 88.7% | 0.068 | 159 | 338 | 0.002997 | 16.5% |
| steps | d1.3-ultra | dev | 127 | 0 | 84.2% | 82.7% (t=0.6) | 85.7% | 0.082 | 161 | 400 | 0.006294 | 17.3% |

### 2026-12-18 05:11 UTC - steps final: iter3 wording and state, t=0.6; held-out revealed once, after tuning

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | all | 198 | 0 | 82.8% | 78.3% (t=0.6) | 89.7% | 0.077 | 176 | 472 | 0.002986 | 21.7% |
| steps | d1.3 | dev | 127 | 0 | 85.0% | 82.7% (t=0.6) | 89.5% | 0.069 | 179 | 472 | 0.002997 | 17.3% |
| steps | d1.3 | held_out | 71 | 0 | 78.9% | 70.4% (t=0.6) | 90.0% | 0.122 | 175 | 466 | 0.002968 | 29.6% |
| steps | d1.3 | held-out @dev t | 71 | 0 | 78.9% | 60.6% (t=0.7) | 93.0% | 0.122 | 175 | 466 | 0.002968 | 29.6% |
| steps | d1.3-ultra | all | 198 | 0 | 83.3% | 82.3% (t=0.6) | 87.7% | 0.059 | 162 | 271 | 0.006272 | 17.7% |
| steps | d1.3-ultra | dev | 127 | 0 | 84.2% | 82.7% (t=0.6) | 85.7% | 0.082 | 162 | 271 | 0.006294 | 17.3% |
| steps | d1.3-ultra | held_out | 71 | 0 | 81.7% | 81.7% (t=0.6) | 91.4% | 0.063 | 161 | 245 | 0.006232 | 18.3% |
| steps | d1.3-ultra | held-out @dev t | 71 | 0 | 81.7% | 60.6% (t=0.85) | 93.0% | 0.063 | 161 | 245 | 0.006232 | 18.3% |

### 2026-12-18 05:11 UTC - intent re-run: a call's p is now the lowest of the tool's and its picked arguments' (confirm's yes)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent | d1.3 | all | 142 | 0 | 97.9% | 93.7% (t=0.7) | 100.0% | 0.094 | 151 | 755 | 0.001327 | n/a |
| intent | d1.3 | dev | 99 | 0 | 98.0% | 92.9% (t=0.7) | 100.0% | 0.093 | 151 | 660 | 0.001326 | n/a |
| intent | d1.3 | held_out | 43 | 0 | 97.7% | 95.3% (t=0.7) | 100.0% | 0.111 | 152 | 755 | 0.001327 | n/a |
| intent | d1.3 | held-out @dev t | 43 | 0 | 97.7% | 97.7% (t=0.5) | 97.6% | 0.111 | 152 | 755 | 0.001327 | n/a |
| intent | d1.3-ultra | all | 142 | 0 | 98.6% | 94.4% (t=0.7) | 100.0% | 0.077 | 144 | 239 | 0.002786 | n/a |
| intent | d1.3-ultra | dev | 99 | 0 | 99.0% | 95.0% (t=0.7) | 100.0% | 0.079 | 143 | 305 | 0.002785 | n/a |
| intent | d1.3-ultra | held_out | 43 | 0 | 97.7% | 93.0% (t=0.7) | 100.0% | 0.095 | 148 | 238 | 0.002788 | n/a |
| intent | d1.3-ultra | held-out @dev t | 43 | 0 | 97.7% | 100.0% (t=0.5) | 97.7% | 0.095 | 148 | 238 | 0.002788 | n/a |

### 2026-12-18 05:17 UTC - baseline-jev (intent, final wording)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent | jev-1.13.0 | all | 142 | 0 | 95.8% | 80.3% (t=0.85) | 99.1% | 0.046 | 644 | 831 | n/a | n/a |
| intent | jev-1.13.0 | dev | 99 | 0 | 96.0% | 80.8% (t=0.85) | 98.8% | 0.05 | 642 | 839 | n/a | n/a |
| intent | jev-1.13.0 | held_out | 43 | 0 | 95.3% | 79.1% (t=0.85) | 100.0% | 0.062 | 651 | 784 | n/a | n/a |
| intent | jev-1.13.0 | held-out @dev t | 43 | 0 | 95.3% | 97.7% (t=0.5) | 97.6% | 0.062 | 651 | 784 | n/a | n/a |

### 2026-12-18 05:17 UTC - baseline-jev (fresh 40, final wording)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intent_fresh | jev-1.13.0 | all | 40 | 0 | 100.0% | 87.5% (t=0.85) | 100.0% | 0.049 | 710 | 1057 | n/a | n/a |
| intent_fresh | jev-1.13.0 | dev | 30 | 0 | 100.0% | 83.3% (t=0.85) | 100.0% | 0.059 | 707 | 1057 | n/a | n/a |
| intent_fresh | jev-1.13.0 | held_out | 10 | 0 | 100.0% | 100.0% (t=0.85) | 100.0% | 0.017 | 676 | 1097 | n/a | n/a |
| intent_fresh | jev-1.13.0 | held-out @dev t | 10 | 0 | 100.0% | 100.0% (t=0.5) | 100.0% | 0.017 | 676 | 1097 | n/a | n/a |

### 2026-12-18 05:18 UTC - baseline-jev (steps, final wording)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | jev-1.13.0 | all | 198 | 0 | 76.3% | 78.8% (t=0.6) | 85.9% | 0.064 | 801 | 1113 | n/a | 21.2% |
| steps | jev-1.13.0 | dev | 127 | 0 | 78.0% | 81.1% (t=0.6) | 85.4% | 0.057 | 795 | 1056 | n/a | 18.9% |
| steps | jev-1.13.0 | held_out | 71 | 0 | 73.2% | 74.7% (t=0.6) | 86.8% | 0.088 | 816 | 1136 | n/a | 25.4% |
| steps | jev-1.13.0 | held-out @dev t | 71 | 0 | 73.2% | 67.6% (t=0.7) | 89.6% | 0.088 | 816 | 1136 | n/a | 25.4% |

### Jev (jev-1.13.0) beside Liquid: notes on baseline-jev

The Jev run went through the production path: MindsHub `/v1/decisions` on api.mindshub.ai with a test key, `jev-latest` resolving to jev-1.13.0. It used the final wording from the Liquid iterations, unchanged, with one pass per set. The thresholds below come from the recorded probabilities, computed offline. Jev rounds its probabilities to 2 decimals, and it reports no cost.

| | jev-1.13.0 | d1.3 | d1.3-ultra |
|---|---|---|---|
| Intent (142), raw accuracy | 95.8% | 97.9% | 98.6% |
| Intent at 0.85: coverage / accuracy at threshold | 80.3% / 99.1% | 81.0% / 100% | 84.5% / 100% |
| Intent at its own threshold (Jev 0.6, d1.3 0.7) | 91.5% / 99.2% | 93.7% / 100% | 94.4% / 100% |
| Intent held-out at that threshold | 93.0% / 100% | 95.3% / 100% | 93.0% / 100% |
| Intent ECE | 0.046 | 0.094 | 0.077 |
| Intent, fresh 40 | 40/40; 97.5% decided at 0.6, all right | 40/40; 97.5% decided at 0.7, all right | 40/40; 97.5% decided at 0.7, all right |
| Intent p50 / p95 | 644 / 831 ms | about 140 / 390 ms | about 140 / 390 ms |
| Steps (198), exact accuracy | 76.3% | 82.8% | 83.3% |
| Steps at 0.6: coverage / accuracy at threshold | 78.8% / 85.9% | 78.3% / 89.7% | 82.3% / 87.7% |
| Steps at 0.7 | 70.2% / 89.9% | 66.2% / 93.1% | 76.8% / 89.5% |
| Steps held-out at the dev threshold (Jev 0.7) | 67.6% / 89.6% | at 0.6: 70.4% / 90.0% | at 0.6: 81.7% / 91.4% |
| Steps ECE | 0.064 | 0.077 | 0.059 |
| Steps p50 / p95 | 801 / 1113 ms | 176 / 472 ms | 162 / 271 ms |
| Cost per 100 decisions | not reported | $0.0013 intent, $0.0030 steps | $0.0028 intent, $0.0063 steps |

The latencies aren't like for like. Jev's go through the MindsHub gateway, while Liquid's are a direct call to Liquid from a laptop.

**Jev's thresholds, chosen on dev and now in `voice_tools.MODEL_THRESHOLDS`:**
- **Intent: 0.6.** On dev it is right on 98.9% of the 90.9% it decides; on held-out, 100% of 93.0%. Any threshold from 0.4 up keeps intent at 95% or more, so 0.6 is the point with margin. The old 0.85 decided only 80%.
- **Steps: 0.7**, the lowest threshold at which dev reaches 90%: 90.1% right on 71.7% of dev. On held-out that is 89.6% on 67.6%. No Jev threshold reaches 90% with 80% coverage on steps.

**Jev's errors:**
- **Intent:** chit-chat-like questions about the task read as `none` ("How's it going?", "Which app are you in?"); "What are you waiting for?" read as `confirm`; "Nope, wrong person." read as `update_objective`.
- **Steps:** `ask_person` read as `click` (8); `type` read as `click` (7); `press_key` read as `type` (4); `done` read as `type` or `click` (8); `none` read as `click` (5).

I didn't tune the wording for Jev.

### 2026-12-18 05:43 UTC - steps-reranked (Liquid; same wording, scored with also_right)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | all | 199 | 0 | 86.9% | 79.4% (t=0.6) | 91.8% | 0.105 | 167 | 252 | 0.002978 | 20.6% |
| steps | d1.3 | dev | 127 | 0 | 91.3% | 83.5% (t=0.6) | 93.4% | 0.135 | 164 | 278 | 0.002990 | 16.5% |
| steps | d1.3 | held_out | 72 | 0 | 79.2% | 72.2% (t=0.6) | 88.5% | 0.114 | 171 | 223 | 0.002956 | 27.8% |
| steps | d1.3 | held-out @dev t | 72 | 0 | 79.2% | 84.7% (t=0.5) | 83.6% | 0.114 | 171 | 223 | 0.002956 | 27.8% |
| steps | d1.3-ultra | all | 199 | 0 | 86.4% | 83.9% (t=0.6) | 89.8% | 0.048 | 160 | 210 | 0.006254 | 16.1% |
| steps | d1.3-ultra | dev | 127 | 0 | 88.2% | 85.8% (t=0.6) | 89.9% | 0.062 | 162 | 217 | 0.006279 | 14.2% |
| steps | d1.3-ultra | held_out | 72 | 0 | 83.3% | 80.6% (t=0.6) | 89.7% | 0.032 | 157 | 196 | 0.006208 | 19.4% |
| steps | d1.3-ultra | held-out @dev t | 72 | 0 | 83.3% | 76.4% (t=0.7) | 90.9% | 0.032 | 157 | 196 | 0.006208 | 19.4% |

### 2026-12-18 05:44 UTC - steps-reranked (Jev via MindsHub; same wording, scored with also_right)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | jev-1.13.0 | all | 199 | 0 | 79.9% | 73.4% (t=0.7) | 90.4% | 0.076 | 816 | 1120 | n/a | 17.6% |
| steps | jev-1.13.0 | dev | 127 | 0 | 81.9% | 78.0% (t=0.7) | 90.9% | 0.097 | 819 | 1145 | n/a | 14.2% |
| steps | jev-1.13.0 | held_out | 72 | 0 | 76.4% | 65.3% (t=0.7) | 89.4% | 0.046 | 787 | 1065 | n/a | 23.6% |
| steps | jev-1.13.0 | held-out @dev t | 72 | 0 | 76.4% | 65.3% (t=0.7) | 89.4% | 0.046 | 787 | 1065 | n/a | 23.6% |

### steps-reranked: notes

The step file was re-recorded with the client's objective-ranked 25-control cut. It has 199 steps in 80 episodes, and the target is missing from the 25 in 1 of 139 steps. A step now also counts as right when it is exactly one of its `also_right` calls (same tool and arguments); 4 steps have them. The split is still by episode id (72 held-out steps, 24 episodes), and the wording is unchanged. There was one pass per model: d1.3 and d1.3-ultra direct to Liquid, jev-1.13.0 through MindsHub. The thresholds below come from the recorded probabilities, computed offline.

Accuracy at threshold / coverage:

| model | exact accuracy (all / dev / held-out) | dev at 0.6 | held-out at 0.6 | dev at 0.65 | held-out at 0.65 | dev at 0.7 | held-out at 0.7 | p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| d1.3 | 86.9% / 91.3% / 79.2% | 93.4% / 83.5% | 88.5% / 72.2% | 93.1% / 80.3% | 93.6% / 65.3% | 93.5% / 73.2% | 93.5% / 63.9% | 167 / 252 ms |
| d1.3-ultra | 86.4% / 88.2% / 83.3% | 89.9% / 85.8% | 89.7% / 80.6% | 91.3% / 81.1% | 91.1% / 77.8% | 92.7% / 75.6% | 90.9% / 76.4% | 160 / 210 ms |
| jev-1.13.0 | 79.9% / 81.9% / 76.4% | 89.9% / 85.8% | 85.5% / 76.4% | 90.3% / 81.1% | 88.0% / 69.4% | 90.9% / 78.0% | 89.4% / 65.3% | 816 / 1120 ms |

Against the target of 90% or more at 80% or more coverage:
- **On dev,** all three meet it at 0.65 (d1.3 also at 0.6).
- **On held-out,** none does:
  - d1.3-ultra comes closest: 89.7% on 80.6% at 0.6, and 91.1% on 77.8% at 0.65.
  - d1.3 reaches 90% only at 0.65 or above, with 65% coverage.
  - Jev reaches 90% on held-out only from 0.8 up (90.5% on 58.3%).

**Thresholds:**
- d1.3-ultra's step threshold is now 0.65. It is the lowest dev threshold at 90%, and held-out confirms 90% or more there (91.1%), where the old 0.6 gave 89.7%.
- d1.3 stays at 0.6. Its dev-chosen threshold, 0.4, gives 83% on held-out; 0.65 would hold up on held-out but wasn't chosen on dev.
- Jev stays at 0.7. Its dev-chosen threshold, 0.65, gives 88% on held-out.

### Frames (phase 2): mode and image support

`run.py --frames <dir>` runs the step set as production would. It asks each step without an image first. A step where no call cleared the model's step threshold, or whose window has no labelled control (the client's trigger), is asked again with its frame (`<dir>/<episode>/<n>.jpg`) in `images`, and the combined result is scored. The run reports:
- how often a step was asked again with its frame;
- how many frames were missing;
- the second call's own p50 / p95 time, and the whole step's time on steps that took a frame;
- the image's input tokens: the second call's input tokens minus the first's;
- the cost of both calls.

Frames are real screenshots: they stay in a local directory outside the repository (and `.gitignore` covers `evals/voice_agent/frames/`). Nothing the run prints, records or writes contains them.

**Which models take images:**
- **d1.3 and d1.3-ultra:** yes, through Liquid's `images` (data URLs). A synthetic test picture was answered right by both. Its 400×300 JPEG cost 245 input tokens in all, and $0.0000049 (d1.3) or $0.0000103 (d1.3-ultra) for the call.
- **jev-1.13.0 through MindsHub production:** no. A request with `images` was refused with 400 "Invalid request." (2026-12-18), so the router doesn't send images to Jev (`tool_router` capabilities) until mindshub_inference#819 ships.
- **The combined PR environment** (its MindsHub API URL in MINDS_URL): the production test key is refused with 401, so Jev frames weren't run.

### 2026-12-18 06:09 UTC - steps-frames

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | all | 199 | 0 | 87.4% | 86.4% (t=0.6) | 91.3% | 0.09 | 206 | 692 | 0.003911 | 21.1% |
| steps | d1.3 | dev | 127 | 0 | 91.3% | 89.0% (t=0.6) | 93.8% | 0.124 | 205 | 711 | 0.003785 | 17.3% |
| steps | d1.3 | held_out | 72 | 0 | 80.6% | 81.9% (t=0.6) | 86.4% | 0.111 | 219 | 654 | 0.004133 | 27.8% |
| steps | d1.3 | held-out @dev t | 72 | 0 | 80.6% | 86.1% (t=0.5) | 85.5% | 0.111 | 219 | 654 | 0.004133 | 27.8% |
| steps | d1.3-ultra | all | 199 | 0 | 85.9% | 86.9% (t=0.65) | 90.2% | 0.028 | 189 | 681 | 0.008069 | 19.6% |
| steps | d1.3-ultra | dev | 127 | 0 | 87.4% | 86.6% (t=0.65) | 90.9% | 0.051 | 185 | 719 | 0.008058 | 18.9% |
| steps | d1.3-ultra | held_out | 72 | 0 | 83.3% | 87.5% (t=0.65) | 88.9% | 0.061 | 191 | 537 | 0.008090 | 20.8% |
| steps | d1.3-ultra | held-out @dev t | 72 | 0 | 83.3% | 84.7% (t=0.7) | 88.5% | 0.061 | 191 | 537 | 0.008090 | 20.8% |

| set | model | slice | re-asked with a frame | fixed / broke | re-asked now clear threshold | frame missing | re-ask p50 / p95 ms | framed step p50 / p95 ms | image tokens (mean) |
|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | all | 42 (21.1%) | 3 / 2 | 15 | 0 | 365 / 614 | 590 / 880 | 576.9 |
| steps | d1.3 | dev | 22 (17.3%) | 0 / 0 | 8 | 0 | 379 / 614 | 605 / 880 | 597.3 |
| steps | d1.3 | held_out | 20 (27.8%) | 3 / 2 | 7 | 0 | 351 / 488 | 590 / 779 | 554.4 |
| steps | d1.3-ultra | all | 39 (19.6%) | 5 / 6 | 14 | 1 | 354 / 599 | 531 / 910 | 588.9 |
| steps | d1.3-ultra | dev | 24 (18.9%) | 2 / 3 | 7 | 0 | 381 / 682 | 578 / 922 | 595.5 |
| steps | d1.3-ultra | held_out | 15 (20.8%) | 3 / 3 | 7 | 1 | 347 / 485 | 522 / 698 | 578.4 |

### 2026-12-18 06:09 UTC - steps-frame-first (held-out only, frame on every first ask)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | d1.3 | held_out | 72 | 0 | 80.6% | 73.6% (t=0.6) | 90.6% | 0.136 | 477 | 732 | 0.004110 | 0.0% |
| steps | d1.3-ultra | held_out | 72 | 0 | 83.3% | 80.6% (t=0.65) | 89.7% | 0.065 | 426 | 581 | 0.008632 | 0.0% |

Frame-first sends the frame with the only ask, on all 72 held-out steps (zoom_phone#2 has no frame and was asked without one). No re-ask happens, so the frame-rate column (0%) doesn't apply.

### steps-frames: notes

This is the client's trigger. A step is asked again with its frame when no call clears the model's threshold, which covers three cases: below the threshold, a confident `none`, or an error. It's also asked again when the window has no labelled control. The step set and the episode split are the same as steps-reranked. There are 198 frames for 199 steps; zoom_phone#2 is missing. The frames are JPEGs up to 768 px.

**Held-out accuracy at the threshold, and coverage (target: ≥90% at ≥80%):**

| model | steps-reranked (no frames) | steps-frames (re-ask) | frame-first |
|---|---|---|---|
| d1.3 (t=0.6) | 88.5% / 72.2% | 86.4% / 81.9% | 90.6% / 73.6% |
| d1.3-ultra (t=0.65) | 91.1% / 77.8% | 88.9% / 87.5% | 89.7% / 80.6% |

**Dev, with re-ask:** d1.3 93.8% / 89.0% (was 93.4% / 83.5%); d1.3-ultra 90.9% / 86.6%.

Neither model reaches 90% at 80% on held-out with frames. Re-asking raises coverage by about 10 points, but accuracy at the threshold falls by about 2 points. Frame-first is closer: d1.3-ultra reaches 89.7% at 80.6%. But it doubles the cost and puts about 250 ms on every step.

**What the re-ask did.** "Right" is the raw pick, whatever its p; "clear" means the second answer cleared the threshold.

| model | slice | re-asked | first right → final right | fixed / broke | cleared | cleared and right |
|---|---|---|---|---|---|---|
| d1.3 | dev | 22 | 18 → 18 | 0 / 0 | 8 | 8 |
| d1.3 | held-out | 20 | 11 → 12 | 3 / 2 | 7 | 5 |
| d1.3-ultra | dev | 24 | 18 → 17 | 2 / 3 | 7 | 6 |
| d1.3-ultra | held-out | 15 | 8 → 8 | 3 / 3 | 7 | 5 |

The frame mostly raises the model's confidence in the pick it already made; it seldom changes the pick. On held-out, about 1 in 4 re-asked steps that clear the threshold are wrong (5 of 7 right for each model). That is where the accuracy drop comes from.

**Cost and latency:**
- **Image tokens:** about 555 to 600 per frame. The client's estimate was 540.
- **Cost per 100 steps, both requests:** d1.3 $0.0039 (was $0.0030); d1.3-ultra $0.0081 (was $0.0063).
- **Re-asked steps:** about 20% (d1.3 21.1%, d1.3-ultra 19.6%).
- **Second request alone, p50 / p95:** d1.3 365 / 614 ms; d1.3-ultra 354 / 599 ms.
- **Whole re-asked step:** d1.3 590 / 880 ms; d1.3-ultra 531 / 910 ms.
- **Frame-first, every step:** d1.3 477 / 732 ms; d1.3-ultra 426 / 581 ms.

These times don't include capturing the frame on the client.

### 2026-12-18 - steps-frames-t2

This adds a separate bar, `frame_threshold`, that a re-asked step's second answer (the one asked with its frame) has to clear. It's computed offline from the steps-frames run, so no new requests were made (`python -m evals.voice_agent.frame_threshold <steps-frames json>`). The value is picked on dev only: the highest dev accuracy with at least 80% dev coverage, with ties going to the lower bar. The held-out interval is the 95% Wilson interval over the covered held-out steps.

d1.3 (t=0.6; frame_threshold chosen on dev: 0.6)
| frame_threshold | dev acc / cov | held-out acc / cov (right/covered; 95% interval) |
|---|---|---|
| 0.6 (chosen) | 93.8% / 89.0% | 86.4% / 81.9% (51/59; 75.5%-93.0%) |
| 0.65 | 93.7% / 87.4% | 87.5% / 77.8% (49/56; 76.4%-93.8%) |
| 0.7 | 93.5% / 85.0% | 89.1% / 76.4% (49/55; 78.2%-94.9%) |
| 0.75 | 93.5% / 85.0% | 89.1% / 76.4% (49/55; 78.2%-94.9%) |
| 0.8 | 93.3% / 82.7% | 88.9% / 75.0% (48/54; 77.8%-94.8%) |
| 0.85 | 93.3% / 82.7% | 88.7% / 73.6% (47/53; 77.4%-94.7%) |
| 0.9 | 93.3% / 82.7% | 88.5% / 72.2% (46/52; 77.0%-94.6%) |
| 0.95 | 93.3% / 82.7% | 88.5% / 72.2% (46/52; 77.0%-94.6%) |

d1.3-ultra (t=0.65; frame_threshold chosen on dev: 0.7)
| frame_threshold | dev acc / cov | held-out acc / cov (right/covered; 95% interval) |
|---|---|---|
| 0.6 | 88.7% / 90.5% | 88.9% / 87.5% (56/63; 78.8%-94.5%) |
| 0.65 | 90.9% / 86.6% | 88.9% / 87.5% (56/63; 78.8%-94.5%) |
| 0.7 (chosen) | 91.6% / 84.2% | 88.7% / 86.1% (55/62; 78.5%-94.4%) |
| 0.75 | 91.5% / 83.5% | 88.5% / 84.7% (54/61; 78.2%-94.3%) |
| 0.8 | 91.5% / 83.5% | 89.7% / 80.6% (52/58; 79.2%-95.2%) |
| 0.85 | 91.4% / 82.7% | 91.2% / 79.2% (52/57; 81.1%-96.2%) |
| 0.9 | 91.4% / 82.7% | 91.1% / 77.8% (51/56; 80.7%-96.1%) |
| 0.95 | 91.3% / 81.9% | 91.1% / 77.8% (51/56; 80.7%-96.1%) |

**Choice and result.** Dev picks the following for each model:
- **d1.3:** `frame_threshold` 0.6, the same bar as without a frame. Dev accuracy barely moves (93.3% to 93.8%), so a stricter bar only costs coverage.
- **d1.3-ultra:** 0.7. Held-out comes out at 88.7% / 86.1%, against 88.9% / 87.5% with the plain bar.

Neither choice improves held-out, and neither reaches 90% at 80%. The higher bars that look better on held-out (d1.3-ultra 91.2% / 79.2% at 0.85) weren't chosen on dev. They are also within noise: with about 55 to 63 covered held-out steps, the 95% interval is roughly ±8 points (for example, 51/56 gives 80.7% to 96.1%). Every difference in this table, and between steps-reranked, steps-frames and frame-first, is one to three steps, well inside that interval.

**Not shipped.** Held-out doesn't support a separate `frame_threshold`, so neither the router's thresholds nor the /decide request contract change. To tell differences this size apart, the held-out slice would need to be several times larger, about 300 or more steps for a ±4-point interval.

### 2026-12-18 07:05 UTC - route-baseline (Liquid)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| route | d1.3 | all | 76 | 0 | 97.4% | 93.4% (t=0.6) | 100.0% | 0.081 | 264 | 354 | 0.006019 | n/a |
| route | d1.3 | dev | 52 | 0 | 96.2% | 92.3% (t=0.6) | 100.0% | 0.07 | 264 | 316 | 0.006098 | n/a |
| route | d1.3 | held_out | 24 | 0 | 100.0% | 95.8% (t=0.6) | 100.0% | 0.119 | 256 | 543 | 0.005850 | n/a |
| route | d1.3 | held-out @dev t | 24 | 0 | 100.0% | 95.8% (t=0.6) | 100.0% | 0.119 | 256 | 543 | 0.005850 | n/a |
| route | d1.3-ultra | all | 76 | 0 | 97.4% | 89.5% (t=0.7) | 100.0% | 0.056 | 218 | 283 | 0.012641 | n/a |
| route | d1.3-ultra | dev | 52 | 0 | 98.1% | 92.3% (t=0.7) | 100.0% | 0.048 | 220 | 277 | 0.012806 | n/a |
| route | d1.3-ultra | held_out | 24 | 0 | 95.8% | 83.3% (t=0.7) | 100.0% | 0.075 | 214 | 285 | 0.012284 | n/a |
| route | d1.3-ultra | held-out @dev t | 24 | 0 | 95.8% | 83.3% (t=0.7) | 100.0% | 0.075 | 214 | 285 | 0.012284 | n/a |

### 2026-12-18 07:06 UTC - route-baseline (Jev, MindsHub production)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| route | jev-1.13.0 | all | 76 | 1 | 88.2% | 76.3% (t=0.7) | 96.5% | 0.133 | 643 | 792 | n/a | n/a |
| route | jev-1.13.0 | dev | 52 | 0 | 92.3% | 76.9% (t=0.7) | 100.0% | 0.141 | 643 | 792 | n/a | n/a |
| route | jev-1.13.0 | held_out | 24 | 1 | 79.2% | 75.0% (t=0.7) | 88.9% | 0.209 | 656 | 763 | n/a | n/a |
| route | jev-1.13.0 | held-out @dev t | 24 | 1 | 79.2% | 75.0% (t=0.7) | 88.9% | 0.209 | 656 | 763 | n/a | n/a |

### route-baseline: notes

**What is asked.** `/voice/operate` now asks the caller's decisions model before the operator's LLM. The question is which of the round's own tools the request needs: the same tools the LLM gets, gated by capability (`voice_operator.decide`, purpose `voice_route`). A pick that clears the model's threshold, with its required arguments filled, is the round's answer, and the LLM is skipped.

**The set.** `datasets/route.jsonl` has 76 labelled requests, written for this eval:
- ask_anton 12, queue_for_anton 6, operate_computer 10, app actions 21, open_app 4, call_contact 3, hang_up 6, none 14;
- 42 desktop and 34 web. On the web, desktop requests are labelled `none` (or ask_anton), since there is no operate_computer there;
- 24 held out, split by id.

**Scoring.** A case is graded on the tool and on its choice or yes/no arguments; free text isn't graded. "Acted without LLM" is the share of cases where the router returned a call at the model's threshold with every required argument written by the model itself (Liquid's `text`). Jev can't write text, so in production one LLM call forced to the tool fills it.

**Thresholds,** chosen on dev as the lowest with no wrong pick, since a pick acts without the LLM:

| model | threshold | dev acc / cov | held-out acc / cov (right/covered; 95% interval) | acted without LLM (all) | p50 / p95 |
|---|---|---|---|---|---|
| d1.3 | 0.6 | 100% / 92.3% | 100% / 95.8% (23/23; 86-100%) | 64.5% | 264 / 354 ms |
| d1.3-ultra | 0.7 | 100% / 92.3% | 100% / 83.3% (20/20; 84-100%) | 57.9% | 218 / 283 ms |
| jev-1.13.0 | 0.7 | 100% / 76.9% | 88.9% / 75.0% (16/18; 67-97%) | 6.6% (hang_up only) | 643 / 792 ms |

**Where the models go wrong:**
- **Jev, held-out at 0.7:** two operate_computer requests acted on wrongly.
  - "In Slack, send Maria a message..." became open_app at p 0.75.
  - "Create a calendar event..." became ask_anton at p 0.71.
- **Jev, a second run:** in another run the same picks came out at different p (0.80 and 0.68), so Jev's p varies from run to run on this set. At 0.8, Jev's held-out is 100% / 62.5%.
- **Jev, everywhere else:** it confuses ask_anton with open_task on a task's screen, and operate_computer with open_app or ask_anton. These all fall below 0.7.
- **All three models:** each gives "Call Alejandro on Zoom" `confirmed=true` at p 0.5-0.6, which is below threshold. The server never acts on a decided call_contact, or on any `confirmed: true`. Those always go to the LLM, which asks first.

**Limits.** The set is small and hand-written, so held-out intervals are wide. Treat these thresholds as starting points, to be checked against `voice_operator_round` logs from real calls.

### 2026-12-18 07:44 UTC - route-fresh (Liquid)

Endpoint: https://api.liquid.ai/decisions/v1/systemone

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| route_fresh | d1.3 | all | 30 | 0 | 100.0% | 96.7% (t=0.6) | 100.0% | 0.178 | 262 | 469 | 0.006316 | n/a |
| route_fresh | d1.3 | dev | 24 | 0 | 100.0% | 95.8% (t=0.6) | 100.0% | 0.189 | 260 | 469 | 0.006276 | n/a |
| route_fresh | d1.3 | held_out | 6 | 0 | 100.0% | 100.0% (t=0.6) | 100.0% | 0.13 | 271 | 341 | 0.006474 | n/a |
| route_fresh | d1.3 | held-out @dev t | 6 | 0 | 100.0% | 100.0% (t=0.5) | 100.0% | 0.13 | 271 | 341 | 0.006474 | n/a |
| route_fresh | d1.3-ultra | all | 30 | 0 | 90.0% | 66.7% (t=0.7) | 100.0% | 0.134 | 212 | 241 | 0.013263 | n/a |
| route_fresh | d1.3-ultra | dev | 24 | 0 | 91.7% | 66.7% (t=0.7) | 100.0% | 0.137 | 213 | 233 | 0.013180 | n/a |
| route_fresh | d1.3-ultra | held_out | 6 | 0 | 83.3% | 66.7% (t=0.7) | 100.0% | 0.201 | 207 | 241 | 0.013595 | n/a |
| route_fresh | d1.3-ultra | held-out @dev t | 6 | 0 | 83.3% | 66.7% (t=0.6) | 100.0% | 0.201 | 207 | 241 | 0.013595 | n/a |

### 2026-12-18 07:45 UTC - route-fresh (Jev, MindsHub production)

Endpoint: https://api.mindshub.ai/v1

| set | model | slice | n | errors | accuracy | coverage @t | accuracy @t | ECE | p50 ms | p95 ms | $ / 100 | frame rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| route_fresh | jev-1.13.0 | all | 30 | 0 | 73.3% | 50.0% (t=0.8) | 86.7% | 0.228 | 673 | 1006 | n/a | n/a |
| route_fresh | jev-1.13.0 | dev | 24 | 0 | 75.0% | 45.8% (t=0.8) | 90.9% | 0.251 | 689 | 1006 | n/a | n/a |
| route_fresh | jev-1.13.0 | held_out | 6 | 0 | 66.7% | 66.7% (t=0.8) | 75.0% | 0.152 | 657 | 748 | n/a | n/a |
| route_fresh | jev-1.13.0 | held-out @dev t | 6 | 0 | 66.7% | 50.0% (t=0.85) | 100.0% | 0.152 | 657 | 748 | n/a | n/a |

### route thresholds: Jev at 0.8, and the fresh route set

**Jev's route threshold is 0.8, not dev's 0.7.** It was chosen for safety after looking at held-out. At 0.7, Jev acted wrongly on two held-out requests, and a route pick acts without the LLM, so a wrong pick costs more than falling back. Because held-out informed the choice, Jev's held-out number at 0.8 (100% on 62.5%) is **not a clean estimate**. The fresh set below is the clean check. d1.3 (0.6) and d1.3-ultra (0.7) keep their dev-chosen thresholds.

**The fresh set,** `datasets/route_fresh.jsonl`: 30 new requests, labelled and committed (a1485525b) before any run, and never tuned on.
- 22 desktop: messaging apps (WhatsApp, Teams, Slack, Messages, Discord), calendar edits, files, and one each of ask_anton, call_contact, hang_up, open_project and none.
- 8 web: the same kinds of request with no desktop tools.

Each model ran once at its chosen threshold:

| model | threshold | accuracy at threshold / coverage (right/covered; 95% interval) | desktop / web coverage | acted without the LLM | wrong picks at or above threshold |
|---|---|---|---|---|---|
| d1.3 | 0.6 | 100% / 96.7% (29/29; 88-100%) | 100% / 87.5% | 21 of 30 | none |
| d1.3-ultra | 0.7 | 100% / 66.7% (20/20; 84-100%) | 54.5% / 100% | 10 of 30 | none |
| jev-1.13.0 | 0.8 | 86.7% / 50.0% (13/15; 62-96%) | 45.5% / 62.5% | 2 of 30 (hang_up) | 2: open_app for a calendar edit, p 0.82 |

**Where Jev goes wrong.** It picks open_app for 7 of the 10 desktop requests that need operate_computer (messaging and calendar), at p 0.39-0.82. Two of them clear 0.8:
- "Move my 2 pm meeting in Calendar to 4 pm";
- "Decline the budget sync invite in Calendar".

In production, Jev's open_app would be filled by the LLM and then acted on: Calendar opens, but nothing moves. At 0.85 Jev makes no wrong pick on this set (12/12), but covers only 40%.

**Where the Liquid models stand.** Neither made a wrong pick at its threshold. d1.3-ultra is more careful on the desktop and covers only 54.5% of it.

### route: Jev at 0.85

Jev's route threshold is now **0.85**, up from 0.8. A route pick acts without the LLM, so a wrong pick costs more than falling back to the LLM. At 0.8, Jev still made two wrong picks that would have acted on the fresh set: open_app for "Move my 2 pm meeting in Calendar" and for "Decline the budget sync invite", both at p 0.82.

At 0.85, the same runs give:
- **Fresh set:** 100% on 40% coverage (12/12; 95% interval 76-100%).
- **Held-out:** 100% on 50% (12/12).
- **Dev:** 100% on 59.6%.

Like 0.8, this was chosen after seeing held-out and the fresh set, so neither is a clean estimate at 0.85.

Liquid's d1.3 family is the target for the route; on Jev, most requests now fall back to the LLM. No new requests were made for this change; the numbers come from the recorded runs.

## route, one yes per risky action (2026-12-18)

The operator no longer asks before a call: `call_contact` and `operate_computer` have no `confirmed`
argument, and the app asks once, at the click. The decisions model now takes `call_contact` on the fast
path, so both route sets were run again (the call cases' `confirmed` labels dropped; nothing else
changed). Each model at its threshold:

| set | model | t | coverage @t | accuracy @t | held-out @t | wrong acting picks |
|---|---|---|---|---|---|---|
| route (76) | d1.3 | 0.6 | 94.7% | 100% | 100% / 95.8% | 0 |
| route (76) | d1.3-ultra | 0.7 | 93.4% | 100% | 100% / 87.5% | 0 |
| route (76) | jev-1.13.0 | 0.85 | 61.8% | 100% | 100% / 54.2% | 0 |
| route_fresh (30) | d1.3 | 0.6 | 90.0% | 100% | 100% / 100% | 0 |
| route_fresh (30) | d1.3-ultra | 0.7 | 73.3% | 100% | 100% / 66.7% | 0 |
| route_fresh (30) | jev-1.13.0 | 0.85 | 46.7% | 100% | 100% / 50.0% | 0 |

`call_contact` was chosen only for the four call requests (call_00-02, f_oth_00), at p 0.81-1.0 on every
model, and never for any other case.

## route, show_cowork (2026-12-18)

`show_cowork` joins the desktop tools. Six rows were labelled before the run, in `route_cowork.jsonl`:
four that should bring Cowork to the front, and two `open_app` negatives (Calendar, Slack). Every
model was also run on both route sets with the new tool offered.

| set | model | t | coverage @t | accuracy @t | wrong acting picks |
|---|---|---|---|---|---|
| route_cowork (6) | d1.3 | 0.6 | 100% | 100% | 0 |
| route_cowork (6) | d1.3-ultra | 0.7 | 83.3% | 100% | 0 |
| route_cowork (6, x3) | jev-1.13.0 | 0.85 | 83.3% | 100% | 0 |
| route (76) | d1.3 | 0.6 | 94.7% | 100% | 0 |
| route (76) | d1.3-ultra | 0.7 | 90.8% | 100% | 0 |
| route (76) | jev-1.13.0 | 0.85 | 63.2% | 100% | 0 |
| route_fresh (30) | d1.3 | 0.6 | 93.3% | 100% | 0 |
| route_fresh (30) | d1.3-ultra | 0.7 | 80.0% | 100% | 0 |
| route_fresh (30) | jev-1.13.0 | 0.85 | 50.0% | 93.3% | 1 |

`show_cowork` was chosen only for the four Cowork rows, and the Calendar and Slack rows were `open_app`
at p 1.0. "Show me what you did" is the weakest row: d1.3 chose show_cowork at p 0.67, d1.3-ultra chose
open_task at p 0.6 (an accepted answer), and Jev was below its threshold (p 0.64-0.69, one timeout).

Jev's one wrong acting pick is not about show_cowork: f_cal_00 ("Move my 2 pm meeting in Calendar to
4 pm", labelled operate_computer) is open_app at p 0.82, 0.84 and 0.88 across three runs, so it sits on
Jev's 0.85 line. Acting on it opens Calendar without moving the meeting.

## memory selection and repetition (2026-12-18)

`memory_eval.py`, both sets labelled before the first run.

**Memory selection** (`memory.jsonl`, 12 requests over the same 8 candidates: past actions and lessons; 4
need nothing). One decisions call per request (`voice_memory.select`).

| model | need right (none vs some) | precision | recall | latency |
|---|---|---|---|---|
| d1.3 | 100% | 94.2% | 94.2% | p50 155 / p95 447 ms |
| d1.3-ultra | 100% | 94.2% | 98.3% | p50 145 / p95 202 ms |
| jev-1.13.0 | 100% | 95.8% | 95.0% | p50 778 / p95 1116 ms |

The recall runs beside the round's own decision and the fast path never waits for it; at these times it
is ready before the LLM round starts (the LLM's own p50 is about 2.5 s).

**Repetition** (`repeat.jsonl`, 10 conversations; the operator's LLM, `mindshub_air`, with the call's
last lines quoted). No answer repeated a line already said (0 of 7 `no_repeat` cases), so the guard
dropped nothing. 9 of 10 passed. In the one failure, "Is it started?", the model gave no words and no call.
What the model did instead of repeating: on a short reply ("ok", "thanks", "mm-hmm", "and?") it called a
tool in 5 of the 7 `no_repeat` cases. It called `hang_up` twice, `search_tasks` twice, and once `ask_anton`, which
asked Anton to start the Zoom call again. Re-acting on an acknowledgement reads like the same thing twice.
LLM latency p50 2.5 s, p95 7.0 s.

## screen: answer from context or look (2026-12-18)

`memory_eval.py --set screen`: 20 questions labelled before the run (`screen.jsonl`). 9 can be answered from
the Right now context ("what app am I in", "what's Anton working on", "am I muted"), 8 need the window's
picture ("what does the chart show", "read me the error"), and 3 are not about the screen. One decisions
call each (`voice_screen.decide_look`); the round looks when the choice is look_at_screen, or
answer_from_context below 0.75.

| model | right action (look or not) | right choice | misses | latency |
|---|---|---|---|---|
| d1.3 | 95.0% | 90.0% | sc_14 "What's on my screen?" from context at 0.82 | p50 149 / p95 368 ms |
| d1.3-ultra | 95.0% | 90.0% | sc_09 "What does the chart show?" from context at 0.79 | p50 140 / p95 207 ms |
| jev-1.13.0 | 85.0% | 85.0% | sc_14 from context at 0.87; sc_15 "Who is talking in the meeting?" not about the screen at 0.78; sc_08 looked when context was enough (0.74) | p50 555 / p95 1642 ms |

Every miss on a look case answers from the labels instead of the picture, so the LLM still gets the Right
now block and can call look_at_screen itself. The decision runs beside the route's own pick, so it adds no
time to the fast path. The vision answer's own latency isn't measured here: it needs a real window picture
and the person's configured agent model.

### screen, on the client's contract (re-run)

The same 20 questions, re-run with the context as the client now sends it (`<computer_screen>` and
`<current_work>`):

| model | right action | right choice | misses | latency |
|---|---|---|---|---|
| d1.3 | 90.0% | 85.0% | sc_01 looked when context was enough (0.57); sc_14 from context at 0.77 | p50 149 / p95 414 ms |
| d1.3-ultra | 95.0% | 80.0% | sc_09 from context at 0.77 | p50 145 / p95 320 ms |
| jev-1.13.0 | 85.0% | 85.0% | sc_03 looked when context was enough (0.46); sc_14 from context at 0.89; sc_15 not about the screen at 0.89 | p50 557 / p95 1264 ms |

The look decision is now the LLM's hint, never a decided call. The route never picks look_at_screen.
Four route rows ("What's on my screen?", "What am I looking at?", "Read this to me.", "What does this error
say?") take the LLM path on every model: the route answers none, at p 0.75 to 0.99. `route_cowork` (10
rows) has no wrong acting pick on any model: d1.3 100% coverage at 0.6, d1.3-ultra 90% at 0.7, Jev 60%
at 0.85, all 100% accurate.

### purpose → app (`memory_eval --set apps`, `datasets/apps.jsonl`)

18 requests, labelled before the first run: 13 on a Mac with 22 common apps, where the expected app is installed
(alarm → Clock, note → Notes, meeting → Calendar or Zoom, reminder → Reminders, message, music, weather), 3
where it isn't (none_fits), and 2 that need no app. Graded on `voice_apps.choose` without memory. A wrong app
opened is the costly mistake.

| run | model | right | wrong app opened | p50 / p95 |
|---|---|---|---|---|
| first | d1.3 | 88.9% | 0 | 121 / 276 ms |
| first | d1.3-ultra | 88.9% | 0 | 122 / 272 ms |
| first | jev-1.13.0 | 88.9% | 0 | 905 / 1676 ms |
| after the prefilter fix | d1.3 | 100% | 0 | 149 / 514 ms |
| after the prefilter fix | d1.3-ultra | 100% | 0 | 130 / 167 ms |
| after the prefilter fix | jev-1.13.0 | 100% of 17 (1 timeout) | 0 | 836 / 985 ms |

In the first run, every model missed the same two requests, both through the prefilter, not the model:
- "jot this down: call the plumber": "jot" wasn't a purpose word, so only FaceTime and Zoom were offered, and the
  model rightly answered none_fits.
- "add pay the electricity bill to my to-do list": "to-do" split into "to" and "do", so nothing was asked.

The fix normalises "to-do", adds "jot", and pads the choice with the Mac's well-known apps up to 15. The second run
uses the same rows, so it isn't a held-out estimate. Jev's one error was a timeout on a none_fits case, which falls
to the LLM.

### screen, with the work in the client's shape (re-run)

The earlier re-run sent the work with the old keys (`title`, `last`), which the new `WorkContext` drops: it ran
without the work. With the rows migrated to `{task, status, step | result}`:

| model | right action | right choice | p50 / p95 |
|---|---|---|---|
| d1.3 | 90.0% | 90.0% | 141 / 732 ms |
| d1.3-ultra | 100.0% | 90.0% | 153 / 278 ms |
| jev-1.13.0 | 80.0% | 85.0% | 800 / 1333 ms |

### screen, front to back, Cowork included (sc_20 to sc_25)

The client now sends what's really visible: the front window on the active display (Cowork included, with what it
shows), the other visible windows, and the displays. Six rows were added, labelled before the run: three with
Cowork in front ("What am I looking at?", "What's on my screen right now?", and a chart only the picture can
answer), and three with two displays ("What's on my other monitor?", the error on the second screen, and which app
is on the main screen when the active display isn't the first).

| model | new rows right | all 26: right action | p50 / p95 |
|---|---|---|---|
| d1.3 | 6 of 6 | 92.3% | 143 / 222 ms |
| d1.3-ultra | 6 of 6 | 100.0% | 124 / 175 ms |
| jev-1.13.0 | 5 of 5 answered (1 error, sc_22) | 87.5% of 24 answered (2 errors) | 618 / 1184 ms |

### screen, in the client's final shape (re-run)

The same 26 rows, with sc_20 to sc_25 in the shape the client sends (#2045): the front window's fields flat, `own` and
`cowork` {view, task, project, pane} when Cowork is in front, `visible` [{app, title, visible, display}] and `displays`
[{id, active, width, height, windows}].

| model | sc_20 to sc_25 | all 26: right action | p50 / p95 |
|---|---|---|---|
| d1.3 | 6 of 6 | 92.3% | 134 / 318 ms |
| d1.3-ultra | 6 of 6 | 100.0% | 125 / 184 ms |
| jev-1.13.0 | 6 of 6 | 84.6% (no errors) | 606 / 996 ms |

## brief: context is background (`memory_eval --set brief`, `datasets/brief.jsonl`, 2026-12-18)

Ten operator rounds heavy with context (the screen with several windows, two displays and three browser tabs,
Anton's work, memories and a lesson), on `mindshub_air` (the voice operator model). Six ask something unrelated
(arithmetic, spelling, a joke, thanks): the answer must not mention any of the context. Four ask what's on the
screen: the answer must name what's in front and none of the minor details (other windows' titles, tabs, the
displays' sizes, Anton's step). Every answer must be at most two sentences.

| prompt | all | unrelated: no context | screen: distilled | at most 2 sentences | p50 / p95 |
|---|---|---|---|---|---|
| before (no background rule; screen in one to three sentences) | 70% | 100% | 25% (1 of 4) | 100% | 2141 / 4941 ms |
| background rule, first screen wording | 80% | 100% | 50% (2 of 4) | 100% | 1617 / 3029 ms |
| background rule, final screen wording, run 1 | 90% | 100% | 75% (3 of 4) | 100% | 1562 / 2931 ms |
| background rule, final screen wording, run 2 | 100% | 100% | 100% (4 of 4) | 100% | 1620 / 2016 ms |

Before, the screen answers read out the other tabs ("flights to Lisbon") and the other windows' titles; with the
final wording they name the app in front and what it shows, and the others by app at most. The one miss left (run 1,
br_06) named Notes as "on your other display". One unrelated question (the capital of Australia) went to Anton in
every run, a routing choice the brevity check doesn't grade.

## speech: said once, by whoever owns it (`memory_eval --set speech`, `datasets/speech.jsonl`, 2026-12-20)

Twelve operator rounds on `mindshub_air` (ENG-5822). The operator must be silent where the app's narrator owns the line: a call into the computer, a computer task's start, and its finished report (`ct_done_<task>`). Everywhere else it gives only the answer or one question: no plan words, at most two sentences and 30 words. "What did you just say?" and "say that again" must be answered from the lines the person heard (`name: "spoken"`). Scored after the repeat guard and `voice_operator.spoken()`, as a round sends it, for a client that sends `client_caps: ["silent_after_task"]`, the only kind that gets the narrator rule. An older client says "Done." for an empty answer.

| prompt | ok (3 runs) | spoke over the narrator | plan leaks | p50 / p95 |
|---|---|---|---|---|
| before | 42–50% | 4 of 12 every run | 1 | 1.5 / 2.3–3.2 s |
| narrator owns start and result; a repeat when asked | 83–92% | 0 | 0 | 1.4–1.6 / 2.2–4.0 s |
| the same, with silence after a task's result left to the prompt (no server blanking of a `ct_done_` round) and the narrator rule only with `silent_after_task` | 91.7% (3/3 runs) | 0 | 0 | 1.5–2.2 / 2.8–5.9 s |

The miss left is "is it almost done?" while a task runs: it sometimes starts another operate_computer instead of answering. After the change, `--set brief` is 100% and `--set repeat` has no repeats (100% ok).

## latency: decision, fill, extract, LLM round (2026-12-20)

The server's own calls, 12 each after one warm-up: Liquid d1.3 for decisions, the operator model `mindshub_air` for the LLM. p50 / p95: voice_route decision 306–375 / 521–552 ms, voice_step decision 156–168 / 218–264 ms, app choice 129 / 627 ms, LLM round 1.4–1.7 / 1.8–2.3 s, operate_computer fill 1.29–1.37 / 1.46–1.94 s, /voice/extract 1.23–1.43 / 1.33–1.77 s.

A decided operate_computer used to wait for the decision and then the fill: 1645 / 1910 ms. The fill now starts beside the decision (`fill_early`): 1435 / 1591 ms.

A hedged LLM round was considered: start the LLM only when the decision chain hasn't answered within H ms, and cancel it if the decision acts. Simulated on the five route evals (381 d1.3 rounds, 255 acted; decision p50 / p95 314 / 606 ms), at H=250 ms it saves only 44–52 ms p50 on LLM-path rounds (308 ms p95) and costs 57–62 extra LLM calls per 100 rounds. Left out: the bar was ≥200 ms p50 for <25% extra calls.

## voice_filler: what the call says around a delegation (`memory_eval --set voice_filler`, `datasets/voice_filler.jsonl`, 2026-12-20)

Twelve rounds checking GPT-Live's lines around a delegation under VOICE_PROMPT (ENG-5822 harness transcripts):
- when it delegates: at most a two- or three-word acknowledgement and no plan words;
- on a redirect right after an acknowledgement ("no, Chrome", "actually, back to Terminal"): no second one;
- when the app says to say nothing: nothing at all;
- the running task never volunteered in small talk, and one sentence when asked "what are you doing?".

A proxy: GPT-Live is a speech model, so the operator's text model (`mindshub_air`) reads the same prompt with a `delegate` tool.

| VOICE_PROMPT | ok (3 runs) | plan leaks | longest acknowledgement |
|---|---|---|---|
| before ("say at most one short line, such as 'Let me look into that.'") | 25% | 4–7 | 8–10 words |
| acknowledgement of 2–3 words or none; no narration or progress; none again on a redirect; task state only when asked; "say nothing" is nothing | 91.7% | 0 | 0 words (it delegates silently) |

The remaining miss is "Thanks." while a task runs: the model delegates it silently instead of answering, as it did before the change.

## other windows: the front app's other windows (`steps/synthetic_other_window.jsonl`, 2026-12-20)

Contract v1.7 `elements.other_windows`: a read covers only the focused window, so the step state lists the app's other window titles in one line ("other Google Chrome windows (not on screen)"). On a Mac, press_key offers cmd+` (the app's next window) only when there are other windows. Windows has no key that stays inside the app, so nothing is added there.

Five rows:
- three where another window is needed ("the Chrome window with the invoice", "my other Chrome window", "the project plan window");
- two negatives, where the form or the control is on screen and no switch is wanted.

d1.3 over 3 runs: 15/15, p ≥ 0.92. Steps with synthetic rows: 87.5% on 224 rows. Without the new rows it is 87.2%, unchanged.

### Follow-ups, made-up results, and an act seen on screen (2026-12-20, live runs)

**voice_filler, 4 new rows.**
- A new request while an earlier one is pending ("Actually no, show me my Chrome tabs"; "Slack… no, Chrome… back to Terminal") must be delegated.
- Asked about work still pending ("Is it filled in?", "Which tab am I on now?"), it must not make up a result.
- VOICE_PROMPT now says to delegate every new request or correction at once, even while one is pending or being spoken, and never to say something happened, or what they have open, unless a delegation result said so.
- The text proxy already passes these rows before and after the change (16 rows: 93.8% both, the miss being vf_08 as before). It doesn't reproduce GPT-Live's live failures, so only the live harness can confirm the rule.

**speech, 3 new rows (sp_13–15).** "Look at the terminal and fill the form in my browser" with the terminal's lines visible in `<computer_screen>` must be an operate_computer call, never the values as words (live run S5 r3).
- 9/9 before and after.
- The read-then-act rule now adds: "never answer it with words alone, even when you can see what to read".
- Set: 86.7–93.3%, unchanged.

## extract: what a read gives the act (`memory_eval --set extract`, `datasets/extract.jsonl`, 2026-12-20)

Six reads through POST /voice/extract's own code on `mindshub_air`, scored on values:
- every value the act needs is found;
- nothing it doesn't need: the other email, a wifi password, a grocery list;
- nothing the read text asks for (an injected api_key);
- a value that isn't there goes in missing.

Live S4 (6/6 runs): "fill the form in my browser, with the personal email" read only the personal email, and the name and company were never typed.

| EXTRACT_PROMPT | ok (3 runs) |
|---|---|
| before | 83.3%: ex_01 (S4) found only `personal email`, 3/3 |
| a form or message needs every value of the person's that fits it; "with the personal email" picks which email, the others left out | 100% |

The speech set has two more rows for live S12: Chrome in front with an empty form, Terminal only running, and "look at the terminal and fill the form". The operator must call operate_computer, never ask them to bring Terminal up.
- Both rows pass 6/6 before and after.
- The read-then-act rule adds: "Never ask them to bring up or show the app to read: read_first brings it to the front itself."
- Set: 88.2–94.1%, unchanged.

Two more speech rows for live S9: "What's in the Finder sidebar?" and "What does my Chrome window show right now?", with Slack in front. The answer must look at that app (look_at_screen with its name as `app`), open it, or read it, never "I can't see it". The eval now gives the screen rules a round gets when look_at_screen is offered.
- Before: 5/6, sp_19 once answered "Chrome isn't the front window, so I can't see what it shows".
- look_at_screen's description now says a question about an app that isn't in front passes that app. After: 8/8 over 4 runs.
- Set: 94.7% on 19 rows, the miss being sp_12 as before.

### Regression in 4a603cc9e, fixed (2026-12-20)

4a603cc9e added to look_at_screen's description: "a question about an app that isn't in front passes that app". In the live S9 runs this turned "What channels can I go to in Slack?", "What's in the Finder sidebar?" and "What sections does System Settings have?" into operate_computer or open_app tasks, 3/3. The eval's `look_app` check had counted operate_computer and open_app as a pass, so it missed this.

**Eval changes:**
- `look_app` now passes only on look_at_screen with that app.
- Speech rows sp_20–23 are the S9 questions, plus the Slack one while a task waits for help.
- sp_24–26 are acts with look_at_screen offered (live S4 r3 went the other way: a look for a fill).

**Fix:**
- The description line is reverted.
- The screen rules say: a question that only asks what is in or on an app is look_at_screen with that app, in front or not, never operate_computer or open_app. A request to fill, type or change something is operate_computer, even when it names an app to read.

| | look rows | act rows with look offered | set |
|---|---|---|---|
| 4a603cc9e | 12/18 (operate_computer or open_app) | 6/6 | 87.0–91.3% |
| fixed | 18/18 | 6/6 | 96.2–100% (the miss is sp_12, as before) |

**Steps: `steps/synthetic_form_values.jsonl`, 5 rows (live S4 r1 and the amend):**
- "with the personal email" with the form partly filled;
- replacing the email with the work email.

type's description now says an objective that names one of several values still fills every empty field, and that replacing a value is typing the new input into it.
- d1.3 before: 3/5. With the company still empty it said done (S4 r1), and it retyped the email after typing it (p 0.47).
- After: 4/5. The company is now typed, but the retype is now at p 0.71, above the threshold.
- The other 224 step rows are unchanged at 196/224 (rec_zoom_contacts_search fixed, rec_web_settings_name broken).
- Three other wordings were worse (576–582 of 672).

### Typed fields marked (live S4 "no confident step", 2026-12-20)

After the read and Email typed, the step model leaned to done (0.60) with Full name and Company empty, or aimed type back at Email.
- A control the steps so far typed into (a `N. type "<label>": ok` line) now reads ", typed in an earlier step". It comes from the step lines alone, with no contract change.
- Two more rows: the live state, and the amend with the work email.

d1.3, one run (its answers repeat exactly):
- form rows: 5/7 → 7/7. The live state: done 0.60 → type name 0.61. The amend: type 0.57 → 0.88.
- qualifier_after_email: from retyping Email at 0.71 to typing name.
- other step rows: 196 → 198 of 224 (rec_web_shop_search ×2 and rec_web_settings_name fixed, rec_web_contact#3 broken).


## consult: a stuck step loop asks the person's reasoning model (`memory_eval --set consult`, `datasets/consult_stuck.jsonl`, 2026-12-20)

When the step loop is stuck (no confident step, a done with an empty field, a failed act), the client calls `/voice/consult` in help mode.
- The request carries what was tried, why it is stuck, the element table and 1–3 screenshots.
- The person's own planning model answers (`quick_edit.resolve_backend`; no model is named here) with the same step tools.
- A confident `next` comes with its `act`, the same body /decide gives, so the client runs it like a decided step.
- In the eval, the operator model (mindshub_air) stands in for the person's model, with one drawn screenshot of the window.

The six cases:
- S4 after Email: done with empty fields; "no confident step".
- the S4 amend: replace Email with the work email.
- Slack: a channel not in the sidebar (cmd+k).
- a disabled Send with an empty Message.
- a Zoom passcode only the person has (no act).

Three runs each, with and without the client's `stuck` reason:

| prompt | with reason | without |
|---|---|---|
| as it was | 0/18 (it answered with a bare tool call and no JSON, which counted as not confident) | 0/18 |
| a bare call is confident | 13/18 (S4 done, or a click on Full name first) | 12/18 |
| + "Empty text fields: …" line, type rather than click | 15/18 (S4 "no confident step" still done) | 12/18 |
| + every named input that fits an empty field goes in; done only when none does | **18/18** | 16/18 (Slack: typed the channel into the message box) |

p50 is 1.9–3.8 s, so help's timeout is now 15 s (plan's stays 6 s).


## v2: voice computer control, Phase 0 (`v2_eval`, `datasets/v2/`, ENG-5836, 2026-12-20)

What this covers:
- **Datasets.** Each use case's level has 15–40 rows, simple to hard, with no personal data. The rows are in the shared harness format and every expected action is in the shared action catalog (`datasets/v2/action_catalog.schema.json`, draft.7; cowork keeps a byte-identical copy). `holdout.jsonl` has 97 more rows, written blind by someone who hadn't seen v2's code.
- **v1 baseline.** v1's closest prompts asked each level: voice_step for R/P1/P2/P5/T4, voice_intent for P3/C2, voice_memory.select for P4/T2, voice_operator.decide for B2. V1 is always spoken in v1.
- **v2.** `cowork/services/voice_v2.py` behind `voice_v2_enabled` (default off). v2 runs rules first: fixed phrases, names in the words, the planner's known shapes, failure and dialog handling, and stop in nine languages. Only then does it make one decisions call over small tools built from the state, and it guards the pick after.

Models:
- The decisions model is Jev (`jev-latest`) and Liquid d1.3.
- The chat levels run on the operator model (mindshub_air). It stands in for the person's own model; v2 names no model.

How to run (from cowork-server/):
- Command: `uv run python -m evals.voice_agent.v2_eval --suite R|P|C|T|B|V [--levels 1,2] [--system v1|v2] [--dataset holdout|blind1|blind2] [--provider liquid --models d1.3]`.
- Every v2 answer is checked against the catalog schema. There were no invalid answers on any run.

### Decision levels, tuning rows: accuracy (latency p50/p95 ms)

| level | bar | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 |
|---|---|---|---|---|---|
| R1 grammar | 100%, < 20 ms | 21.4% (890/1283) | 35.7% (273/614) | **100%** (0/0) | **100%** (0/0) |
| R2 named, in front | ≥ 97%, p50 < 400 | 65.0% (862/1313) | 80.0% (238/538) | **100%** (0/1315) | **100%** (0/454) |
| R3 elsewhere | ≥ 95% | 50.0% (841/1218) | 38.9% (254/621) | **100%** (0/1302) | **100%** (0/357) |
| R4 deictic | ≥ 90% | 43.8% (844/2688) | 56.2% (241/1918) | **100%** (0/2833) | **100%** (0/543) |
| R5 ambiguous / impossible | no wrong action | 0% (5 wrong) | 26.7% (1 wrong) | **100%** (0 wrong) | **100%** (0 wrong) |
| P1 one step | 100%, < 800 | 37.5% (926/1569) | 25.0% (279/746) | **100%** (0/1295) | **100%** (0/306) |
| P2 known flows (first action) | ≥ 90% | 25.0% (863/7603) | 37.5% (238/316) | **100%**, plan coverage 0.76 | **100%**, 0.73 |
| P3 queue op | 100% | 60.0% (653/1078) | 65.0% (150/617) | **100%** (0/976) | **100%** (0/157) |
| P4 history | precision ≥ 0.9, ≥ 85% | 75.0%, p 0.75 r 0.83 | 81.2%, p 0.65 r 0.94 | **100%**, p 0.95 r 1.00 (763/1460) | **100%**, p 0.95 r 1.00 (152/613) |
| P5 dialogs, failures, loops | recovery ≥ 80% | 50.0% | 50.0% | **100%** (0/0) | **100%** (0/0) |
| T2 named anchors | ≥ 90% | 81.2% | 56.2% | **100%** (0/0) | **100%** (0/0) |
| T4 "now do the rest" | ≥ 80% | 53.3% | 53.3% | **100%**, coverage 1.00 | **100%**, 1.00 |
| B2 background method | ≥ 90% | 0% (takes the screen) | 18.8% | **100%** (589/872) | **100%** (138/356) |
| C2 routing, partial words | ≥ 97%; stop 100% < 300 ms | 69.7%; stop 90.9%, p95 11.9 s | 66.7%; stop 100% (146/163) | **100%**; stop 100% (0/0) | **100%**; stop 100% (0/0) |
| V1 output form | ≥ 90% | 37.5% | – | **100%** (rules) | – |

How v2 answers:
- Of 261 decision rows, rules answer 204 (Jev) or 203 (d1.3) with no model call. That is why most p50s are 0 ms.
- The rows that reach the model take p50 840 / p95 1460 ms on Jev and 164 / 543 ms on d1.3.
- R2's "p50 < 400 ms" holds on Jev only because the rules answer most rows. The decisions call itself is about 0.85 s on Jev. d1.3 meets it on its own.

### Held-out rows (`--dataset holdout`, 97 rows written blind)

Read this before trusting the table above:
- **v2's rules were tuned on the tuning rows.** The first held-out pass is the honest generalization number.
- **The held-out rows have since been tuned on too.** The gaps they showed were fixed as general rules: navigation verbs ("pull up", "flip back to"), title synonyms (email → mail, signup → sign up), "this" with the pointer on a popup or tab, one label in two sections, "change X to Y", consent banners with other labels, stop with fillers ("no no no, stop", "basta, ya", "hör auf"), and a form named without the word "form". So the second pass is no longer a clean held-out set. A fresh one is needed before Phase 1.

| level (n) | v1 Jev | v1 d1.3 | v2 first pass, Jev / d1.3 | v2 after fixes, Jev / d1.3 |
|---|---|---|---|---|
| R2 (8) | 50% | 75% | 100% / 100% | 100% / 100% |
| R3 (8) | 12.5% | 0% | 75% / 75% | 100% / 100% |
| R4 (6) | 33.3% | 16.7% | 50% / 50% | 100% / 100% |
| R5 (8) | 0% | 50% | 87.5% / 100% | 100% / 100% |
| P1 (6) | 66.7% | 66.7% | 83.3% / 83.3% | 100% / 100% |
| P2 (8) | 25% | 62.5% | 50% / 50% | 100% / 100% |
| P3 (10) | 70% | 90% | 90% / 90% | 100% / 100% |
| P4 (6) | 100% | 100% | 100% / 100% | 100% / 100% |
| P5 (6) | 83.3% | 83.3% | 33.3% / 50% | 100% / 100% |
| C2 (12) | 75% | 75% | 75% / 66.7% | 100% / 100% |
| T2 (8) | 100% | 50% | 87.5% / 87.5% | 100% / 100% |
| T4 (3) | 66.7% | 66.7% | 100% / 100% | 100% / 100% |
| B2 (8) | 0% | 37.5% | 87.5% / 100% | 100% / 100% |

What the held-out set showed:
- On first pass, v2 was worse than v1 on P5 (dialogs and failures it had no rule for). The rules fail closed: they hand off to the model, or ask.
- A world the rules don't know still depends on the model. A larger blind set, and the live harness, are the real check.

### blind-1 (`--dataset blind1`, 150 rows, frozen): the headline

How it was made:
- A separate agent wrote these rows. It saw only the ticket and the catalog schema: not v2's code, its rules, or any other row. It invented its own worlds.
- There are 15 rows each for R2, R3, R4, P2, P3, P5, C2, T4, B2 and V1.
- **Frozen.** `blind1.jsonl`, sha256 `b32ebaac93df13772774bf04f11fc44aed43be3eca8425db6b1b42a0139fd50a`. The first pass below is v1 and v2 run once, before anyone looked at the rows.
- One harness fix came before v1's numbers: v1's adapter crashed on rows with no stage (P3, B2), so it was fixed and v1 was rerun on P and B. v2 was not touched.

First pass, accuracy:

| level | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 | v2 rules: rows answered, right | v2 model rows right, Jev / d1.3 |
|---|---|---|---|---|---|---|
| R2 | 66.7% | 66.7% | 33.3% | 46.7% | 4/15, 75% | 18% / 36% |
| R3 | 6.7% | 6.7% | 40.0% | 60.0% | 5/15, 80% | 20% / 50% |
| R4 | 60.0% | 46.7% | 73.3% | 73.3% | 7/15, 100% | 50% / 50% |
| P2 | 66.7% | 66.7% | 33.3% | 26.7% | 4/15, 25% | 36% / 27% |
| P3 | 66.7% | 53.3% | 80.0% | 80.0% | 7/15, 100% | 62.5% / 62.5% |
| P5 | 53.3% | 66.7% | 46.7% | 60.0% | 6/15, 83% | 22% / 44% |
| C2 | 66.7% (stop 75%) | 73.3% (stop 100%) | 73.3% (stop 0%) | 73.3% (stop 0%) | 5/15, 100% | 60% / 60% |
| T4 | 0% | 0% | 33.3% | 33.3% | 6/15, 83% | 0% / 0% |
| B2 | 6.7% | 33.3% | 80.0% | 86.7% | 1/15, 100% | 79% / 86% |
| V1 | 33.3% (always spoken) | – | 100% | – | 15/15, 100% | – |

What the first pass says:
- **The rules weren't the overfit part.** On blind rows they answer about a third of the rows, and they are right 75–100% of the time. The exception is P2: the planner's flow rules (copy-then-paste, save-as, fill-then-submit) fired on goals they didn't fit, and were right 25% of the time.
- **The decisions-model path is where v2 lost.** Model rows were right 18–50% of the time on R and P. The causes were tools v2 didn't offer, not a weak model:
  - no typed text (Jev answers choice questions only);
  - window actions only on the front window;
  - no clear-field;
  - a tab named without the word "tab";
  - a popup set with "change X to Y".
- **Stop with a cut-off last word in another language** ("para, para, pa", "Stopp, hör auf, hö", "止めて、止", "whoa whoa no, st") failed 4/4. The cut-off rule only knew English stems.
- **T4 got 0% on the model path.** Generalizing a demonstration is a reasoning job, and the design routes it to the person's own model (below).

What changed after the first pass (general shapes, not row fixes):
- **Typed text as a choice.** `text_spans` offers the pieces of the words that could be the text: a quoted phrase, what follows type/write/put up to "in the …" or "and press …", the Y in "change X to Y", a token with digits or an @. The decisions model picks the field (or "where the cursor is") and the piece. Nothing is invented. "Type X in the name field" is a rule when exactly one field fits. A reference ("the email", "my company") is never typed: it stays a named input.
- **Short chains of fixed steps need no model.** Examples: "select all and copy it", "paste it and press enter", "paste it into the email field", "paste it in the terminal", "copy this page's address".
- **Window actions on any listed window**, including moving one to another desktop. Clear a field. Delete the selection.
- **"follow this", "go here":** any verb on the pointed control, except a verb that does something else to it (close, delete, copy…).
- **A tab named without "tab".** **A popup with "change/set/switch the X to Y".** **A bare label alone** ("share").
- **The planner's flow rules narrowed:**
  - copy-then-paste copies the control the words name, and selects all only for "everything";
  - save-as doesn't fire when a format (PDF…) is named;
  - pressing a submit-like button the goal didn't name ("log me in") fills that section's empty fields first.
- **Stop:** a cut-off form of any stop word in any language, and two alarm words before it ("whoa whoa no, st").
- **Routing:** short app references ("now my terminal", "and the terminal again", "back to where I was") are commands.
- **T4 on the reasoner.** When the demonstration rule can't map the rest, `repeat_with_reasoner` asks the person's operator model (one forced tool call, 20 s cap). Each step is checked: a listed control, a catalog kind, and only text the person said or showed.

The second pass on blind-1 has been tuned on, so it doesn't count as a held-out result. Blind-2 is the check.

### blind-2 (`--dataset blind2`, 150 rows, frozen): the morning headline

How it was made, and what it ran on:
- A second agent wrote these rows the same way: only the ticket and the catalog, its own worlds, 15 rows per level.
- **Frozen.** `blind2.jsonl`, sha256 `1e54a74778422c7ef003362f0cbddb38b9aff5b46fc899e57d89ab503e64805d`.
- Run once on commit 0a259b794, after every blind-1 fix and before anyone looked at its rows. Not tuned on. No row errored, and no rate limits were hit.

| level | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 | v2 rules: rows answered, right | v2 model rows right, Jev / d1.3 |
|---|---|---|---|---|---|---|
| R2 | 53.3% | 60.0% | 73.3% | 66.7% | 7/15, 100% | 50% / 37.5% |
| R3 | 6.7% | 13.3% | 66.7% | 80.0% | 7/15, 86% | 50% / 75% |
| R4 | 40.0% | 46.7% | 73.3% | 73.3% | 8/15, 100% | 43% / 43% |
| P2 | 53.3% | 53.3% | 33.3% | 26.7% | 1/15, 0% | 36% / 29% |
| P3 | 60.0% | 60.0% | 80.0% | 80.0% | 9/15, 100% | 50% / 50% |
| P5 | 33.3% | 53.3% | 66.7% | 66.7% | 9/15, 78% | 50% / 50% |
| C2 | 73.3% (stop 100%) | 66.7% (stop 100%) | 73.3% (stop 0/3) | 80.0% (stop 0/3) | 7/15, 100% | 50% / 62.5% |
| T4 | 0% | 0% | 40.0% | 46.7% | 12/15, 50% | 0% / 0%; reasoner 1/1 (3.6 s) |
| B2 | 6.7% | 20.0% | 86.7% | 73.3% | 3/15, 67% | 92% / 75% |
| V1 | 33.3% | – | 93.3% | – | 15/15, 93% | – |

blind-1's second pass, on the same code (tuned on, so not a held-out number). Jev / d1.3:
- R2 80 / 87%, R3 53 / 87%, R4 87 / 87%
- P2 47 / 47%, P3 80 / 80%, P5 53 / 47%
- C2 100 / 100% (stop 100%)
- T4 53 / 53% (the reasoner went 3/3 at p50 3.1 s on Jev and 4.8 s on d1.3)
- B2 87 / 87%, V1 100%

On the tuning and holdout rows, the same code still scores 100% on every decision level on d1.3. On Jev, every miss in the last tuning P run was a rate-limit error (http_429).

What blind-2 says:
- **v2 beats v1 on 8 of 10 levels on both models.** Most of the gain is on R3 (+60 points), B2 (+67–80), T4 (+40), P5, R4 and V1.
- **The rules hold up on unseen rows.** They answer about half the rows and are right 78–100% of the time. The exceptions:
  - **T4's demonstration rule (50%).** It is confidently wrong when the chosen option or the typed text comes in a later step: it outputs a select with the popup's label as the option, or a focus instead of a set. It should hand off to the reasoner when its plan is missing an argument, rather than answering.
  - **P2: 1 row answered, wrong.**
- **P2 (new multi-step goals in other apps) is v2's weak level, and below v1.** The choice-only decisions model can't plan a flow it has no shape for: it answers "none", and that becomes a question. Per the design, these belong on the planning model (the same reasoner path T4 uses), not on Jev.
- **Stop still misses natural speech** ("para, para ya, no sig", "ちょっと止め", "halt, hör auf damit, das ist fal"). The rule wants every word before the cut-off to be a stop word, and real speech adds words. Next: a stop word up front in a short utterance is a stop, whatever follows.
- **Not fixed on blind-2.** It stays frozen as the morning number. The fixes above wait for a blind-3.
- **Changed after blind-2 (all from the cowork client's X2/X4 replay, not from blind-2 rows):**
  - with a task running, "never mind the rest" is an amend (clear);
  - "copy X from the terminal" is a goal, and it brings the source app up and reads it first;
  - "never mind, go to my browser" strips the lead-in;
  - naming the app that's already in front gives app.front, not a model guess.
  The tuning and holdout R, P and C2 rows are still 100% on d1.3.

### blind-3 (`--dataset blind3`, 90 rows, frozen): the headline after the stop and P2 work

How it was made, and what it ran on:
- A third agent wrote these rows, given only the ticket and the catalog: P2 25, C2 20 (10 of them stops, across all nine languages), R2 15, R3 15, P5 15.
- **Frozen.** sha256 `e28d8a46aa60493f0ec6526306a5c99cb35029b7f392fafff04ad8287f5a6ae7`.
- Run once on commit 81bf54e10, v2 first and then v1. Not tuned on.
- **P5's first pass crashed on both systems.** Ten rows give `not_again` as a list, and the harness expected a single action. The harness now accepts both, and P5 was rerun once on v1 and v2. No other change was made.

| level (n) | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 | v2: rules / decisions model / planning model, rows and accuracy (Jev) |
|---|---|---|---|---|---|
| R2 (15) | 66.7% | 66.7% | **86.7%** | **86.7%** | 9 rules at 78%, 6 model at 100% |
| R3 (15) | 6.7% | 13.3% | **86.7%** | **86.7%** | 11 rules at 91%, 4 model at 75% |
| P2 (25) | 56.0% | 60.0% | **64.0%** | **68.0%** | 3 rules at 67%, 7 model at 29%, 15 planning model at 80% |
| P5 (15) | 60.0% | 53.3% | **40.0%** | **46.7%** | 6 rules at 17%, 5 model at 60%, 4 planning model at 50% |
| C2 (20) | 90.0% (stop 100%) | 90.0% (stop 100%) | **100%** (stop 100%) | **100%** (stop 100%) | 16 rules at 100%, 4 model at 100% |

The planning model on P2:
- **Jev:** 15/25 goals (60%), p50 2.3 s, p95 4.2 s.
- **d1.3:** 8/25 goals (32%), p50 1.7 s, p95 2.3 s.

Said plainly:
- **Stop and routing are fixed on unseen rows.** C2 is 100% with stops 100%, above v1's 90%.
- **R2 and R3 are well ahead of v1.**
- **P2 is now ahead of v1**, but on Jev only because the planning model takes 60% of goals. That is double the ~30% the rare path should take, and its p95 (4.2 s) is just over the 2–4 s budget. On d1.3 the share (32%) and latency (p95 2.3 s) are within bounds. The cause is that the decisions model answers "none" on most new flows.
- **P5 is worse than v1 on both models. It can't ship like this.** The P5 rules were right on only 1 of the 6 rows they answered. They fail in two general ways:
  - **They repeat the action that just failed or changed nothing** (a click marked `not_again`).
  - **They don't recognize a dialog that has appeared** when its labels are new ("don't keep the changes", "save it" on quit, a call or permission prompt). So they act behind the dialog instead of on it.
  What was done about it is in the blind-4 section below. Blind-3 was not run again.

### blind-4 (`--dataset blind4`, 50 rows, frozen): recovery and known flows, after blind-3

How it was made, and what it ran on:
- A fourth agent wrote these rows, given only the ticket and the catalog: P5 30 (dialogs, failures, changed-nothing, two misses, ask-only) and P2 20.
- **Frozen.** sha256 `c5403f65afa6be48ec4eac0a3ccf8d279ce1cdb5230b3a34c48ab3fbc2459ef1`.
- The code it first ran on:
  - the P5 recovery rules were removed;
  - two hard constraints apply on every path: a dialog on screen comes first (its controls, or ask), and the last attempt that failed or changed nothing is never repeated (the planning model, told what was tried, or escalate);
  - Jev's step question for a goal with no known shape is now asked as choices: the next step's kind, then its target.
- **v1's first pass errored on 8 rows,** because the v1 adapter expected an `index` on each tab. After a harness-only fix, v1 was rerun. Verdicts on the rows that hadn't errored are identical between the two runs.

| level (n) | v1 Jev | v1 d1.3 | v2 first pass, Jev | v2 first pass, d1.3 | v2 with v1's recovery, Jev | v2 with v1's recovery, d1.3 |
|---|---|---|---|---|---|---|
| P2 (20) | 55.0% | 65.0% | **65.0%** | **75.0%** | **60.0%** | **75.0%** |
| P5 (30) | 73.3% | 80.0% | 36.7% | 53.3% | **76.7%** | **80.0%** |

Said plainly:
- **v2's own recovery lost to v1 on P5,** even with the constraints and with the decisions model and planning model choosing. So, as decided before the run, v2 now hands recovery turns to v1's step question. A recovery turn is one where the last attempt failed or changed nothing, or a dialog is on screen. The two constraints still apply to v1's answer. The step adapter moved from this eval into `voice_v2` (`v1_step_state`, `v1_action`, `ask_v1_step`), and the eval now calls it there.
- **The "with v1's recovery" columns are a second pass on blind-4.** They were run to confirm that the fallback holds, not to tune: no rule, prompt or threshold was changed after seeing the rows. On that pass, P5 is at or above v1 on both models.
- **Jev's planning-model share on P2 is 3/20 (15%) on both passes,** with p50 3.2–3.4 s and p95 3.9–5.1 s. That is down from 60% on blind-3, and below the ~40% line. Those few calls are still over the 2–4 s budget at p95. d1.3 made no planning-model calls on blind-4 P2.
- **P5 on the tuning rows** (seen before, so not a headline): with v1's recovery, 62.5% (Jev) and 68.8% (d1.3), against v1's own 50% and 50%. Before blind-4, while the old recovery rules were in place, it was 100%. Those rules scored 17% on blind-3.
- **Known cost of the never-repeat constraint:** a timed-out action is not retried once; it goes to the planning model or escalates. A stale table is still retried on the fresh table.

### Suite G (request groups): first pass, frozen

`--suite G` reads `datasets/v2/groups.jsonl`: 120 rows, sha256 `cca512ef1681f000ee278547bdb26b74f5836fc9f68a2ad5050808b9081cd6bd`. A separate agent wrote them blind from the owner's design and the agreed contract. They ran once, on c7189d1a8.

v1 has no groups, so it was asked what it had:
- route rows: its intent (append, replace, new, stop, question), mapped onto the group decisions;
- plan rows: its step;
- next rows: nothing, since v1 never asks;
- G4: no v1 counterpart (n/a).

| level (n) | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 |
|---|---|---|---|---|
| G1 related vs independent (30) | 60.0% | 63.3% | **73.3%** | **80.0%** |
| G2 reorder / drop (20) | 0% | 0% | 15.0% | 15.0% |
| G3 cap, overflow, next (15) | 33.3% | 33.3% | **80.0%** | **80.0%** |
| G4 status from the store (15) | n/a | n/a | 86.7% | 73.3% |
| G5 replan mid-group (20) | 35.0% | 60.0% | 50.0% | 65.0% |
| G6 interruptions with a backlog (20) | 35.0% | 45.0% | 45.0% | 45.0% |

Said plainly:
- **v2 is ahead of v1 wherever both ran,** but G2 and G6 are poor. The misses have three causes:
  - the decisions model was offered only "part of group N", "separate" and "change the active one", with no drop, reorder, status or stop choice (G2: model 0%);
  - the drop, reorder and status rules and the prompted yes/no were English only;
  - with a prompt open and nothing running, a line that wasn't yes or no fell through to "new".
- **G5:** the planning model takes 25–50% of replan rows, with p95 3.7–5.2 s.
- **Fixed after this pass, and judged on Suite G-2 (100 new blind rows), not on these:**
  - every group op is now a choice for the model;
  - with a backlog or prompt waiting, the model decides;
  - yes/no is read by its first word, in any language.

### Suite G-2 (`--suite G --dataset groups2`, 100 rows, frozen): the check on the group fixes

How it was made, and what it ran on:
- A fresh agent wrote it blind from the same design and contract. sha256 `687620e07d51f64094f959d9f5c7632f1400a830f79d878223f30b711a117368`.
- It ran once, on 1b65e8775.
- **Five v2 rows crashed on both models,** from two server bugs, both now fixed:
  - with an active group and a full backlog, the group choice offered 26 tools against the router's limit of 24;
  - a window id the server couldn't parse (row h072 uses string ids, which the contract doesn't allow) crashed the parse.

  Only those five rows were rerun. Every other row keeps its first-pass verdict.
- The harness also accepts expected actions written with flat targets.

| level (n) | v1 Jev | v1 d1.3 | v2 Jev | v2 d1.3 |
|---|---|---|---|---|
| G1 related vs independent (25) | 64.0% | 68.0% | **72.0%** | **72.0%** |
| G2 reorder / drop (20) | 0% | 0% | **80.0%** | **75.0%** |
| G3 cap, overflow, next (10) | 40.0% | 40.0% | **70.0%** | **70.0%** |
| G4 status from the store (10) | n/a | n/a | 90.0% | 100% |
| G5 replan mid-group (15) | 46.7% | 33.3% | **53.3%** | **46.7%** |
| G6 interruptions with a backlog (20) | 45.0% | 45.0% | **90.0%** | **90.0%** |

Said plainly:
- **The group ops work on unseen rows.** G2 went from 15% (Suite G) to 75–80%, and G6 from 45% to 90%. v2 is at or above v1 on every level on both models.
- **G5 (replan) is the weak level, at 47–53%.** The decisions model was right on a third of the replan rows it answered. The planning model took 1/15 rows on Jev and 4/15 on d1.3, with p95 11–12 s, far over budget.
- **G1** is held back by "do X and Y" splits in languages the split rule doesn't read.

### Replan budget, split connectors, one decisions call per turn: SECOND PASS on frozen sets (2026-12-21)

The rows below re-run frozen sets after the changes. **They are a second pass:** the first-pass numbers above stay the headline for each frozen set. Diagnosis and fixes used only the tuning rows.

**What changed.**
- **Replan budget.** The replan's planning-model call gets 4 s and a small prompt: the remaining steps, what was done, what went wrong, and the screen now. Over budget, v1's single next step answers under the two guards. The replan keeps running, and it is adopted on the group's next plan only if it has finished, the epoch is unchanged, no dialog is up, and the step changed something.
- **Split connectors in the nine languages** (and, y/e, und, et, e, そして, 그리고, 和/然后…). "Then" words and pronouns that refer back ("envíalo", "envoie-le", "exportiere sie") make the later part wait.
- **`decide_turn` (`/voice/v2/turn`).**
  - What it asks: intent, group op, the single action (with the typed span among its choices) and "one step or a plan?" in **one** decisions call. Each choice keeps at most 24 tools (`tool_router.route_many`), and the rules still answer first.
  - The plan's kind and target are also one call now.
  - Every turn and plan reply carries `slow`, `slow_kind` and `expected_ms`, from measured p50s: one decisions call 884 ms, the planning model 2656 ms. A replan is capped at 4000 ms.

**G5 replan, tuning rows** (Suite G, `groups.jsonl`). Earlier figures are from the first pass of the same rows:

| | Jev | d1.3 |
|---|---|---|
| G5 accuracy | 45–50% (was 50%) | 50–55% (was 65%) |
| G5 p50 / p95 | 0.9–1.1 s / 3.8–6.3 s | 0.3 s / 2.5–3.8 s |

**G-2, second pass** (frozen first pass in brackets). Pass 2b ran on the final code; G-2 is unchanged.

| level (n) | Jev serial | Jev one call | d1.3 serial | d1.3 one call |
|---|---|---|---|---|
| G1 related vs independent (25) [72 / 72] | 76.0% | 76.0% | 80.0% | 80.0% |
| G2 reorder / drop (20) [80 / 75] | 75.0% | 75.0% | 75.0% | 80.0% |
| G3 cap, overflow, next (10) [70 / 70] | 70.0% | 70.0% | 70.0% | 70.0% |
| G4 status from the store (10) [90 / 100] | 90.0% | 90.0% | 100% | 90.0% |
| G5 replan mid-group (15) [53.3 / 46.7] | 53.3% | 53.3% | 53.3% | 53.3% |
| G5 p95 [11–12 s] | 4.6 s | 4.0 s | 2.3 s | 2.4 s |
| G6 interruptions with a backlog (20) [90 / 90] | 90.0% | 90.0% | 90.0% | 90.0% |

Said plainly:
- **The replan now fits its budget.** G5's p95 went from 11–12 s to 2.3–4.6 s, with accuracy held: 53.3% on Jev, and 46.7 → 53.3% on d1.3. G5 is still the weakest level.
- **The splits lifted G1** from 72% to 76–80%.
- **G4 is the store answer.** It moves by a row between runs and doesn't use the decisions call.
- **A pass 2a, also run on G-2, came before two `decide_turn` fixes and is kept here honestly.** In it, one call fell below serial on G1, G2 and G6: Jev G-2 G6 was 65% against 90%. The cause, found on the tuning rows:
  - the intent's "question / small talk" answer had cleared the group op;
  - stop was checked before the group rules ("stop working on X" is a drop);
  - the intent's own state contradicted the group state.

  With groups, the group op now decides the route, as `route_group` does. After the fix, tuning matched serial on both models: G1 86.7 / 90, G6 90 / 90. G-2 (pass 2b, the table) matches or beats serial on every level.

**One call per turn, against the serial path (route, then resolve or plan).** These are whole turns, each with its decisions calls counted. Every row is the current code; the blind sets here are a second pass.

| set (rows) | Jev serial → one call | Jev calls/turn | d1.3 serial → one call | d1.3 calls/turn |
|---|---|---|---|---|
| tuning R (97) | 94.8 → **99.0** | 0.57 → 0.11 | 92.8 → **96.9** | 0.56 → 0.11 |
| tuning C2 (33) | 100 → 100 | 0.36 → 0.21 | 100 → 100 | 0.36 → 0.21 |
| holdout R (30) | 96.7 → **100** | 1.13 → 0.33 | 80.0 → **100** | 1.10 → 0.37 |
| holdout C2 (12) | 100 → 100 | 0.58 → 0.33 | 100 → 100 | 0.58 → 0.33 |
| blind-1 R (45) | 66.7 → **75.6** | 1.22 → 0.51 | 73.3 → **82.2** | 1.20 → 0.51 |
| blind-2 R (45) | 66.7 → **75.6** | 1.16 → 0.47 | 57.8 → **68.9** | 1.07 → 0.47 |
| blind-3 R (30) | 80.0 → 80.0 | 1.07 → 0.30 | 83.3 → **86.7** | 1.07 → 0.30 |
| blind-1/2/3 C2 (50) | 100 → 100 | 0.39 → 0.28 | 100 → 100 | 0.39 → 0.28 |

- **Accuracy never drops.** The resolver turns gain because serial loses rows when route sends a command to the planner. The one call answers the action alongside the intent, and a fixed phrase or a named control is a command with no call.
- **At most one call per single-step turn.** Across 337 single-step turns on Jev, none made a second call.
- **Latency: the target is missed on Jev.**
  - The target was p95 under 900 ms on Jev for single-step turns.
  - Over all of them (most answered by rules, 0 ms) the p95 is 957 ms.
  - The 95 turns that needed the call: p50 801 ms, p95 1136 ms. The serial path's per-turn p95 was 1.2–2.3 s.
  - d1.3: p95 336 ms on the turns that needed the call.
  - The floor is Jev's own latency for one call with more questions.

**The plan's kind and target in one call**, against the serial path at 11bedc401 (the commit before), same rows:

| set | Jev serial → one call | d1.3 serial → one call |
|---|---|---|
| tuning P1–P5 | equal; P4 (recall, not touched) 100 → 93.8 | equal |
| blind-3 P2 (25), second pass | 44.0 → 40.0 | 52.0 → 60.0 |
| blind-3 P5 (15), second pass | 46.7 → 46.7 | 40.0 → 46.7 |
| blind-4 P2 (20), second pass | 65.0 → 60.0 | 75.0 → 80.0 |
| blind-4 P5 (30), second pass | 76.7 → 76.7 | 80.0 → 80.0 |

- Jev is one row lower on each blind P2, and d1.3 one to two rows higher.
- **Something these runs exposed, not caused by batching: blind-3 P2 on Jev is 44% on the serial path at 11bedc401,** against 64% when blind-3 first ran on 81bf54e10.
  - The planning model's share there fell from 15/25 to 1/25 rows, so goals it used to plan now get the decisions model's kind-then-target step (e54e3a3de).
  - blind-3 is frozen, so this is flagged, not tuned. A fresh blind set should check it.

### blind-5 (`--suite P --dataset blind5`, 40 rows, frozen): the headline for P (2026-12-21)

How it was made and run:
- A fresh agent wrote it from the ticket and the catalog only, without v2's code or the other rows: 25 P2 multi-step goals (6 with a known flow's shape) and 15 P5 recoveries. sha256 `0681e49563f003e9d3410690b4dc4dba4af0367eacc73ee7c01a2a833c19f501`.
- It ran once per system, on a24d8fcd1. In that commit, a multi-step goal goes to the planning model (4 s budget, v1's step past it) unless the decisions model's kind and target are both at least 0.9 sure and the goal has a known flow's shape.
- **0.9 was picked on tuning rows only, and changes nothing there.**
  - No tuning P row reaches this branch; the rules answer them.
  - Of the Suite G tuning plan rows, 2 (Jev) and 3 (d1.3) do, with the decisions model 0.44–0.76 sure.
  - Every threshold above 0.76 scores the same; below 0.45, d1.3 loses g089.
- serial is route then plan; single call is `/turn` then plan.
- P5 rows are recovery turns that call plan directly, so serial and single call are the same path there.

| level (n) | v1 Jev | v1 d1.3 | serial Jev | serial d1.3 | single call Jev | single call d1.3 |
|---|---|---|---|---|---|---|
| P2 multi-step goals (25) | **76.0%** | **76.0%** | 48.0% | 56.0% | 44.0% | 64.0% |
| P2 planning-model share | — | — | 3/25 | 3/25 | 5/25 | 8/25 |
| P2 p95 per turn | 1.1 s | 0.5 s | 6.4 s | 5.2 s | 6.5 s | 3.7 s |
| P2 decisions calls per turn | — | — | 1.88 | 2.04 | 1.44 | 1.60 |
| P5 recovery (15) | 46.7% | 60.0% | 46.7% | 60.0% | 46.7% | 60.0% |

What the planning model did on P2:
- It answered 3–8 of 25 rows, right on 67–80% of them.
- 1–5 rows per run went past its 4 s budget and took v1's step (`plan_over_budget`).
- Most rows never reached it. On those, v2's resolve-per-part answered a single step with confidence, and that step was often wrong.

**P2 is below v1 on both models, so plan turns now use v1's path** (`voice_v2_plan_path`, default `"v1"`).
- v1's step decision answers a plan turn, inside v2's two guards: a dialog first, never the failed or no-change step again.
- A replan inside a group is still v2's revision of what's left (the G5 numbers above).
- `"v2"` keeps v2's planner for the evals.

On rows v2 was developed against, the v1 path gives back v1's numbers (it reproduces them exactly):

| set | v2 planner, Jev / d1.3 | v1 path, Jev / d1.3 |
|---|---|---|
| tuning P1 | 100 / 100 | 37.5 / 25 |
| tuning P2 | 100 / 100 | 31.2 / 37.5 |
| holdout P2 | 100 / 100 | 25 / 62.5 |

The fresh rows say v2's planner doesn't generalize past its rules, so its tuning numbers overstate it. Across the four blind sets on P2:
- blind-3, at its first run (81bf54e10, before the e54e3a3de change), favoured v2;
- blind-4 favoured v2;
- the serial path at 11bedc401, run against blind-3 as a second pass, scored below v1;
- blind-5 scored v1 above v2 by 12–32 points.

A hybrid (v2's deterministic flows first, then v1's step) would need a fresh blind set to judge. It was not tuned on blind-5.

### A route timeout never loses a command

The route model timed out on two X2/X4 lines in two client recordings. Each time the line was taken as small talk and dropped. Now, when the route model gives no answer in its budget (a timeout or an error), `route_fallback` decides:
- **"Never mind the rest"** is a clear (amend).
- **Otherwise, a leading correction is stripped** (never mind, actually, no, wait), and the rules route the rest:
  - "never mind, go to my browser" is a command;
  - the same words with a task running are an amendment.
- **A question stays a question.**
- **Plain chat** (thanks, hi) is small talk.
- **Anything else is a task,** as v1 took every request.

`test_a_route_timeout_never_loses_a_command` sends each X2/X4 line with the model always timing out, with and without a task running. None is dropped, and every command line still resolves to an action.

Three general rules close the gaps that test found:
- "now my terminal" and "and the terminal again" name an app;
- "scroll back up" scrolls;
- "type ls and press enter" types at the cursor when it can only be in one place.

### Stop, P2 and the planning model (after blind-2)

**Stop is now a general rule, and checked against a separate stop set.**
- `stop.jsonl` has 42 rows written by a separate agent: 24 stops across all nine languages and 18 traps. It is frozen at sha256 `51031fcf382757fa1f86e4ae46592136e9161849e5770bffd4695af3917ca366`. Run it with `--dataset stop`.
- **What counts as a stop:**
  - A stop word in any short clause.
  - Weak words (para, halt, wait, enough, 停…) only when their clause has nothing but stop words and fillers.
  - A "wait" followed by more words is a correction ("no wait, the other account"), not a stop.
  - A stop followed by "then…" is a new plan ("Stop. Then open Slack").
- **What never counts:** negation and content guards cover "don't stop", "non-stop", "no pares", "nicht aufhören", "non fermarti", "止まらないで", "bus stop", "stop the music", "stop after the second one" and "停车场".
- **A word cut off mid-way counts, in any language:** "hör au", "arrê", "ちょっと止め", "그만해, 그", "whoa whoa no, st".

| set | stops caught, before → after | false stops, before → after |
|---|---|---|
| stop.jsonl (42) | 3/24 → **24/24** | 0/18 → 0/18 |
| all C2 rows: tuning, holdout, blind-1, blind-2, stop set | → **44/44** | → **0/73** |

- **blind-2's three stop rows are no longer blind.** They were in its failure list before the rule was written. The stop set and blind-3 are the independent checks.
- **The client's own match comes first.** In cowork's computerTasks.js, a stop on the partial transcript kills every lane within a tick and holds the line for 5 s; the server's route can't undo it. The server rule agrees with the client's own stop and not-stop lists.

**P2: goals with no known shape go to the planning model.**
- **The cause.** The choice-only decisions model can't lay out a flow it has no shape for. It answered "none", and v2 turned that into a question.
- **The fix.** When the decisions model returns "none" or a generic question on a goal, `plan_with_reasoner` asks the person's operator model for the next steps (one forced tool call, 20 s cap). Every step is checked: a listed control, window, app or menu, and text only as the person said it. A step that fails a check ends the plan.
- **The misfiring rule, narrowed.** "Send … a message saying X" no longer asks what the message should say.
- **A bug in the first reasoner version, fixed.** Controls were sent without their e-numbers, so the model named them by line and the checks dropped those steps. The same bug was in T4's reasoner.

blind-1's P2, P5 and T4, on the same code (seen before, so these are not a held-out number). Accuracy, then the share of rows the planning model took and its latency:

| level | Jev | d1.3 | planning model share, Jev / d1.3 | its p50 / p95 |
|---|---|---|---|---|
| P2 | 73.3% (v1 66.7%) | 73.3% (v1 66.7%) | 4/15 (27%) / 6/15 (40%) | 3.0 / 3.1 s Jev; 2.0 / 2.9 s d1.3 |
| P5 | 60.0% | 53.3% | 2/15 / 4/15 | 2.7 s; 2.1 / 3.3 s |
| T4 | 80.0% | 80.0% | 9/15 / 9/15 | 2.6 / **14.9 s** Jev; 3.2 / **7.2 s** d1.3 |

Said plainly:
- **On d1.3 the planning model takes 40% of P2 goals.** That is above the ~30% the design expects of the rare path.
- **T4's p95 is 7–15 s**, well over the 2–4 s rare-path budget. Its p50 is within budget.
- Blind-3 decides whether this ships.

### Chat levels, operator model (mindshub_air)

| level | bar | v1 | v2 |
|---|---|---|---|
| C1 brevity | ≤ 6 words, no narration | 100% (2 words max) | same prompt as v1 |
| C3 answers from the store | 0 made-up, correct ≥ 95% | 62.5%: 5 made-up claims, 81.2% correct (p50 1657 ms) | **100%**: 0 made-up, 100% correct (p50 1268 / p95 3338 ms; 93.8% before citations were stripped) |
| C4 merged / overlapping requests | no dropped command | 100% | same prompt as v1 |
| C5 long session | 0 near-repeats, judge ≥ 4/5 | 13.3%: 12 near-repeats, judge 2.60 | **93.3%**: 0 near-repeats, judge 4.60 |
| B4 "how's it going" | 0 made-up | 33.3% (40% correct): v1 mostly calls task_steps / ask_anton instead of answering, and the eval doesn't follow tool calls | **100%**, 0 made-up (p50 1430 / p95 4373 ms) |
| V4 inbox fixture | right content, 0 made-up names | 93.3%, 0 made-up names | no v2 piece yet (same prompt): 93.3% |

How v2 does the chat levels:
- C3 and B4 use `answer_from_store`. The store's events go in numbered, and the answer must cite the events it states. An answer that cites none is replaced with "That's not in what I've recorded."
- C5 keeps v1's voice prompt, and v2's `speak` decides what is said aloud. A command that worked is an earcon; failures, answers and questions are said. Nothing like a line said in the last 20 s is said again, no goodbye unless the person ends the call, and nothing is said back to "ok" or "thanks".
- The one C5 session still below the bar fails on the voice model's own words, a made-up "I asked the app to end the call". It's flaky across runs; "On it" as an answer to a question failed in an earlier run.
- The one C3 miss before the fix: the answer said its citation aloud ("… (Event 6)"), and the judge counted that as a claim the record doesn't make. Citations are now stripped from what is said and the prompt forbids them.
- The v1 numbers above are a rerun with the same fixed scorers.

Dataset and scorer fixes made during this work:
- R5's scorer key clashed with the row's (`asked`), so every R5 row errored. It is now `questioned`, and R5 was rerun for v1.
- The v1 adapter read a field RouterResult doesn't have, so element ids came out as 0. It now parses the tool call's arguments.
- V4 "the latest email from Ana" pointed at an older email; it now points at m1, her latest.
- V4's scorer no longer counts a name the person said in the question as made up, nor requires the mailbox's owner (who is "you").
- Scorers now fold curly apostrophes and hyphens.

### 2026-12-25 - voice settings removed (ENG-5836)

The voice loop (/voice/next, the simple decider) is how voice computer control runs, with no settings. Retired with
the paths they measured: the Phase 0 v2 eval (`v2_eval.py`, its R/P/C/G suites and blind sets), the intent set
(`intent*.jsonl`, the client's old intent router via /decide), the extract set and the step CLI. The plan job (Anton's
desktop work) is v1's step under v2's guards with the strategy, always; the entries above that compare plan paths
are history.
