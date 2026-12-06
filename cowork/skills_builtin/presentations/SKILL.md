---
name: presentations
description: >
  Use this skill when the user wants to create, edit, review, or polish a
  presentation, deck, or slides. By default a new presentation is a web
  presentation: one self-contained page the user opens, presents full screen,
  and shares. Make a PowerPoint (.pptx) file only when the user asks for
  PowerPoint or .pptx, wants a file to open in PowerPoint or Keynote, or gives
  a .pptx to edit. Use it for new decks, slide rewrites, source-deck
  adaptation, template following, visual cleanup, storytelling improvements,
  speaker support, charts, diagrams, and final deck quality checks.
---

# Presentations

Make decks that look designed by a senior designer and read like a sharp
speaker wrote them: one idea per slide, a clear story, a deliberate look, and
nothing generic. The way there is a fixed process. Decide the story and the
look before anything is built, then check the result against a gate.

## 1. Choose the output format

A new presentation is a **web presentation** unless the user asks for a file:

- **Web presentation (the default).** Asked for "a presentation", "a deck",
  "slides", "a pitch deck" or "a talk", with no format named: register an
  `html-app` artifact with `create_artifact`, then build it with
  `generate_artifact`. The generator already knows how a deck works and
  looks: one slide per view at 16:9, keyboard and click navigation, a
  counter, full screen, one slide per printed page, hidden speaker notes, and
  the palettes and type below. Your job is to give it the story, the words
  and the direction (section 4).
- **PowerPoint (.pptx).** Only when the user names PowerPoint or .pptx, wants
  a file to open in PowerPoint or Keynote, or gives a .pptx to edit or follow
  as a template. Write the file yourself into a `document` artifact, with
  the same story, slide and design rules (fonts: section 5).
- **Google Slides.** When the user asks for Google Slides, use the
  google-slides skill.

## 2. Classify the request

- CREATE: build a new deck from source material or instructions.
- EDIT: revise an existing deck. Keep its look unless asked to restyle.
- TEMPLATE: follow a provided deck, brand or reference. It is the visual
  source of truth; never mix in a second system.
- CLEANUP, STORY, VISUALS, SPEAKER SUPPORT: fix layout, flow, evidence or
  talk track, within the deck's existing look.
- SUMMARIZE: explain or audit a deck; nothing is built.

## 3. Decide the story before the slides

Write down, for yourself:

- **Audience and setting.** Who is in the room, and is it a lit meeting room
  or shared screen (light deck) or a stage or dim room (dark deck)?
- **Purpose.** The decision or action the deck should lead to.
- **The one-sentence takeaway.** If the audience remembers one thing, what is it?
- **Tone.** Executive, sales, investor, technical, teaching, workshop, internal.
- **Facts available.** Only the user's material and what you looked up. Never
  invent figures, quotes, customer names, logos or testimonials. When a
  number is missing, say so on the slide or leave the claim out.
- **Live data.** A deck shows numbers as of a moment: fetch them in the
  scratchpad, pass them on with the time and source, and label the slide
  ("NVDA $142.10, as of 14:05 ET, Dec 5, from Yahoo Finance"). A page can't
  call a data service from the browser, so a deck never "updates itself".
  When the user wants numbers that keep updating, say so. Where you can
  build full-stack apps, offer a live dashboard (a full-stack app that polls
  its backend) next to the deck; otherwise, that asking again or a scheduled
  task refreshes the numbers.

Then the arc. For a persuasive deck: framing, problem, insight, evidence,
recommendation, next step. For an informational one: overview, then parts,
then what it means. Every slide moves toward the takeaway; cut slides that don't.

**Write the outline with the actual words first**, one block per slide:

```
3. Churn halved after onboarding changed            ← the title is the claim
   layout: big number
   48% → 23% monthly churn, Jan–Jun 2026 (source: billing export)
   note: credit the CS team; the change shipped in March
```

- The title states the slide's point as a claim, in 2-9 words. "Churn halved
  after onboarding changed", not "Churn".
- Each slide gets about 40 words at most. A fuller slide splits in two;
  detail goes to the speaker notes or an appendix. Never solve density by
  shrinking text.
- Pick a layout per slide from the content: statement, big number, two
  columns, chart, diagram, image, quote, timeline, comparison, section
  divider. Avoid repeating one bullet layout on every slide.
- Title slide: the title, one line under it, the presenter or date.
  Nothing else.
- Close on the decision or next step, not "Thank you" or "Questions?" alone.

## 4. Pick the direction, then brief the generator

Choose **one** palette and **one** type pairing and say why in a line
(audience, setting). A brand, template or colours the user gave win over
these.

| Palette | Mood | bg / surface / ink / muted / accent |
|---|---|---|
| Sheet and biro | crisp, neutral, any business deck | #ffffff #f4f4f4 #111111 #6b6b6b #1a4be0 |
| Frost and slate | calm, technical, health, data | #f7f9fa #ecf0f2 #1f3038 #5d6b72 #0d7480 |
| Stone and blueprint | considered, architecture, strategy | #dfdedb #d3d2ce #26251e #5f5d55 #2456d6 |
| Oxblood and grey | editorial, bold statements, finance | #e2e2e2 #d6d6d6 #7d0c14 #7a4a4e #7d0c14 |
| Charcoal and sage | stage, dark room, quiet confidence | #1c1c1c #262626 #f1f1ef #9a9b96 #8fa68e |
| Graphite and orange | stage, launch, energetic | #18191b #222427 #eff0f1 #9c9ea3 #ff4a1f |

Type pairings: **Editorial** (Charter titles, a humanist sans for text),
**Classic** (an old-style serif throughout), **Modern** (Avenir throughout),
**Bold** (a DIN-style condensed sans for titles, a humanist sans for text).
The generator holds the exact font stacks; name the pairing.

Name the look this kind of deck usually gets and say to avoid it. For a
startup pitch that's a blue-purple gradient with glowing cards; for a report
it's a dashboard grid. A deck that looks like every other one is a failure
even when it's tidy.

Then call `generate_artifact` with a request that carries:

1. that it is a slide presentation, and the number of slides;
2. the audience, setting, tone and takeaway;
3. the chosen palette and type pairing by name (or the user's brand), and
   the look to avoid;
4. the full outline from section 3: every slide's title, layout, words, data
   with units and sources, and speaker notes.

## 5. Design rules (any format)

- **One accent**, used for the key number, the key data series and progress.
  The slide is otherwise neutral. Never pure #000 text.
- **Type:** at most two families. Sizes at 1920×1080: title slide 120-150px,
  slide titles 64-80px, body 28-32px, nothing under 20px (in a .pptx: titles
  36-44pt, body 18-24pt, nothing under 14pt). Headlines weight 400-600, not
  heavy. Sentence case, no all-caps paragraphs, no justified text.
- **.pptx fonts** must exist on the viewer's machine: Georgia or Cambria for
  serif titles, Aptos, Calibri or Segoe UI for text. Embed nothing exotic.
- **Grid:** wide, equal margins and one spacing scale on every slide. Align
  everything; give more space between groups than inside them. Group by
  space before adding boxes; never nest cards.
- **Charts:** line for time, bar for comparison (horizontal for long
  labels), scatter for relationships; pie only for a simple part of a whole.
  Label directly, highlight the point in the accent, give units and the
  source. No 3D, no chart junk, never colour as the only signal.
- **Diagrams** when the point is how things connect, at most one per slide,
  short labels, connectors behind nodes.
- **Images** only real and relevant (product, place, people, evidence),
  cropped to the subject, never text over a busy photo. Real logos in their
  own colours. One icon style, used sparingly; never emoji as icons.
- **Motion:** instant or a short fade between slides; at most one build where
  the order means something. Nothing bounces, glows, pulses or types itself.

**Words to cut** (they read as generated): unlock, empower, seamless,
leverage, elevate, robust, revolutionary, game-changer, cutting-edge,
world-class, synergy, "In today's fast-paced world", "It's not just X, it's
Y", "The result?". Also cut exclamation marks, emoji bullets, and bullets
all the same length.

**Looks to avoid:**
- purple-blue or violet gradients, gradient text, neon glows, glassmorphism;
- spotlight or dot-grid backgrounds;
- a pill label above every title, and "01/02/03" numbering that means nothing;
- rows of identical icon cards, and a coloured stripe on every card;
- clip-art illustrations, and placeholder text left in.

## 6. Check before delivering

Look at the built deck. Fix everything you find in one batch, and go round
at most three times:

1. The deck covers what was asked, in a story that leads to the takeaway.
2. Every slide has one idea and a claim title. The title slide is minimal and
   the last slide asks for the decision or next step.
3. Nothing overflows, overlaps or clips, at full screen, in a smaller window
   or in print. No placeholder, stale or invented content.
4. One palette, one pairing, one accent, used the same way on every slide.
   Body text contrast is at least 4.5:1.
5. Charts and numbers match the source, with units, and every visual renders.
6. Navigation, the counter, full screen and print (one slide per page) work.
   Speaker notes are hidden and don't print.
7. Tell the user what you assumed, any fact you couldn't confirm, and any
   slide where you cut detail to keep it readable.

## Editing an existing deck

- Preserve its style unless a redesign is asked for.
- Change only the slides in scope. Keep the charts, images, notes and links
  that still matter.
- After the edit, check the slide order, the story, and that nothing stale
  or contradictory is left.
