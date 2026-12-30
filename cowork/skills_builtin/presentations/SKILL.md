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
  counter, full screen, one slide per printed page, hidden speaker notes, the
  catalog of named styles and their fonts, the org's brand, and the design
  rules. Your job is to give it the story, the outline and the direction
  (section 4).
- **PowerPoint (.pptx).** Only when the user names PowerPoint or .pptx, wants
  a file to open in PowerPoint or Keynote, or gives a .pptx to edit or follow
  as a template. Write the file yourself into a `document` artifact, with
  the same story and outline, and the file rules in section 5.
- **Google Slides.** When the user asks for Google Slides, use the
  google-slides skill.
- **A copy of a web presentation.** When the user asks for a PowerPoint or
  Google Slides copy of a web presentation that already exists, it is a copy,
  not a new deck: skip sections 2 to 4 and reproduce the deck as it is, the
  same slides, text, look and speaker notes, as an editable .pptx. Text stays
  text, never a picture of a slide. For Google Slides, upload the .pptx to
  Drive with mimeType `application/vnd.google-apps.presentation`; if that
  fails, deliver the .pptx and say so.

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
- **Live data.** A deck shows numbers as of a moment: they go in with their
  time and source (pass any you already have), and the slide is labelled
  ("NVDA $142.10, as of 14:05 ET, Dec 5, from Yahoo Finance"). A page can't
  call a data service from the browser, so a deck never "updates itself".
  When the user wants numbers that keep updating, say so. Where you can
  build full-stack apps, offer a live dashboard (a full-stack app that polls
  its backend) next to the deck; otherwise, that asking again or a scheduled
  task refreshes the numbers.

Then the arc. For a persuasive deck: framing, problem, insight, evidence,
recommendation, next step. For an informational one: overview, then parts,
then what it means. Every slide moves toward the takeaway; cut slides that don't.

**Write the outline first**, one short block per slide: the claim title,
the layout, the key data points or bullets, and a brief note. Not the final
prose: the generator writes the slide text from it.

```
3. Churn halved after onboarding changed            ← the title is the claim
   layout: big number
   48% → 23% monthly churn, Jan–Jun 2026 (source: billing export)
   note: credit the CS team; the change shipped in March
```

- The title states the slide's point as a claim, in 2-9 words. "Churn halved
  after onboarding changed", not "Churn".
- About 40 words a slide at most; a fuller slide splits in two, and detail
  goes to the notes or an appendix.
- Pick a layout per slide from the content: statement, big number, two
  columns, chart, diagram, image, quote, timeline, comparison, section
  divider. Avoid one bullet layout on every slide.
- Title slide: the title, one line under it, the presenter or date.
- Close on the decision or next step, not "Thank you" or "Questions?" alone.
- Plain words: no "unlock", "seamless", "leverage", "game-changer" and the
  like, no exclamation marks, no emoji bullets.

## 4. Pick the direction, then brief the generator

The look is one **style** from the generator's catalog of named styles
(Swiss, Editorial, Luxury Editorial, Bauhaus, ISOTYPE and many more). The
org's brand, when it has one, reaches the generator on its own: its colours,
type and logo win over the style's, and only the styles the org allows are
offered. A brand, template, colours or style the user named win too.

- **The user named a style, or described a look**: name that style, or the
  one closest to the look.
- **Otherwise, before building**: call `show_style_options` with the deck's
  title and `page_kind: "deck"`. It shows the user a few styles that fit, as
  cards in the chat, already limited to the org's house and allowed styles,
  and their pick (or "Just pick for me") comes back as their next message.
- **When the user asked you to act without questions**: name the style that
  fits the audience and setting, in a line, and go.

Name the look this kind of deck usually gets and say to avoid it: for a
startup pitch, a blue-purple gradient with glowing cards; for a report, a
dashboard grid.

Then call `generate_artifact` with a request that carries:

1. that it is a slide presentation, and the number of slides, each of which
   fits the screen without scrolling;
2. the audience, setting, tone and takeaway;
3. the style by name, and the look to avoid;
4. the outline from section 3, with data, units and sources.

## 5. A .pptx file

You write a .pptx yourself, so the design is yours to apply:

- One palette and one accent, used for the key number and series only; the
  slide is otherwise neutral, text never pure black.
- Fonts that exist on the viewer's machine: Georgia or Cambria for serif
  titles, Aptos, Calibri or Segoe UI for text. Titles 36-44pt, body 18-24pt,
  nothing under 14pt, sentence case.
- Wide, equal margins and one grid on every slide; charts labelled directly
  with units and source; no 3D, gradients, clip art or emoji icons.

## 6. Check before delivering

The generator already checks a web deck in a browser. Look once, and fix
only concrete defects, in one pass: text that overflows or is cut off, a
slide taller than the screen (each slide must fit the window's height, so
nobody scrolls up or down to read it; split a slide that doesn't fit rather
than shrink its text), navigation or print that doesn't work, data that is
wrong or missing, or a placeholder left in. Don't run cosmetic rewrite rounds.
For a .pptx, check each slide's text boxes the same way: at 0.6 × the font
size per character, every text fits its box at the size written in the file. Then tell the user
what you assumed, any fact you couldn't confirm, and where you cut detail.

## Editing an existing deck

- Preserve its style unless a redesign is asked for.
- Change only the slides in scope. Keep the charts, images, notes and links
  that still matter.
- After the edit, check the slide order, the story, and that nothing stale
  or contradictory is left.
