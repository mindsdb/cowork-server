# inline-pages: what the skill describes

For maintainers. This is the copy Cowork uses everywhere: it is read before the
one anton still ships. Only `SKILL.md` is loaded into the model's context.

The skill tells the agent how Cowork shows a page inside a chat reply. Re-check
it when changing:

- the theme, the `--host-*` tokens and the controls' base styles:
  `cowork/services/preview_shim.js`, and the values the app sends
  (`previewThemeVars` in cowork)
- `window.anton` and the capture of form controls:
  `cowork/services/preview_shim.js`
- the 32 KB state limit and `state.json`: `useInlineArtifactState.js` in cowork
- the frame's height: `ArtifactInlinePreview.jsx` in cowork

NO NETWORK is a rule for the page, stricter than what the preview blocks: the
draft host (`cowork/draft_host/app.py`) allows some data hosts.

anton shows the skill only where the host sets `inline_visuals`, by its name, so
the name must stay `inline-pages`. It builds on anton's `build-html-dashboard`
and names its view helper (`defineView`, `runView`).
