# Shared doc themes

`doc_themes.json` pins what a doc's appearance theme holds and how it is drawn, shared by the server (`cowork/docs/theme.py`, the page in `cowork/docs/render.py`, the saved themes in `cowork/services/doc_themes.py`) and the editor (cowork, `docTheme.js` and the `.doc-themed` wrapper):

- `builtins`: the three built-in themes, in the order the appearance bar shows them. Default follows the app's colours (`text` and `background` both `null`);
- `fonts`, `tabs`, `pageWidth`: the values a theme takes. `pageWidth` is a whole number of pixels from `min` to `max`, or `full` (0);
- `widthPresets`: the page widths the appearance bar offers; any other valid width is kept and shows no preset;
- `name`: the longest name, and the names no saved theme may take: the built-in ones, and Custom, which the editor gives a changed built-in theme (compared by name key);
- `savedThemesLimit`: how many themes one person may save;
- `nameKey`: how two names are compared, with cases both sides agree on. The cases leave out letters whose case folds differently in the two languages (such as `ß`); there the server's key decides;
- `scheme`: which scheme palette (tones, accents, code colours) a theme with colours takes, with cases;
- `tokens`: `mix` is each colour token's share of the text colour mixed into the background, keyed by the editor's token name; `page` names the page's tokens (`render.PAGE_TOKEN_MIX`) that take the same value. Tokens missing from `page` exist in the editor only.

cowork keeps a byte-identical copy at `src/renderer/cowork/__fixtures__/doc-themes/doc_themes.json`. Change both files together and pin the new sha256 in both test files:

- here, `tests/test_docs_theme.py` (and `tests/test_docs_page_theme.py` reads its `tokens`);
- in cowork, `docTheme.test.js`.
