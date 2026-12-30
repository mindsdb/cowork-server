# Shared diagram settings

`contract.json` pins how a doc's Mermaid diagram is drawn in the editor (cowork, `src/renderer/cowork/components/markdown/drawMermaid.js` and `components/doc/DiagramView.jsx`) and on its page (`cowork/docs/diagram.py`):

- `mermaid_version`: the version cowork's `package-lock.json` installs and the page loads. A new version also needs a new `MERMAID_INTEGRITY` in `cowork/docs/diagram.py`;
- `config`: the settings Mermaid gets in both, without `themeVariables`;
- `theme_variables`: what each of Mermaid's theme variables takes: a colour token, a `color-mix()` of tokens, a list of tokens, or a value of Mermaid's own. `darkMode` and `fontFamily` are added to them when a diagram is drawn;
- `series` and `tones`: the values of the chart colours and of the colour names (fill, then border and text) in light and dark. The tones' tokens are named differently: `--tone-green-bg` and `--tone-green-ink` in cowork, `--green-bg` and `--green` on the page;
- `classdef_types`: Mermaid's ids of the diagrams that can use a colour name as a class;
- `name_cases`: sources, and the names that get a `classDef` line when each is drawn. `fill_to` pads the source with `x` to that length.

cowork keeps a byte-identical copy at `src/renderer/cowork/__fixtures__/docs-diagram/contract.json`. Change both files together and pin the new sha256 in both test files:

- here, `tests/test_docs_diagram.py`;
- in cowork, `components/markdown/drawMermaid.test.js`.
