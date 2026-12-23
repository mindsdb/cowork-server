# Shared diagram settings

`contract.json` pins how a doc's Mermaid diagram is drawn in the editor (cowork, `src/renderer/cowork/components/markdown/drawMermaid.js` and `components/doc/DiagramView.jsx`) and on its page (`cowork/docs/diagram.py`):

- `mermaid_version`: the version cowork's `package-lock.json` installs and the page loads. A new version also needs a new `MERMAID_INTEGRITY` in `cowork/docs/diagram.py`;
- `config`: the settings Mermaid gets in both, without `themeVariables`;
- `theme_variables`: the colour token each of Mermaid's theme variables takes. `darkMode` and `fontFamily` are added to them when a diagram is drawn.

cowork keeps a byte-identical copy at `src/renderer/cowork/__fixtures__/docs-diagram/contract.json`. Change both files together and pin the new sha256 in both test files:

- here, `tests/test_docs_diagram.py`;
- in cowork, `components/markdown/drawMermaid.test.js`.
