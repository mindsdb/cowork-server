# build-html-dashboard: what the skill describes

For maintainers. This is the copy Cowork uses everywhere: it is read before the
one anton still ships. Only `SKILL.md` is loaded into the model's context.

The skill tells the agent how to write a page by hand. Most of its rules restate
what anton checks or gives its own page generator, so re-check it when anton is
updated and one of these changed:

- the HOST CONTRACT items: the frontend contract in
  `anton/core/tools/generate_artifact/prompts.py` and the checks in `verifiers.py`
- the view helper (`defineView`, `runView`), word for word: `VIEW_HELPER_JS` in
  the same `prompts.py`
- the library versions: `_DESIGN_RULES` there and `anton/core/artifacts/geography_guidance.py`
- the line for a deployment with no browser check: `_NO_PAGE_CHECK` in
  `anton/core/tools/tool_handlers.py`

The library addresses are written out here, because anton fills its
`{library_base}` placeholders only in its own copy. They follow
`cowork/preview_policy.py`: a host added there has to be named here too.

anton's prompts name the skill, and so does `inline-pages`, so the name must stay
`build-html-dashboard`.
