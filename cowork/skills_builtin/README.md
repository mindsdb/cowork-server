# Builtin skills

Skills shipped with cowork and seeded into the canonical skills store. Desktop
uses `COWORK_SKILLS_DIR` (default `~/.cowork/skills`); org mode lazily seeds each
organization's `<shared>/<org_id>/skills` store on its first read or turn.

Layout — one folder per skill, each holding only a `SKILL.md` (a test enforces
it: an update replaces that one file atomically):

    skills_builtin/
      my-skill/
        SKILL.md

Seeding is versioned by `BUILTIN_SKILLS_VERSION`:

- Desktop stores the version in the `Setting` sentinel `_builtin_skills_set`.
- Org mode stores it beside that organization's skills in `.builtins_seeded`,
  so a lost durable volume reseeds instead of being masked by a surviving DB
  row.
- Seeding runs only when the stored version < `BUILTIN_SKILLS_VERSION`.
- A builtin the store lacks is copied only if it is new since the store's
  version, so a builtin someone deleted stays deleted.
- A builtin the store has is replaced only when its files are exactly a version
  we shipped (`shipped.json`). Anton's `stats.json` sidecar and dot-files such as
  Finder's `.DS_Store` or an interrupted save's temp are ignored and kept. For a
  Factory built-in, `shipped.json` also lists each version's skill without the
  store's bookkeeping (`enabled`, `projects`, `display_name`, `created_at` and
  `updated_at`), so a copy that a switch or a Projects pick rewrote is updated
  too, and keeps that bookkeeping. A copy someone edited, or one holding a link,
  is left as it is. The update
  writes the new text beside `SKILL.md` and renames it over the old one, so a
  copy is never missing or half written. A file that can't be replaced (a
  Windows lock, say) is logged and skipped, and retried at the next version
  bump; it never stops Desktop from starting.
- To ship a new or changed builtin, in this order:
  1. Bump `BUILTIN_SKILLS_VERSION` (`CODE_BUILTIN_SKILLS_VERSION` for a Code
     skill). A store already at the old version would never see the change.
  2. Edit or add the skill here.
  3. Run `python scripts/builtin_skills_shipped.py` in a full clone (it reads
     git history). It refuses a new or changed builtin until the version is
     bumped, and records a new one as introduced in the bumped version.
  `test_every_packaged_builtin_is_in_the_shipped_list` fails if a builtin was
  edited without running the script, and CI runs the script's `--check`: a
  pull request against its base branch, a push against the commit before it.
  The check collects shipped versions from the branch's own history only, so
  a version that only another branch holds, such as staging's unreleased
  edits on `main`, never fails it. For a pull request that changes a builtin
  or a version constant, the required `migration-freshness` check also runs
  it, against the tip of the base branch, so a refusal there blocks the merge. If the base already
  records your version, because another pull request bumped to it first,
  raise the version above the one the refusal names and run the script again.

On desktop, seeded copies remain ordinary editable/deletable file-backed skills.
In org mode, packaged slugs are reserved and immutable for members, admins, and
owners. This is enforced from the packaged slug catalogue rather than mutable
frontmatter, so editing a copied `SKILL.md` cannot turn a builtin into a custom
skill. Project-rename link repair is the sole system consistency path that may
rewrite a packaged copy; it does not transfer authorship or record a skill edit.

Factory work-item skills carry a per-skill `metadata.version` and a `cowork.builtin` metadata field identifying their packaged origin. A renamed personal copy identifies its origin with the same field. A kind names its agents in `cowork.agents`; roles list shared dependencies in `cowork.requires`. The general Skills library lists these files. Ordinary chats and tasks started with Code’s New task exclude Factory skills. A Code fork copies its parent’s pinned skill snapshot. A fork of a Factory task therefore keeps that task’s skills and runs without Factory ownership or tools. Hosted Claude and Factory Codex load only the starter skills selected for their role and work kind. Each agent's start line names its kind skill and its agent skill, by slug for Codex and under the `cowork-factory:` plugin prefix for Claude Code (`skills_instruction` in `cowork/factory/starter_skills.py`). Start work saves its draft, opens a sign-off with `step_done`, and ends its turn. The person's decision opens the next prompt or offers a new attempt with their note.

The agent skills carry neither the shared opening paragraphs nor a closing hand-off paragraph. Each agent's launch text opens with a frame from `cowork/factory/launch_frame.py` that carries them: the agent's stops, its hand-off and the `mail_send` rule ([Launch frames](../../FACTORY.md#launch-frames)). Each step id an agent skill writes beside a step must match the sidecar's step table in `cowork/factory/handoffs.py`, and a contract test checks it.

`findings-format` sets the shape of every Factory findings page and states the parse rule for its "Needs your word" section: the section's heading, its item and answer-line syntax, and that nothing inside a code fence counts. The rule's sample pages live outside this folder, in `tests/factory/fixtures/findings_pages/`, beside `tests/factory/test_findings_format_skill.py`. The first line of each page lists the keys it holds open and closed, and the section's parser runs its tests over them. The skill's own examples of the section must match `open_items.md` and `answered_item.md` word for word.

In a partitioned store, a custom skill can predate a built-in with the same name. Seeding preserves the user's files and existing grants. Members can still use an ordinary skill shared with them, and an authorized owner or administrator can change or revoke those grants. The content under the reserved name stays read-only. Its owner can copy it to a new name for further edits. The organization catalog exposes the shipped starter separately as `cowork-factory:<slug>`. Where the server serves no single user, Factory launches read the operator's managed skills, where a managed folder is allowed (org tenancy refuses one), and the shipped starter, never a user's store. On the desktop, a skill in the folder of a Factory name that claims the name in `cowork.builtin` replaces the starter, whether it is the operator's managed skill, the user's own, or a team's Git skill source switched on for the work item's Project, and they win in that order ([Go check](../../FACTORY.md#launching-claude-code-from-a-go)).
