# Code mode skills

## Team skill folders

A team Git skill source comes from a Git repository. The Skills Library (`GET /api/v1/coding/skills/library`) lists each source with a `kind`:

- `folder`: the source was added from a Git folder on this computer, such as `/Users/me/team-skills`.
- `git`: the source was added from a Git URL, such as an HTTPS or SSH remote.

The server computes `kind` from the source's repository each time it lists the source, and stores nothing new.

Agents never read a source's folder. The Skills Library clones every source into Cowork's store, and each agent runs the clone at the source's applied revision. A team skill's file therefore reaches agents in three steps: someone edits it in the folder, commits it on the source's branch, and refreshes and applies the source in the Skills Library.

### Two states

A folder source can be in two states, and agents keep running the applied revision in both:

- **Edits not committed.** A file under one of the source's team skill folders has staged, unstaged or untracked changes.
- **Update available.** The source's branch in the folder names another commit than the source's applied revision.

When the folder has another branch checked out than the source's branch, an edit still saves, and Apply still takes commits on the source's branch only.

### Folder status

`GET /api/v1/coding/skills/sources/{source_id}/folder` answers a folder source's state:

| Field | Meaning |
|---|---|
| `source_id` | The source. |
| `branch` | The folder's checked-out branch, or `null` when its HEAD is detached. |
| `on_source_branch` | Whether `branch` is the source's branch. |
| `uncommitted` | The repository-relative paths with staged, unstaged or untracked changes under the source's team skill folders, sorted, at most 50. |
| `uncommitted_count` | How many such paths there are, before the cap. |
| `unapplied_commit` | Whether the source's branch in the folder names another commit than the source's applied revision. A branch the folder no longer holds names none. |

The team skill folders are the folders of the source's skills at its applied revision. The server reads the branch from the folder's Git files, and asks Git only when those files name no branch, as in a repository that keeps its refs in the reftable format. Git runs with `GIT_OPTIONAL_LOCKS=0`, so `git status` never rewrites the folder's index. Git never fetches, writes or runs a hook there, and the variables that point Git at another repository, such as `GIT_DIR`, are dropped. When Git can't make one of these reads, the status answers 409 with Git's message rather than a clean folder.

### Read and write a team skill's files

A team skill is a library item with `origin` `team` and `kind` `skill`. Its folder is the folder that holds its `SKILL.md`.

`GET /api/v1/coding/skills/library/folder?itemId=<id>&path=<path>` reads one file of a team skill from the folder's working tree, not from the clone. `path` is relative to the skill folder and defaults to the skill's `SKILL.md`. The answer holds:

| Field | Meaning |
|---|---|
| `item_id`, `source_id` | The item and its source. |
| `skill_path` | The skill folder, relative to the repository's top level. |
| `files` | Every editable file in the skill folder, each with its `path`, `size` and `sha256`. |
| `selected_path` | The file read, relative to the skill folder. |
| `content` | The file's text. |
| `sha256` | The hex SHA-256 of the file's bytes as read. |

The editable files follow the Skills Library's preview rules: no links, no path with a part that starts with `.`, no `stats.json`, only UTF-8 text with no NUL, at most 512,000 bytes each and at most 100 files.

`PUT /api/v1/coding/skills/library/folder` saves one file. It asks for the window proof. Its body is `{ item_id, path, content, base_sha256 }`, where `base_sha256` is the `sha256` the edit started from, and it answers the read of that file after the save. The server:

- writes only a file the read lists, so the write never creates or deletes a file;
- opens each folder below the source's folder without following a link;
- replaces the file only while it still holds the bytes `base_sha256` names, comparing them under the write itself;
- writes the UTF-8 bytes of `content` as sent, so CRLF line endings stay, and keeps the file's permission bits and extended attributes;
- runs no `git add`, commit, checkout or any other Git command that writes.

### Refusals

Each refusal answers its code in the `X-MindsHub-Error-Code` header and a sentence in `detail`. The codes live in `cowork/coding/skill_folder_contract.py`.

| Code | Status | When |
|---|---|---|
| `skill_source_not_found` | 404 | No source has that id. |
| `skill_item_not_found` | 404 | No library item has that id, or the item isn't a team skill. |
| `skill_source_not_folder` | 409 | The source is a Git URL source. |
| `skill_folder_unavailable` | 409 | The folder is gone, holds no `.git` of its own, or its history lacks the source's applied revision, as when someone replaced it with another repository. |
| `skill_file_not_listed` | 404 | The path isn't one of the read's files: it leaves the skill folder, is absolute, has a dot segment such as `.git`, or passes through a link. |
| `skill_file_changed` | 409 | The file on disk no longer holds the bytes `base_sha256` names. The file stays as it is. |
| `skill_file_invalid` | 422 | The content isn't UTF-8, holds a NUL, or passes 512,000 bytes. |
