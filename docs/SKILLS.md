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

The team skill folders are the folders of the source's skills at its applied revision. The server reads the branch from the folder's Git files, and asks Git only when those files name no branch, as in a repository that keeps its refs in the reftable format. Git runs with `GIT_OPTIONAL_LOCKS=0`, so `git status` never rewrites the folder's index. Git never fetches, writes or runs a hook there, and the variables that point Git at another repository, such as `GIT_DIR`, are dropped. When Git can't make one of these reads, the status answers 503 `skill_folder_git_unreadable` with Git's message rather than a clean folder.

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

The server opens the skill folder without following a link and lists it through that opened folder, so a link put in mid-walk adds nothing. After the walk, the folder's path must still name the folder the server opened, the same device and inode. A folder swapped or removed during the walk answers `skill_file_changed`. A read takes its file from the same opened folder, so `files` and `content` always describe one folder. On Windows, which has no folder descriptors, the server pins the folder as the shared no-follow helpers do there: `named_folder` holds the skill folder and each folder above it open, so none of them can be renamed or removed until the read or write ends, and the files and subfolders below the skill folder are reached by their paths.

The Skills Library gives each item an `actionable` flag. It is `false` when a folder on the item's path has a name the server's no-follow folder walk refuses, such as a name with a backslash on macOS or Linux. Agents still run such a skill, but the folder routes answer `skill_file_not_listed` for it and Adapt answers `team_skill_not_found`, so the Skills page offers neither Edit nor Adapt on its row. It is also `false` for a Git URL source's skill at the repository's top level, because Adapt answers `team_skill_not_found` for a skill with no folder of its own.

`PUT /api/v1/coding/skills/library/folder` saves one file. It asks for the window proof. Its body is `{ item_id, path, content, base_sha256 }`, where `base_sha256` is the `sha256` the edit started from. It answers the document of that file built from the bytes it wrote: `content` is the content sent, `sha256` is the hash of its UTF-8 bytes, and the file's entry in `files` takes their size and hash. The server never reads the file again for the answer, so a save someone makes right after the write never shows as the person's own text. The server:

- writes only a file the listing names, so the write never creates or deletes a file;
- lists the skill folder and writes below that same opened folder, opening each folder without following a link;
- replaces the file only while it still holds the bytes `base_sha256` names, comparing them under the write itself;
- writes the UTF-8 bytes of `content` as sent, so CRLF line endings stay, and keeps the file's permission bits and extended attributes;
- runs no `git add`, commit, checkout or any other Git command that writes.

### Refusals

Each refusal answers its code in the `X-MindsHub-Error-Code` header and a sentence in `detail`. The codes live in `cowork/coding/skill_folder_contract.py`.

| Code | Status | When |
|---|---|---|
| `skill_source_not_found` | 404 | No source has that id, as when someone removed the source while the server read it. |
| `skill_source_unavailable` | 409 | The source's clone in Cowork's store is gone, so Cowork can't find the source's team skills. Reconnecting the source in Project settings fixes it. |
| `skill_item_not_found` | 404 | No library item has that id, or the item isn't a team skill. |
| `skill_source_not_folder` | 409 | The source is a Git URL source. |
| `skill_folder_unavailable` | 409 | The folder is gone, holds no `.git` of its own, or its history lacks the source's applied revision, as when someone replaced it with another repository. |
| `skill_folder_unreadable` | 409 | A read of the skill folder, a folder below it or one of its files failed for another reason than nothing being there, such as no permission or an I/O error. The listing never leaves out such a folder or file. The person checks that they can open the folder, then reopens the editor, or saves again for a refused save. |
| `skill_folder_git_unreadable` | 503 | Git couldn't make one of its reads of the folder: the check that the folder holds the applied revision, which the status, the read and the write each make, or one of the status's reads of the checked-out branch, the uncommitted changes, or the source's branch. `detail` holds Git's message, and a later try can succeed. |
| `skill_file_not_listed` | 404 | The path isn't one of the read's files: it leaves the skill folder, is absolute, has a dot segment such as `.git`, or passes through a link. A skill whose path holds a folder name the no-follow walk refuses (`actionable` is `false`) answers it too. |
| `skill_file_changed` | 409 | The file on disk no longer holds the bytes `base_sha256` names, the file went or was replaced by a link since the listing, or the skill folder was swapped during the listing. The file stays as it is. |
| `skill_file_invalid` | 422 | The content isn't UTF-8, holds a NUL, or passes 512,000 bytes. |
| `skill_file_unwritable` | 409 | The folder refused the write: no permission, a read-only volume, or no room left. The file stays as it is, and a later try can save once the person fixes the folder. |

## Adapt a team skill

On the Skills page, Adapt on a skill from a Git URL source makes the person's own copy in Cowork's Skills, under the same name. `POST /api/v1/skills/{name}/adapt` takes the team library item's id as `teamItemId`, and the item's skill must have the name `{name}`. Cowork reads the skill from the source's clone at the revision Apply took, not from a folder, and refuses while the clone is at another revision, as during an Apply. It finds a skill whose file is `SKILL.md` in any case, as discovery does. The copy keeps the team `SKILL.md`'s frontmatter and records `team:<source id>@<applied revision>` as `cowork.adapted_from`, with its form as `cowork.adapted_form`.

A copy takes one of two forms:

- **Full copy.** The copy holds the person's whole text and every file of the team skill's folder. It also keeps the [steps](../FACTORY.md#steps-a-skill-declares) that the team skill declares in `cowork.steps`, as they stand at that revision. It shows "Update available" once Apply takes a newer revision. Review the update shows the change to the team's `SKILL.md`, and Keep mine records the new revision.
- **Start from the team's version.** The body begins with "Follow `replaced/team.md`, with these changes:" and lists only the person's changes. It is only for a team skill that claims a Factory skill's name, with `cowork.builtin` set to that name, because only Factory's bundle puts the team's `SKILL.md` beside the copy as `replaced/team.md`. Any other name takes the full copy only. This form leaves out the team skill's `cowork.steps`, and a kind's steps for its stages, and inherits them, so a stop the team adds later reaches the copy once Apply takes that revision.

In either form, steps that the person enters in the **Steps** field take the place of the team's. With **Use inherited steps** cleared, an empty field selects Factory's own steps.

### What a full copy takes

A full copy takes every file the Factory bundle's own copy of a team's skill takes (`skill_folder_files` in `cowork/coding/skill_layers.py`), binary files included. A file with an executable bit keeps it. The copy leaves out:

- links and anything that is neither a folder nor a regular file;
- any path with a part that starts with `.`;
- a subfolder that holds a Factory `SKILL.md`;
- `stats.json`, which Cowork's Skills store keeps beside each skill for its own counts.

The server opens the team skill's folder without following a link and reads each file through it. Before Adapt writes the copy's files, it removes every entry of the store's folder except its `SKILL.md` and `stats.json`, so a copy over a Factory built-in keeps none of the built-in's other files and the folder holds exactly the copy. A team skill past 8 MB, counting its `SKILL.md`, or with more than 256 files beside its `SKILL.md`, refuses with `team_skill_too_large`, and nothing is written. A copy never leaves out a file it can't take: a file whose name the store's no-follow write refuses, such as one with a backslash on macOS or Linux, refuses the whole copy with `team_skill_invalid`, which names the file, and nothing is written.

### Refusals

Each refusal of a team skill's copy answers its code in the `X-MindsHub-Error-Code` header and a sentence in `detail`. The codes live in `AdaptRefusal` in `cowork/services/skill_adaptation.py`. Keep mine and Review the update answer the same codes for a copy of a team skill.

| Code | Status | When |
|---|---|---|
| `adapt_form_unavailable` | 422 | A version that starts from the team's text for a team skill that claims no Factory name. `detail` holds the code too. |
| `team_skill_mismatch` | 422 | The team item's skill has another name than the one in the path. |
| `team_name_unusable` | 422 | The team skill's name is one no skill in Skills may take, such as one with `_` or capitals. |
| `team_skill_not_found` | 404 | No team skill in the Skills Library has that item id, the skill sits at the repository's top level, or its path holds a folder name the no-follow walk refuses (`actionable` is `false` for both). Keep mine and Review the update answer 409 when the source no longer holds the skill. |
| `team_skill_unavailable` | 409, 503 | 409 when the source's clone is gone. 503 while the clone is at another revision than the applied one, or when the source catalog or the skill's folder can't be read. A later try can succeed. |
| `team_skill_invalid` | 422 | The team's `SKILL.md` isn't text Cowork can read, or has no frontmatter. A full copy also answers it when the team skill's folder holds a file whose name the store's no-follow write refuses, such as one with a backslash on macOS or Linux, and `detail` names that file. |
| `team_skill_too_large` | 422 | The team skill's folder is past 8 MB or 256 files beside its `SKILL.md`. |
| `skill_name_taken` | 409 | Skills already holds a skill under the name: the person's own, their version of the Factory built-in, or one someone shares with them. |

### Where the copy runs

The copy replaces the team's skill in Factory agents of a Project that switches that skill on, as the person's own skills outrank team skills there. A plain Code task in such a Project loads the copy in place of the team's skill too, when the copy is on, reaches the Project, and claims no Factory name. Turned off, the copy leaves the name to the team's skill again.

Code mode's Skills Library (`GET /api/v1/coding/skills/library?projectId=<id>`) lists what a Code task in that Project loads. Where the task loads the copy, the copy is the item in effect, with the id `adapted:<name>`, origin `personal` and source "Yours", and the team's item sits in its `supersedes`. `GET /api/v1/coding/skills/library/content?itemId=adapted:<name>` reads the copy's files. With no Project picked, nothing is in effect, and the team's item is listed as it is.
