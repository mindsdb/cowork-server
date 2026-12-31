# Docs: structured document artifacts

A doc is a living document the agent and the person write together. It opens beside the chat. The agent writes it section by section while the person watches, and the person types in it, picks statuses in its tables, and selects a passage to ask the agent to change. It is modelled on Claude's Docs artifacts.

The code is in `cowork/docs/`, the agent tools are in `cowork/harnesses/anton_harness/doc_tools.py`, and the HTTP API is in `cowork/api/v1/endpoints/docs.py`. The renderer side lives in the cowork repo under `src/renderer/cowork/components/doc/`.

The modules depend in one direction, each on those above it:

| Module | What it holds |
| --- | --- |
| `theme` | A doc's appearance theme: its values, the one validator and its colour scheme |
| `model` | The doc shape, validation and limits |
| `markdown` | The Markdown dialect the agent writes, both ways |
| `ops` | The atomic edit operations |
| `undo` | What puts back one of the person's writes |
| `changes` | What changed between two versions, in one line |
| `render` | The agent's outline and full views, the page (`doc.html`) and export markup |
| `diagram` | Which blocks are Mermaid diagrams, and the script that draws them on the page |
| `store` | The doc file in its artifact folder: the lock, atomic writes, one kept version per editing session |
| `hub` | In-process fan-out of changes to the editors and chats watching, and the hand-off to `relay` |
| `relay` | Hub events between replicas over Redis pub/sub (`cowork:docs:<topic>`), only on the `redis` stream backend |
| `writer` | One writer per doc and process: edits gathered into batches, the page rendered once they pause |
| `applied` | Which edit of each client the doc file already holds |
| `images` | Images on this computer, kept beside the doc |
| `sharing` | Which docs are shared |
| `service` | Create, the change a set of ops makes, the page, and the events (`announce_doc`, `announce_in_chat`) |
| `history` | The versions listed and described, and restoring one |
| `republish` | A shared page following its edits |
| `sync` | What follows a batch of writes (announce, republish), and catching shared docs up at startup |
| `prompt`, `export` | What the agent is told; downloads |

The package uses the services; they never import its behaviour, and know a doc only by its files (`store`'s names).

## The format

```json
{"schema": "cowork.doc/1", "id": "<artifact id>", "title": "…", "rev": 7,
 "tabs": [{"id": "t_…", "title": "…", "blocks": [{"id": "b_…", "type": "paragraph", "v": 7, "by": "agent", "text": "…"}]}]}
```

Block types:

| Group | Types |
| --- | --- |
| Text | `paragraph`, `heading` (`level` 1–3), `bullet`, `numbered`, `task` (`done`), `quote`, `callout` (`tone`, `title`) |
| Code | `code` (a Mermaid diagram when its `language` is `mermaid`) |
| Data | `table`, `chart`, `metrics` |
| Other | `image`, `divider`, `pending` |

- `table`: columns of kind `text`, `number`, `status` or `date`, and rows whose cells are keyed by column id. A date column's cells are ISO (`YYYY-MM-DD`): a whole date written out ("November 4, 2026") is stored as ISO wherever it comes from (`model.to_iso_date`, the editor's `toIsoDate`), so the column sorts by date and the editor's date picker reads it.
- `chart`: `bar`, `hbar`, `stacked`, `line`, `area` or `donut`, drawn from a table `source` or from inline `x`/`series`.
- `code` in the `mermaid` language shows as a diagram. The app draws it itself; the page fetches Mermaid from jsDelivr, pinned by version and hash, after its `load` event and only when the doc has a diagram, and runs it in a sandboxed frame of its own (no `allow-same-origin`, a policy that runs only that exact file and fetches nothing), one frame per drawing pass; it gets each SVG back as text and shows it as an image. Word, PDF and Markdown keep the source. The page and the app draw with the same settings (`cowork.docs.diagram` and cowork's `components/markdown/drawMermaid.js`); `tests/fixtures/docs_diagram/contract.json` pins both. A source sets its own colours with Mermaid's syntax; `green`, `red`, `yellow`, `blue`, `purple` and `gray` used as a class get the page's tones, through `classDef` lines added when it is drawn and never stored.
- `image`: `src` is a web address, a `data:` image or a file beside the doc (`images/…`), never a path elsewhere on the machine.
- `pending`: a placeholder the agent fills later.
- Inline text is the Markdown subset the agent writes, plus the chips `{{date:YYYY-MM-DD}}` and `{{status:Label}}`.

Each block's `v` is the rev that last changed it, and `by` who changed it.

## Edit operations

`ops.apply_ops` is atomic: every op lands or none does. A refusal names the op by index and says how to fix it.

| Ops | Applies to |
| --- | --- |
| `insert`, `replace`, `update`, `edit_text`, `delete`, `move` | Blocks |
| `update_cell`, `add_rows`, `delete_rows`, `add_column`, `update_column`, `delete_column`, `sort_rows` | Tables |
| `add_tab`, `rename_tab`, `delete_tab`, `move_tab`, `rename_doc` | Tabs and the doc |
| `set_theme` | The doc's appearance (`{theme}`, or `null` for the default look). The person's alone: an agent call is refused as an unknown op, and the agent's tool schema and refusals never name it |

Positions are `start`, `end`, `{after}`, `{before}` and `{end_of_section: heading id}`.

An edit that passes `if_rev` is refused as `stale` when a block it touches moved on after that rev, unless the change was made earlier in the same call. That rule lets an agent edit and a person's typing coexist without silent overwrites.

The person's ops (`by: "user"`) are taken as sent: an empty text empties a block. The agent's are sifted for the blanks models fill into every field they are offered. A chart the agent writes with its own copy of a table's numbers is pointed at that table (`ops.link_inline_charts`), so the numbers live in one place.

No write takes a chart's data away. When a write deletes the table a chart draws from, its label column or all its value columns, the chart keeps what it last drew as its own `x` and `series` and loses its `source` (`ops._repair_chart_sources`); undo links it back. It moves to another table with the same columns instead when that table is new in the write or holds the same data, and, for the agent's writes, whatever it holds.

`undo.undo_ops` gives the ops that put back what one write changed, from the doc just before and after it, and nothing else: another writer's change in between is never part of them. An undo is a write like any other, so its own undo is the redo.

## Storage

A doc is an ordinary anton artifact folder:

```
<project>/.anton/artifacts/<slug>/
  metadata.json            type "document", primary "doc.cdoc.json"
  doc.cdoc.json            the doc (schema cowork.doc/1)
  doc.html                 its page, rendered once the edits pause (what sharing publishes)
  .revisions/doc-history/  kept versions, index.json, and open.json (the session writing now)
```

The artifacts library, cards, provenance and delete therefore work unchanged. `card_for_folder` marks the card `kind: "Doc"` and `format: "doc"`, which is how the renderer knows to open the doc editor.

## One write path

Both the agent and the editor send their edits to the doc's writer, `cowork.docs.writer.submit`: one per doc and process. It takes what has gathered, up to 100 edits and one second of work, applies it in order through `cowork.docs.store.mutate_batch`, writes the file once and answers each edit. Each edit gets its own rev, and a refused one leaves the others as they are. Then it rests 75 ms if more is waiting, so another replica can take the lock. An edit taken is written even when its sender goes away; more than 500 waiting answers `busy`. A shutdown writes what is queued within two seconds and answers the rest `busy`.

The write path:

- serialises writers of one doc on its lock, which holds across processes too (the artifact's `.revisions/.lock`), so two replicas serving one shared tree never write the same rev;
- keeps one version per editing session: when a session ends, the doc as it left it is kept. A session is one reply of the agent's (`turn`, which the doc tools name per turn), or a stretch of people's typing that ends after a five-minute pause, after thirty minutes, or when a new reply of the agent's writes. A reply starts a session with its first write only: when people type while the agent works, its later writes join their session, which then has `agent: true`. `people` lists the ids of those who typed, never the person whose agent wrote. The newest 100 are kept, and only as many as fit in 50 MB, always at least one;
- writes nothing when the lock was taken over meanwhile (a pause past its 30 seconds): the edits answer `busy`;
- keeps, in the doc file's `applied` field, the number of the last edit of the 50 newest clients, so an edit sent twice lands once. A client is kept there as a digest, so the file names no one, and the docs API, its events, the kept versions, exports and the agent's reads leave the field out;
- for the person's writes, answers `undo`, the ops that put that write back, worked out under the same lock. It is left out when a later edit of someone else in the same batch changed the same blocks.

With `COWORK_DOC_COEDIT` on, several people edit one doc at once:

- An editor numbers its edits (`seq`) and names the doc each was made on: its rev and its file's hash. Text is sent as what was typed (`text`, `split`, `merge`), not as whole blocks.
- `cowork.docs.changelog` keeps the edits of the last hour per doc, 2000 batches and 4 MB at most: in Redis (`cowork:doclog:<topic>`) where replicas share it, otherwise in memory. Each batch names the file's hash before and after it, so batches form a chain, and a chain that doesn't end at the file is not used.
- An edit made on an older doc is carried over the edits applied since (`cowork.docs.rebase`, `cowork.docs.steps`). Two people's text in one block both stay; of two writes of one cell, or of one property such as a chart's data or the tiles of a metrics block, the later stays. An edit that would wipe out someone's text otherwise is refused: `gone` (the block was deleted), `changed` (someone changed the block it deletes or replaces) or `reload` (the log doesn't reach back that far, or there is too much to carry the edit over).
- An editor that names no base is an older one, and its whole-block write is refused as `stale` when someone else changed that block in the last ten seconds.
- Losing the log loses no text. While Redis doesn't answer, edits of the newest doc are saved and older ones answer `busy`; the log takes at most a second of one hold of the lock.

Editors that edit together do it over the realtime WebSocket (`cowork.docs.live`), one connection for all their docs:

- `POST …/live` checks the caller's rights and answers a token. It opens this doc, once, within 60 seconds, on a connection of the same person.
- The connection sends `doc.open` `{doc, clientId, rev, hash, token}` with the state the editor has and hears `doc.opened` `{projectId, clientId, canEdit, expiresIn, lastSeq, batches}`, or `reload: true` in place of `batches`. A subscription lasts two minutes, and `doc.open` with a new token renews it. A right taken away may so work for three minutes more: the token's one and these two. Edits go to the doc's owner and, in an organization, to whoever its sharing gives the `editor` role, as long as they see its project (`cowork.docs.access`); the history stays the owner's. An edit is sent only after `doc.opened`; before it there is no subscription.
- An edit is `doc.ops` `{doc, seq, baseRev, baseHash, tab, ops}`. A saved one comes back in `doc.changes` `{batches}` with `own`, `seq` and `undo`; a refused one as `doc.refused` `{seq, code, message}`; besides the codes below, `forbidden`, `rate_limited` and `failed` (the server's own trouble: send it again). One that was taken is saved even when the connection ends before the answer: the next `doc.opened` names it in `lastSeq`.
- Each subscription reads the log on from the state its editor has, so everyone hears every batch once and in order, whichever replica wrote it. The hub and the relay only say that there is something new; the file's mtime, looked at every 2 s, makes up for a signal that was lost. A file that two looks in a row find elsewhere than where the log ends is the doc: the log's batches count no more until a new one comes.
- A client that reads slowly holds up its own subscription only: `cowork.realtime.protocol` makes a send wait for it, and the subscription reads the log on afterwards.
- A batch may come twice, in `doc.changes` and again in the `doc.opened` of a renewal: the editor passes over one that is not newer than what it has. Only the first carries `undo`.
- When the log can't tell how the doc got where it is, the editor hears `doc.reload` once and nothing more until it has read the doc and sent `doc.open` with the new state; that needs no token while the subscription lasts. An edit too long for the log is `{"reload": true}` in its batch: the editor reads the doc again too, but the batches after it keep coming.
- After `doc.closed` `{reason}` nothing more comes of that doc until it is opened again, a renewal that fails included: `expired`, `gone`, `token`, `off`, `busy`, `failed`, `rate_limited`, `too_many`, `bad_message`, or the code of a doc that can't be read (`bad_doc`, `too_big`). `doc.published` says the shared page changed. `doc.close` leaves a doc.
- `doc.cursor` `{doc, cursor}` says where the editor's caret is: `{rev, block, field, anchor, head}`, offsets in the text `field` (`text` or `title`) had in the doc of `rev`, without a field the block as a whole, or null. `doc.lock` `{doc, blocks}` names all the blocks its agent has in hand (`Edit with agent`), none to let go of them. Neither is answered, and 20 a second are taken. Everyone in the doc hears `doc.presence` `{people}`, at most ten times a second: each `{id, userId, cursor, locked}` who may edit, but the person themselves, and `name` where no directory has it. Readers hear it and aren't named in it. Whoever leaves goes with their caret and locks, and an editor (`clientId`) that comes back on another connection takes the place of the one before; the locks only tell the editors' pages, and `if_rev` is what keeps the agent off a person's text.
- Presence (`cowork.docs.live.presence`) is kept in memory. Each replica tells the others the whole of its own over the hub's `live:` topic and the relay, after a change and every 15 s, and is forgotten after 40 to 55 s of silence.
- A connection may send 20 doc messages a second besides and have 16 docs open. One doc has one subscription on a connection, so one `clientId`: opening it with another one takes the first one's place.

With it off there is no log, and an edit that names its base is taken only when that base is the newest doc.

Then `cowork.docs.sync.after_batch` announces the batch on the in-process hub (`cowork.docs.hub`), one event to the editors and one per edit to the chats, and for a shared doc schedules its republish. The editors' event names a `clientId` only when the whole batch is that client's.

`doc.html`, the page a doc is shared as, is rendered a second after the last edit and at least every five seconds while they go on. Every publish renders it first (only the owner's change of who may open the link goes out with the page as it is when the doc's lock stays busy), and opening a doc whose page is older than its file has it rendered again.

Where replicas share Redis (`COWORK_STREAM_BACKEND=redis`), `cowork.docs.relay` also carries each event to the other replicas, without the doc. There an editor's stream reads the doc from the file and sends it as `doc.updated`, with the writer's `clientId`, only when the doc read is exactly that write's rev; a newer or older read is left to the nudge of that rev or to the mtime poll. A conversation's event reaches its chat and the replay as it is. A message lost to Redis costs latency only: a doc stream also polls the file's mtime every 2 s.

Every write lands at once, like a Google Doc's: there is no save step and no versions to manage.

## HTTP API

Everything is under `/api/v1/docs` and addressed like the artifact workspace routes. Reads need review access. Edits and images need `artifact.manage` and the doc to be yours or shared with you as an editor.

| Method | Path | What |
| --- | --- | --- |
| POST | `/` | Create a doc the person starts: `{projectId, title, markdown?}` |
| GET | `/{project}/{artifact}?clientId=` | `{doc, card, capabilities, originConversationId}`; the card (with the share's access) for the owner only. `capabilities.themes` says this server keeps a doc's theme. With `clientId` also `hash`, `lastSeq` (that client's last edit in the doc) and `evictedRev`. |
| POST | `/{project}/{artifact}/ops` | `{ops, tab?, ifRev?, clientId?}` → `{doc, rev, results, touched, removed, unlinked, undo}`; 409 for `stale`. `unlinked` lists the charts that kept their data without their table. The editor's Cmd+Z sends `undo` back. |
| POST | `/{project}/{artifact}/ops` | The same with `seq`, `baseRev`, `baseHash` and `clientId`: `{coedit, lastSeq, batches, undo}`, the batches applied since that base with this edit in them, or `reload: true` in place of `batches`; 409 for `gone`, `changed`, `reload`, `stale` and `unknown` |
| GET | `/{project}/{artifact}/changes?clientId=&rev=&hash=` | What was applied since that state: `{coedit, canEdit, lastSeq, batches}`, or `reload: true` in place of `batches`. The caller's own edits carry `own` and `seq`; nobody else's ids are in it. |
| POST | `/{project}/{artifact}/live` | `{coedit, canEdit, token}`: a one-time token that opens the doc on the caller's realtime connection. `{coedit: false}` where editing together is off, or can't work: no WebSocket, or replicas without the relay. |
| POST | `/{project}/{artifact}/images` | An image's bytes (PNG, JPEG, GIF or WebP, 10 MB at most), kept beside the doc as `images/<hash>.<ext>` → `{src}`, for the editor's next insert |
| GET | `/{project}/{artifact}/events` | SSE `doc.updated` with the doc. Hears other replicas' writes through the relay, and catches writes no hub announced by watching the file. |
| GET | `/{project}/{artifact}/export?format=md\|html\|docx\|pdf` | Download. Word and PDF are made as an artifact's export makes them (the fetch-free inliner, the Word writer, and for PDF the render service a deployment configures); the read's `capabilities.exportFormats` says which this deployment offers. They carry images beside the doc; a web image is left out, never fetched. |
| GET | `/events?conversation_id=` | SSE `doc.created` / `doc.updated` for docs the agent touches in that conversation |

A person's saved themes are under `/api/v1/doc-themes`, each person's own in every mode (`cowork/services/doc_themes.py`): `GET /` lists them oldest first; `POST /` saves `{name, font, text, background, pageWidth, tabs}` → 201; `PUT /{id}` overwrites one with the same body → 200; `DELETE /{id}` → 204. A refusal answers `detail: {code, message}`, and the editor translates `code`: `invalid_theme` (422, the validator's message), `name_reserved` (409, Default, Light, Dark or Custom, the name the editor gives a changed built-in theme), `name_taken` (409, a name another of the person's themes uses in any case), `limit_reached` (409, 50 themes), `not_found` (404, also for another person's theme) and `no_person` (403, a scope with no person, which also lists none). A body that is not a JSON object gets FastAPI's own 422. The writes need the window proof. A doc keeps its own copy of a theme's values, so overwriting or deleting a saved theme changes no doc.

`POST /api/v1/responses` takes three optional fields:

- `docs: true`: the client shows docs, so the agent may write them. Without it (or one of the two below, which imply it) the turn has no doc tools.
- `doc_context`: the doc, tab and selection open beside the chat, plus an "Edit with agent" `request`. It is handed to the agent as a `<doc-view-context>` block ahead of the message.
- `output: "doc"`: the composer's "Write it as a doc" choice.

## Agent tools

`create_doc`, `read_doc`, `edit_doc` and `list_docs` are registered for in-process turns (desktop and local) whose client shows docs (`docs: true`). `create_doc` carries the system-prompt section (`cowork/docs/prompt.py`: `DOC_PROMPT`), which covers:

- when to write a doc;
- the outline-then-fill workflow with `{{pending: …}}` blocks;
- the Markdown dialect: tables, `chart`, `metrics` and `mermaid` fences, callouts and chips;
- how to shape content;
- how to edit safely with `if_rev` and the doc view context.

Each handler streams one progress line, for example "Writing “Risks”", so the call shows as a step in the chat. Results are plain text built for a model: an outline of block ids, what was written, the pending sections still to fill, words an edit took out, and text it left in the doc twice.

An image the agent puts in from a local path is copied beside the doc when it was attached to the conversation or is in the project (`cowork.docs.images`). Any other local path is refused with a message saying which images can be used.

Turns that run on a remote worker (org mode) do not get these tools yet, so they are not handed `doc_context` or the Output: Doc note either: such a turn is answered like any other. Moving the engine and tools into anton and adding them to the cloud allowlist is the follow-up that brings docs there.

## A shared doc follows its edits

Sharing a doc publishes its page (`doc.html`) through the normal publish flow and access. From then on `cowork.docs.republish` republishes it four seconds after the last write, keeping its URL and access, so there is no "update the shared copy" step; a burst of writes (a person typing, the agent filling sections) is one republish. That is not done in org mode, where autopublish owns what a shared artifact shows. At startup (`sync.start`) each shared doc's page is re-rendered and republished if it differs from what went out, which catches an edit made just before the app quit.

Once an Anton agent has run in the Factory on this computer, a republish that nobody asks about sends only what the app itself wrote. An agent's step can change `doc.cdoc.json`, the page rendered from it, the images beside it, the name in `metadata.json` and the audience in `.published.json` like any other file, with no card. So the app keeps a digest of its own last write of each, in its data folder and not in the project (`cowork.services.app_written`), and compares them before a page goes out by itself. A publish records them again once its page is out, for everyone, and one that fails changes none of them. Where no such agent has run, nothing is compared and the page follows every write.

A shared doc that something else changed keeps its last page online. The person's next edits don't send it either, and nor does a restart. It goes out when the person publishes it again, from Share or by allowing an agent's publish, and from then on the page follows edits as before. Any program that writes these files past the app has this effect, an ordinary chat's code included. An image or another file that the page shows, and that appears beside the doc only after the page went out, counts as changed too unless the app put it there.

- A name changed on disk is the exception: the doc's own title replaces it at the next edit, and that is what the edit sends.
- A `doc.html` that something else wrote is rendered again before it goes out. When the app can't replace the file, the page waits until it can.
- A doc that the person never shared, or stopped sharing, stays private when something else writes a sharing record for it. The app notes that such a doc isn't shared when it makes it, when the sharing stops and at each start.
- An agent's edit of a shared doc can name an image beside the doc by its file name. The doc then gets its own copy in `images/`, as for a full path, so the page shows the image as it was when the person was asked.
- When the app starts, a doc it has no digest of, such as one whose project moved, waits for the next edit or publish.
- A doc shared before the app kept digests is taken as it is once, at the first start that keeps them. What the app has a digest of by then isn't taken again.
- An agent's edit that the person allows while signed out of MindsHub waits for the next publish, because its card can't say who can open the doc.

## Version history

The editor's clock button lists the doc's versions, newest first and the doc as it is now on top, and restores one. All three routes are the owner's alone, an editor's not, because a version can hold what was later taken out:

- `GET /{project}/{artifact}/history?limit=30` returns `current` and `versions`, each with `rev`, `at` (the session's last write), `by` (`agent` or `user`), `summary` and, for a restore, `restoredFrom` (`{rev, at}`). A session people wrote has `people` (`{id, own}`, `own` for whoever asks) and `agent: true` when the agent wrote in it too.
- `GET /{project}/{artifact}/history/{rev}` returns that version's doc, for the read-only preview.
- `POST /{project}/{artifact}/history/{rev}/restore` brings it back and returns `replacedRev`.

`summary` is what changed since the version before it, worked out by `changes.describe` from the two docs, block by block: "Budget: Paid search 72 → 80, and 2 more cells", "Added the Risks tab", "3 changes across Budget and Risks". The first version reads "First draft". A version whose predecessor was let go has none. Kept versions never change, so a summary is worked out once per pair of revs.

A restore is an ordinary write through the doc's writer (`history.restore_change`): the doc as it was is kept first, and the restore is a version of its own, so restoring `replacedRev` undoes it. Every block takes the new rev, so an edit made against the doc before the restore (the agent mid-reply) is refused as stale rather than written over it. It then follows every write: announced, and a shared page republishes.

## Working on it

Tests, in `tests/`:

- `test_docs_format.py`: the model, Markdown and rendering.
- `test_docs_ops.py`: the edit operations and the stale guard.
- `test_docs_undo.py`: undoing and redoing each kind of edit.
- `test_docs_store.py`: the write path, editing sessions and their versions, and the hub.
- `test_docs_batch.py`, `test_docs_writer.py` and `test_docs_applied.py`: edits written together, the doc's writer, and an edit sent twice.
- `test_docs_hub.py`: what the hub hands the relay, and what it does with another replica's message.
- `test_docs_relay.py`: the relay on fakeredis, and an editor on one replica hearing a write made on another.
- `test_docs_endpoints.py`: the HTTP API.
- `test_docs_images.py`: images kept beside the doc.
- `test_docs_tools.py`: the agent's tools.
- `test_docs_sharing.py`: which docs are shared, catching them up at startup, and the debouncer.
- `test_docs_history.py`: what changed between versions, the history listed, restoring and undoing.
- `test_docs_theme.py`, `test_docs_theme_ops.py`, `test_docs_page_theme.py`: a doc's theme, `set_theme`, and the page drawn in it.
- `test_doc_themes.py`: a person's saved themes.

By hand: run the app against a server with a throwaway `COWORK_HOME` (never your own `~/.cowork`). The editor's tests sit beside it in the cowork repo, under `src/renderer/cowork/components/doc/`.

Model-in-the-loop check: give a model only `DOC_PROMPT` and the tool schemas, and let it call the real handlers.
