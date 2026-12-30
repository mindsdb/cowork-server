# cowork-server

This helm chart is just using a subchart of our standardized deployment helm charts.

## Introduction

This chart bootstraps a highly available deployment on a [Kubernetes](http://kubernetes.io) cluster using the [Helm](https://helm.sh) package manager.

## Prerequisites

- Kubernetes 1.10+ with Beta APIs enabled
- The kubectl binary
- The helm binary
- Helm diff plugin installed

## Installing the Chart

```bash
# dev
export SERVICE_NAME="cowork-server"
export CI_ENVIRONMENT_SLUG="dev"
export K8S_NAMESPACE="dev"
export HELM_CHART=$SERVICE_NAME
export CURRENT_HELM_CHART=$SERVICE_NAME
export HELM_IMG_TAG="latest" # Change this to the tag of the image you want to deploy


# Go into our deployment folder
cd deployment
# Update our helm subchart (fetches the pinned deployment subchart into charts/)...
helm dependencies update $SERVICE_NAME/
# View the diff of what you want to do
helm diff upgrade --namespace $K8S_NAMESPACE --allow-unreleased $CURRENT_HELM_CHART $HELM_CHART     -f $CURRENT_HELM_CHART/values.yaml     -f $CURRENT_HELM_CHART/values-${CI_ENVIRONMENT_SLUG}.yaml --set global.namespace="$K8S_NAMESPACE" --set global.image.tag="$HELM_IMG_TAG"
# Actually do it...
helm upgrade --namespace $K8S_NAMESPACE --install $CURRENT_HELM_CHART $HELM_CHART     -f $CURRENT_HELM_CHART/values.yaml     -f $CURRENT_HELM_CHART/values-${CI_ENVIRONMENT_SLUG}.yaml  --set global.namespace="$K8S_NAMESPACE" --set global.image.tag="$HELM_IMG_TAG"
```

Swap `CI_ENVIRONMENT_SLUG` / `K8S_NAMESPACE` for `staging` or `prod` to target those environments.

## Who rolls out each environment

- **staging and prod:** CI, on a push to `staging` or `main` (the `deploy` job in `.github/workflows/build-deploy.yml`).
- **A PR's own environment:** CI, when the PR carries the `deploy` label. It gets a namespace of its own, `pr-cowork-server-<N>`.
- **dev** (`cowork.dev.mindshub.ai`): CI, when a PR carries the `deploy-to-dev` label (the `deploy-dev` job). That PR's `development` image rolls into `dev` on every push while the label stays. Removing the label leaves the last rollout in place. Two labeled PRs take turns, so the last push wins.

Each rollout runs `python -m cowork.db.hosted_migrate` on that environment's database first: cowork's lineage, then the Factory's PostgreSQL lineage, in one transaction. A PR that adds a migration leaves `dev`'s database at its revision, so a later rollout from a branch without that revision fails its `db-migrate` init container until a branch that has it rolls out again. The running pods keep serving meanwhile.

## Required cluster secrets

The chart references these Secrets in the target namespace:

- `cowork-db` — key `database_uri`, a Postgres SQLAlchemy URI. Consumed by the
  `db-migrate` initContainer (`python -m cowork.db.hosted_migrate`) and the app's
  `DATABASE_URI`.
- `mindsdb-secrets` — provider API keys: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `GEMINI_API_KEY`.
- `datasource-service-keys` — the producer role of the cloud datasource
  identities: `DATASOURCE_PRODUCER_KEY_ID` and `DATASOURCE_PRODUCER_KEY`,
  declared and provisioned by the auth repository's secrets inventory. The
  references are optional: without the Secret the pod starts and every
  datasource turn is refused, so the bundle must exist before
  `COWORK_TURN_DATASOURCE_ENABLED` turns on, not before this deploys. PR
  environments get it from the keycloak chart's ephemeral secrets.
- `mindsdb-secrets`, key `COWORK_DRAFT_LINK_KEYS` — the draft-link signing
  keys, a JSON object `{"<kid>": "<secret>"}`. Each secret must be at least 32
  characters. A shorter secret is ignored, and a value that is not a JSON
  object counts as no keys. `COWORK_DRAFT_LINK_KID` (`v1`, in `values.yaml`)
  names the kid that signs new links, and a link signed with any listed kid
  still opens. So a rotation adds the new kid, moves `COWORK_DRAFT_LINK_KID`
  to it, and drops the old kid once its links have expired (30 minutes). The
  reference is optional: without the key, or without the signing kid in it,
  the pod starts, logs `draft_host_misconfigured` at boot and keeps previews
  on srcdoc. The pod reads the key at start, so a change needs a rollout
  restart.
- `mindsdb-secrets`, key `COWORK_FACTORY_CLOUD_ORG_IDS` — the ids of the
  organizations the Factory is offered to, comma-separated UUIDs. They stay
  out of the values files because this repository is public. The reference is
  optional: without the key the Factory is offered to nobody. The pod reads
  the key at start, so a change needs a rollout restart. A new pod refuses to
  start on an entry that isn't a UUID, and the old pods serve on, so check the
  rollout's status. Then `GET /api/v1/capabilities`, asked by a member of the
  organization, answers `"factory_cloud": true`. To undo it, take the id out,
  or delete the key, and restart the rollout. The Factory closes for the
  organization once the last old pod has stopped, and its records stay.

## Draft-preview host

Off in `values.yaml`. An environment turns it on in `values-<env>.yaml` with
two names and one switch:

```yaml
deployment:
  draftHost: draft-staging.mindshub.co
  webOrigin: https://cowork.staging.mindshub.ai
  ingress_secondary:
    enabled: true
```

The draft Ingress, the draft port and the `COWORK_DRAFT_*` variables live in
`values.yaml`, templated from these two names, so do not repeat them per
environment. `draftHost` must be one of the hosts cowork's web build frames
(`src/shared/draft-link-origins.ts` in the cowork repository), and `webOrigin`
is `https://` plus the primary Ingress host, where the web app runs.
`tests/test_chart_values.py` pins both. Links turn on once
`COWORK_DRAFT_LINK_KEYS` holds the signing kid, and `/health` then reports
`draft_links: true`.

## Datasource grants for hosted turns

Two switches, both off in `values.yaml`, and both set per environment by the
release gate as scalars under `deployment:` in `values-<env>.yaml`. Never add
the env names themselves there: `extraEnvs` appends to the base list, so the
variable would render twice. `tests/test_chart_values.py` pins which
environments are on.

- `deployment.datasourceTurnsEnabled`, rendered as
  `COWORK_TURN_DATASOURCE_ENABLED`: `"true"` registers grants and queues the
  datasource block for hosted turns.
- `deployment.datasourceLabelsEnabled`, rendered as
  `COWORK_TURN_DATASOURCE_LABELS_ENABLED`: `"true"` in `values.yaml`, so every
  environment sends each connection's name and connector id once its grants
  are on; it does nothing where `datasourceTurnsEnabled` is off. An anton older
  than the change refuses a block carrying them, so before an environment turns
  grants on, its scratchpad image must have that anton and no live pod may
  predate the image. Rollback for one environment sets the scalar to `"false"`
  in its values file, the only value the chart test lets it set.
- `deployment.datasourceCapabilities`, rendered as
  `COWORK_DATASOURCE_CAPABILITIES`: the methods this deployment may run, as a
  versioned manifest such as
  `{"manifest_version": 1, "enabled": ["postgres:host-port"]}`. Empty offers
  none, so with only the first switch on no method is available. A method
  whose own spec says the adapters cannot run it stays unavailable whatever
  this lists.

`COWORK_TURN_DATASOURCE_GATEWAY_BASE_URL` is not a switch. It is where this
server reaches the gateway to check a connection someone just saved, the
inference Service by name, and the same in every environment.

Turn the switches on only after auth serves the datasource endpoints with the
bundle above, mindshub_inference serves `/v1/datasources/`, and a scratchpad
image with the datasource helper is deployed and older pods are recycled.
Rollback removes both `datasourceTurnsEnabled` and `datasourceCapabilities`
from the environment's values file, and drops the environment from both
`ENABLED_ENVIRONMENTS` and `OFFERED_METHODS` in `tests/test_chart_values.py`
in the same change; the test expects both keys absent, not `"false"`, outside
enabled environments. Rolling back one engine instead drops only its pair
(`mysql:host-password` or `postgres:host-port`) from `datasourceCapabilities`
and from that environment's `OFFERED_METHODS` entry.
Without grants no datasource block is queued, and without the capability list
no new connection is accepted or edited through this server. Encrypted records
stay in auth, where users can still delete them, and OAuth connections are
unaffected.

`deployment.customApiTurnsEnabled`, rendered as `COWORK_TURN_CUSTOM_API_ENABLED`,
gives a member's org-mode turns the custom API connections they connected. It
is `"false"` in `values.yaml`; an environment sets `"true"` in its own values
file and is listed in `CUSTOM_API_ENVIRONMENTS` in `tests/test_chart_values.py`.
Turn it on only after auth serves the custom API connection listing and grants,
mindshub_inference serves the custom API gateway, the turn controller forwards
the `custom_api` block, a scratchpad image whose anton reads the version 1
custom API block is deployed, and the producer key bundle
(`datasource-service-keys`) exists in the namespace. Rollback removes the
line from the environment's values file and the environment from
`CUSTOM_API_ENVIRONMENTS` in the same change.

`deployment.customMcpTurnsEnabled`, rendered as `COWORK_TURN_CUSTOM_MCP_ENABLED`,
gives a member's org-mode turns the switched-on tools of the custom MCP servers
they added and opens the web routes under `/api/v1/connectors/custom-mcp`. It
is `"false"` in `values.yaml` and `"true"` in `values-staging.yaml`;
`CUSTOM_MCP_ENVIRONMENTS` in `tests/test_chart_values.py` pins which
environments have it on. Turn it on per environment only after
auth's custom MCP switch and the inference gateway's are on there, a
scratchpad image whose anton reads the version 1 `custom_mcp` block is
deployed, the turn controller passes that block on (one older than the
change that forwards it drops it without a log line, so turns would run
without the tools while each still spends a grant and quota), the producer key bundle (`datasource-service-keys`) exists, and
every model cloud turns offer was checked against a large custom tool set. With it on, the producer mints the
turn key prefix even when datasource and custom API turns are off. Rollback
removes the line from the environment's values file and the environment from
`CUSTOM_MCP_ENVIRONMENTS` in the same change; a member can still remove a stored server through
`DELETE /api/v1/connectors/custom-mcp/connections/{name}`.

## Required cluster permissions

In `dev`, `staging` and `prod` this chart renders a NetworkPolicy (`networkPolicy.enabled`
is true in those values files). Argo CD deploys every environment and creates it. A PR
environment renders the base values, where the policy is off; its deploy turns the policy
on with a parameter of its own. See the `networkPolicy` block in `values.yaml`
for the two selector checks to run alongside it, since getting either one wrong
drops every real request without failing the release.

## Who can reach the pod

The realtime WebSocket path is the one exception to the identity-header trust described here: see [Realtime WebSocket](#realtime-websocket).

In MindsHub mode the pod trusts the identity headers of whoever reaches it, so who can open a connection to it is the boundary. `templates/network-policy.yaml` draws it in `dev`, `staging`, `prod` and every PR environment.

The `/api` Ingress `auth-url` points at auth's `/v1/person/authenticate/`, not `/v1/authenticate/`. The person endpoint accepts only a person's Keycloak JWT or their own user key; the generic one also accepts a turn key, an instance key and a service-account key. Scratchpad cell code in a cloud turn can read its turn key, so the generic gate let it call this API as the turn's member. `values-dev.yaml` and `values-staging.yaml` set the person endpoint; `values-prod.yaml` follows after staging proves it, and the base `values.yaml` keeps the per-environment placeholder. A route that is legitimately called with a turn key — the decisions proxy, `POST /api/v1/browse/decisions`, once `COWORK_BROWSER_DECISIONS_URL` is set — must get its own Ingress without this `auth-url`; that address is unset today, so no such route exists yet. PR environments set `auth-url` outside this chart and must be switched there too.

The policy admits connections on ports 9010 and 9011 from pods in the `infrastructure` namespace labeled `nginx-ingress-controller: "true"`. Two controllers carry that label: the public one, which routes to cowork-server, and the internal (VPN) one, which routes nothing here today. Two more paths reach the pod whatever the policy says. The pod's own node can connect, which is how the kubelet's probes get through. Anything inside the pod's network namespace can connect over loopback, and `kubectl port-forward` lands there too.

uvicorn runs with `--forwarded-allow-ips '*'` (the `Dockerfile` CMD), so it takes `X-Forwarded-For` and `X-Forwarded-Proto` from every peer above and rewrites the client address from them. A controller fills `X-Forwarded-For` from what its own caller sent when that caller sits inside the network it trusts, so the client address the app sees is not a credential. `require_local` (`cowork/api/v1/endpoints/guards.py`) decides on the local address of the socket the request landed on, which no header changes. A request through the ingress lands on the pod's own address, so it is refused there.

These seven routes hand out or write secrets, and only the desktop app calls them. Each declares `LoopbackDesktopOnly`, so MindsHub mode refuses it whatever the request carries:

| Route | What it does on the desktop |
|-------|-----------------------------|
| `GET /api/v1/settings/reveal-key/{name}` | returns a stored provider key |
| `POST /api/v1/connectors/connections/save` | stores a connector's credentials |
| `POST /api/v1/connectors/connections/validate-and-save` | checks and stores a Code connector's credentials |
| `PATCH /api/v1/connectors/connections/{engine}/{name}/token` | stores a refreshed token |
| `PUT /api/v1/connectors/connections/{engine}/{name}/app-held` | holds an MCP connection's access token and access mode in server memory |
| `GET /api/v1/connectors/oauth/{engine}/credentials` | returns a built-in OAuth client ID and secret |
| `POST /api/v1/connectors/oauth/{engine}/mcp/identity` | resolves the account behind an MCP access token |

Other desktop-only routes that hand out or write secrets declare it too, such as `GET` and `POST /api/v1/settings/raw` and the `/api/v1/runtime-credential` routes. A caller that is not on loopback gets 403 `local requests only`. A caller that is, from inside the pod or through a port-forward, gets 403 `not available in org deployments`.

To prove the policy after a rollout, run the forged-header curl from a pod in another namespace and expect a timeout. A port-forward can't observe the policy, for the reason in the `networkPolicy` block of `values.yaml`.

## Realtime WebSocket

`deployment.websocketEnabled` switches the realtime WebSocket on. When it is `"true"`, the chart sets `COWORK_WS_ENABLED` in the pod and renders `templates/ingress-websocket.yaml`, a third Ingress that routes only `/api/v1/ws` to the pod. The base `values.yaml` turns it on for every environment.

That Ingress has no `auth-url`, because a browser cannot send `Authorization` on a WebSocket handshake. The single-use ticket in the query string is the credential, and the pod checks it before anything else. The identity headers on this path are never read, and the client controls them.

Invariant: no HTTP route may exist at `/api/v1/ws`. Every method on that path reaches the pod unauthenticated, so `tests/test_realtime_route.py::test_no_http_route_answers_on_the_socket_path` must stay green.

Rollback: set `websocketEnabled: "false"` in the environment's values file and roll out. The Ingress disappears and the pod stops accepting sockets.

## Request size limits

In MindsHub mode, the cap applies to the entire request body, including all files, form fields, and multipart framing. If `Content-Length` exceeds the cap, the server returns HTTP 413 before reading the body. For a request without a length, the server counts bytes as they arrive. Its 413 response includes a JSON `detail` that names the limit. An upstream proxy can return its own response first.

| Requests | Cap | Name in `cowork/api/body_limits.py` |
| -- | -- | -- |
| `POST /api/v1/files/`, `POST /api/v1/projects/{project}/files/upload`, `POST /api/v1/attachments/{project}/{session}/upload` | 500 MiB | `UPLOAD_MAX_BYTES` |
| `POST /api/v1/skills/upload` | 208 MiB: the skill zip's 200 MB expansion bound plus room for its headers | `SKILL_UPLOAD_MAX_BYTES` |
| `POST /api/v1/artifacts/workspace/{project}/{artifact}/comment-images` | 5 MiB plus 64 KiB of form framing | `COMMENT_IMAGE_UPLOAD_MAX_BYTES` |
| Every other request | 32 MiB | `DEFAULT_BODY_MAX_BYTES` |

The ingress annotation `nginx.ingress.kubernetes.io/proxy-body-size: 500m` in `values.yaml` is the largest cap, `UPLOAD_MAX_BYTES`, and the two change together. `tests/test_chart_values.py` pins the annotation in every environment to that cap. A smaller ingress limit would refuse an upload the server takes, with nginx's own page in place of the server's sentence.

File and attachment uploads copy to storage in 1 MiB chunks. In hosted multipart uploads, files larger than 4 KiB spool to disk. The parser accepts up to 1,000 files and limits their form fields and part headers to 1 MiB combined. FastAPI can still read an accepted JSON body into memory up to its request cap. The desktop server omits the hosted request caps.

In every mode, importing a skill returns HTTP 413 if the ZIP central directory exceeds 4 MiB or its `SKILL.md` exceeds 2 MiB. The server checks those limits before opening the directory with the ZIP parser or parsing the Markdown. Stored, Deflate, BZIP2, and LZMA members are supported. An LZMA member returns 413 when both its declared dictionary and its expanded size exceed 16 MiB. Repack that archive with a smaller dictionary or Deflate.

## Memory


Each pod runs one uvicorn process with a 1Gi memory limit and request (`resources` in `values.yaml`). The image sets `MALLOC_ARENA_MAX=2` (`Dockerfile`, final stage). Without it, glibc gives each new thread its own malloc arena, up to 8 per CPU the process sees, and a pod sees its node's CPUs rather than its CPU limit. FastAPI's worker threads and `asyncio.to_thread` keep making threads, and each arena keeps the memory its threads freed. On 5 Dec 2026, a prod pod with 15 live threads held 619MB of its 1Gi in 27 thread-arena heaps. Its memory rose at each busy hour, held flat overnight, and reached 96% of the limit two days after its deploy. With two arenas, every thread reuses the same freed memory. On the image's base, a script that ran 12 rounds of 12 short-lived allocating threads ended at 683MB with no bound and at 474MB with `MALLOC_ARENA_MAX=2`, holding the same live objects.

A values file never sets `MALLOC_ARENA_MAX`, since a container env entry replaces the image's. `tests/test_chart_values.py` pins the image's bound and checks that no values file sets it.

To see where a pod's memory sits, read `/proc/1/smaps` in its container. Each heap of a thread arena is an `rw-p` region followed by a `---p` region that together span 64MB, and an arena grows more heaps as it fills. The `[heap]` region is the main arena. `memory.events` in `/sys/fs/cgroup/` counts how often the pod reached its limit (`max`) and how often the kernel killed it (`oom_kill`).


## Probes

The kubelet probes two routes, and neither reads the database, the file store or settings. A probe that can fail for an outside reason turns that outage into a pod restart, or into every replica leaving the service at once.

| Probe | Path | Timing | Effect of failing |
| -- | -- | -- | -- |
| Readiness | `/api/v1/health/ready` | every 5 s, 3 failures | The pod leaves the Service's endpoints until it answers again |
| Liveness | `/api/v1/health/live` | starts after 180 s, every 10 s, 6 failures | The kubelet restarts the container |

Both answer as soon as the event loop does. A request that needs a busy database or a stuck file store is refused on its own, with `503` and `Retry-After`, so the probes stay green while it waits.

The liveness delay covers the boot. The lifespan runs file store and database work before uvicorn binds the port, and the subchart renders no `startupProbe`. On 28 Oct 2026 staging pods booting under load served their first request about 120 s after start, the moment the old 60 s delay plus 60 s of failures killed them. With 180 s, a boot of up to about 230 s survives: the kubelet's first probe lands between 180 and 190 s after start, and the sixth failure 50 s after that, between 230 and 240 s. A process that hangs after it has started is still restarted after 60 s. Each boot logs `startup_finished` with its length, counted from the start of the container's server process, and each lifespan step's. That length is the number to compare when the delay is changed. A step still running 10 s after it starts logs `startup_step_running` then, once, and a step that took 10 s or more logs `startup_step_slow` as it ends. So a boot killed before `startup_finished` still names each step that ran for 10 s, including the step it was killed in if that step had run that long.

The `deployment` subchart is pinned to one version in `requirements.yaml`, because these probes are its templates. `tests/test_chart_values.py` pins both paths, the delay and the subchart version.

## What a shutdown does to answers in progress

A rollout, an autoscaler scale-in, a node drain and a deleted pod all stop a
pod the same way, so an answer can be interrupted outside a release too. The
times below count from the pod's deletion.

| Time | What happens |
| --- | --- |
| 0 to 15 s | The preStop hook sleeps. ingress-nginx drops the pod's endpoint and sends new requests, reconnects included, to the other pods. Answers already streaming from this pod keep streaming, and one that finishes now ends normally. |
| About 15 s | The kubelet sends SIGTERM. Before uvicorn sees it, the server refuses new turns (503, code `server_busy`, `Retry-After: 1`) and stops its scheduler. A scheduled run whose turn it refuses is recorded as not started, and its slot stays due for the next poll on a pod still serving. Then it ends each answer still running: it writes the sandbox controller's cancel flag so the sandbox turn stops, saves the answer as it stands, and sends "The response was interrupted before it finished. Please try again." on the answer's open stream, which then ends cleanly. This takes at most 5 s (`TURN_SHUTDOWN_GRACE_SECONDS`). If an answer's save is still running a second after that, the message goes to its stream without waiting for the save, which goes on in the background. The pod logs `Cancelled in-flight turns for shutdown` at WARNING, with `event` `shutdown_turns_cancelled` and the number of answers it ended in `count`. |
| Up to about 22 s | uvicorn closes its listener and waits at most 2 s (`--timeout-graceful-shutdown` in the Dockerfile's `CMD`) for responses still open, such as a `/tail` of an answer another pod runs, then cuts them. |
| Up to about 44 s | The lifespan teardown's bounded waits, about 22 s: the draft listener's own drain when `COWORK_DRAFT_PORT` is set (2 s), another pass over turns and scheduled runs (5 s), the artifact backfills' stop (2 s, `LOCATION_BACKFILL_SHUTDOWN_SECONDS`), channel tasks (3 s, then up to 5 s more) and scratchpad closes (5 s), with the docs' own stop inside that wait: edits still queued are written (2 s), then, at the same time, the doc relay sends what they announced (1 s) and the doc publish worker lets go of its uploads (3 s). The three artifact backfills (location, then held-root, then sort-time) run in one task, and the walk running ends at its next project, root or id once the teardown sets their stop. When the task is still running after 2 s, as during a file store stall, the pod logs `artifact backfills (location, held-root, sort-time) still running at shutdown; going on` at WARNING, with `event` `shutdown_location_backfill_unfinished`, and the teardown goes on without it. The channel drain waits up to 3 s for the channel answers in flight, then cancels each one still running. The pod logs `Cancelled channel inbound tasks still running at the shutdown drain's timeout` at WARNING, with `event` `shutdown_channel_tasks_cancelled` and the number it cancelled in `count`. The drain then waits up to 5 s more while each cancelled answer writes its sandbox turn's cancel flag and records its artifacts. If an answer is still running after those 5 s, the pod logs `Cancelled channel inbound tasks still unwinding; shutdown goes on without them` at WARNING, with `event` `shutdown_channel_tasks_unfinished` and the number still running in `count`, and the teardown goes on without it. |
| Up to about 52 s | Last, only while an answer's artifact diff or record is still running, as it is during a file store stall: the teardown waits up to 8 s more for those (`TURN_END_RECORD_DRAIN_SECONDS` in `cowork/db/units.py`). A stall that clears within that wait keeps the answer's artifact rows. For each one still running after it, the pod logs `A turn's artifact record was still running at shutdown; its rows are lost` at ERROR, with `event` `shutdown_turn_record_lost`, `conversation_id`, `project_id`, `touched` and `count`. `touched` holds the new artifacts' slugs its diff found, or, when the diff had not returned, the artifacts the pod named as its tools' (`artifacts_touched`; empty for a pod that sends no usable list), the first of them in sorted order, none longer than 255 characters, at most 50 (`TURN_END_RECORD_NAMES_LOGGED`) and only as many as fit in 12 KiB as the line encodes them (`TURN_END_RECORD_TOUCHED_BYTES`), so the line stays under the 16 KiB a container runtime splits a line at; `count` says how many the record held. |
| 62 s | `terminationGracePeriodSeconds`. Outside a file store stall, the bounded waits above end by about 44 s, which leaves about 18 s before the kubelet's SIGKILL for the closes at the end of the teardown, which have no bound. During a stall they end by about 52 s, which leaves about 10 s. When the teardown ends, the event loop's close cancels every task still running. It cuts an artifact diff that has not returned and a record still waiting for its database slot, so that answer's artifact rows are lost. A web answer still streaming at SIGTERM is saved anyway, marked `turn_lost`, before the loop closes; its stream already ended with the turn-lost message. An answer that had finished streaming and was recording its artifacts at SIGTERM starts its save only once that record ends, and if that is in the last wait, the save starts as the loop closes and may not finish. A file store call already running on the stuck mount keeps its worker thread, which is not a daemon thread, so the process stays alive until the SIGKILL ends it. |

The chart sets no `image.command` or `image.args`, so the image's `CMD` and its
shutdown bound apply; `tests/test_chart_values.py` fails if a values file sets
either again, and checks that the grace period covers the steps above.

The rollout uses `maxSurge: 100%` and `maxUnavailable: 0`. It creates every new
pod at once, as many as the Deployment runs when the rollout starts, and stops
no old pod until a new one is Ready. When the cluster has room for every new
pod, the old pods stop within seconds of each other, and the retry an
interrupted answer asks for lands on a new pod rather than on an old one about
to stop too. A new pod still waiting for a node keeps one old pod running until
it turns Ready, as the default rollout does, so a retry that reaches that old
pod can be interrupted a second time. During a rollout the namespace briefly
holds twice the Deployment's current pod count, the old half until it finishes
stopping, each pod requesting 1 CPU and 1Gi. Staging and prod autoscale
between 2 and 4 pods (`values-staging.yaml`, `values-prod.yaml`), so a rollout
there can hold up to 8.

An answer is interrupted rather than continued on another replica because only
the replica that took the request relays the controller's replies into the
answer's stream and saves the answer when it ends. Nothing hands that relay
over: another replica can replay what the stopping one already wrote, but it
reads no reply the controller sends after that and saves nothing. Ending the
answer, saving it and stopping its sandbox turn leaves the user a saved answer
to retry from instead of one that never ends.

Each answer holds its conversation's turn claim in Redis while it runs, so a
second question that reaches another pod is refused with `409` (README.md, the
`turn_in_progress` refusal). A pod that stops this way releases each claim once
the answer's stream has its last frame. A pod that never runs the steps above
(a SIGKILL, an OOM kill, a lost node) releases nothing, so a question sent into
one of its conversations is refused with `409` until that claim lapses, 90 s
after the pod's last renewal. A container restarted in place (an OOM kill or a
crash) keeps the pod's name, and the new process releases the claims its pod
left as it starts, and writes the controller's cancel flag for each of their
turns, so their sandbox turns stop. That relies on one uvicorn process per pod,
which `tests/test_turn_claim.py` pins for the image's command. The claims are
still held only when the container starts again within 90 s. A liveness
restart kills a stalled process only after its claims lapsed (the probe gives
up after about 60 s, then the 62 s grace runs out), so it frees nothing sooner,
but the new process still stops those sandbox turns.

The first rollout of the claim mixes pods that take it with pods that predate
it, for the readiness spread of the new pods plus about 20 s, and longer while
a new pod waits for a node (the rollout timing above). Until the last older pod
stops, an older pod admits a duplicate question as it always did, also one sent
during a newer pod's turn, and its turn index write replaces the newer turn's
entry. A Stop for that newer turn that reaches a pod other than the one running
it then answers `404`, and a stale question at its number is not refused.

Desktop and other non-hosted deployments are unchanged. They run turns in the
server's own process, keep uvicorn's SIGTERM handling, and end their turns in
the lifespan teardown, as before. A single-replica PR environment renders these
values too, and they change only how its pod stops.

## The agent's browser

`COWORK_BROWSER_ROUTER_URL` turns on the agent's browser for the web app: it
names the browser router, served on the same host under `/browser`.
`values-dev.yaml`, `values-staging.yaml` and `values-prod.yaml` set it to
their own host. The router must answer on that host's `/browser` path before
the entry ships, since without it the path reaches the web frontend. PR
environments get theirs from where they are deployed.
`tests/test_chart_values.py` pins each value to its environment's host. What
the router does with it is in the top-level README ("The agent's browser").

The router's scope key is the `browser-scope-key` volume: the router's own
Secret, `browser-proxy`, key `scope_key`, in the same namespace, mounted at
`/etc/cowork/browser-scope/scope_key` (`COWORK_BROWSER_SCOPE_KEY_FILE`,
`values.yaml`). The router takes a turn key's scope only with that key beside
it, so the two must match, and reading one Secret keeps them so. cowork-server
reads the file on every scope, and the kubelet fills it when the Secret first
appears and rewrites it on rotation, so no restart is needed. The volume is
optional: a namespace with no router has no such Secret and scopes no turn.

## Browser organization boundary

Every environment refuses a browser request whose tab names a different
organization than the auth gateway resolved: 426 for a missing
`X-Cowork-Expected-Organization-Id`, 409 for a malformed or mismatched one. This
is not configurable. An overlay that still carries the retired
`COWORK_ORGANIZATION_BOUNDARY_MODE` key boots normally and ignores it, so a
stale entry is safe to leave and safe to delete.

`COWORK_ORGANIZATION_SWITCH_ENABLED` shows or hides the organization picker.
`values-dev.yaml`, `values-staging.yaml`, and `values-prod.yaml` set it to
`"true"`, so the picker is on wherever an overlay applies. PR environments take
base values, where the code default `false` keeps it off. It is the product
enable and the lever to reach for first, because it is a values entry the
pipeline reapplies on every deploy. To hide the picker, set its `value` to
`"false"` under `deployment.extraEnvs` in that environment's values file and
ship the commit through CI. Restarting the pods does not apply a values edit,
and `kubectl set env` lasts only until the next deploy.
`COWORK_IDENTITY_ENFORCE=audit` also hides the picker, by dropping
`expectedOrganizationEnforced` from the capability, but it reopens the
no-principal path and leaves the boundary refusing anyway, so it is never the
right lever here.

`deployment.speculativeSearchEnabled`, rendered as
`COWORK_TURN_SPECULATIVE_SEARCH_ENABLED`, starts a turn's web search at the same
time as Jev's route decision (ENG-6076), so every short message reaches the
search provider before Jev says whether it needs the web. It is `"true"` in the
base, so dev and PR environments measure it, and `"false"` in
`values-staging.yaml` and `values-prod.yaml` until its owner signs off on that
privacy and billing trade. The code default is off. The search made after Jev
says the web is needed (`COWORK_TURN_FAST_SEARCH_ENABLED`) is on everywhere.

`COWORK_ARTIFACT_WEBSITES` offers "Public website" in the Share panel of org
mode. `values-dev.yaml` and `values-staging.yaml` set it to `"on"`;
`values-prod.yaml` leaves the code default `off` until mindshub_services serves
websites in prod. PR environments take base values, so they stay off. Turn it
on only where mindshub_services runs with `ArtifactWebsites=on`: elsewhere the
owner's save gets 409 `website_not_enabled` from the upload service. The server
refuses to start with `on` on an anton without the website mode. Setting it back
to `off` keeps existing websites re-publishing and only stops new ones.

`COWORK_REMOTE_DOCS` turns docs on in org mode: `/health` reports
`docs_enabled`, the web app offers docs, and web turns get the doc tools, which
this server runs for the turn's pod. `values-staging.yaml` sets it to `"true"`;
dev, prod and PR environments keep the code default `false`, so they offer no
docs. Turn it on only where the `minds-anton-scratchpad` image runs an anton
that relays host tools (every release since 2.26.11.29.1) and the
scratchpad-controller relays them too: otherwise the agent is told to call doc
tools its pod does not have. It also needs `COWORK_ASK_USER_ENABLED` on (the
default), because doc tools answer the pod over the stdin only an interactive
turn keeps open.

`COWORK_DOC_COEDIT` lets several people edit one doc at once: the server keeps
an hour of applied edits per doc in Redis and carries a late edit over them.
`values-staging.yaml` sets it to `"true"`; dev, prod and PR environments keep
the code default `false`. Turn it on only once every replica runs a server with
this setting: one without it writes no log, so the editors read the doc again
after each of its edits. No text is lost either way. Where replicas share Redis
it also needs `COWORK_REMOTE_DOCS`: they hear of each other's edits only while
docs are on, and without that nobody edits together. Sharing a doc with an
editor needs auth and mindshub_inference that know the `editor` role: an older
auth refuses it with a 400.

Deploy this server only with the capability-aware Cowork client image. An older
client does not send the expected-organization header and receives 426. The
current client also sends no header until its access token carries a readable
`activate_organization` id, so a `missing expected organization` count alone
does not prove an old client is serving.

### Back out enforcement

No values entry turns enforcement off on the current image. Backing it out
means running code from before
[cowork-server#524](https://github.com/mindsdb/cowork-server/pull/524) together
with that code's values files. An earlier image deployed with today's values
files still enforces, because that code defaults the boundary mode to `enforce`
and today's overlays no longer set it.

| Environment | Kube context | Namespace | Helm release |
| --- | --- | --- | --- |
| Staging | `newdev` | `staging` | `cowork-server` |
| Production | `newprod` | `prod` | `cowork-server` |

**A Helm rollback cannot back this change out in either environment.**

- CI runs `helm upgrade` without `--history-max`, so Helm keeps only the last
  ten revisions of each release. Every upgrade and every rollback adds one and
  prunes the oldest. `helm history --max 256` only caps the listing and cannot
  bring a pruned revision back. Staging retains no revision from before the
  September 13 boundary change.
- Each pod's `db-migrate` initContainer runs cowork's `alembic upgrade head` from its
  own image. Every production image built before 2026-09-13 lacks
  `e2262a14c001_artifact_identities.py`, which reached production in the same
  release as the boundary change. A production rollback to one of those
  revisions fails with `Can't locate revision identified by 'e2262a14c001'`.
  The new pod never becomes ready, `--wait` times out, and the old pods keep
  serving with the boundary on.

To check a candidate yourself, read the history, then list the migrations its
image lacks, taking each SHA from its image tag:

```bash
helm --kube-context <context> -n <namespace> history cowork-server --max 256
git diff --name-only --diff-filter=A <candidate-sha> <deployed-sha> -- cowork/db/alembic/versions
```

**Revert in Git and ship the revert through CI.** Revert the cowork-server#524
merge and keep its `values-*.yaml` hunks. They restore
`COWORK_ORGANIZATION_BOUNDARY_MODE: "audit"` together with the code that reads
it, and they set the picker back to `"false"`:

```bash
git revert -m 1 dc79a531
```

Later commits touched `cowork/principal.py`, so expect conflicts there. The
revert and its conflict resolution go through review like any other change. A
revert merged to `staging` deploys through `publish-staging.yml`, which has no
approval gate. Production takes the revert only from `main`: `publish.yml` then
waits at the `prod` GitHub Environment for an Infrastructure approval before
`build-deploy / deploy` runs. A push to `main` also syncs into `staging`. Unlike
an image rollback, the revert backs out nothing else, and later deploys keep it.

After the backout, check every replica's image and repeat the probes below.
Expect the pre-change behavior. Missing, malformed, and mismatched expectations
reach the route and return its normal status, and each still logs
`organization boundary: <reason> on <METHOD> <path> (audit mode)` at WARNING.
The capability reports `expectedOrganizationEnforced: false` and
`enabled: false`, and a valid `mdb_` API key still succeeds. A documented
command is not a completed rehearsal: record the revert commit, image tag, UTC
timestamps, and results when an operator exercises it.

**Disabling the picker is a separate rehearsal.** In staging, merge a change
that sets `COWORK_ORGANIZATION_SWITCH_ENABLED` to `"false"` in
`values-staging.yaml`, verify the result, then merge the restore the same way.
Each merge runs all of `publish-staging.yml`, which rebuilds the image from
unchanged code. The capability's `enabled` becomes false, while
`expectedOrganizationEnforced` stays true and the 426/409 refusals remain. This
tests the picker switch only; enforcement stays on.

### Verify replicas and the gateway separately

Check the running image and effective environment on every serving replica,
using the contexts above. Each must use org tenancy, enforced identity, and
`COWORK_ORGANIZATION_SWITCH_ENABLED=true` outside a picker-disable rehearsal.
The retired boundary-mode setting cannot change enforcement.

Then probe each replica directly with a browser-shaped bearer and the identity
headers the gateway would inject, `X-User-Id` and `X-Organization-Id`. A
browser-shaped bearer has three dot-separated parts, does not start with
`mdb_`, and has a first part that decodes to a JSON header with a non-empty
`alg`, such as `eyJhbGciOiJSUzI1NiJ9.e30.sig`. A placeholder such as `x.y.z`
skips the boundary, so every probe returns the route's normal answer. Vary
`X-Cowork-Expected-Organization-Id`: a matching organization must pass, a
missing header must return 426, and malformed and mismatched headers must
return 409. Both refusals must carry `organization_reload_required`,
`X-Cowork-Organization-Reload: required`, and `Cache-Control: no-store`.
`GET /api/v1/capabilities/organization-switch` must report `protocolVersion: 1`
and `expectedOrganizationEnforced: true`. Its `enabled` must be `true` outside a
picker-disable rehearsal.

These probes test the server after identity resolution. They do not prove that
the ingress authenticates a real credential or replaces caller-supplied identity
headers. Verify that path separately through the public hostname with a valid
browser session and an `mdb_` API key. Keep the credential out of recorded
commands and output. Record the environment, UTC time, image digest, replica,
request class, status, and response headers with each result.

### Count refusals by reason

The server still logs every boundary refusal at WARNING after removal of the
mode setting. In OpenSearch, filter `kubernetes.container_name.keyword` to
`cowork-server` and `kubernetes.namespace_name.keyword` to the environment's
namespace, match `organization boundary` in `message`, and count each fragment
below as its own `message` phrase:

| Reason | Message fragment | HTTP status |
| --- | --- | --- |
| Missing | `missing expected organization` | 426 |
| Malformed | `malformed expected organization` | 409 |
| Mismatch | `organization mismatch` | 409 |

Use the same explicit UTC start and end for staging and production. Record the
namespace and application filter, retained time range, and total matching
application records. Verify that logging includes WARNING and every serving
replica reaches the log store. A zero count is meaningful only when that
environment has other records in the window. Status 409 alone cannot distinguish
malformed and mismatched expectations, or separate these refusals from unrelated
conflicts.

Label counts from a retained 48-hour window after deployment as post-deploy
evidence. They cannot reconstruct an unavailable pre-deploy baseline. Keep
deliberate verification probes identifiable by timestamp and path when comparing
traffic before and after a change. The 2026-09-23 counts for both environments
are recorded on [ENG-2701](https://linear.app/mindsdb/issue/ENG-2701).

## Configuration

For configuration options possible, please see our [helm-charts](#todo) repository.
