# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

llmconduit is a personal LLM API gateway written in Rust. It runs in front of self-hosted model servers (Flare, vLLM, SGLang, any OpenAI-compatible `/v1/chat/completions` server) and serves three client protocols: Anthropic Messages (`/v1/messages`, used by Claude Code), OpenAI Responses (`/v1/responses` over HTTP and WebSocket, used by codex) and OpenAI Chat Completions (`/v1/chat/completions`). It adds model routing across upstreams, fallback chains, load-balance groups, per-model request shaping, server-side Brave web search, configuration reload, mDNS discovery of model servers that advertise themselves on the local network, and a live inspection page at `/debug`.

No route authenticates clients, `/debug` included. Access control is the bind address and network placement. Do not add client authentication, persistence, or multi-tenant features without asking.

## Commands

```bash
cargo build --release          # build
cargo test                     # run all tests
cargo test <name>              # run tests whose name contains <name>
cargo clippy --all-targets     # lint
cargo fmt                      # format
```

```bash
./target/release/llmconduit configure               # interactive prompts; writes the YAML config
./target/release/llmconduit start                   # serve; running with no subcommand does the same
./target/release/llmconduit start --raw             # also write model delta text to stdout (log output is discarded)
./target/release/llmconduit start --with-debug-ui   # also serve /debug
./target/release/llmconduit start --model-route 'claude-*=http://host:8000/v1,model-id'
./target/release/llmconduit analyze-log             # prefix-stability diff of the upstream request log
```

## Code layout

| Path | Role |
|-|-|
| `src/main.rs` | Binary entry: CLI dispatch, tracing setup, bind, graceful shutdown on SIGINT/SIGTERM (`serve_until_shutdown`) |
| `src/lib.rs` | Composition root: `build_app_generation` turns a `Config` into upstream clients, a `Gateway` and a router |
| `src/cli.rs` | clap CLI and the interactive `configure` flow |
| `src/config.rs` | `PersistedConfig` (file form), `Config` (resolved form), profile resolution, environment overrides |
| `src/reload.rs` | `ReloadableApp`: config file watcher, discovery overlay, generation swap |
| `src/http.rs` | axum router, `log_api_call` middleware, the path decision (`native_plan`), handlers, the Responses WebSocket, `/v1/models` shaping |
| `src/native/` | Patches for forwarded request bodies (`chat.rs`, `messages.rs`, `responses.rs`), SSE event reader (`sse.rs`), `/debug` observer (`observe.rs`) |
| `src/engine.rs` | `Gateway`: model resolution, `stream_responses`, the `run_turn` tool loop, web search, unknown-tool repair |
| `src/adapters/` | Pure conversions between the wire formats and the internal form |
| `src/models/` | Wire types: `responses.rs`, `chat.rs`, `anthropic.rs` |
| `src/upstream.rs` | `UpstreamClient` trait and its three clients (leaf, fallback chain, routing), request finalization, context-overflow retry, forwarding (`proxy`) |
| `src/upstream/health.rs` | Endpoint reachability, last good model list, background probers, member backoff |
| `src/upstream/balance.rs` | Least-outstanding-requests reservation for load-balance groups |
| `src/upstream/describe.rs` | Description of every upstream endpoint for `GET /debug/upstreams` |
| `src/discovery.rs` | mDNS browser for advertised model servers and the overlay that turns them into upstreams |
| `src/search.rs` | `SearchClient` trait and the Brave client |
| `src/monitor.rs`, `src/monitor/payload.rs` | Event hub behind `/debug`: event model, derived request summary, retention budgets, snapshots, image store |
| `src/debug_ui.rs` | Handlers for the `/debug` page, its assets, extracted images, the upstreams report and the event WebSocket |
| `src/debug/` | The `/debug` page: `index.html`, `app.css`, `core.js` (DOM-free logic), `ui.js` (widgets), `app.js` (socket and views) |
| `src/sse_guard/` | Per-frame byte cap for upstream SSE streams |
| `src/tool_delta_gate.rs` | Buffers streamed tool-argument deltas until the tool name is classified |
| `src/redaction.rs` | Secret-key and image-URI redaction for log output |
| `src/log_rotation.rs` | Startup age-based cleanup of dump files |
| `src/request_log.rs` | `analyze-log` implementation |
| `src/raw.rs` | `--raw` stdout delta writer |
| `src/error.rs` | `AppError` and the `UpstreamFailure` classification |
| `tests/` | Integration tests; shared fixtures in `tests/common/` |
| `profiles/` | Reference model-profile fragments, loaded by a test in `src/config.rs` |

## Request paths

Every request first passes the `log_api_call` middleware. The POST handlers of the three surfaces and the WebSocket handler then call `native_plan` in `src/http.rs` on the raw body, before any typed parsing, to assign the request to one of two paths.

**Native pass-through.** The body is forwarded to the same path on an upstream that speaks the client's protocol, and the upstream's status, headers and body bytes are relayed unchanged. A request takes this path only when all of the following hold; `native_plan` returns `None` otherwise:

1. The body is a JSON object whose `model` is absent or a string. HTTP POSTs to the three surfaces must also declare a JSON `Content-Type`; `/v1/messages/count_tokens` and WebSocket frames are not checked for one.
2. At least one configured upstream lists the surface in `native_apis` (`Config::lists_native_api`), and model resolution succeeds.
3. Every upstream that could receive a request for the resolved model lists the surface (`UpstreamClient::serves_natively`): the selected upstream with its whole fallback chain, every member of its load-balance group, or the model-route target.
4. No profile matched for the model has a `roles` policy.
5. The request carries no hosted web-search tool while `brave_api_key` is set. Without a key the hosted tool is removed from the forwarded body instead.

`NativeRequest::patched_body` in `src/native/mod.rs` applies a fixed set of patches for the provider model the body is sent with: model id, system prompt prefix, sampling defaults gap-filled from `upstream_chat_kwargs`, reasoning effort, hosted-search removal, and Responses `store: true` rewritten to `false`. Chat bodies also get template-family kwargs (only when a `template_family` is configured) and `flatten_content`. Client credentials (`authorization`, `x-api-key`, `api-key`, `cookie`) are not forwarded; the upstream's configured key is sent. A forwarded request gets none of the engine's turn handling: no context-overflow shrink-and-retry, unknown-tool repair, context budgeting, stop-sequence validation, Anthropic reasoning suppression or `--raw` output, and the response carries the upstream's own model name.

**Engine path.** Everything else, including every malformed request, so the engine path owns request error reporting. The inbound request is converted to the internal form, `Gateway::stream_responses` lowers it to a chat request, the upstream `/v1/chat/completions` is always called with `stream: true`, and the resulting chunk stream is converted back to the client's protocol. Non-streaming clients get a collected response.

`/v1/completions` is a third, raw route: the body is forwarded to the upstream the model resolves to with only `model` rewritten, and `native_apis` does not apply to it.

## Internal form and adapters

The internal form on the engine path is the OpenAI Responses request and event shape (`ResponsesRequest`, `SseEvent` carrying `response.*` events). All inbound shapes convert into it and all outbound shapes convert out of it. Do not add a converter directly between two client-facing shapes.

| Module | Direction |
|-|-|
| `adapters/anthropic_to_responses.rs` | Anthropic Messages request → internal request |
| `adapters/chat_completions.rs` | Chat request → internal request; internal events → Chat SSE or JSON |
| `adapters/responses_to_chat.rs` | Internal request → `LoweredTurn` (chat messages, tools, `ToolRegistry`); applies `roles` |
| `adapters/chat_to_responses.rs` | Upstream chat chunks → internal events (`StreamState`) |
| `adapters/responses_to_anthropic/` | Internal events → Anthropic SSE or JSON; `conformance.rs` asserts stream-shape invariants |

## Upstream topology and model resolution

`build_app_generation` in `src/lib.rs` picks the client from the configuration:

- **Single upstream** (`upstream_base_url`, no `upstreams`, no `model_routes`): a bare `ReqwestUpstreamClient`, or a `FailoverUpstreamClient` when top-level `fallback_upstreams` exist.
- **Routing** (`upstreams` or `model_routes` present): a `RoutingUpstreamClient`. Each `upstreams` entry is a provider with its own nested `fallback_upstreams` chain and optional `load_balance_group`. With `model_routes` but no `upstreams`, the top-level upstream and its fallbacks serve as a provider named `primary`. Any `upstreams` entry, configured or discovered, takes the top-level upstream and top-level `fallback_upstreams` out of service (`Config::serves_top_level_upstream`).
- **Fallback chain**: providers are tried in order when an attempt fails before the first chunk. A persisting context overflow is returned without trying the next provider.
- **Load-balance group**: among group members whose catalogs list the resolved model id, the member with the fewest outstanding requests is reserved (`balance.rs`); a member that fails before the first chunk with a dial failure, transport error, header timeout, 5xx or 429 is replaced by a sibling, each member at most once.
- **Model routes**: a request-model name or glob mapped to its own upstream. Routes are not listed in `/v1/models`, never inherit `upstream_api_key`, and keep declaration order (first matching glob wins).
- **Strict routing** (`strict_routing: true`): drops all fallback providers and their `exposed_model` aliases, canonical-key matching and unknown-model defaulting; an unresolvable nonblank model is a 400, including on `/v1/completions`.

Resolution order for a request model:

1. `Config::resolve_upstream_model`: a profile named after the request model with `upstream_model`, else the global `upstream_model`, else the name as sent. Strict routing honors only the exactly named profile.
2. `Gateway::normalize_upstream_model` against the catalog: exact id; a matching model route (name passes through unchanged); a unique canonical-key match (`canonical_model_key`: lowercase alphanumerics only); the first catalog model. A blank name selects the first catalog model. An unavailable catalog passes the name through, or is an error under strict routing.
3. In routing mode `RoutingModelCatalog::resolve` repeats the same ladder at dispatch to pick the provider: exact id, exact route name, route glob, canonical key, default.
4. The selected provider's `upstream_model` (and a fallback's) rewrites the id that is sent.

## Upstream health and probing

State lives in `src/upstream/health.rs`, one `EndpointHealth` per base URL plus API key, shared by every leaf client of that endpoint and carried across reloads by `HealthRegistry`.

- Only a failed dial on a request or a probe that gets no HTTP response marks an endpoint unreachable. Any HTTP response, to a request or a probe, marks it reachable.
- One background task per endpoint fetches `<base>/models` every `upstream_probe_interval_secs` (minimum 1), bounded by `connect_timeout_secs` plus 3 s. `ReloadableApp::load` completes one probe round before serving, and a reloaded generation probes its not-yet-probed endpoints before the swap.
- The request path performs no catalog network IO: `GET /v1/models`, model resolution and routing read the last good model lists. An unreachable endpoint keeps contributing its last good list.
- A standalone upstream (a one-provider chain outside any group) records nothing for the responses it gives; while unreachable, its requests fail with a 502 naming it, without dialing.
- Chain and group members: unreachable members are skipped; three consecutive counted failures put a member last in attempt order for 15 s; when every member is marked, all are tried in configured order. Request-shaped failures (400, 413, 415, 422, an in-stream `invalid_request_error`) and context overflows are never counted. A stream that runs to its end clears the count.

## Discovery

With `discovery.enabled: true`, `src/discovery.rs` browses mDNS for `_ai-gateway._tcp.local.` behind the `DiscoverySource` trait. The service type and TXT record are the DNS-SD profile of the Internet-Draft `draft-su-ai-gateway-discovery-00`; the service name is the draft's proposal and is not IANA-registered. Flare is one product that advertises this way. DNS-SD subtypes are not browsed.

`DiscoveredServer::from_instance` validates an advertisement, reading TXT keys case-insensitively:

- `txtvers` must be `1`; `tls` and `auth` must each be `0` or `1`; `path` must be a mount prefix (`is_mount_path`: `/`, or `/`-led segments with no trailing `/`, no empty, `.` or `..` segment, and only visible ASCII without `?`, `#`, `\` and `%`). A record that lacks one of the four, carries another value, or has SRV port 0 is ignored. None of the four has a default.
- `protocols` is optional: `chat-completions`, `responses` and `messages` map to `NativeApi::Chat`, `Responses` and `Messages`, and every other token is ignored.
- `id` is optional, non-empty printable ASCII; any other value counts as absent. Every other key is ignored.

A server is identified by its lower-case DNS-SD full name: the registry, the skipped map and the published order are keyed by it, and two instances that advertise the same `id` are two servers. The `id` has two uses: a record whose `id` differs from the stored one under the same full name changes the published set, and the `id` supplies the name suffix described below. A server that mDNS conflict resolution renames is the removal of one full name and the addition of another; while both are cached they have the same base URL, and `overlay` makes one upstream of them (`SkipReason::Duplicate`).

Each valid server becomes one `upstreams` entry appended by `overlay`: named after the instance (`ai-gateway` when the name is empty), in the load-balance group `discovered`, with `native_apis` from `protocols` and `discovery.api_key` when the server advertises `auth=1`. Its base URL is `<scheme>://<address>:<port><path>/v1`, with `https` for `tls=1` and nothing for a `path` of `/`. `path` is the mount prefix of the standard routes, not the API base path. The gateway connects by address, so an HTTPS server's certificate has to cover the address. A taken name gets a suffix: the first eight characters of the `id`, then the whole `id`, then the lowest free number from 2.

`choose_address` never picks an unspecified, multicast or IPv6 link-local address, and `MdnsSource` drops loopback addresses from what it resolves. An injected `DiscoverySource` is not filtered, which lets the integration tests in `tests/discovery.rs` advertise loopback listeners. With `discovery.allow` set, the address is chosen among the server's addresses inside those networks, and a server with none is skipped; so is one at the host and port of a configured upstream in service. With discovery enabled, any conforming server on the link that passes `discovery.allow` is used, and `discovery.api_key` is sent to each one that advertises `auth=1`.

Discovery never contacts a server; models and reachability come from the probers. A discovered upstream leaves the catalog once unreachable for 30 s (`UNREACHABLE_CATALOG_LIMIT`). `Watcher` in `src/reload.rs` rebuilds the generation when the published server set changes.

## `/debug` and the event hub

`--with-debug-ui` registers `/debug`, `/debug/{asset}`, `/debug/images/{hash}`, `/debug/upstreams` and `/debug/ws` and creates an enabled `MonitorHub`; otherwise the hub is `MonitorHub::disabled()` and the routes are 404.

**Events.** Request-path code reports `MonitorEventKind` events keyed by a `resp_…` id:

- `RequestStarted` carries the requested model, input statistics, a preview of the last user text, and a `DebugOrigin` (protocol, path, client `User-Agent`, stream flag) built by the HTTP layer. `RequestPayload` is the client's body as sent: on the engine path the handler hands it to `Gateway::stream_responses_from` in a `ClientCapture`, which the engine takes once the turn reports itself; a capture still in place after an error means the request was refused before any turn, and `report_refused` in `src/http.rs` records it.
- `UpstreamRequest` is one on-wire request, emitted by the leaf client with its target (upstream name, base URL, model sent). `UpstreamOutcome` is how that request ended: status, time to response headers, failure kind and message, and whether another attempt follows. The leaf emits it for both paths; the failover layer adds one when a chat stream opens and then fails before its first chunk. `will_retry` comes from `RetryHint`, which the failover layer (a later chain member exists) and the routing layer (a load-balance sibling is left) set on each attempt; dispatch never reads the hint.
- Text deltas, `FunctionCallArgumentsDelta` (with the tool name once known), `ToolPhase`, `Usage` (a running total), `FinalResponse`, `ResponseMeta` (HTTP status sent to the client and the finish reason), then `Completed` or `Failed`. The engine emits these directly; `native::observe` derives them from the relayed bytes of a forwarded response in each protocol.

**Hub.** `src/monitor.rs` serializes each event once into a `/debug/ws` frame, broadcasts it and retains it per request under the budgets at the top of the file. It derives what no single emitter knows: round and attempt numbers (an upstream request that follows an outcome with `will_retry` is the next attempt of the same round, any other opens a round), the first-token time, and the terminal status, where `incomplete` means the output was cut at a token limit. The request summary (`DebugRequest`) is sent again to live subscribers whenever one of its fields changes; a snapshot carries it once. Snapshot and live frames have the same shapes, and `hello` carries `DEBUG_PROTOCOL_VERSION`. Payloads are shown as sent, without redaction; base64 images are stored once by SHA-256 and served by `/debug/images/{hash}`.

**Upstreams report.** `UpstreamClient::describe_upstreams` (`src/upstream/describe.rs`) lists every endpoint with its role, chain and group membership, health and last good model list from in-memory state; `GET /debug/upstreams` serves it with the discovery flag from the configuration. It names no API key and performs no network IO.

**Page.** `src/debug/` is embedded with `include_str!` and served under a Content-Security-Policy with no inline script or style and no outside origin: `index.html`, `app.css`, and three ES modules. `core.js` is DOM-free (store, metrics, filters, conversation extraction, JSON tree and diff models, timeline model, hash routing) and is what `tests/debug_app.test.cjs` exercises under node; `ui.js` holds the widgets; `app.js` holds the socket and the views. There is no build step and no dependency. Untrusted content enters the document only as text nodes or through attribute setters, never as HTML, and styles are set through the CSSOM, never a `style` attribute. Views repaint at most once per animation frame, and a payload body is parsed only when a view needs it.

The disabled hub must stay zero-cost: emit through `emit_with` so the event is built only when enabled, and gate any clock read, loop or allocation that exists only for the hub on `is_enabled()`. An observer or hub failure must never change, delay or fail the relayed response. A field added to an event needs a Rust test, and one the page reads needs a case in `tests/debug_app.test.cjs`; `tests/debug_page.rs` covers what the hub is told over HTTP on both paths, the upstreams report and the served assets.

## Conventions

- `extra_body: BTreeMap<String, Value>` is flattened on `ResponsesRequest` and `ChatCompletionRequest`, so vendor-specific keys round-trip without schema changes. Prefer it to a typed field for a provider-specific knob. Request types do not use `deny_unknown_fields`; configuration types do. A wire field that is added gets a deserialize-then-serialize test.
- Explicit request values win over configured defaults (`merge_chat_kwargs_gap_fill`, `native::gap_fill`). The max-token aliases (`max_tokens`, `max_output_tokens`, `max_completion_tokens`) are one setting: a request that sets any suppresses every configured alias.
- Per-model request shaping is applied at the leaf (`finalize_request_for_backend`), keyed by the model id actually sent to the provider, so a routed or fallback target gets its own model's settings.
- Errors are `AppError`. `AppError::internal` logs the detail and returns `internal server error`; `with_client_message` separates logged and client text; `AppError::cancelled()` (499) is for a client that hung up; upstream attempt failures carry an `UpstreamFailure` kind that the failover and routing layers read.
- Seams are trait objects (`Arc<dyn UpstreamClient>`, `Arc<dyn SearchClient>`, `Arc<dyn DiscoverySource>`); tests inject mocks through them.
- Server logs use `tracing`. Stdout is for `configure`, `analyze-log` and `RawOutput` only.
- Long-running work on the request path selects on `tx.closed()` so a client hang-up cancels upstream work.
- No blocking IO on the tokio runtime: file reads, the request log append and log cleanup use `spawn_blocking`.
- Health and discovery timing uses `tokio::time::Instant`, so paused-clock tests can advance it.
- In-memory state is bounded: hub budgets, the unknown-tool counter key cap, the model-fallback warning map.

## Hard rules enforced in code

Do not change these without a strong reason and a matching test.

- **Failover only before the first chunk.** A mid-stream error or timeout ends the stream with that error; nothing is retried and no token is duplicated (`FailoverUpstreamClient::stream_after_prefetch`).
- **Routing providers are not failure fallbacks.** Only the selected provider's nested chain and its load-balance siblings are candidates.
- **Context overflow.** The leaf shrinks `max_tokens` and retries once (`dispatch_chat_stream`, floor `min_completion_tokens`); a second overflow is `UpstreamFailure::ContextOverflow` and never fails over.
- **Web-search round ceiling.** `WEB_SEARCH_ROUNDS_HARD_CEILING = 25` in `run_turn` caps `max_web_search_rounds`, and `0` means 25. At the limit the search tool is withdrawn and the model is asked once more to answer from the results it has; a further `web_search` call then takes the unknown-tool repair path.
- **Unknown-tool repair.** A tool call naming a tool that was not offered is hidden from the client, the whole batch is discarded, and one repair round runs (`UNKNOWN_TOOL_REPAIR_CEILING = 1`); a repeat ends the turn with `response.failed`, code `invalid_tool_call`.
- **Stop sequences.** More than `OPENAI_MAX_STOP_SEQUENCES = 4` is a 400 before the stream starts (`normalize_stop`); never truncate.
- **Hosted web search.** Without `brave_api_key` the hosted tool is stripped and a `tool_choice` it left unsatisfiable is relaxed to `auto`. On Messages the hosted tool is identified by a `web_search_*` tool `type`, never by name; a client function named `web_search` stays a client tool. Chat Completions has no hosted search.
- **Search actions.** Only search queries run; `open_page`, `find_in_page` and unknown actions fail the turn (`extract_web_search_query`). A failed or timed-out Brave call is injected as tool-result text so the turn can finish.
- **Mixed tool batches.** A batch that mixes a server-run search with client tools fails the turn (`handle_tool_calls`). Server tool batches run sequentially in model order; `parallel_tool_calls` is passed through, never forced.
- **Truncated tool call.** A `length` finish in the middle of a tool call drops the round's tool calls and ends the turn as incomplete.
- **`previous_response_id`** is a 400 from lowering (`validate_request`). There is no response store, and `store: true` is never forwarded.
- **Image generation tools** are accepted on the Responses surface and never sent upstream.
- **Request body limits.** `log_api_call` enforces `max_request_body_bytes` on every route: on the declared `Content-Length`, on the buffered read, and on the decoded size. `Content-Encoding` `zstd`, `gzip`, `deflate` and `br` are decoded before any handler runs; an unknown coding is a 415, corrupt data a 400, oversize a 413. WebSocket request frames have the same cap.
- **Upstream stream limits.** `max_sse_frame_bytes` caps one SSE frame on both paths. `ToolDeltaGate` caps tool-argument bytes buffered before a tool name at 256 KiB per call and 1 MiB per round.
- **Log redaction.** Logged request bodies pass `redact_payload_secrets` and the image-URI redactor; the upstream request log redacts URIs. Any logged surface that is added must do the same. `/debug` is not a log and is not redacted.
- **Responses WebSocket.** `GET /v1/responses` accepts one request frame (text JSON, or binary zstd JSON) and streams `response.*` events as text frames, closing after a terminal event; a GET without an upgrade is a 426. The protocol is undocumented upstream, so validate against a real codex session before changing the frame shape.

## Profile resolution

A profile is its `extends` templates merged in list order, then its own fields. Later values override earlier ones; `upstream_chat_kwargs` deep-merge; `system_prompt_prefix` values concatenate; `roles`, `capabilities` and `reasoning_effort` replace wholesale. Any key that names no typed profile field is shorthand for an `upstream_chat_kwargs` entry; an explicit `upstream_chat_kwargs` entry wins over the shorthand, and a key within edit distance 2 of a typed field is a parse error.

Which profile applies depends on the attribute:

- `upstream_model`: the profile named after the request model (`Config::resolve_upstream_model`).
- `system_prompt_prefix`, `roles`: the profiles matching the request model, the configured rewrite target and the resolved model; the request-model profile wins (`model_profiles_for_resolved_model`). The global prefix precedes the profile prefix.
- `upstream_chat_kwargs`, `template_family`, `reasoning_effort`, `reasoning_effort_map`: the profile for the model id sent to the provider (`policy_for_model`): exact name, else the one profile with the same canonical key.
- `capabilities`: the profile named after the listed model id, else the first profile whose `upstream_model` is that id.

The `*` profile applies only when no named profile matches; a matching profile that leaves an attribute unset falls through to the global value, not to `*`. Chat kwargs layer as request over provider `upstream_chat_kwargs` over profile over global.

## Testing

- Unit tests sit next to the code in `#[cfg(test)]` modules. Integration tests are topic-focused files under `tests/`; each compiles as its own crate and shares mocks, chunk builders and SSE collectors from `tests/common/`. Add a test to the file for its topic, and add shared helpers to `tests/common/` instead of copying them.
- Two styles of upstream double exist. In-process mocks implementing `UpstreamClient` and `SearchClient` drive a `Gateway` directly and suit engine, adapter and tool-loop behavior. `wiremock` servers behind the real `ReqwestUpstreamClient` suit anything about the wire: routing, fallback, health, native forwarding, headers, timeouts.
- Mock streams should end the way real upstreams do, with a final chunk carrying a `finish_reason`; a test of a stream that ends without one should say so.
- Streaming tests collect events and assert on the sequence, never on timing. Health, probing and keep-alive tests use tokio's paused clock.
- Converter changes need both the streaming and the collected (non-streaming) path covered. Anthropic stream shape is checked with `adapters::responses_to_anthropic::conformance::{assert_stream_conformant, assert_sse_conformant}`.
- Tests must not read the developer's real configuration: build a `Config` in code or load an explicit temporary path.

## Gotchas

- `flatten_content` defaults to `true`: a message whose content array holds only text parts is sent upstream as one string.
- The engine clamps an unmapped reasoning effort to `none`, `low` or `high` (`clamp_reasoning_effort`); a profile with a typed `reasoning_effort` block passes unmapped levels through instead.
- The paths differ in small ways: template-family kwargs (`kimi`, `deepseek`) are detected from the model id on the engine path but applied on the native chat path only when `template_family` is configured, and Anthropic `top_k` is a 400 on the engine path but forwarded on the native path.
- `OPENAI_API_KEY` is a fallback for `upstream_api_key` only when neither the file nor `LLMCONDUIT_UPSTREAM_API_KEY` sets one.
- Environment overrides and `--model-route` specs are re-applied on every reload. A reload that changes `bind_addr` or `debug_log_max_age_hours` is rejected as a whole. `.toml` config files are read-only; `configure` writes YAML and refuses a `.toml` path.
- `/v1/models` is reshaped to the Anthropic list format when the request carries `anthropic-version` or `anthropic-beta`. The upstream `ETag` is returned only when the body is one upstream's list, unreshaped and unfiltered.
- `/health` returns `{"status":"healthy"}` and `/` returns `{"status":"ok"}`; there is no `/healthz`. `/v1/messages` answers `HEAD` and `OPTIONS` with `204` and `Allow: POST, HEAD, OPTIONS`.
- Responses on the three surfaces carry `x-llmconduit-model` (the served model) and, when it differs, `x-llmconduit-requested`; error responses the gateway generates itself carry neither.
- Model routes and discovered upstreams write the top-level `upstream_request_log_path`. Log cleanup runs once at startup and removes only top-level `*.json` and `*.ndjson` files in the request-log directories.
- `count_tokens` on the engine path calls the upstream's `/tokenize` at the server root; an endpoint that answers 404 or 405 is remembered as having none until it next becomes unreachable.
- A `thinking` block without an upstream signature gets a synthetic `llmconduit-synthetic-v1:` signature (`SYNTHETIC_SIGNATURE_PREFIX`), which is stripped again on Anthropic ingress.
- `response.web_search_results` is a non-standard internal event read only by the Anthropic converter; `estimated_input_tokens` on `response.created` is internal too and is stripped by `responses_wire_event_data`.
- Don't add CI or new top-level files without checking with the user.
