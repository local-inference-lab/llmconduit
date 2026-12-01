# llmconduit

llmconduit is a personal gateway in front of self-hosted model servers. One process serves three
client protocols and dispatches each request to the model server that has the requested model:

- **Anthropic Messages** (`/v1/messages`), the protocol Claude Code speaks.
- **OpenAI Responses** (`/v1/responses`, over HTTP and WebSocket), the protocol codex speaks.
- **OpenAI Chat Completions** (`/v1/chat/completions`).

A model server that implements the client's protocol itself, such as Flare, can be declared as
such (`native_apis`) and then receives the request unchanged apart from a few gateway-owned
fields. Any other OpenAI-compatible `/v1/chat/completions` server (vLLM, SGLang) is served by
converting the request to chat completions and the response back.

The gateway also provides model routing across several servers, fallback chains, load balancing,
per-model request defaults, server-side web search through Brave, configuration reload without a
restart, automatic discovery of model servers advertised on the local network, and a live request
inspector at `/debug`.

**The gateway has no authentication on any route, including `/debug`, and does not terminate
TLS.** It is built for one person on a trusted network. Access control is the bind address and
network placement: the default bind address is loopback, and binding anything wider exposes every
route to every host that can reach the port.

![llmconduit architecture: clients reach the three protocol surfaces through a middleware; a path decision sends each request to native forwarding or to the engine path; both dispatch through the upstream layer, which holds routing, endpoint health and discovery, to the model servers; the engine also calls Brave Search; both paths report to the debug hub.](architecture.svg)

## Quick start

```bash
cargo build --release
./target/release/llmconduit configure     # asks for the bind address, the upstream URL and keys
./target/release/llmconduit start
```

With no configuration file the gateway listens on `127.0.0.1:4000` and uses
`http://127.0.0.1:8000/v1` as its upstream. Check it:

```bash
curl http://127.0.0.1:4000/v1/models
curl http://127.0.0.1:4000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

A request without a `model` is served by the first model the upstream lists.

Point clients at the gateway instead of the model server. OpenAI-style clients take the base URL
`http://127.0.0.1:4000/v1`. Anthropic-style clients take `http://127.0.0.1:4000` and append
`/v1/messages` themselves. Any API key the client sends is ignored and never forwarded.

## Command line

```text
llmconduit [--with-debug-ui] [COMMAND]
```

Running without a command is `start` with the default configuration path.

| Command | Purpose |
|-|-|
| `start` | Serve. |
| `configure` | Prompt for the common settings and write them to the configuration file. |
| `analyze-log` | Report how stable the prefix of consecutive upstream requests is. See [Logging](#logging). |

| Flag | Applies to | Meaning |
|-|-|-|
| `--with-debug-ui` | all | Serve the traffic inspector at `/debug`. See [`/debug`](#debug). |
| `--config <PATH>` | all commands | Configuration file to use instead of the default path. |
| `--raw` | `start` | Write model output text to stdout as it streams, for requests on the engine path. Log output is discarded in this mode. |
| `--model-route <NAME=URL[,UPSTREAM_MODEL]>` | `start` | Add a model route; repeatable. `NAME` may be a glob. A route given here replaces a file route of the same name. |
| `--path <PATH>` | `analyze-log` | Request log to read instead of `upstream_request_log_path`. |
| `--pairs <N>` | `analyze-log` | Number of consecutive request pairs to report. Default `10`. |
| `--version` | | Print the version, the git commit it was built from and the build time. |

`configure` asks for the bind address, the upstream URL and key, an upstream model override, the
request log path, extra upstream chat kwargs, and the Brave settings and request timeout. It keeps
every other setting of an existing file, writes YAML with mode `0600`, and refuses a `.toml`
path. The file is rewritten from the parsed values, so comments in it are not preserved.

On SIGINT or SIGTERM the gateway stops accepting connections and lets requests in flight finish
for up to 30 seconds before it exits.

## Configuration

The configuration file is `llmconduit/config.yaml` in the platform configuration directory:
`~/.config/llmconduit/config.yaml` on Linux, or under `$XDG_CONFIG_HOME` when that is set. A
missing file means all defaults. A path ending in `.toml` is parsed as TOML with the same keys;
every other path is parsed as YAML.

**Unknown keys are rejected.** A key that names no setting, at the top level or inside an
upstream, a fallback upstream, a model-route table or the `discovery` table, is a startup error
that names the key. A model profile is the one place where other keys are accepted (see
[Model profiles](#model-profiles)).

Settings are resolved in this order, later sources winning: built-in defaults, the file,
environment variables, `--model-route` flags.

### Reload

The file is read every 500 ms. New contents are applied once two consecutive reads agree, so a
half-written save is never applied. Each request runs entirely on the configuration that was
active when it arrived; requests in flight finish on it. A successful reload logs
`configuration reloaded`.

- An empty, unreadable, deleted or invalid file leaves the active configuration in place and logs
  a warning. Fixing the file applies it.
- A reload that changes `bind_addr` or `debug_log_max_age_hours` is rejected as a whole; those two
  need a restart. Command-line flags are fixed for the life of the process.
- Environment variables and `--model-route` flags are applied again on every reload.
- Upstream health state and the `/debug` history survive a reload.

### Server

| Key | Type | Default | Meaning |
|-|-|-|-|
| `bind_addr` | socket address | `127.0.0.1:4000` | Address and port to listen on. |
| `max_request_body_bytes` | integer | `10485760` (10 MiB) | Largest accepted request body, after decompression. Larger bodies get HTTP 413. Also bounds one WebSocket request frame. Minimum 1024. |
| `request_timeout_secs` | integer | `60` | Longest wait for an upstream's response headers, for its first chunk, and between two chunks of a stream. Also bounds one Brave search. A forwarded non-streaming request is not bounded by it. |
| `connect_timeout_secs` | integer | `10` | Longest wait to establish a connection to an upstream or to Brave. |

### Upstream

These keys describe the single top-level upstream. It serves requests when `upstreams` is empty.

| Key | Type | Default | Meaning |
|-|-|-|-|
| `upstream_base_url` | URL | `http://127.0.0.1:8000/v1` | Base URL of the model server's OpenAI-compatible API. |
| `upstream_api_key` | string | unset | Sent to the upstream as a bearer token. |
| `upstream_model` | string | unset | Model id sent upstream in place of whatever the client names, unless a profile named after the client's model sets its own. Ignored under `strict_routing`. |
| `native_apis` | list of `chat`, `responses`, `messages` | `[]` | Client protocols this upstream serves itself. See [Native forwarding](#native-forwarding). |
| `fallback_upstreams` | list | `[]` | Upstreams tried, in order, when the top-level upstream fails before its first chunk. See [Fallback upstream entries](#fallback-upstream-entries). |
| `upstream_request_log_path` | path | unset | Append every request body sent upstream to this JSONL file. See [Logging](#logging). |

### Topology

| Key | Type | Default | Meaning |
|-|-|-|-|
| `upstreams` | list | `[]` | Model servers to route between by model id. See [Upstream entries](#upstream-entries). When the list is non-empty, the top-level upstream and the top-level `fallback_upstreams` are not used. |
| `model_routes` | map | `{}` | Request-model names or globs that go to their own upstream. See [Model route entries](#model-route-entries) and [Model routes](#model-routes). |
| `strict_routing` | boolean | `false` | Require exact model ids and disable every fallback. See [Strict routing](#strict-routing). |
| `upstream_probe_interval_secs` | integer | `5` | Seconds between background `/models` probes of each upstream. Values below 1 are treated as 1. See [Upstream health](#upstream-health). |
| `discovery` | table | off | Discovery of model servers advertised on the local network. See [Discovery](#discovery). |

#### Upstream entries

Each entry of `upstreams` accepts:

| Key | Type | Default | Meaning |
|-|-|-|-|
| `upstream_base_url` | URL | required | Base URL of the server. |
| `name` | string | `upstream-N` | Name used in logs and error messages. `N` is the 1-based position. |
| `upstream_api_key` | string | unset | Bearer token for this server. |
| `upstream_model` | string | unset | Pin the entry to one model: it lists only that model and every request sent to it carries that id. |
| `load_balance_group` | string | unset | Entries with the same group name share requests for the model ids they have in common. |
| `native_apis` | list | `[]` | Client protocols this server serves itself. |
| `upstream_chat_kwargs` | map | `{}` | Request defaults applied only when this entry serves the request. |
| `upstream_request_log_path` | path | unset | Request log for this entry. |
| `fallback_upstreams` | list | `[]` | Fallbacks of this entry only. |

#### Fallback upstream entries

Each entry of a `fallback_upstreams` list, top-level or nested in an upstream, accepts:

| Key | Type | Default | Meaning |
|-|-|-|-|
| `upstream_base_url` | URL | required | Base URL of the fallback server. |
| `name` | string | `fallback-N` | Name used in logs and error messages. |
| `upstream_api_key` | string | unset | Bearer token for this server. |
| `upstream_model` | string | unset | Model id sent to the fallback. Unset keeps the id the request was routed with. |
| `exposed_model` | string | unset | Lists this fallback in `/v1/models` under an alias and sends requests for the alias straight to it. Takes effect only in a configuration with `upstreams` or `model_routes`. |
| `native_apis` | list | `[]` | Client protocols this server serves itself. |
| `upstream_chat_kwargs` | map | `{}` | Request defaults applied only when this fallback serves the request. |
| `upstream_request_log_path` | path | unset | Request log for this fallback. |

#### Model route entries

`model_routes` maps a request-model name to an upstream. The value is a URL, or a table:

| Key | Alias | Meaning |
|-|-|-|
| `upstream_base_url` | `url` | Base URL of the route's upstream. Required. |
| `upstream_model` | `model` | Model id sent to it. Unset sends the client's name. |
| `api_key` | | Bearer token for it. A route never uses `upstream_api_key`. |
| `native_apis` | | Client protocols it serves itself. |

### Request shaping

| Key | Type | Default | Meaning |
|-|-|-|-|
| `system_prompt_prefix` | string | unset | Text placed before the system prompt of every request. |
| `upstream_chat_kwargs` | map | `{}` | Default request fields for every upstream request, for example `temperature` or `chat_template_kwargs`. A value the client sends wins. |
| `model_profiles` | map | `{}` | Per-model settings, keyed by model name. See [Model profiles](#model-profiles). |
| `model_profile_templates` | map | `{}` | Named groups of profile settings that profiles pull in with `extends`. |
| `template_family` | `kimi` or `deepseek` | unset | Chat-template family to assume for every model. Any other value is ignored. See [Template family](#template-family). |
| `flatten_content` | boolean | `true` | Send a message whose content is a list of text parts as one string. |
| `min_completion_tokens` | integer | `4096` | Lowest output-token budget the gateway will reduce a request to when it retries after a context-window overflow. Minimum 1. |

### Web search

| Key | Type | Default | Meaning |
|-|-|-|-|
| `brave_api_key` | string | unset | Brave Search API key. Setting it enables server-side web search. |
| `brave_base_url` | URL | `https://api.search.brave.com/res/v1` | Brave API endpoint. |
| `brave_max_results` | integer | `5` | Results requested per search. |
| `max_web_search_rounds` | integer | `5` | Search rounds one request may run. `0` and every value above 25 mean 25. |

### Limits and logging

| Key | Type | Default | Meaning |
|-|-|-|-|
| `max_sse_frame_bytes` | integer | `8388608` (8 MiB) | Largest single event an upstream stream may carry. A larger or unterminated event ends the stream with an error. Minimum 1024. |
| `debug_log_max_age_hours` | integer | unset | At startup, delete old dump files from the request-log directories. See [Logging](#logging). Unset or `0` disables it. |

### Discovery table

| Key | Type | Default | Meaning |
|-|-|-|-|
| `discovery.enabled` | boolean | `false` | Browse the local network for advertised model servers and serve each conforming one found. See [Discovery](#discovery). |
| `discovery.api_key` | string | unset | Bearer token sent to every discovered server that advertises `auth=1`. Without it such servers are not used. |
| `discovery.allow` | list of CIDR networks | unset | When set, a server is reached only at an address inside one of these networks, and a server that advertises none is not used. A bare address names one host. |

### Environment variables

A variable that is unset or blank changes nothing. A numeric or boolean variable with a malformed
value is a startup error that names the variable.

| Variable | Overrides |
|-|-|
| `LLMCONDUIT_BIND_ADDR` | `bind_addr` |
| `LLMCONDUIT_UPSTREAM_BASE_URL` | `upstream_base_url` |
| `LLMCONDUIT_UPSTREAM_API_KEY` | `upstream_api_key` |
| `OPENAI_API_KEY` | `upstream_api_key`, only when neither the file nor `LLMCONDUIT_UPSTREAM_API_KEY` sets one |
| `LLMCONDUIT_UPSTREAM_MODEL` | `upstream_model` |
| `LLMCONDUIT_TEMPLATE_FAMILY` | `template_family` |
| `LLMCONDUIT_SYSTEM_PROMPT_PREFIX` | `system_prompt_prefix` |
| `LLMCONDUIT_UPSTREAM_REQUEST_LOG_PATH` | `upstream_request_log_path` |
| `LLMCONDUIT_UPSTREAM_CHAT_KWARGS_JSON` | `upstream_chat_kwargs`, as a JSON object that replaces the file's value |
| `LLMCONDUIT_UPSTREAM_PROBE_INTERVAL_SECS` | `upstream_probe_interval_secs` |
| `LLMCONDUIT_BRAVE_BASE_URL` | `brave_base_url` |
| `BRAVE_SEARCH_API_KEY` | `brave_api_key` |
| `LLMCONDUIT_BRAVE_MAX_RESULTS` | `brave_max_results` |
| `LLMCONDUIT_REQUEST_TIMEOUT_SECS` | `request_timeout_secs` |
| `LLMCONDUIT_CONNECT_TIMEOUT_SECS` | `connect_timeout_secs` |
| `LLMCONDUIT_MAX_WEB_SEARCH_ROUNDS` | `max_web_search_rounds` |
| `LLMCONDUIT_FLATTEN_CONTENT` | `flatten_content` (`true` or `false`) |
| `LLMCONDUIT_DEBUG_LOG_MAX_AGE_HOURS` | `debug_log_max_age_hours` |
| `LLMCONDUIT_MIN_COMPLETION_TOKENS` | `min_completion_tokens` (at least 1) |
| `LLMCONDUIT_MAX_SSE_FRAME_BYTES` | `max_sse_frame_bytes` (at least 1) |
| `LLMCONDUIT_MAX_REQUEST_BODY_BYTES` | `max_request_body_bytes` (at least 1) |
| `RUST_LOG` | Log filter. Default `info`. |

The topology keys, `native_apis`, `strict_routing`, profiles and the `discovery` table have no
environment variable.

## Upstream topology

### One upstream

```yaml
bind_addr: "127.0.0.1:4000"
upstream_base_url: "http://127.0.0.1:8000/v1"
```

Add `fallback_upstreams` to try other servers when it fails:

```yaml
upstream_base_url: "http://127.0.0.1:8000/v1"
fallback_upstreams:
  - name: "backup"
    upstream_base_url: "http://10.0.0.8:8000/v1"
```

### Several upstreams

```yaml
upstreams:
  - name: "big"
    upstream_base_url: "http://10.0.0.5:8000/v1"
  - name: "small"
    upstream_base_url: "http://10.0.0.6:8000/v1"
    fallback_upstreams:
      - name: "hosted"
        upstream_base_url: "https://api.example.com/v1"
        upstream_api_key: "..."
        upstream_model: "provider/model-id"
        exposed_model: "hosted-model"
```

`GET /v1/models` lists, entry by entry, each entry's models and then its `exposed_model` aliases;
an id that several entries list appears once. A request goes to the first entry that lists its
model. When that entry
fails before its first chunk, only that entry's own `fallback_upstreams` are tried: the next entry
of `upstreams` is never used as a fallback.

### Load-balance groups

```yaml
upstreams:
  - name: "replica-0"
    upstream_base_url: "http://10.0.0.5:8000/v1"
    load_balance_group: "local"
  - name: "replica-1"
    upstream_base_url: "http://10.0.0.6:8000/v1"
    load_balance_group: "local"
```

Members of a group share the requests for each model id that more than one of them lists. Each
request goes to the member with the fewest requests outstanding from this gateway; ties go to the
member chosen least recently. A request counts from dispatch until its stream ends or the client
disconnects. When the chosen member cannot be reached, times out before sending headers, or
answers 5xx or 429 before its first chunk, the request is retried on another member, each member
at most once. Other statuses are returned to the client.

### Model routes

```yaml
model_routes:
  "claude-opus-*": "http://10.0.0.5:8000/v1"
  "claude-haiku-*":
    url: "http://10.0.0.6:8000/v1"
    model: "small-model"
    native_apis: [messages]
```

A route sends requests whose model matches its name to its own upstream. Names match
case-insensitively; a name containing `*`, `?` or `[...]` is a glob. An exact route name beats a
glob, and among globs the first one in the file wins. Routes are not listed in `/v1/models`. With
`model_routes` and no `upstreams`, models that match no route are served by the top-level
upstream.

### Model resolution

The model a client names is resolved in this order:

1. A profile named after it with `upstream_model` replaces it. Otherwise the top-level
   `upstream_model`, when set, replaces it.
2. An exact model id from an upstream's model list is used as is.
3. A matching model route takes the request.
4. A name that differs from exactly one listed id only by case or punctuation is corrected to
   that id.
5. Anything else, including a missing or blank model, is served by the first model of the first
   upstream that lists any. A named model that falls through to this default logs a warning.
   When no model list is available at all, the name is sent upstream as it is.

A response on one of the three protocol surfaces carries an `x-llmconduit-model` header with the
model that served it, and an `x-llmconduit-requested` header when the client asked for a
different name. Error responses that the gateway generates itself carry neither.

### Strict routing

`strict_routing: true` turns model resolution into an exact match:

- A named model must be an exact listed id, the name of a profile with `upstream_model`, or match
  a model route. Anything else is HTTP 400. Steps 4 and 5 above do not apply to named models.
- A missing or blank model still selects the first listed model.
- Every `fallback_upstreams` list is ignored, together with its `exposed_model` aliases. Members
  of a load-balance group still share requests.
- The top-level `upstream_model` is ignored. A per-entry `upstream_model` still applies.

It applies to all four inference routes, `/v1/completions` included.

## Native forwarding

`native_apis` on an upstream lists the client protocols that server implements itself: `chat` for
`/v1/chat/completions`, `responses` for `/v1/responses`, `messages` for `/v1/messages` and
`/v1/messages/count_tokens`.

```yaml
upstream_base_url: "http://127.0.0.1:8000/v1"
native_apis: [chat, responses, messages]
```

A request is forwarded natively when all of these hold:

- every upstream that could receive it lists the client's protocol: the selected upstream and all
  of its fallbacks, every member of its load-balance group, or the route's upstream;
- no profile that applies to the model has a `roles` block;
- it does not ask for hosted web search while `brave_api_key` is set.

Every other request is converted (see [Limitations](#limitations) for what conversion implies).

**What forwarding does.** The gateway sends the client's JSON body to the same path on the
upstream and relays the upstream's status, headers and body bytes to the client as they arrive.
Before sending, it changes only these fields of the body:

- `model` becomes the resolved model id.
- `system_prompt_prefix` is placed before the system text (`system`, `instructions`, or the
  first `system` message).
- Fields from `upstream_chat_kwargs` fill in what the client left unset: every key for Chat
  Completions; `temperature`, `top_p`, `top_k` and the output-token limit for Messages;
  `temperature`, `top_p` and the output-token limit for Responses.
- The profile's reasoning-effort mapping is applied to the protocol's effort field.
- A Chat Completions body gets `flatten_content` applied and, when a `template_family` is
  configured for the model, that family's `chat_template_kwargs`.
- A hosted web-search tool is removed when `brave_api_key` is unset, and a `tool_choice` that
  required it becomes `auto`.
- Responses `store: true` becomes `false`.

Client credentials (`Authorization`, `x-api-key`, `api-key`, `Cookie`) are dropped and the
upstream's configured key is sent. Other request headers, including `anthropic-version` and
`anthropic-beta`, are forwarded. Routing, fallback, load balancing and health work as for
converted requests: in a fallback chain, an attempt that fails with a non-2xx status, or whose
stream opens with an error event, moves on to the next fallback while one is left. The last
attempt's response is relayed as it is.

**What forwarding does not do.** The response is the upstream's own, so it names the upstream's
model id. The gateway does not retry with a smaller output budget after a context-window
overflow, does not repair calls to tools that were not offered, does not validate the request,
and does not write `--raw` output for it.

## Model profiles

A profile applies settings to one model. Profiles are keyed by model name:

```yaml
system_prompt_prefix: |
  Shared instructions for every request.

upstream_chat_kwargs:
  temperature: 0.7

model_profile_templates:
  thinking:
    chat_template_kwargs:
      enable_thinking: true

model_profiles:
  GLM-5.2:
    extends: [thinking]
    system_prompt_prefix: |
      Extra instructions for this model.
    upstream_chat_kwargs:
      parallel_tool_calls: true

  fast:
    upstream_model: "GLM-5.2"
```

Profile keys:

| Key | Meaning |
|-|-|
| `extends` | Templates from `model_profile_templates` to start from, applied in list order. The profile's own values override them. |
| `upstream_model` | Makes the profile name an alias: a request for it is served by this model. |
| `system_prompt_prefix` | Added after the global prefix and before the request's system prompt. |
| `upstream_chat_kwargs` | Request defaults for this model, merged over the global ones. |
| `template_family` | `kimi` or `deepseek`. See [Template family](#template-family). |
| `reasoning_effort` | Effort mapping and thinking switch. See [Reasoning effort](#reasoning-effort). |
| `reasoning_effort_map`, `reasoning_effort_default` | Effort mapping to arbitrary request fragments. See [Reasoning effort](#reasoning-effort). |
| `roles` | Message-role policy. See [Roles](#roles). |
| `capabilities` | Capabilities advertised to Anthropic clients. See [Capabilities](#capabilities). |

Any other key in a profile is shorthand for an entry of `upstream_chat_kwargs`, so
`chat_template_kwargs: {...}` at the profile level means
`upstream_chat_kwargs: {chat_template_kwargs: {...}}`. A key within two character edits of
`extends`, `upstream_model`, `system_prompt_prefix`, `template_family`, `roles`,
`reasoning_effort` or `capabilities` (for example `role`) is treated as a misspelling and is a
startup error.

Which profile applies:

- Request defaults, the template family and the effort mapping come from the profile named after
  the model id that is sent to the upstream.
- The prompt prefix and the role policy come from the profile named after the model the client
  asked for, or else the one named after the model it resolved to.
- A profile named `*` applies to models that have no profile of their own. A model with its own
  profile takes nothing from `*`.

Request defaults layer in this order, later ones winning: global `upstream_chat_kwargs`, the
profile's, the serving upstream entry's, the client's request. Nested maps such as
`chat_template_kwargs` are merged key by key. The three output-limit names (`max_tokens`,
`max_output_tokens`, `max_completion_tokens`) count as one setting: a request that sets any of
them gets none from the defaults.

`profiles/glm52.yaml` is a complete reference profile.

### Reasoning effort

Clients express how hard the model should think in different ways: `reasoning_effort` in Chat
Completions, `reasoning.effort` in Responses, and a `thinking` block with `output_config.effort`
in Messages. On converted requests the gateway sends one `reasoning_effort` value upstream. For a
Messages request that enables thinking, a budget of up to 5,000 tokens means `low`, up to 20,000
`medium`, and more `high`; no budget counts as 10,000. With adaptive thinking,
`output_config.effort` is used instead when present. A Messages request that does not enable
thinking carries no level.

Without an effort mapping in the profile, `none` and `low` are sent as they are and every other
level is sent as `high`. On natively forwarded requests the client's level is forwarded as sent,
and a profile mapping is written into the protocol's own effort field.

```yaml
model_profiles:
  GLM-5.2:
    reasoning_effort:
      default: high
      map:
        none: none
        minimal: none
        low: high
        medium: high
        xhigh: max
        "*": high
      thinking_param_name: enable_thinking
      thinking_param_value_on: true
      thinking_param_value_off: false
```

- `map` translates the client's level to the level sent upstream. `*` covers every level not
  listed. A level that is neither listed nor covered by `*` is sent unchanged.
- `default` is sent when the client names no level. It is sent as written, and the level it names
  always maps to itself.
- On Messages requests the gateway also writes an explicit thinking switch into
  `chat_template_kwargs`, because chat templates commonly treat a missing switch as "on" while
  Anthropic clients expect thinking to be off unless they enable it. `thinking_param_name` is the
  kwarg (default `enable_thinking`) and `thinking_param_value_on` / `thinking_param_value_off` are
  its two values (default `true` / `false`). The switch is off when the request does not enable
  thinking or when the level resolves to `none`. Without a `reasoning_effort` block the switch is
  still written, as `enable_thinking`, except for the `kimi` template family, which always keeps
  thinking on.
- When a Messages request does not enable thinking, reasoning text the model produces anyway is
  left out of the response.

`reasoning_effort_map` is the general form: each level maps to a fragment that is merged into
the upstream request, and the top-level `reasoning_effort` is removed. `reasoning_effort_default`
names the level used when the client sends none. A profile uses either this pair or the
`reasoning_effort` block, not both.

```yaml
model_profiles:
  some-model:
    reasoning_effort_default: high
    reasoning_effort_map:
      none: { chat_template_kwargs: { enable_thinking: false } }
      high: { chat_template_kwargs: { reasoning_effort: high } }
```

### Template family

Some chat templates need specific `chat_template_kwargs` to separate reasoning from the answer.
The gateway knows two families:

- `kimi`: sets `thinking: true` and `preserve_thinking: true`, and removes `enable_thinking`,
  `clear_thinking` and `reasoning_effort` from `chat_template_kwargs`.
- `deepseek`: sets `enable_thinking: true` unless a default already sets it, and copies the
  effort level into `chat_template_kwargs.reasoning_effort`.

On converted requests the family is detected from the model id (a name containing `kimi` or
`deepseek`); `template_family`, per profile or global, overrides detection. On natively forwarded
Chat Completions requests the kwargs are added only when `template_family` is configured.
`chat_template_kwargs` the client sends always win.

### Roles

A `roles` block decides what happens to each message role before a conversation is sent upstream.
It applies to converted requests, and a model with a `roles` block is never forwarded natively.
Without one, `developer` messages become `system` messages and the leading run of system messages
is merged into one.

```yaml
model_profiles:
  # Accepts system messages only at the start; later ones become user messages.
  Qwen3.5:
    roles:
      "*":       { action: reject }
      user:      {}
      assistant: {}
      tool:      {}
      system:
        - { when: inline, action: rewrite, target_role: user }
        - {}
      developer:
        - { when: inline, action: rewrite, target_role: user }
        - { action: rewrite, target_role: system }

  # Has no system or tool role.
  Gemma:
    roles:
      merge_adjacent: [user]
      "*":       { action: reject }
      user:      {}
      assistant: {}
      system:    { action: rewrite, target_role: user }
      tool:      { action: rewrite, target_role: user, tag: tool_result }
```

Each role maps to one rule or a list of rules; in a list the first rule whose `when` matches is
used. `*` covers roles without their own entry. A role with no rule and no `*` entry is rejected
with HTTP 400.

| Rule key | Values | Meaning |
|-|-|-|
| `when` | `always` (default), `leading`, `inline` | `leading` matches the first message sent upstream, `inline` every later one. |
| `action` | `accept` (default), `reject`, `drop`, `rewrite` | `reject` fails the request with HTTP 400, `drop` removes the message, `rewrite` changes its role. |
| `target_role` | string | The new role. Required with `rewrite`, invalid otherwise. |
| `tag` | string | Wrap the message text in `<tag>...</tag>`. |
| `tag_attributes` | map of strings | Attributes on the opening tag. Requires `tag`. |

`merge_adjacent` lists roles whose consecutive messages are joined into one, after rewrites. Only
`system`, `developer` and `user` may be listed.

### Capabilities

`capabilities` overrides what `/v1/models` tells Anthropic clients about a model. Each capability
that is configured replaces the upstream's (or the default, all unsupported) value for that
capability; the others are left as they are.

```yaml
model_profiles:
  GLM-5.2:
    capabilities:
      thinking: { types: [adaptive, enabled] }
      effort: { levels: [max, xhigh, high, medium, low, minimal, none] }
      structured_outputs: true
      image_input: false
```

`batch`, `citations`, `code_execution`, `image_input`, `pdf_input` and `structured_outputs` take
`true`, `false` or `{supported: ...}`. `thinking` takes `types` (`adaptive`, `enabled`), `effort`
takes `levels` (`max`, `xhigh`, `high`, `medium`, `low`, `minimal`, `none`), and
`context_management` takes `features` (`clear_thinking_20251015`, `clear_tool_uses_20250919`,
`compact_20260112`); each also takes `supported`, default `true`.

## Upstream health

The gateway tracks, per upstream endpoint, whether it is reachable and the last model list it
returned.

- A background task fetches each upstream's `/models` every `upstream_probe_interval_secs` (5 by
  default). All upstreams are probed once before the gateway starts serving. `GET /v1/models` and
  model resolution answer from these lists and never wait on an upstream.
- An upstream is marked unreachable when a connection to it cannot be established or a probe gets
  no HTTP response. Any HTTP response from it, to a request or a probe, marks it reachable again.
  Each change is logged once.
- An unreachable upstream keeps its last model list, so its models stay listed and routable.
- A request whose only possible upstream is unreachable fails immediately with HTTP 502 naming the
  upstream. Nothing else an upstream answers is held against it when it is the only candidate.
- In a fallback chain or a load-balance group, unreachable members are skipped and a member that
  failed three times in a row is tried last for 15 seconds. Errors caused by the request itself
  (400, 413, 415, 422) do not count. When every member is marked, all are tried anyway.
- A failure after the first chunk of a response is passed to the client. It is never retried,
  because output has already been delivered.

## Discovery

```yaml
discovery:
  enabled: true
  api_key: "..."              # only for servers that require a key
  allow: ["192.168.1.0/24"]   # optional
```

With `discovery.enabled: true` the gateway browses mDNS for the DNS-SD service
`_ai-gateway._tcp.local.` and serves every conforming server it finds, with no entry in the file.
The service type and its TXT record are the DNS-SD profile of the Internet-Draft
[`draft-su-ai-gateway-discovery-00`](https://datatracker.ietf.org/doc/html/draft-su-ai-gateway-discovery-00/).
The service name `ai-gateway` is that draft's proposal and is not registered with IANA. Flare
servers advertise this way unless started with `--no-advertise` or bound to loopback.

**With discovery enabled, the gateway uses any conforming server on the link that passes
`discovery.allow`, and sends `discovery.api_key` to every such server that advertises `auth=1`.**
mDNS advertisements are not authenticated, so any host on the link can publish one.
`discovery.allow` limits the addresses a server is accepted at.

**What a server advertises.** The gateway expects one DNS-SD instance per HTTP listener. The port
of the instance's SRV record is the listener's port. The gateway reads these keys of the TXT
record, without regard to the letter case of the key:

| Key | Required | Value | Meaning |
|-|-|-|-|
| `txtvers` | yes | `1` | Version of the key set. |
| `path` | yes | `/`, or a path such as `/ai` | The mount prefix the standard routes hang under, not the API base path. With `/` the routes are `/v1/chat/completions`, `/v1/models` and so on; with `/ai` they are `/ai/v1/...`. |
| `tls` | yes | `0` or `1` | `0` for plain HTTP, `1` for HTTPS. |
| `auth` | yes | `0` or `1` | `1` when the server requires a key. |
| `protocols` | no | comma-separated tokens | The protocols the server speaks itself. `chat-completions`, `responses` and `messages` are read; every other token is ignored. Without the key the server has no native protocol. |
| `id` | no | printable ASCII | An id of the server. It does not identify the server: servers are told apart by instance name, and two that advertise the same `id` are both used. The `id` supplies the suffix of an upstream name that is already taken. An empty value, or one that is not printable ASCII, counts as absent. |

An advertisement is ignored when it lacks a required key, carries any other value for one, or
has the port 0. No required key has a default. A `path` is valid when it is `/`, or starts with
`/`, does not end with `/`, has no empty, `.` or `..` segment, and holds only printable ASCII
without a space, `?`, `#`, `\` or `%`. Every other key, such as `product`, `auth_type` and
`role`, is ignored. The gateway takes the protocols from the TXT record and does not browse
DNS-SD subtypes.

**What the gateway does with it.** Each server becomes an upstream named after its mDNS instance
name, with the base URL `<scheme>://<address>:<port><path>/v1`: the scheme is `http` for `tls=0`
and `https` for `tls=1`, and a `path` of `/` adds nothing. A server at `192.168.1.20:8000` gets
`http://192.168.1.20:8000/v1` with `path=/` and `http://192.168.1.20:8000/ai/v1` with `path=/ai`.
Its `native_apis` are set from `protocols` (`chat-completions` is `chat`), and its key is
`discovery.api_key` when the server advertises `auth=1`. The models it serves and whether it is
reachable come from the regular `/models` probes, not from the advertisement. All discovered
servers are in one load-balance group, `discovered`, so servers that list the same model share
its requests.

- A server is skipped when it requires a key and `discovery.api_key` is unset, when none of its
  addresses is inside `discovery.allow`, or when it advertises no usable address. A server that
  advertises several addresses is reached at one inside `discovery.allow`. Loopback, unspecified,
  multicast and IPv6 link-local addresses are never used.
- The gateway connects to a server by address, not by host name, also over HTTPS. A certificate
  that does not cover the address fails verification, which makes the server unreachable. So does
  a self-signed certificate or one from a private authority: certificates are verified against
  the public web roots built into the gateway.
- A discovered server at the host and port of an upstream that is already configured is not added
  a second time. The configured entry is used.
- When the instance name is already the name of another upstream, the discovered upstream's name
  gets a suffix: the first eight characters of the server's `id`, or a number when it has none.
- In a file without `upstreams`, the discovered servers serve in place of the top-level upstream
  and its fallbacks while they are advertised, unless every discovered server is one of those
  configured upstreams or a route's upstream. In a file with `upstreams`, they are added after
  the configured entries.
- When an advertisement is withdrawn or expires, the upstream is removed. The advertisement of a
  server that was killed can outlive it, so a discovered upstream is also dropped from the model
  list once it has been unreachable for 30 seconds, and returns when it answers again.
- Changes are collected for half a second, a server that joins is probed, and the change is then
  applied and logged as `discovered server added` or `removed`.

Discovery needs multicast on the local network. A gateway in a Docker container must run with
host networking for it (see [Docker](#docker)); with the default bridge network no server is
found.

## Server-side web search

With `brave_api_key` set, the gateway runs web searches itself, so a model without internet
access can search:

1. A client sends a request with the hosted search tool: a tool of type `web_search` on
   Responses, or of a `web_search_*` type such as `web_search_20250305` on Messages.
2. The model sees a `web_search(query)` function. When it calls it, the gateway queries Brave and
   returns titles, URLs and snippets to the model.
3. The model answers or searches again, up to `max_web_search_rounds` rounds. At the limit the
   search tool is withdrawn and the model is asked to answer from what it has.

Responses clients see each search as a `web_search_call` item. Messages clients see
`server_tool_use` and `web_search_tool_result` blocks with the result links. A failed or
timed-out search is reported to the model as text, and the request continues.

Without `brave_api_key` the hosted tool is removed from the request. Chat Completions has no
hosted search tool; a function a client names `web_search`, on any protocol, is the client's own
tool and is returned to the client to run.

## `/debug`

`llmconduit start --with-debug-ui` serves a traffic inspector at `http://<bind_addr>/debug`. The
page is embedded in the binary and loads nothing from outside the gateway. It follows the system
light or dark theme, with a toggle in the top bar.

**`/debug` is unauthenticated and shows complete prompts, images and responses, unredacted.**
Anyone who can reach the port can read them. Use it only with a bind address you trust, such as
the loopback default.

The top bar shows the state of the page's connection to the gateway, the number of requests in
flight, the requests received in the last minute, the requests that failed in the last five
minutes, and how many upstreams are reachable. Three views sit under it, and the URL names the
view, the selected request and its tab (`#/live`, `#/requests/<id>/timeline`, `#/upstreams`), so a
reload or a pasted link returns to the same place.

**Live** shows each request in flight as a card: model, protocol, path, upstream, elapsed time,
tokens per second and the end of the streaming output, with reasoning set apart from answer text
and tool calls named. Requests that finished in the last 90 seconds stay below. With nothing in
flight the view lists the base URL to give each kind of client.

**Requests** lists every retained request, newest first: status (running, completed, incomplete,
failed), protocol (Messages, Responses, Responses WS, Chat, Completions), path (native or engine),
the model that served it, upstream, client, start time, duration, tokens in and out, tokens per
second, and the start of the last user message. A failed request shows its error instead. The list
filters by status, protocol, path, model and upstream, and its search matches ids, models, errors,
streamed text and the full text of every retained payload. Selecting a request opens:

- a summary: status and HTTP status, protocol, path, requested and served model, upstream name and
  base URL, client, time to first token, total time, prompt, cached, completion and reasoning
  tokens, tokens per second, finish reason, and the error text of a failed request. Buttons copy
  the request id, copy the client's request as a `curl` command against the gateway, and download
  everything retained for the request as one JSON file;
- **Conversation**: the system prompt, the tools offered with their parameter schemas, the
  messages with images shown inline, tool calls with their results attached, reasoning, and the
  response as it streams. The transcript is read from the request as it was sent upstream, or as
  the client sent it;
- **Wire**: the client's request, every request sent upstream (labelled with round, attempt and
  upstream) and the final response, as a collapsible JSON tree with search and copy. An upstream
  request can be shown as a diff against the client's request, which makes the gateway's changes
  (model id, system prompt prefix, sampling defaults, removed tools, `store`) visible; when the
  two are in different protocols they are shown side by side (Split) instead;
- **Timeline**: a waterfall from receipt to completion: each upstream request with its HTTP
  status, time to response headers and failure reason, a failover to the next upstream, the first
  token, server tool phases, and the end.

**Upstreams** lists every configured and discovered upstream with its base URL, role (primary,
fallback, model route), load-balance group, `native_apis`, whether it is reachable and since when,
the age of the last probe, the last error, the requests outstanding on a load-balanced upstream,
and the models it lists with their context windows. The same data is served as JSON at
`GET /debug/upstreams`; it contains no API keys.

| Key | Action |
|-|-|
| `j` / `k`, `↓` / `↑` | Move through the request list. With a request open, open the next one. |
| `Enter` | Open the request under the cursor. |
| `1` `2` `3` | Conversation, Wire, Timeline. |
| `/` | Search. |
| `Esc` | Leave the search field, close the open request, or clear the filters. |

Requests on `/v1/messages`, `/v1/responses` (HTTP and WebSocket), `/v1/chat/completions` and
`/v1/completions` are recorded on both paths, including requests the gateway refuses before
dispatch. `/v1/messages/count_tokens` and `/v1/models` are not. Token counts are the upstream's
own; where it reports none while a response streams, the page estimates the output from the text
and marks the figure with `~`.

History is kept in memory only and is gone after a restart. The inspector keeps up to 512
requests, drops a request 30 minutes after its last event, and holds at most 128 MiB of request
and response bodies (24 MiB per request), dropping the oldest bodies first. Without the
flag the `/debug` routes return 404 and nothing is recorded. The page stores its theme, filters
and tab choices in the browser's `localStorage`.

## Logging

Logs go to stdout. `RUST_LOG` sets the filter (default `info`).

For every request the gateway logs the method, path, body size, a SHA-256 of the body and a
summary of its shape, and afterwards the status, the model that served it and the elapsed time.
Bodies of up to 16 KiB are logged in full, with credential fields replaced by `[redacted]` and
every `data:` and `http(s)://` URI replaced by `<redacted uri>`.

### Upstream request log

`upstream_request_log_path` appends each request body the gateway sends to an upstream as one
JSON line: every converted chat request, including the retry after a context-window overflow, and
every natively forwarded body. `/v1/completions` bodies are not logged. In a body that contains a
`data:` or `http(s)://` URI, every such URI is written as `<redacted uri>`, so image data never
reaches the file.

Upstream entries and their fallbacks have their own `upstream_request_log_path`. Model routes and
discovered servers write to the top-level one. The file is append-only and is never rotated.

`debug_log_max_age_hours: N` deletes, once at startup, the `*.json` and `*.ndjson` files older
than `N` hours that sit directly in a directory holding a configured request log. It does not
match a log named `*.jsonl`, and it does match unrelated `.json` files in those directories.

### `analyze-log`

```bash
./target/release/llmconduit analyze-log
./target/release/llmconduit analyze-log --path /tmp/llmconduit-upstream.jsonl --pairs 20
```

Model servers reuse cached work for the part of a prompt that is identical to the previous
request, so a prompt whose early bytes change between turns is slow. `analyze-log` reads the
request log and, for each consecutive pair of requests, reports how many leading bytes they share
and which JSON paths differ, then lists the paths that change most often.

## Docker

```bash
docker build -t llmconduit .
docker run --rm -p 127.0.0.1:4000:4000 \
  --add-host=host.docker.internal:host-gateway \
  -e LLMCONDUIT_UPSTREAM_BASE_URL=http://host.docker.internal:8000/v1 \
  llmconduit
```

The image runs as a non-root user and sets `LLMCONDUIT_BIND_ADDR=0.0.0.0:4000`, so inside the
container the gateway listens on every interface. What can reach it is decided by how the port is
published: `-p 127.0.0.1:4000:4000` keeps it on the host's loopback, while `-p 4000:4000`
exposes it, unauthenticated, on every host interface.

To use a configuration file, mount it at `/home/nonroot/.config/llmconduit/config.yaml`.
Arguments after the image name replace the default `start`; end the `docker run` line with
`llmconduit start --with-debug-ui` to serve `/debug`. The image is built without the git
history, so `--version` reports the commit as `unknown`.

Discovery needs host networking, because mDNS multicast does not cross Docker's bridge network:

```bash
docker run --rm --network host \
  -e LLMCONDUIT_BIND_ADDR=127.0.0.1:4000 \
  -v "$HOME/.config/llmconduit/config.yaml:/home/nonroot/.config/llmconduit/config.yaml:ro" \
  llmconduit
```

With host networking the bind address is the host's own, so set it explicitly as above.

## Endpoints

| Method and path | Behavior |
|-|-|
| `POST /v1/messages` | Anthropic Messages, streaming and non-streaming. |
| `POST /v1/messages/count_tokens` | Token count for a Messages request. Forwarded to an upstream that lists `messages`; otherwise computed through the upstream's `/tokenize` API, and HTTP 404 when it has none. |
| `HEAD`, `OPTIONS /v1/messages` | `204` with `Allow: POST, HEAD, OPTIONS`. |
| `POST /v1/responses` | OpenAI Responses, streaming and non-streaming. |
| `GET /v1/responses` | WebSocket form of Responses: one request message, then one text message per response event. A plain `GET` gets `426 Upgrade Required`. |
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming and non-streaming. |
| `POST /v1/completions` | OpenAI text completions. The body is forwarded to the upstream the model resolves to and the response is relayed. |
| `GET /v1/models` | The models of all upstreams. With an `anthropic-version` or `anthropic-beta` header the list is in Anthropic's format and accepts `limit`, `after_id` and `before_id`. |
| `GET /health` | `{"status":"healthy"}` |
| `GET /` | `{"status":"ok"}` |
| `GET /debug`, `/debug/{app.js,ui.js,core.js,app.css}`, `/debug/images/{hash}`, `/debug/upstreams`, `/debug/ws` | The traffic inspector: page, assets, extracted images, upstream report and event stream. Only with `--with-debug-ui`. |

Request bodies may be compressed with `Content-Encoding: zstd`, `gzip`, `deflate` or `br`. Any
other path returns 404.

## Limitations

- **No authentication, no TLS, no rate limiting, no per-client accounting.** See the top of this
  document.
- **Nothing is stored.** There is no response store: `previous_response_id` is rejected with HTTP
  400 and `store` is never passed on as `true`. `/debug` history is in memory.
- **Conversion targets chat completions only.** A converted request is always sent to an
  upstream's `/v1/chat/completions`. Protocol features with no chat-completions equivalent are
  not available on converted requests: Anthropic `top_k` is rejected with HTTP 400, image
  generation tools are dropped, and at most 4 stop sequences are accepted.
- **Converted Messages requests are normalized.** Lines of the form `Today's date is YYYY-MM-DD.`
  are removed from the text of user messages, and lines starting with
  `x-anthropic-billing-header:` are removed from the system prompt.
- **Forwarded and converted requests behave differently.** The same client can get either path
  depending on configuration; see [Native forwarding](#native-forwarding) for what forwarding
  leaves out.
- **Web search is search only.** Opening a page or finding text in a page is not implemented, and
  a model response that mixes a server-side search with client tool calls fails the request.
- **Failures after the first chunk are not retried.**
- **Load is counted per gateway process.** Requests sent to a model server by anything else are
  not seen by load balancing.
- **Discovery needs multicast and does not authenticate advertisements.** Any host on the link
  can advertise a server. An HTTPS server is reached by address, so its certificate has to cover
  that address and chain to a public web root.

## Development

```bash
cargo test
cargo clippy --all-targets
cargo fmt
```

`AGENTS.md` describes the code layout and the rules the code enforces.

## License

MIT
