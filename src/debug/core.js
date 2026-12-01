// DOM-free logic of the /debug page: the request store fed by /debug/ws,
// derived metrics, filters, payload-to-conversation extraction, the JSON tree
// and diff models, the timeline model and URL-hash routing. Nothing here
// touches the document, so tests/debug_app.test.cjs runs it under node.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Characters of payload bodies kept per request and across all requests, and
// characters of streamed text kept per request. Oldest content yields first.
const PAYLOAD_CHAR_LIMIT = 24 * 1024 * 1024;
const TOTAL_PAYLOAD_CHAR_LIMIT = 128 * 1024 * 1024;
const SEGMENT_CHAR_LIMIT = 256 * 1024;
// Parsed payload bodies kept alive at once.
const PARSE_CACHE_SIZE = 8;
// A payload refers to an image the server extracted from it as this prefix
// followed by the image's SHA-256; /debug/images/<sha256> serves the bytes.
export const IMAGE_REFERENCE_PREFIX = "llmconduit-image:";
const RECONNECT_BASE_MS = 500;
const RECONNECT_MAX_MS = 15_000;

export const STATUS_LABELS = {
  running: "Running",
  completed: "Completed",
  incomplete: "Incomplete",
  failed: "Failed",
};
export const PROTOCOL_LABELS = {
  messages: "Messages",
  responses: "Responses",
  responses_ws: "Responses WS",
  chat: "Chat",
  completions: "Completions",
};
export const PATH_LABELS = { native: "native", engine: "engine" };
const PROTOCOL_ROUTES = {
  messages: "/v1/messages",
  responses: "/v1/responses",
  responses_ws: "/v1/responses",
  chat: "/v1/chat/completions",
  completions: "/v1/completions",
};

// Capped exponential backoff between WebSocket connection attempts.
export const reconnectDelayMs = (attempt) => Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** attempt);

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

export const formatCount = (value) => Number(value || 0).toLocaleString("en-US");

export function formatCompact(value) {
  const n = Number(value || 0);
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 10e3) return `${Math.round(n / 1e3)}k`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

// A duration in the unit that keeps three significant figures readable.
export function formatDuration(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return "";
  const value = Math.max(0, Number(ms));
  if (value < 1000) return `${Math.round(value)} ms`;
  if (value < 10_000) return `${(value / 1000).toFixed(2)} s`;
  if (value < 60_000) return `${(value / 1000).toFixed(1)} s`;
  const minutes = Math.floor(value / 60_000);
  const seconds = Math.floor((value % 60_000) / 1000);
  if (minutes < 60) return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m`;
}

export function formatRelativeTime(ms, now) {
  if (!ms) return "";
  const seconds = Math.max(0, Math.floor((now - Number(ms)) / 1000));
  if (seconds < 5) return "now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m ago`;
}

// How long ago something happened, given its age in milliseconds.
export function formatAge(ms) {
  const seconds = Math.max(0, Math.round(Number(ms || 0) / 1000));
  if (seconds < 1) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${String(seconds % 60).padStart(2, "0")}s ago`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m ago`;
}

const pad2 = (n) => String(n).padStart(2, "0");

// Local wall-clock time, with milliseconds when `precise`.
export function formatClock(ms, precise = false) {
  if (!ms) return "";
  const date = new Date(Number(ms));
  const text = `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
  return precise ? `${text}.${String(date.getMilliseconds()).padStart(3, "0")}` : text;
}

export function formatBytes(value) {
  const bytes = Number(value || 0);
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export function formatTokensPerSecond(value) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "";
  return value >= 100 ? String(Math.round(value)) : value.toFixed(1);
}

// A context window in tokens as a short label: 131072 -> "128K".
export function formatContext(tokens) {
  const n = Number(tokens || 0);
  if (!n) return "";
  if (n >= 1024 * 1024) return `${+(n / 1024 / 1024).toFixed(1)}M`;
  if (n >= 1024) return `${Math.round(n / 1024)}K`;
  return String(n);
}

// The product a User-Agent names first, with its version: the family shown
// in the request list.
export function clientFamily(userAgent) {
  const text = String(userAgent || "").trim();
  if (!text) return { name: "", version: "", label: "" };
  const products = [...text.matchAll(/([A-Za-z][\w.-]*)\/([\w.-]+)/g)].map((m) => ({ name: m[1], version: m[2] }));
  let chosen = products[0] || { name: text.split(/[\s/(]/)[0], version: "" };
  const named = (pattern) => products.find((p) => pattern.test(p.name));
  if (/^Mozilla$/i.test(chosen.name)) {
    chosen = named(/^(Firefox|Edg|Chrome|Safari)$/i) || chosen;
  } else if (/^(Python|node|Go-http-client|Java)$/i.test(chosen.name) && products.length > 1) {
    // A runtime first: the library that follows says more.
    chosen = products[1];
  }
  let name = chosen.name;
  if (/^codex/i.test(name)) name = "codex";
  const version = chosen.version.split(".").slice(0, 3).join(".");
  return { name, version, label: version ? `${name} ${version}` : name };
}

// ---------------------------------------------------------------------------
// URL-hash routing: #/live, #/requests, #/requests/<id>[/<tab>[/<item>]],
// #/upstreams.
// ---------------------------------------------------------------------------

export const VIEWS = ["live", "requests", "upstreams"];
export const DETAIL_TABS = ["conversation", "wire", "timeline"];

export function parseHash(hash) {
  const parts = String(hash || "").replace(/^#\/?/, "").split("/").filter(Boolean).map((part) => {
    try { return decodeURIComponent(part); } catch (_) { return part; }
  });
  const view = VIEWS.includes(parts[0]) ? parts[0] : "live";
  const route = { view, id: null, tab: null, item: null };
  if (view === "requests" && parts[1]) {
    route.id = parts[1];
    route.tab = DETAIL_TABS.includes(parts[2]) ? parts[2] : null;
    route.item = route.tab && parts[3] ? parts[3] : null;
  }
  return route;
}

export function formatHash(route) {
  const parts = [VIEWS.includes(route.view) ? route.view : "live"];
  if (parts[0] === "requests" && route.id) {
    parts.push(route.id);
    if (route.tab) {
      parts.push(route.tab);
      if (route.item) parts.push(route.item);
    }
  }
  return `#/${parts.map(encodeURIComponent).join("/")}`;
}

// ---------------------------------------------------------------------------
// Images. The server replaces each base64 image in a payload with a
// reference string and serves the bytes itself; a remote image URL stays in
// the payload as text and is shown as a link, never fetched by the page.
// ---------------------------------------------------------------------------

// The SHA-256 a reference string names, or null for any other value.
export function imageReferenceHash(value) {
  if (typeof value !== "string" || !value.startsWith(IMAGE_REFERENCE_PREFIX)) return null;
  const hash = value.slice(IMAGE_REFERENCE_PREFIX.length);
  return /^[0-9a-f]{64}$/.test(hash) ? hash : null;
}

export const imageUrl = (hash) => `/debug/images/${hash}`;

// Where an image content block points, across the three protocols' shapes:
// { image: <sha256> } for an extracted image, { link: <url> } for a remote
// http(s) URL, or null when the block names neither.
function imageBlockMedia(block) {
  const candidates = [
    block.image_url && typeof block.image_url === "object" ? block.image_url.url : block.image_url,
    block.source && typeof block.source === "object" ? (block.source.data ?? block.source.url) : undefined,
    block.url,
  ];
  for (const candidate of candidates) {
    if (typeof candidate !== "string") continue;
    const hash = imageReferenceHash(candidate);
    if (hash) return { image: hash };
    if (/^https?:\/\//i.test(candidate)) return { link: candidate };
  }
  return null;
}

// Every image reference inside a JSON value, in document order, each once.
export function collectImageHashes(value, hashes = []) {
  if (typeof value === "string") {
    const hash = imageReferenceHash(value);
    if (hash && !hashes.includes(hash)) hashes.push(hash);
  } else if (Array.isArray(value)) {
    for (const item of value) collectImageHashes(item, hashes);
  } else if (value && typeof value === "object") {
    for (const item of Object.values(value)) collectImageHashes(item, hashes);
  }
  return hashes;
}

// ---------------------------------------------------------------------------
// Conversation extraction: turns a parsed request payload into a uniform
// list of items (message / tool_call / tool_result) plus the offered tools,
// covering OpenAI Chat Completions, Anthropic Messages and OpenAI Responses
// shapes, including reasoning carried as Responses `reasoning` items, chat
// `reasoning_content` and Anthropic `thinking` blocks.
// ---------------------------------------------------------------------------

function reasoningItemText(item) {
  const parts = [];
  for (const list of [item.summary, item.content]) {
    if (!Array.isArray(list)) continue;
    for (const block of list) {
      if (block && typeof block === "object" && typeof block.text === "string" && block.text) parts.push(block.text);
      else if (typeof block === "string" && block) parts.push(block);
    }
  }
  return parts.join("\n");
}

function parseJsonText(value) {
  if (typeof value !== "string") return value;
  try { return JSON.parse(value); } catch (_) { return value; }
}

// The tools a request offers, as { name, description, parameters, kind }.
// `kind` is "function" for a client tool and the tool's type otherwise (a
// hosted tool such as web_search).
export function toolsFromPayload(parsed) {
  if (!parsed || !Array.isArray(parsed.tools)) return [];
  const tools = [];
  for (const tool of parsed.tools) {
    if (!tool || typeof tool !== "object") continue;
    const fn = tool.function && typeof tool.function === "object" ? tool.function : null;
    const type = typeof tool.type === "string" ? tool.type : "function";
    const hosted = !fn && type !== "function" && type !== "custom" && tool.input_schema === undefined && tool.parameters === undefined;
    tools.push({
      name: (fn ? fn.name : tool.name) || type,
      description: (fn ? fn.description : tool.description) || "",
      parameters: fn ? fn.parameters : (tool.input_schema ?? tool.parameters ?? (hosted ? tool : undefined)),
      kind: hosted ? type : "function",
    });
  }
  return tools;
}

export function conversationFromPayload(parsed) {
  if (!parsed || typeof parsed !== "object") return null;
  const items = [];
  const pushReasoning = (text) => {
    items.push({ kind: "message", role: "reasoning", content: text || "[encrypted reasoning]" });
  };
  const pushFromContent = (role, content) => {
    if (content === null || content === undefined) return;
    if (typeof content === "string") {
      if (content) items.push({ kind: "message", role, content });
      return;
    }
    const blocks = Array.isArray(content) ? content : [content];
    // A message is its text, with one `[image]` marker per image block. A
    // message that names images also keeps `parts`: the same text split
    // around { image } / { link } entries, so the image can be shown where
    // its marker stands.
    let textBuf = "";
    let parts = [];
    let hasMedia = false;
    const appendText = (text) => {
      if (!text) return;
      if (textBuf) textBuf += "\n";
      textBuf += text;
      parts.push({ text });
    };
    const appendImage = (block) => {
      const media = imageBlockMedia(block);
      appendText("[image]");
      if (media) {
        parts[parts.length - 1] = media;
        hasMedia = true;
      }
    };
    const flushText = () => {
      if (textBuf) {
        const item = { kind: "message", role, content: textBuf };
        if (hasMedia) item.parts = parts;
        items.push(item);
      }
      textBuf = "";
      parts = [];
      hasMedia = false;
    };
    for (const block of blocks) {
      if (typeof block === "string") { appendText(block); continue; }
      if (!block || typeof block !== "object") continue;
      const t = block.type;
      if (t === "text" || t === "input_text" || t === "output_text" || typeof block.text === "string") {
        appendText(block.text || "");
      } else if (t === "thinking" || t === "redacted_thinking") {
        flushText();
        pushReasoning(typeof block.thinking === "string" && block.thinking ? block.thinking : "[redacted thinking]");
      } else if (t === "tool_use" || t === "server_tool_use") {
        flushText();
        items.push({ kind: "tool_call", name: block.name || "", call_id: block.id || "", arguments: block.input });
      } else if (t === "tool_result" || t === "web_search_tool_result") {
        flushText();
        items.push({
          kind: "tool_result",
          call_id: block.tool_use_id || "",
          output: block.content !== undefined ? block.content : block.output,
          is_error: block.is_error === true,
        });
      } else if (t === "refusal") {
        appendText(`[refusal] ${block.refusal || ""}`);
      } else if (t === "image" || t === "input_image" || t === "image_url") {
        appendImage(block);
      } else {
        appendText(`[${t || "block"}]`);
      }
    }
    flushText();
  };

  // Anthropic carries system content outside messages[]. It is kept as an
  // ordinary ordered entry, so later system and developer messages keep
  // their place.
  if (typeof parsed.system === "string" || Array.isArray(parsed.system)) {
    pushFromContent("system", parsed.system);
  }

  if (Array.isArray(parsed.messages)) {
    // Anthropic and OpenAI Chat Completions: top-level messages[].
    for (const msg of parsed.messages) {
      if (!msg) continue;
      const role = typeof msg.role === "string" ? msg.role : "user";
      if (role === "tool") {
        items.push({
          kind: "tool_result",
          call_id: msg.tool_call_id || "",
          output: msg.content !== undefined ? msg.content : msg.output,
        });
        continue;
      }
      if (role === "assistant") {
        // Reasoning lowered onto the chat assistant message.
        const reasoning = [msg.reasoning_content, msg.reasoning, msg.thinking].find((v) => typeof v === "string" && v);
        if (reasoning) pushReasoning(reasoning);
      }
      pushFromContent(role, msg.content);
      if (Array.isArray(msg.tool_calls)) {
        for (const tc of msg.tool_calls) {
          if (!tc) continue;
          const fn = tc.function || {};
          items.push({
            kind: "tool_call",
            name: fn.name || tc.name || "",
            call_id: tc.id || "",
            arguments: parseJsonText(fn.arguments),
          });
        }
      }
    }
  } else if (parsed.input !== undefined) {
    // OpenAI Responses: `input` is a string or an array of typed items.
    if (typeof parsed.instructions === "string" && parsed.instructions) {
      pushFromContent("instructions", parsed.instructions);
    }
    if (Array.isArray(parsed.input)) {
      for (const item of parsed.input) {
        if (!item) continue;
        if (typeof item === "string") {
          items.push({ kind: "message", role: "user", content: item });
          continue;
        }
        if (typeof item !== "object") continue;
        const t = item.type;
        if (t === "reasoning") {
          pushReasoning(reasoningItemText(item));
        } else if (t === "function_call") {
          items.push({ kind: "tool_call", name: item.name || "", call_id: item.call_id || item.id || "", arguments: parseJsonText(item.arguments) });
        } else if (t === "function_call_output") {
          items.push({ kind: "tool_result", call_id: item.call_id || "", output: parseJsonText(item.output) });
        } else if (t === "custom_tool_call") {
          items.push({ kind: "tool_call", name: item.name || "custom_tool", call_id: item.call_id || item.id || "", arguments: item.input });
        } else if (t === "custom_tool_call_output") {
          items.push({ kind: "tool_result", call_id: item.call_id || "", output: item.output });
        } else if (t === "tool_search_call") {
          items.push({
            kind: "tool_call",
            name: "tool_search",
            call_id: item.call_id || item.id || "",
            arguments: { execution: item.execution, arguments: item.arguments },
          });
        } else if (t === "tool_search_output") {
          items.push({
            kind: "tool_result",
            call_id: item.call_id || "",
            output: { status: item.status, execution: item.execution, tools: item.tools },
          });
        } else if (t === "local_shell_call") {
          items.push({ kind: "tool_call", name: "local_shell", call_id: item.call_id || item.id || "", arguments: item.action });
        } else if (t === "web_search_call") {
          items.push({
            kind: "tool_call",
            name: "web_search",
            call_id: item.id || "",
            arguments: item.action !== undefined ? item.action : item.query,
          });
        } else if (t === "image_generation_call") {
          items.push({
            kind: "tool_result",
            call_id: item.id || "",
            output: { status: item.status, revised_prompt: item.revised_prompt, result: item.result },
          });
        } else if (typeof item.role === "string") {
          pushFromContent(item.role, item.content);
        } else if (typeof item.text === "string") {
          items.push({ kind: "message", role: "user", content: item.text });
        } else {
          // An item of a type this view does not know is shown as its JSON.
          let detail;
          try { detail = JSON.stringify(item, null, 2); } catch (_) { detail = String(item); }
          items.push({ kind: "message", role: "meta", content: detail });
        }
      }
    } else if (typeof parsed.input === "string") {
      if (parsed.input) items.push({ kind: "message", role: "user", content: parsed.input });
    }
  } else if (typeof parsed.prompt === "string") {
    // Legacy completions.
    if (parsed.prompt) items.push({ kind: "message", role: "user", content: parsed.prompt });
  } else {
    return null;
  }

  return { items, tools: toolsFromPayload(parsed) };
}

// The conversation items of a complete (non-streamed) response body in any of
// the protocols: chat `choices`, a Messages `content` array, a Responses
// `output` list, or legacy completion text.
export function responseItemsFromPayload(parsed) {
  if (!parsed || typeof parsed !== "object") return [];
  let conversation = null;
  if (Array.isArray(parsed.choices)) {
    const messages = [];
    for (const choice of parsed.choices) {
      if (!choice) continue;
      if (choice.message) messages.push({ role: "assistant", ...choice.message });
      else if (typeof choice.text === "string") messages.push({ role: "assistant", content: choice.text });
    }
    conversation = conversationFromPayload({ messages });
  } else if (Array.isArray(parsed.output)) {
    conversation = conversationFromPayload({ input: parsed.output });
  } else if (Array.isArray(parsed.content)) {
    conversation = conversationFromPayload({ messages: [{ role: "assistant", content: parsed.content }] });
  }
  return conversation ? conversation.items : [];
}

const SYSTEM_ROLES = new Set(["system", "developer", "instructions"]);

// Split a conversation into its leading system entries and everything after.
export function splitSystem(items) {
  let index = 0;
  while (index < items.length && items[index].kind === "message" && SYSTEM_ROLES.has(items[index].role)) index++;
  return { system: items.slice(0, index), rest: items.slice(index) };
}

// Attach each tool result to the call it answers. A result whose call is not
// among the items stays where it is.
export function attachToolResults(items) {
  const calls = new Map();
  const out = [];
  for (const item of items) {
    if (item.kind === "tool_call") {
      const call = { ...item, result: undefined };
      if (item.call_id && !calls.has(item.call_id)) calls.set(item.call_id, call);
      out.push(call);
    } else if (item.kind === "tool_result" && calls.has(item.call_id) && calls.get(item.call_id).result === undefined) {
      calls.get(item.call_id).result = item;
    } else {
      out.push(item);
    }
  }
  return out;
}

// Split text at Markdown code fences into { type: "text" | "code" } blocks. A
// fence that is still open at the end (a stream in progress) yields a code
// block with `open: true`.
export function splitFences(text) {
  const blocks = [];
  const lines = String(text ?? "").split("\n");
  let buffer = [];
  let fence = null;
  const flush = (type, extra = {}) => {
    const body = buffer.join("\n");
    buffer = [];
    if (type === "text" && !body.trim()) return;
    blocks.push({ type, text: body, ...extra });
  };
  for (const line of lines) {
    const match = /^ {0,3}(`{3,}|~{3,})\s*([^`\s]*)[^`]*$/.exec(line);
    if (!fence) {
      if (match) {
        flush("text");
        fence = { marker: match[1], lang: match[2] || "" };
      } else {
        buffer.push(line);
      }
    } else if (match && match[1][0] === fence.marker[0] && match[1].length >= fence.marker.length && !match[2]) {
      flush("code", { lang: fence.lang, open: false });
      fence = null;
    } else {
      buffer.push(line);
    }
  }
  if (fence) flush("code", { lang: fence.lang, open: true });
  else flush("text");
  return blocks;
}

// A tool result as display text: a string as it is, text content blocks
// joined, anything else as formatted JSON.
export function toolOutputText(output) {
  if (output === null || output === undefined) return "";
  if (typeof output === "string") return output;
  if (Array.isArray(output) && output.every((part) => part && typeof part === "object" && typeof part.text === "string")) {
    return output.map((part) => part.text).join("\n");
  }
  try { return JSON.stringify(output, null, 2); } catch (_) { return String(output); }
}

// ---------------------------------------------------------------------------
// Payload bodies. A body is parsed when a view first needs it and the result
// is kept while the event is among the most recently used, so streaming text
// never re-parses a payload.
// ---------------------------------------------------------------------------

const parsedByEvent = new WeakMap();
const recentlyParsed = [];

// The parsed body of a payload event, or undefined when the event has no
// body (never retained, or dropped by a budget) or the body is not JSON.
export function parsePayload(event) {
  if (!event || !event.payload_preview) return undefined;
  const cached = parsedByEvent.get(event);
  if (cached && cached.text === event.payload_preview) {
    const at = recentlyParsed.indexOf(event);
    if (at > 0) { recentlyParsed.splice(at, 1); recentlyParsed.unshift(event); }
    return cached.value;
  }
  let value;
  try { value = JSON.parse(event.payload_preview); } catch (_) { value = undefined; }
  parsedByEvent.set(event, { text: event.payload_preview, value, conversation: undefined });
  recentlyParsed.unshift(event);
  while (recentlyParsed.length > PARSE_CACHE_SIZE) parsedByEvent.delete(recentlyParsed.pop());
  return value;
}

function payloadConversation(event) {
  const value = parsePayload(event);
  const entry = parsedByEvent.get(event);
  if (!entry) return null;
  if (entry.conversation === undefined) {
    entry.conversation = value && typeof value === "object" ? conversationFromPayload(value) : null;
  }
  return entry.conversation;
}

export const isPayloadEvent = (event) => event.kind === "upstream_request" || event.kind === "request_payload";

// The payload events of a request that the Wire tab lists, oldest first.
export function wirePayloads(request) {
  const entries = [];
  for (const event of request.events) {
    let label;
    let detail = "";
    if (event.kind === "request_payload") {
      label = "Client request";
      detail = PROTOCOL_LABELS[request.origin?.protocol] || "";
    } else if (event.kind === "upstream_request") {
      const attempt = event.attempt || {};
      label = "Upstream request";
      detail = [attempt.round ? `round ${attempt.round}` : "", attempt.attempt ? `attempt ${attempt.attempt}` : ""]
        .filter(Boolean).join(" · ");
      if (attempt.upstream) detail += `${detail ? " " : ""}→ ${attempt.upstream}`;
    } else if (event.kind === "final_response") {
      label = "Final response";
      detail = event.summary || "";
    } else {
      continue;
    }
    entries.push({
      key: String(event.sequence),
      kind: event.kind,
      label,
      detail,
      event,
      chars: event.payload_preview ? event.payload_preview.length : Number(event.payload_original_chars || 0),
      available: Boolean(event.payload_preview),
    });
  }
  return entries;
}

// Whether the client request and an upstream request of `request` have the
// same protocol shape, so a structural diff between them is meaningful: a
// forwarded request always, and a chat request the engine lowered to chat.
export function payloadsComparable(request) {
  const origin = request.origin;
  if (!origin) return false;
  return origin.path === "native" || origin.protocol === "chat";
}

// What the Conversation tab shows for a request.
//   source     the payload event the transcript is read from (null: none)
//   sources    payload events that could be chosen, newest upstream first
//   system     leading system entries      tools    offered tools
//   items      the remaining transcript, tool results attached to calls
//   response   blocks of the response that follows `source`
//   truncated  long string values were shortened by the server
//   notice     why the picture is incomplete, or ""
export function conversationView(request, sourceKey = null) {
  const sources = wirePayloads(request).filter((entry) => entry.kind !== "final_response").reverse();
  const usable = sources.filter((entry) => entry.available);
  const chosen = usable.find((entry) => entry.key === sourceKey)
    || usable.find((entry) => entry.kind === "upstream_request")
    || usable[0]
    || null;
  let conversation = chosen ? payloadConversation(chosen.event) : null;
  let source = chosen;
  let notice = "";
  if (chosen && !conversation) {
    // Not a conversation (for one, the server's notice that the payload's
    // structure exceeds the preview budget): fall back to an older payload.
    const fallback = usable.find((entry) => entry !== chosen && payloadConversation(entry.event));
    if (fallback) {
      source = fallback;
      conversation = payloadConversation(fallback.event);
      notice = "The newest payload cannot be shown as a conversation. This is the newest one that can.";
    }
  }
  if (!conversation) {
    const dropped = sources.find((entry) => !entry.available || entry.event.payload_truncated);
    if (dropped) {
      const entries = Number(dropped.event.payload_entry_count);
      const size = Number.isFinite(entries) && entries > 0 ? ` of ${formatCount(entries)} entries` : "";
      notice = `The payload${size} is not retained in a form that can be shown as a conversation. The Wire and Timeline tabs show what remains.`;
    }
    source = null;
  }
  const items = conversation ? conversation.items : [];
  const { system, rest } = splitSystem(items);
  const fromSequence = source ? Number(source.event.sequence) : 0;
  return {
    source,
    sources: usable,
    system,
    tools: conversation ? conversation.tools : [],
    items: attachToolResults(rest),
    response: responseBlocks(request, fromSequence),
    truncated: Boolean(source?.event.payload_truncated),
    notice,
  };
}

// The response of a request as display blocks: the streamed runs that follow
// the payload event numbered `fromSequence`, or, for a response that was not
// streamed, the items of its final payload.
//   { kind: "output" | "reasoning" | "note", text }
//   { kind: "tool_call", name, call_id, text }      (text: argument JSON so far)
export function responseBlocks(request, fromSequence = 0) {
  const blocks = [];
  for (const segment of request.segments) {
    if (Number(segment.payload_sequence || 0) < fromSequence) continue;
    if (segment.kind === "tool_call") {
      blocks.push({ kind: "tool_call", name: segment.name || "", call_id: segment.call_id || "", text: segment.text });
    } else {
      blocks.push({ kind: segment.kind === "tool" ? "note" : segment.kind, text: segment.text });
    }
  }
  if (blocks.some((block) => block.kind !== "note")) return blocks;
  const final = [...request.events].reverse().find((event) => event.kind === "final_response");
  const items = final ? responseItemsFromPayload(parsePayload(final)) : [];
  for (const item of items) {
    if (item.kind === "tool_call") {
      let text;
      try { text = typeof item.arguments === "string" ? item.arguments : JSON.stringify(item.arguments); } catch (_) { text = ""; }
      blocks.push({ kind: "tool_call", name: item.name, call_id: item.call_id, text: text ?? "" });
    } else if (item.kind === "message") {
      blocks.push({ kind: item.role === "reasoning" ? "reasoning" : "output", text: item.content });
    }
  }
  return blocks;
}

// The last `maxChars` characters of a request's response as blocks, for the
// live view: its streamed text, or the final payload of a response that was
// not streamed.
export function liveTail(request, maxChars) {
  const source = request.segments.length || request.status === "running"
    ? request.segments.map((segment) => ({ kind: segment.kind === "tool" ? "note" : segment.kind, name: segment.name || "", text: segment.text }))
    : responseBlocks(request);
  const blocks = [];
  let budget = maxChars;
  for (let i = source.length - 1; i >= 0 && budget > 0; i--) {
    const block = source[i];
    const text = block.text.length > budget ? block.text.slice(block.text.length - budget) : block.text;
    budget -= text.length;
    blocks.unshift({ kind: block.kind, name: block.name || "", text, clipped: text.length < block.text.length });
  }
  return blocks;
}

// ---------------------------------------------------------------------------
// Store: every retained request, rebuilt from /debug/ws frames. Views listen
// for "list-changed" (membership, order or a summary field changed) and
// "request-changed" (detail.id: anything about that request changed).
// ---------------------------------------------------------------------------

function omitPayloadBody(store, request, event) {
  const chars = event.payload_preview?.length || 0;
  if (!chars) return false;
  event.payload_original_chars ||= chars;
  event.payload_preview = null;
  event.payload_retention_omitted = true;
  request.payloadChars -= chars;
  store.payloadChars -= chars;
  request.local_payload_previews_omitted += 1;
  return true;
}

function enforceRequestPayloadBudget(store, request) {
  for (const event of request.events) {
    if (request.payloadChars <= PAYLOAD_CHAR_LIMIT) return;
    omitPayloadBody(store, request, event);
  }
}

// Returns the ids of the requests that lost a body.
function enforceTotalPayloadBudget(store) {
  const changed = new Set();
  if (store.payloadChars <= TOTAL_PAYLOAD_CHAR_LIMIT) return changed;
  // Oldest requests and oldest payloads yield first, as on the server.
  for (const id of [...store.order].reverse()) {
    const request = store.requests.get(id);
    if (!request?.payloadChars) continue;
    for (const event of request.events) {
      if (store.payloadChars <= TOTAL_PAYLOAD_CHAR_LIMIT) return changed;
      if (omitPayloadBody(store, request, event)) changed.add(id);
    }
  }
  return changed;
}

function enforceSegmentBudget(request) {
  let excess = request.segmentChars - SEGMENT_CHAR_LIMIT;
  while (excess > 0 && request.segments.length) {
    const first = request.segments[0];
    const dropped = Math.min(excess, first.text.length);
    if (dropped === first.text.length) request.segments.shift();
    else first.text = first.text.slice(dropped);
    request.segmentChars -= dropped;
    request.local_segments_omitted_chars += dropped;
    excess -= dropped;
  }
}

const sameRun = (a, b) => a.kind === b.kind
  && Number(a.payload_sequence || 0) === Number(b.payload_sequence || 0)
  && (a.call_id ?? null) === (b.call_id ?? null);

export class Store extends EventTarget {
  constructor() {
    super();
    this.requests = new Map();
    this.order = []; // Newest first.
    this.protocolVersion = 0;
    this.historyLimit = 0;
    this.retentionMs = 30 * 60 * 1000;
    // Characters of payload bodies held across all requests.
    this.payloadChars = 0;
    this.snapshotLoading = false;
    // A complete snapshot has been applied at least once.
    this.ready = false;
  }

  get(id) { return this.requests.get(id); }

  ensureRequest(id) {
    let request = this.requests.get(id);
    if (!request) {
      request = {
        response_id: id,
        model: "",
        status: "running",
        stats: {},
        segments: [],
        events: [],
        segmentChars: 0,
        // Characters of streamed text received, including text since dropped.
        streamedChars: 0,
        payloadChars: 0,
        local_payload_previews_omitted: 0,
        local_segments_omitted_chars: 0,
        // Bumped on every change, and on every change to the text or events,
        // so a view can tell what it has to redraw.
        version: 0,
        textVersion: 0,
        eventsVersion: 0,
      };
      this.requests.set(id, request);
      this.order.unshift(id);
    }
    return request;
  }

  removeRequest(id) {
    const request = this.requests.get(id);
    if (!request) return false;
    this.payloadChars -= request.payloadChars;
    this.requests.delete(id);
    this.order = this.order.filter((other) => other !== id);
    return true;
  }

  pruneExpired(now = Date.now()) {
    const cutoff = now - this.retentionMs;
    let changed = false;
    for (const id of [...this.order]) {
      const request = this.requests.get(id);
      const lastUpdate = Number(request?.updated_at_ms || request?.completed_at_ms || request?.started_at_ms || 0);
      if (lastUpdate && lastUpdate < cutoff) changed = this.removeRequest(id) || changed;
    }
    if (changed) this._emit("list-changed");
    return changed;
  }

  applyMessage(message) {
    switch (message.type) {
      case "hello":
        // A snapshot follows: on connect, and again whenever the server
        // resynchronizes a connection that fell behind. Every request is
        // rebuilt from it as a new object. Views are not notified until
        // snapshot_done, so a burst of hundreds of requests renders once and
        // a resynchronization does not blank the page.
        this.protocolVersion = Number(message.protocol_version || 0);
        this.historyLimit = Number(message.history_limit || 0);
        if (message.history_retention_ms) this.retentionMs = Number(message.history_retention_ms);
        this.requests.clear();
        this.order = [];
        this.payloadChars = 0;
        this.snapshotLoading = true;
        return;

      case "snapshot_done": {
        this.snapshotLoading = false;
        this.ready = true;
        // The list shows newest first, whatever order the snapshot used.
        this.order.sort((a, b) => Number(this.requests.get(b)?.started_at_ms || 0) - Number(this.requests.get(a)?.started_at_ms || 0));
        enforceTotalPayloadBudget(this);
        this._emit("list-changed");
        this._emit("snapshot");
        return;
      }

      case "request_upsert": {
        const id = message.request.response_id;
        const exists = this.requests.has(id);
        const request = this.ensureRequest(id);
        // The summary carries only server fields; locally tracked state on
        // the record is left alone.
        Object.assign(request, message.request);
        if (!exists) this.order = [id, ...this.order.filter((other) => other !== id)];
        this._changed(request, true);
        return;
      }

      case "request_remove":
        if (this.removeRequest(message.response_id) && !this.snapshotLoading) {
          this._emit("list-changed");
          this._emit("request-changed", { id: message.response_id, removed: true });
        }
        return;

      case "segment_append": {
        const request = this.ensureRequest(message.response_id);
        const segment = message.segment;
        request.updated_at_ms = segment.timestamp_ms || request.updated_at_ms;
        const last = request.segments[request.segments.length - 1];
        if (last && sameRun(last, segment)) {
          // One run of text: a live delta, or the next stored chunk of a run
          // in a snapshot.
          last.text += segment.text;
          if (!last.name && segment.name) last.name = segment.name;
        } else {
          request.segments.push({ ...segment });
        }
        request.segmentChars += segment.text.length;
        request.streamedChars += segment.text.length;
        enforceSegmentBudget(request);
        request.textVersion += 1;
        this._changed(request, false);
        return;
      }

      case "event_append": {
        const request = this.ensureRequest(message.response_id);
        const event = message.event;
        request.updated_at_ms = event.timestamp_ms || request.updated_at_ms;
        request.events.push(event);
        const bodyChars = event.payload_preview?.length || 0;
        request.payloadChars += bodyChars;
        this.payloadChars += bodyChars;
        enforceRequestPayloadBudget(this, request);
        const others = this.snapshotLoading ? new Set() : enforceTotalPayloadBudget(this);
        request.eventsVersion += 1;
        this._changed(request, false);
        for (const id of others) {
          const other = this.requests.get(id);
          if (other && other !== request) {
            other.eventsVersion += 1;
            this._changed(other, false);
          }
        }
        return;
      }

      case "usage": {
        const request = this.ensureRequest(message.response_id);
        request.usage = {
          prompt: Number(message.prompt || 0),
          completion: Number(message.completion || 0),
          total: Number(message.total || 0),
          cached: Number(message.cached || 0),
          reasoning: Number(message.reasoning || 0),
        };
        this._changed(request, true);
        return;
      }

      case "request_status": {
        const request = this.ensureRequest(message.response_id);
        request.status = message.status;
        request.completed_at_ms = message.completed_at_ms;
        request.updated_at_ms = message.completed_at_ms || request.updated_at_ms;
        request.error = message.error;
        this._changed(request, true);
        return;
      }
    }
  }

  // Note a change to `request`; `summary` when a field the list shows changed.
  _changed(request, summary) {
    request.version += 1;
    if (this.snapshotLoading) return;
    if (summary) this._emit("list-changed");
    this._emit("request-changed", { id: request.response_id });
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }
}

// ---------------------------------------------------------------------------
// Derived metrics
// ---------------------------------------------------------------------------

// The model the upstream is addressed with, or the one the client named.
export const servedModel = (request) => request.upstream?.model || request.model || "";

// Timing and throughput of a request at time `now`.
//   totalMs            receipt to completion (or to now while running)
//   ttftMs             receipt to first token, null before one arrived
//   generationMs       first token to completion (or now)
//   tokensIn/Out       reported usage; tokensOut is estimated from the
//                      streamed characters while the upstream has reported
//                      none (`estimated`)
//   tokensPerSecond    tokensOut over generationMs, null when either is unknown
export function requestMetrics(request, now = Date.now()) {
  const start = Number(request.started_at_ms || 0);
  const end = Number(request.completed_at_ms || 0) || Math.max(now, start);
  const first = Number(request.first_token_at_ms || 0);
  const usage = request.usage || null;
  const reported = usage ? Number(usage.completion || 0) : 0;
  const estimated = reported <= 0 && request.streamedChars > 0;
  const tokensOut = reported > 0 ? reported : (estimated ? Math.max(1, Math.round(request.streamedChars / 4)) : null);
  const generationMs = first ? Math.max(0, end - first) : null;
  // A response that arrives in one piece has no measurable generation span.
  const tokensPerSecond = tokensOut && generationMs && generationMs >= 50 ? tokensOut / (generationMs / 1000) : null;
  return {
    startedAtMs: start,
    totalMs: start ? end - start : null,
    ttftMs: first && start ? Math.max(0, first - start) : null,
    generationMs,
    tokensIn: usage ? Number(usage.prompt || 0) : null,
    tokensCached: usage ? Number(usage.cached || 0) : null,
    tokensOut,
    tokensReasoning: usage ? Number(usage.reasoning || 0) : null,
    tokensTotal: usage ? Number(usage.total || 0) : null,
    estimated,
    tokensPerSecond,
    running: request.status === "running",
  };
}

// At-a-glance state of the gateway for the top bar.
export function gatewaySummary(store, now = Date.now()) {
  let running = 0;
  let lastMinute = 0;
  let failedRecently = 0;
  for (const request of store.requests.values()) {
    if (request.status === "running") running++;
    const started = Number(request.started_at_ms || 0);
    if (now - started <= 60_000) lastMinute++;
    if (request.status === "failed" && now - Number(request.completed_at_ms || started) <= 5 * 60_000) failedRecently++;
  }
  return { running, lastMinute, failedRecently, retained: store.requests.size };
}

// Reachable and unreachable counts of an upstreams report.
export function upstreamHealthSummary(report) {
  const upstreams = Array.isArray(report?.upstreams) ? report.upstreams : [];
  const down = upstreams.filter((upstream) => !upstream.reachable);
  return { total: upstreams.length, reachable: upstreams.length - down.length, unreachable: down.length, down: down.map((u) => u.name) };
}

// ---------------------------------------------------------------------------
// Filters and search
// ---------------------------------------------------------------------------

export const emptyFilters = () => ({ q: "", status: [], protocol: "", path: "", model: "", upstream: "" });

// Whether any field of `filters` narrows the list.
export const filtersActive = (filters) => Boolean(
  filters.q || filters.status.length || filters.protocol || filters.path || filters.model || filters.upstream,
);

// Free-text match over the summary and everything retained for the request:
// streamed text, event summaries and payload bodies.
export function matchesSearch(request, query) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return true;
  const fields = [
    request.response_id, request.model, request.preview, request.error,
    request.upstream?.name, request.upstream?.model, request.upstream?.base_url,
    request.origin?.client, request.finish_reason,
  ];
  for (const field of fields) {
    if (field && String(field).toLowerCase().includes(q)) return true;
  }
  for (const segment of request.segments) {
    if (segment.text && segment.text.toLowerCase().includes(q)) return true;
    if (segment.name && segment.name.toLowerCase().includes(q)) return true;
  }
  for (const event of request.events) {
    if (event.summary && event.summary.toLowerCase().includes(q)) return true;
    if (event.payload_preview && event.payload_preview.toLowerCase().includes(q)) return true;
    if (event.attempt?.message && event.attempt.message.toLowerCase().includes(q)) return true;
  }
  return false;
}

export function matchesFilters(request, filters) {
  if (filters.status.length && !filters.status.includes(request.status)) return false;
  if (filters.protocol && request.origin?.protocol !== filters.protocol) return false;
  if (filters.path && request.origin?.path !== filters.path) return false;
  if (filters.model && servedModel(request) !== filters.model) return false;
  if (filters.upstream && request.upstream?.name !== filters.upstream) return false;
  return matchesSearch(request, filters.q);
}

// Ids of the requests that pass `filters`, newest first.
export function filterRequests(store, filters) {
  return store.order.filter((id) => matchesFilters(store.requests.get(id), filters));
}

// The values each filter can take, from the retained requests, and how many
// requests are in each status.
export function filterOptions(store) {
  const models = new Set();
  const upstreams = new Set();
  const protocols = new Set();
  const paths = new Set();
  const statuses = { running: 0, completed: 0, incomplete: 0, failed: 0 };
  for (const request of store.requests.values()) {
    if (servedModel(request)) models.add(servedModel(request));
    if (request.upstream?.name) upstreams.add(request.upstream.name);
    if (request.origin?.protocol) protocols.add(request.origin.protocol);
    if (request.origin?.path) paths.add(request.origin.path);
    if (statuses[request.status] !== undefined) statuses[request.status]++;
  }
  const sorted = (set) => [...set].sort((a, b) => a.localeCompare(b));
  return {
    models: sorted(models),
    upstreams: sorted(upstreams),
    protocols: Object.keys(PROTOCOL_LABELS).filter((protocol) => protocols.has(protocol)),
    paths: Object.keys(PATH_LABELS).filter((path) => paths.has(path)),
    statuses,
  };
}

// ---------------------------------------------------------------------------
// JSON tree model
// ---------------------------------------------------------------------------

export function jsonKind(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  return typeof value; // object, string, number, boolean
}

export const isContainer = (value) => value !== null && typeof value === "object";

// A path (array of keys and indices) as a JSONPath-like string.
export function jsonPathString(path) {
  let text = "$";
  for (const key of path) {
    if (typeof key === "number") text += `[${key}]`;
    else if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) text += `.${key}`;
    else text += `[${JSON.stringify(key)}]`;
  }
  return text;
}

// What a collapsed container shows in place of its children.
export function jsonSummary(value) {
  if (Array.isArray(value)) return value.length === 1 ? "1 item" : `${formatCount(value.length)} items`;
  const count = Object.keys(value).length;
  return count === 1 ? "1 key" : `${formatCount(count)} keys`;
}

// The value at `path` inside `root`, or undefined.
export function jsonAt(root, path) {
  let value = root;
  for (const key of path) {
    if (!isContainer(value)) return undefined;
    value = value[key];
  }
  return value;
}

// Paths of the keys and scalar values that contain `query`, in document
// order, at most `limit`. `truncated` tells that more exist.
export function searchJson(root, query, limit = 500) {
  const q = String(query || "").toLowerCase();
  const matches = [];
  let truncated = false;
  if (!q) return { matches, truncated };
  const visit = (value, path) => {
    if (matches.length >= limit) { truncated = true; return; }
    if (isContainer(value)) {
      const keys = Array.isArray(value) ? value.keys() : Object.keys(value);
      for (const key of keys) {
        if (matches.length >= limit) { truncated = true; return; }
        const child = value[key];
        const childPath = [...path, key];
        const inKey = typeof key === "string" && key.toLowerCase().includes(q);
        if (isContainer(child)) {
          if (inKey) matches.push({ path: childPath, inKey: true, inValue: false });
          visit(child, childPath);
        } else {
          const inValue = String(child).toLowerCase().includes(q);
          if (inKey || inValue) matches.push({ path: childPath, inKey, inValue });
        }
      }
    } else if (String(value).toLowerCase().includes(q)) {
      matches.push({ path, inKey: false, inValue: true });
    }
  };
  visit(root, []);
  return { matches, truncated };
}

// ---------------------------------------------------------------------------
// JSON diff: a tree that says, per key or array element, whether the two
// documents agree. Used to show what the gateway changed between the
// client's request and the request it sent upstream.
//   { key, status: "same" | "changed" | "added" | "removed", kind, a, b, children }
// `children` is present on a "changed" node whose sides are both objects or
// both arrays. `a` is absent on an added node and `b` on a removed one.
// ---------------------------------------------------------------------------

const LCS_CELL_LIMIT = 250_000;

function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

const containerKind = (value) => Array.isArray(value) ? "array" : (value && typeof value === "object" ? "object" : "value");

function diffNode(key, a, b) {
  if (canonical(a) === canonical(b)) return { key, status: "same", kind: containerKind(b), a, b };
  const kind = containerKind(a);
  if (kind !== "value" && kind === containerKind(b)) {
    return { key, status: "changed", kind, a, b, children: kind === "array" ? diffArrays(a, b) : diffObjects(a, b) };
  }
  return { key, status: "changed", kind: "value", a, b };
}

function diffObjects(a, b) {
  const children = [];
  for (const key of Object.keys(a)) {
    if (Object.prototype.hasOwnProperty.call(b, key)) children.push(diffNode(key, a[key], b[key]));
    else children.push({ key, status: "removed", kind: containerKind(a[key]), a: a[key] });
  }
  for (const key of Object.keys(b)) {
    if (!Object.prototype.hasOwnProperty.call(a, key)) children.push({ key, status: "added", kind: containerKind(b[key]), b: b[key] });
  }
  return children;
}

// Align two arrays on their equal elements (longest common subsequence), so
// an element inserted at the front does not make every later one "changed".
// Unmatched elements that face each other in a gap are paired as "changed".
function diffArrays(a, b) {
  const keysA = a.map(canonical);
  const keysB = b.map(canonical);
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && keysA[prefix] === keysB[prefix]) prefix++;
  let suffix = 0;
  while (suffix < a.length - prefix && suffix < b.length - prefix
    && keysA[a.length - 1 - suffix] === keysB[b.length - 1 - suffix]) suffix++;
  const midA = a.length - prefix - suffix;
  const midB = b.length - prefix - suffix;
  // Pairs of matched indices inside the middle, in order.
  const pairs = [];
  if (midA && midB && midA * midB <= LCS_CELL_LIMIT) {
    const width = midB + 1;
    const table = new Uint32Array((midA + 1) * width);
    for (let i = midA - 1; i >= 0; i--) {
      for (let j = midB - 1; j >= 0; j--) {
        table[i * width + j] = keysA[prefix + i] === keysB[prefix + j]
          ? table[(i + 1) * width + j + 1] + 1
          : Math.max(table[(i + 1) * width + j], table[i * width + j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < midA && j < midB) {
      if (keysA[prefix + i] === keysB[prefix + j]) { pairs.push([prefix + i, prefix + j]); i++; j++; }
      else if (table[(i + 1) * width + j] >= table[i * width + j + 1]) i++;
      else j++;
    }
  }
  const children = [];
  const same = (indexA, indexB) => children.push({ key: indexB, indexA, status: "same", kind: containerKind(b[indexB]), a: a[indexA], b: b[indexB] });
  const gap = (fromA, toA, fromB, toB) => {
    while (fromA < toA && fromB < toB) {
      const node = diffNode(fromB, a[fromA], b[fromB]);
      node.indexA = fromA;
      children.push(node);
      fromA++; fromB++;
    }
    for (; fromA < toA; fromA++) children.push({ key: fromA, indexA: fromA, status: "removed", kind: containerKind(a[fromA]), a: a[fromA] });
    for (; fromB < toB; fromB++) children.push({ key: fromB, status: "added", kind: containerKind(b[fromB]), b: b[fromB] });
  };
  for (let index = 0; index < prefix; index++) same(index, index);
  let atA = prefix;
  let atB = prefix;
  for (const [matchA, matchB] of pairs) {
    gap(atA, matchA, atB, matchB);
    same(matchA, matchB);
    atA = matchA + 1;
    atB = matchB + 1;
  }
  gap(atA, a.length - suffix, atB, b.length - suffix);
  for (let index = 0; index < suffix; index++) same(a.length - suffix + index, b.length - suffix + index);
  return children;
}

export const diffJson = (a, b) => diffNode(null, a, b);

// How many leading and trailing characters two texts share, so a view can
// point at the part that differs.
export function commonAffixes(a, b) {
  const limit = Math.min(a.length, b.length);
  let prefix = 0;
  while (prefix < limit && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < limit - prefix && a[a.length - 1 - suffix] === b[b.length - 1 - suffix]) suffix++;
  return { prefix, suffix };
}

// How many leaves of a diff were added, removed and changed.
export function diffCounts(node) {
  const counts = { added: 0, removed: 0, changed: 0 };
  const visit = (current) => {
    if (current.status === "same") return;
    if (current.children) { current.children.forEach(visit); return; }
    counts[current.status]++;
  };
  visit(node);
  return counts;
}

// The changed leaves of a diff as { path, status, a, b }, for a flat summary.
export function diffChanges(node, limit = 200) {
  const changes = [];
  const visit = (current, path) => {
    if (changes.length >= limit || current.status === "same") return;
    const here = current.key === null ? path : [...path, current.key];
    if (current.children) { current.children.forEach((child) => visit(child, here)); return; }
    changes.push({ path: here, status: current.status, a: current.a, b: current.b });
  };
  visit(node, []);
  return changes;
}

// ---------------------------------------------------------------------------
// Timeline model: the life of a request as rows of a waterfall. Times are
// milliseconds from receipt.
//   { key, kind, label, detail, startMs, endMs, state, event, attempt, children }
// `kind` selects the mark: "wait" (request sent until response headers),
// "stream" (first token until the end), "tool" (a tool phase with a
// duration), or "point" (an instant). `state` is "ok", "failed", "retry",
// "running" or "info". `event` is the timeline event whose payload the row
// can show.
// ---------------------------------------------------------------------------

const TOOL_PHASE_LABELS = {
  provider_tool_detected: "Server tool call detected",
  provider_tool_running: "Server tool running",
  provider_tool_completed: "Server tool completed",
  client_tool_handoff: "Tool call handed to the client",
  client_tool_result: "Tool result from the client",
  unknown_tool_rejected: "Unknown tool call rejected",
  unknown_tool_repair: "Repair round requested",
};

export function buildTimeline(request, now = Date.now()) {
  const origin = Number(request.started_at_ms || request.events[0]?.timestamp_ms || 0);
  const at = (timestamp) => Math.max(0, Number(timestamp || origin) - origin);
  const end = Number(request.completed_at_ms || 0) || Math.max(now, origin);
  const rows = [];
  const attempts = new Map();
  let openTool = null;
  for (const event of request.events) {
    const start = at(event.timestamp_ms);
    const key = `e${event.sequence}`;
    switch (event.kind) {
      case "request_started":
        rows.push({ key, kind: "point", label: "Request received", detail: event.summary, startMs: 0, endMs: null, state: "info", event: null });
        break;
      case "request_payload": {
        const received = rows.find((row) => row.label === "Request received" && !row.event);
        if (received) received.event = event;
        else rows.push({ key, kind: "point", label: "Client request", detail: event.summary, startMs: start, endMs: null, state: "info", event });
        break;
      }
      case "upstream_request": {
        const attempt = event.attempt || {};
        const row = {
          key,
          kind: "wait",
          label: `Upstream request${attempt.upstream ? ` → ${attempt.upstream}` : ""}`,
          detail: [attempt.round ? `round ${attempt.round}` : "", attempt.attempt ? `attempt ${attempt.attempt}` : ""].filter(Boolean).join(" · "),
          startMs: start,
          endMs: null,
          state: "running",
          event,
          attempt: { ...attempt },
          outcome: null,
        };
        attempts.set(`${attempt.round}/${attempt.attempt}`, row);
        rows.push(row);
        break;
      }
      case "upstream_response": {
        const outcome = event.attempt || {};
        const row = attempts.get(`${outcome.round}/${outcome.attempt}`);
        const state = outcome.failure ? (outcome.will_retry ? "retry" : "failed") : "ok";
        if (row && !row.outcome) {
          row.outcome = outcome;
          row.endMs = row.startMs + Number(outcome.elapsed_ms ?? (start - row.startMs));
          row.state = state;
        } else {
          // A second outcome of one attempt: a stream that opened and then
          // failed before its first chunk.
          if (row && outcome.failure) row.state = state;
          rows.push({
            key,
            kind: "point",
            label: outcome.failure ? "Stream failed before the first token" : "Upstream response",
            detail: outcome.upstream || "",
            startMs: start,
            endMs: null,
            state,
            event: null,
            outcome,
          });
        }
        break;
      }
      case "provider_tool_running":
        openTool = { key, kind: "tool", label: "Server tool", detail: event.summary, startMs: start, endMs: null, state: "running", event: null };
        rows.push(openTool);
        break;
      case "provider_tool_completed":
        if (openTool) {
          openTool.endMs = start;
          openTool.state = "ok";
          if (event.summary) openTool.detail = event.summary;
          openTool = null;
        } else {
          rows.push({ key, kind: "point", label: TOOL_PHASE_LABELS[event.kind], detail: event.summary, startMs: start, endMs: null, state: "info", event: null });
        }
        break;
      case "final_response":
        rows.push({ key, kind: "point", label: "Final response", detail: event.summary, startMs: start, endMs: null, state: "info", event });
        break;
      case "completed":
        rows.push({
          key, kind: "point",
          label: request.status === "incomplete" ? "Incomplete" : "Completed",
          detail: request.finish_reason ? `finish reason ${request.finish_reason}` : "",
          startMs: start, endMs: null, state: request.status === "incomplete" ? "retry" : "ok", event: null,
        });
        break;
      case "failed":
        rows.push({ key, kind: "point", label: "Failed", detail: event.summary, startMs: start, endMs: null, state: "failed", event: null });
        break;
      default:
        rows.push({
          key,
          kind: "point",
          label: TOOL_PHASE_LABELS[event.kind] || event.kind,
          detail: event.summary,
          startMs: start,
          endMs: null,
          state: "info",
          event: event.payload_preview ? event : null,
        });
    }
  }
  if (request.first_token_at_ms) {
    const first = at(request.first_token_at_ms);
    const stream = {
      key: "stream",
      kind: "stream",
      label: "Response stream",
      detail: "first token to the end",
      startMs: first,
      endMs: request.completed_at_ms ? at(request.completed_at_ms) : null,
      state: request.status === "running" ? "running" : "ok",
      event: null,
    };
    // After the row of the attempt that produced it.
    let index = rows.length;
    for (let i = 0; i < rows.length; i++) {
      if (rows[i].startMs > first) { index = i; break; }
    }
    rows.splice(index, 0, stream);
  }
  const totalMs = Math.max(1, end - origin, ...rows.map((row) => row.endMs ?? row.startMs));
  for (const row of rows) {
    if (row.endMs === null && row.kind !== "point") {
      // Still open: runs to now while the request runs, else to its end.
      row.endMs = totalMs;
    }
  }
  return { originMs: origin, totalMs, rows, running: request.status === "running" };
}

// The label of an axis tick: a round number without trailing zeros.
export function formatTick(ms) {
  if (ms === 0) return "0";
  if (ms < 1000) return `${+ms.toFixed(1)} ms`;
  if (ms < 60_000) return `${+(ms / 1000).toFixed(2)} s`;
  return `${+(ms / 60_000).toFixed(2)} min`;
}

// Round tick positions for an axis that spans `totalMs`: at most `maxTicks`
// steps of 1, 2 or 5 times a power of ten.
export function timelineTicks(totalMs, maxTicks = 6) {
  const raw = totalMs / Math.max(1, maxTicks);
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-9)));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((candidate) => candidate >= raw) || 10 * magnitude;
  const ticks = [];
  for (let value = 0; value <= totalMs + 1e-6; value += step) ticks.push(Math.round(value * 1000) / 1000);
  return ticks;
}

// ---------------------------------------------------------------------------
// Export: a curl command that replays the client's request, and one JSON
// bundle of everything retained for a request.
// ---------------------------------------------------------------------------

const BODY_DELIMITER = "LLMCONDUIT_REQUEST_BODY";

// A shell command that sends the client's request to the gateway at
// `baseUrl` again, or null when the request body is not retained. Images the
// hub extracted appear as references and are not restored.
export function curlCommand(request, baseUrl) {
  const event = request.events.find((candidate) => candidate.kind === "request_payload");
  if (!event || !event.payload_preview) return null;
  const protocol = request.origin?.protocol;
  const route = PROTOCOL_ROUTES[protocol] || "/v1/chat/completions";
  const lines = [`curl -sS${request.origin?.stream ? " -N" : ""} '${String(baseUrl).replace(/\/+$/, "")}${route}' \\`, "  -H 'content-type: application/json' \\"];
  if (protocol === "messages") lines.push("  -H 'anthropic-version: 2023-06-01' \\");
  lines.push(`  --data-binary @- <<'${BODY_DELIMITER}'`, event.payload_preview, BODY_DELIMITER);
  return lines.join("\n");
}

// Everything retained for a request as one JSON-serializable object. Payload
// bodies are embedded as JSON values where they parse.
export function requestBundle(request, exportedAtMs = Date.now()) {
  const summary = {};
  const local = new Set(["segments", "events", "segmentChars", "streamedChars", "payloadChars", "version", "textVersion", "eventsVersion",
    "local_payload_previews_omitted", "local_segments_omitted_chars"]);
  for (const [key, value] of Object.entries(request)) {
    if (!local.has(key)) summary[key] = value;
  }
  return {
    exported_at_ms: exportedAtMs,
    request: summary,
    metrics: requestMetrics(request, exportedAtMs),
    events: request.events.map((event) => {
      const { payload_preview: text, ...rest } = event;
      if (!text) return rest;
      let payload;
      try { payload = JSON.parse(text); } catch (_) { payload = text; }
      return { ...rest, payload };
    }),
    segments: request.segments.map((segment) => ({ ...segment })),
  };
}
