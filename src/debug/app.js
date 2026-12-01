// Entry module of the /debug page: the socket to /debug/ws, the app frame,
// and the Live, Requests and Upstreams views. The DOM-free logic lives in
// core.js and the shared widgets in ui.js.

import * as core from "./core.js";
import {
  JsonTree, append, attachTooltip, chevron, clear, copyButton, copyText, diffView, downloadJson, fold, h, icon,
  onNextFrame, pathBadge, prose, proseParts, protocolBadge, renderProse, setText, statusMark, toast,
  updateStatusMark,
} from "./ui.js";

// ---------------------------------------------------------------------------
// Preferences kept in localStorage: theme, filters, last tab, follow-tail and
// the wire view mode.
// ---------------------------------------------------------------------------

const PREFS_KEY = "llmconduit.debug.prefs";
const prefs = {
  theme: "auto",
  filters: core.emptyFilters(),
  tab: "conversation",
  follow: true,
  upstreamMode: "",
  plainMode: "tree",
};

function loadPrefs() {
  try {
    const saved = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
    if (["auto", "light", "dark"].includes(saved.theme)) prefs.theme = saved.theme;
    if (saved.filters && typeof saved.filters === "object") {
      const filters = core.emptyFilters();
      for (const key of ["q", "protocol", "path", "model", "upstream"]) {
        if (typeof saved.filters[key] === "string") filters[key] = saved.filters[key];
      }
      if (Array.isArray(saved.filters.status)) {
        filters.status = saved.filters.status.filter((status) => core.STATUS_LABELS[status]);
      }
      prefs.filters = filters;
    }
    if (core.DETAIL_TABS.includes(saved.tab)) prefs.tab = saved.tab;
    if (typeof saved.follow === "boolean") prefs.follow = saved.follow;
    if (["tree", "raw", "diff", "side"].includes(saved.upstreamMode)) prefs.upstreamMode = saved.upstreamMode;
    if (["tree", "raw"].includes(saved.plainMode)) prefs.plainMode = saved.plainMode;
  } catch (_) { /* unreadable preferences fall back to the defaults */ }
}

function savePrefs() {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch (_) { /* storage may be unavailable */ }
}

function applyTheme() {
  if (prefs.theme === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = prefs.theme;
}

// ---------------------------------------------------------------------------
// WebSocket connection to the hub, reconnecting with capped exponential
// backoff. Each message is applied to the store as it arrives.
// ---------------------------------------------------------------------------

class DebugSocket extends EventTarget {
  constructor(store) {
    super();
    this.store = store;
    // Connection attempts since the last one that delivered a snapshot.
    this.failedAttempts = 0;
    this.state = "connecting";
    this.retryAt = 0;
  }

  start() { this.connect(); }

  connect() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${scheme}://${location.host}/debug/ws`);
    this.setState("connecting");
    ws.addEventListener("open", () => this.setState("open"));
    ws.addEventListener("message", (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message.type === "hello") this.failedAttempts = 0;
        this.store.applyMessage(message);
      } catch (error) {
        console.error("invalid /debug/ws frame", error);
      }
    });
    ws.addEventListener("close", () => {
      const delay = core.reconnectDelayMs(this.failedAttempts);
      this.failedAttempts += 1;
      this.retryAt = Date.now() + delay;
      this.setState("closed");
      setTimeout(() => this.connect(), delay);
    });
  }

  setState(state) {
    this.state = state;
    this.dispatchEvent(new CustomEvent("state"));
  }
}

// ---------------------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------------------

const store = new core.Store();
const socket = new DebugSocket(store);

function navigate(route) {
  const hash = core.formatHash(route);
  if (location.hash === hash) return;
  location.hash = hash;
}

const kv = (key, value, title) => h("span", { class: "kv" },
  h("span", { class: "k", text: key }),
  h("span", { class: "v", text: value, title: title || value }));

function tokensText(metrics) {
  if (metrics.tokensIn === null && metrics.tokensOut === null) return "";
  const input = metrics.tokensIn === null ? "?" : core.formatCompact(metrics.tokensIn);
  const output = metrics.tokensOut === null ? "?" : `${metrics.estimated ? "~" : ""}${core.formatCompact(metrics.tokensOut)}`;
  return `${input} → ${output}`;
}

function rateText(metrics) {
  if (metrics.tokensPerSecond === null) return "";
  return `${metrics.estimated ? "~" : ""}${core.formatTokensPerSecond(metrics.tokensPerSecond)} tok/s`;
}

function prettyArguments(text) {
  try { return JSON.stringify(JSON.parse(text), null, 2); } catch (_) { return text; }
}

// ---------------------------------------------------------------------------
// Request list
// ---------------------------------------------------------------------------

const HEAD_COLUMNS = [
  ["", ""], ["Started", ""], ["Protocol", ""], ["Path", ""], ["Model", ""], ["Upstream", ""], ["Client", ""],
  ["Last user message", ""], ["Duration", "right"], ["Tokens in → out", "right"], ["Speed", "right"],
];

class RequestList {
  constructor(app) {
    this.app = app;
    this.filters = prefs.filters;
    this.ids = [];
    this.rows = new Map();
    this.cursorId = null;
    this.selectedId = null;
    // Free-text match results by request id, reused until the request changes.
    this.searchCache = new Map();

    this.searchInput = h("input", {
      type: "search", placeholder: "Search ids, models, prompts, payloads…", value: this.filters.q,
      attrs: { "aria-label": "Search requests", spellcheck: "false", autocomplete: "off" },
    });
    let searchTimer = 0;
    this.searchInput.addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => this.setFilter("q", this.searchInput.value.trim()), 140);
    });
    this.statusChips = {};
    const chips = h("div", { class: "chips", attrs: { role: "group", "aria-label": "Status" } });
    for (const status of Object.keys(core.STATUS_LABELS)) {
      const count = h("span", { class: "n" });
      const chip = h("button", {
        class: "chip", type: "button", dataset: { status },
        attrs: { "aria-pressed": String(this.filters.status.includes(status)) },
        on: { click: () => this.toggleStatus(status) },
      }, statusMark(status), count);
      this.statusChips[status] = { chip, count };
      chips.append(chip);
    }
    this.selects = {};
    for (const [key, label] of [["protocol", "Protocol"], ["path", "Path"], ["model", "Model"], ["upstream", "Upstream"]]) {
      const select = h("select", { class: "select", attrs: { "aria-label": label } });
      select.addEventListener("change", () => this.setFilter(key, select.value));
      this.selects[key] = { select, label, signature: null };
    }
    this.clearButton = h("button", { class: "icon-btn", type: "button", text: "Clear", hidden: true, on: { click: () => this.clearFilters() } });
    this.countNode = h("span", { class: "result-count" });
    const filters = h("div", { class: "filters" },
      h("label", { class: "search" }, icon("search"), this.searchInput, h("kbd", { text: "/" })),
      chips,
      h("div", { class: "selects" }, Object.values(this.selects).map((entry) => entry.select), this.clearButton),
      this.countNode);

    const head = h("div", { class: "list-head", attrs: { "aria-hidden": "true" } },
      HEAD_COLUMNS.map(([label, align]) => h("span", { class: align, text: label })));
    this.rowsNode = h("div", { class: "list-rows", attrs: { role: "list" } });
    this.emptyNode = h("div", { class: "empty", hidden: true });
    this.rowsNode.append(this.emptyNode);
    this.el = h("section", { class: "list-pane", attrs: { "aria-label": "Requests" } }, filters, head, this.rowsNode);
  }

  setFilter(key, value) {
    if (this.filters[key] === value) return;
    this.filters[key] = value;
    this.filtersChanged();
  }

  toggleStatus(status) {
    const at = this.filters.status.indexOf(status);
    if (at >= 0) this.filters.status.splice(at, 1);
    else this.filters.status.push(status);
    this.filtersChanged();
  }

  clearFilters() {
    Object.assign(this.filters, core.emptyFilters());
    this.searchInput.value = "";
    this.filtersChanged();
  }

  filtersChanged() {
    this.searchCache.clear();
    savePrefs();
    this.refresh();
  }

  matches(request, now) {
    const filters = this.filters;
    if (!filters.q) return core.matchesFilters(request, filters);
    if (!core.matchesFilters(request, { ...filters, q: "" })) return false;
    // The text search reads every retained payload, so its result is kept
    // until the request changes, and for a running request for a second.
    const cached = this.searchCache.get(request.response_id);
    if (cached && (cached.version === request.version || (request.status === "running" && now - cached.at < 1000))) {
      return cached.result;
    }
    const result = core.matchesSearch(request, filters.q);
    this.searchCache.set(request.response_id, { version: request.version, at: now, result });
    return result;
  }

  // Recompute which requests are listed and reconcile the rows.
  refresh() {
    const now = Date.now();
    this.ids = store.order.filter((id) => this.matches(store.get(id), now));
    const wanted = new Set(this.ids);
    for (const [id, row] of this.rows) {
      if (!wanted.has(id)) {
        row.el.remove();
        this.rows.delete(id);
        this.searchCache.delete(id);
      }
    }
    let previous = this.emptyNode;
    for (const id of this.ids) {
      let row = this.rows.get(id);
      if (!row) {
        row = this.makeRow(id);
        this.rows.set(id, row);
        this.updateRow(row, store.get(id), now);
      }
      if (previous.nextSibling !== row.el) previous.after(row.el);
      previous = row.el;
    }
    this.refreshFilterControls();
    const total = store.requests.size;
    setText(this.countNode, this.ids.length === total ? `${core.formatCount(total)} requests` : `${core.formatCount(this.ids.length)} of ${core.formatCount(total)}`);
    this.emptyNode.hidden = this.ids.length > 0;
    if (!this.ids.length) {
      clear(this.emptyNode);
      if (total) {
        append(this.emptyNode, [
          h("h2", { text: "No request matches the filters" }),
          h("p", { text: `${core.formatCount(total)} requests are retained.` }),
          h("button", { class: "btn", type: "button", text: "Clear filters", on: { click: () => this.clearFilters() } }),
        ]);
      } else {
        append(this.emptyNode, [
          h("h2", { text: store.ready ? "No requests yet" : "Connecting…" }),
          h("p", { text: "Requests appear here as clients send them. The Live view shows where to point each client." }),
        ]);
      }
    }
    if (this.cursorId && !wanted.has(this.cursorId)) this.cursorId = null;
    this.markSelection();
  }

  refreshFilterControls() {
    const options = core.filterOptions(store);
    for (const status of Object.keys(this.statusChips)) {
      const { chip, count } = this.statusChips[status];
      chip.setAttribute("aria-pressed", String(this.filters.status.includes(status)));
      setText(count, String(options.statuses[status]));
    }
    const lists = {
      protocol: options.protocols.map((value) => [value, core.PROTOCOL_LABELS[value]]),
      path: options.paths.map((value) => [value, core.PATH_LABELS[value]]),
      model: options.models.map((value) => [value, value]),
      upstream: options.upstreams.map((value) => [value, value]),
    };
    for (const [key, entry] of Object.entries(this.selects)) {
      const current = this.filters[key];
      const values = lists[key];
      // A chosen value stays selectable after its last request expired.
      if (current && !values.some(([value]) => value === current)) values.push([current, current]);
      const signature = JSON.stringify(values);
      if (signature !== entry.signature) {
        entry.signature = signature;
        clear(entry.select);
        entry.select.append(h("option", { value: "", text: `${entry.label}: all` }));
        for (const [value, label] of values) entry.select.append(h("option", { value, text: label }));
      }
      entry.select.value = current;
      entry.select.dataset.active = String(Boolean(current));
    }
    this.clearButton.hidden = !core.filtersActive(this.filters);
  }

  makeRow(id) {
    const cells = {
      status: h("span", { class: "c-status" }, statusMark("running", { iconOnly: true })),
      proto: protocolBadge(null),
      path: pathBadge(null),
      model: h("span", { class: "c-model" }),
      upstream: h("span", { class: "c-upstream" }),
      client: h("span", { class: "c-client" }),
      time: h("span", { class: "c-time" }),
      preview: h("span", { class: "c-preview" }),
      dur: h("span", { class: "c-dur" }),
      tokens: h("span", { class: "c-tokens" }),
      tps: h("span", { class: "c-tps" }),
    };
    const el = h("a", { class: "row", href: core.formatHash({ view: "requests", id }), attrs: { role: "listitem" } },
      cells.status,
      h("div", { class: "row-l1" }, cells.proto, cells.path, cells.model, cells.upstream, cells.client, cells.time),
      h("div", { class: "row-l2" }, cells.preview, cells.dur, cells.tokens, cells.tps));
    el.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
      event.preventDefault();
      this.app.openRequest(id);
    });
    return { id, el, cells, originKey: "" };
  }

  updateRow(row, request, now) {
    if (!request) return;
    const { cells } = row;
    const status = request.status;
    if (row.el.dataset.status !== status) {
      row.el.dataset.status = status;
      updateStatusMark(cells.status.firstChild, status, { iconOnly: true });
    }
    const origin = request.origin;
    const originKey = origin ? `${origin.protocol}/${origin.path}` : "";
    if (originKey !== row.originKey) {
      row.originKey = originKey;
      const proto = protocolBadge(origin?.protocol);
      const path = pathBadge(origin?.path);
      cells.proto.replaceWith(proto);
      cells.path.replaceWith(path);
      cells.proto = proto;
      cells.path = path;
    }
    const served = core.servedModel(request);
    setText(cells.model, served || "—");
    cells.model.title = request.model && request.model !== served ? `requested ${request.model}, served ${served}` : served;
    setText(cells.upstream, request.upstream?.name || "");
    cells.upstream.title = request.upstream?.base_url || "";
    const client = core.clientFamily(origin?.client);
    setText(cells.client, client.label);
    cells.client.title = origin?.client || "";
    cells.time.title = new Date(Number(request.started_at_ms || 0)).toLocaleString();
    if (status === "failed" && request.error) {
      setText(cells.preview, request.error);
      cells.preview.title = request.preview ? `${request.error}\n\nLast user message: ${request.preview}` : request.error;
      cells.preview.classList.add("err-text");
    } else {
      setText(cells.preview, request.preview || "");
      cells.preview.title = request.preview || "";
      cells.preview.classList.remove("err-text");
    }
    this.updateRowClock(row, request, now);
  }

  // The cells that change with time alone.
  updateRowClock(row, request, now) {
    const metrics = core.requestMetrics(request, now);
    setText(row.cells.time, core.formatRelativeTime(request.started_at_ms, now));
    setText(row.cells.dur, core.formatDuration(metrics.totalMs));
    setText(row.cells.tokens, tokensText(metrics));
    setText(row.cells.tps, rateText(metrics));
  }

  updateRows(ids) {
    const now = Date.now();
    for (const id of ids) {
      const row = this.rows.get(id);
      if (row) this.updateRow(row, store.get(id), now);
    }
  }

  tick(now) {
    for (const row of this.rows.values()) {
      const request = store.get(row.id);
      if (request) this.updateRowClock(row, request, now);
    }
  }

  setSelected(id) {
    this.selectedId = id;
    if (id) this.cursorId = id;
    this.markSelection();
  }

  markSelection() {
    for (const row of this.rows.values()) {
      const selected = row.id === this.selectedId;
      if (selected) row.el.setAttribute("aria-current", "true");
      else row.el.removeAttribute("aria-current");
      row.el.classList.toggle("cursor", row.id === this.cursorId && !selected);
    }
  }

  // Move the keyboard cursor by `delta` rows. Returns the id it lands on.
  moveCursor(delta) {
    if (!this.ids.length) return null;
    const at = this.ids.indexOf(this.cursorId);
    const next = at < 0 ? (delta > 0 ? 0 : this.ids.length - 1) : Math.max(0, Math.min(this.ids.length - 1, at + delta));
    this.cursorId = this.ids[next];
    this.markSelection();
    this.rows.get(this.cursorId)?.el.scrollIntoView({ block: "nearest" });
    return this.cursorId;
  }

  focusSearch() {
    this.searchInput.focus();
    this.searchInput.select();
  }
}

// ---------------------------------------------------------------------------
// Request detail: conversation tab
// ---------------------------------------------------------------------------

const ROLE_LABELS = {
  user: "User", assistant: "Assistant", system: "System", developer: "Developer",
  instructions: "Instructions", meta: "Item", tool: "Tool",
};
// Transcript entries shown at first; earlier ones are revealed in pages.
const TRANSCRIPT_TAIL = 40;
// Characters of one message shown before a "show all" control.
const MESSAGE_CHAR_LIMIT = 12_000;

function longProse(text, parts) {
  if (parts) return proseParts(parts);
  if (text.length <= MESSAGE_CHAR_LIMIT) return prose(text);
  const container = prose(`${text.slice(0, MESSAGE_CHAR_LIMIT)}…`);
  const more = h("button", { class: "btn", type: "button", text: `Show all ${core.formatCount(text.length)} characters` });
  more.addEventListener("click", () => { renderProse(container, text); });
  container.append(h("p", null, more));
  return container;
}

function messageElement(role, text, parts) {
  return h("article", { class: "msg", dataset: { role } },
    h("header", { class: "msg-head" },
      h("span", { class: "role", text: ROLE_LABELS[role] || role }),
      copyButton(() => text, "Copy message", "Message copied")),
    longProse(text, parts));
}

function reasoningElement(text, open = false) {
  // The body is built when the section first opens, which may be at once.
  const state = { text, body: null };
  const details = fold({
    title: "Reasoning",
    meta: `${core.formatCount(text.length)} chars`,
    open,
    className: "reasoning",
    build: (container) => {
      state.body = h("div", { class: "prose" });
      container.append(state.body);
      renderProse(state.body, state.text);
    },
  });
  details.setReasoning = (next) => {
    if (next === state.text) return;
    state.text = next;
    details.setMeta(`${core.formatCount(next.length)} chars`);
    if (state.body) renderProse(state.body, next);
  };
  return details;
}

function toolCard({ name, callId, argumentsText, result }) {
  const pre = h("pre", { text: argumentsText });
  const card = h("article", { class: "toolcard" },
    h("header", { class: "toolcard-head" },
      icon("tool"),
      h("span", { class: "name", text: name || "tool call" }),
      h("span", { class: "call-id", text: callId, title: callId }),
      copyButton(() => pre.textContent, "Copy arguments", "Arguments copied")),
    pre);
  card.setArguments = (text) => setText(pre, text);
  if (result) {
    const output = core.toolOutputText(result.output);
    const shown = output.length > MESSAGE_CHAR_LIMIT ? `${output.slice(0, MESSAGE_CHAR_LIMIT)}…` : output;
    const resultPre = h("pre", { text: shown });
    const head = h("div", { class: "result-head", dataset: { error: String(Boolean(result.is_error)) } },
      h("span", { text: result.is_error ? "Result (error)" : "Result" }),
      h("span", { class: "dim", text: `${core.formatCount(output.length)} chars` }),
      copyButton(() => output, "Copy result", "Result copied"));
    if (output.length > MESSAGE_CHAR_LIMIT) {
      head.append(h("button", { class: "jn-more", type: "button", text: "show all", on: { click: (event) => { resultPre.textContent = output; event.target.remove(); } } }));
    }
    card.append(h("div", { class: "result" }, head, resultPre));
  }
  return card;
}

function itemElement(item) {
  if (item.kind === "tool_call") {
    let text;
    try { text = typeof item.arguments === "string" ? item.arguments : JSON.stringify(item.arguments, null, 2); } catch (_) { text = String(item.arguments); }
    return toolCard({ name: item.name, callId: item.call_id, argumentsText: text ?? "", result: item.result });
  }
  if (item.kind === "tool_result") {
    return toolCard({ name: "tool result", callId: item.call_id, argumentsText: "(the call is not part of this payload)", result: item });
  }
  if (item.role === "reasoning") return reasoningElement(item.content);
  return messageElement(item.role, item.content, item.parts);
}

class ConversationTab {
  constructor(detail) {
    this.detail = detail;
    this.sourceKey = null;
    this.staticKey = null;
    this.blocks = [];
    this.pinned = true;
    this.staticNode = h("div", { class: "transcript-static" });
    this.responseNode = h("div", { class: "transcript-response" });
    this.transcript = h("div", { class: "transcript" }, this.staticNode, this.responseNode);
    this.jump = h("button", { class: "btn jump-latest", type: "button", hidden: true }, icon("down"), "Latest");
    this.jump.addEventListener("click", () => { this.pinned = true; this.scrollToEnd(); });
    this.panel = h("div", { class: "tab-panel" }, this.transcript);
    this.panel.addEventListener("scroll", () => {
      const fromEnd = this.panel.scrollHeight - this.panel.scrollTop - this.panel.clientHeight;
      this.pinned = fromEnd < 60;
      this.jump.hidden = this.pinned || !this.live;
    });
    this.el = h("div", { class: "tab-body" }, this.panel, this.jump);

    this.sourceSelect = h("select", { class: "select", attrs: { "aria-label": "Transcript source" } });
    this.sourceSelect.addEventListener("change", () => {
      this.sourceKey = this.sourceSelect.value || null;
      this.staticKey = null;
      this.update(this.detail.request);
    });
    this.followButton = h("button", { class: "btn", type: "button", title: "Keep the end of a running response in view" }, icon("down"), "Follow");
    this.followButton.addEventListener("click", () => {
      prefs.follow = !prefs.follow;
      savePrefs();
      this.syncFollow();
      if (prefs.follow) { this.pinned = true; this.scrollToEnd(); }
    });
    this.tools = [this.sourceSelect, this.followButton];
    this.syncFollow();
  }

  syncFollow() {
    this.followButton.setAttribute("aria-pressed", String(prefs.follow));
  }

  reset() {
    this.sourceKey = null;
    this.staticKey = null;
    this.blocks = [];
    this.pinned = true;
    clear(this.staticNode);
    clear(this.responseNode);
  }

  scrollToEnd() {
    this.panel.scrollTop = this.panel.scrollHeight;
    this.jump.hidden = true;
  }

  update(request) {
    if (!request) return;
    const view = core.conversationView(request, this.sourceKey);
    this.live = request.status === "running";
    const staticKey = `${request.response_id}|${view.source ? view.source.key : "none"}|${view.notice}|${view.sources.map((s) => s.key).join(",")}`;
    if (staticKey !== this.staticKey) {
      this.staticKey = staticKey;
      this.renderStatic(request, view);
      this.blocks = [];
      clear(this.responseNode);
    }
    this.renderResponse(request, view);
    if (prefs.follow && this.live && this.pinned) this.scrollToEnd();
    this.jump.hidden = this.pinned || !this.live;
  }

  renderStatic(request, view) {
    clear(this.sourceSelect);
    for (const source of view.sources) {
      this.sourceSelect.append(h("option", { value: source.key, text: source.kind === "request_payload" ? "As the client sent it" : `As sent upstream · ${source.detail || "request"}` }));
    }
    this.sourceSelect.hidden = view.sources.length < 2;
    if (view.source) this.sourceSelect.value = view.source.key;

    const node = clear(this.staticNode);
    node.className = "transcript-static transcript-flow";
    if (view.notice) node.append(h("div", { class: "banner", dataset: { tone: "warn" } }, icon("warn"), h("div", { class: "body", text: view.notice })));
    if (view.truncated) {
      node.append(h("div", { class: "banner", dataset: { tone: "info" } }, icon("warn"),
        h("div", { class: "body", text: "Long values in this payload were shortened by the hub to fit its preview budget." })));
    }
    if (view.system.length) {
      const text = view.system.map((item) => item.content).join("\n\n");
      node.append(fold({
        title: "System prompt",
        meta: `${core.formatCount(text.length)} chars`,
        open: text.length <= 600,
        build: (body) => body.append(h("div", { class: "msg-head" }, h("span", { class: "role", text: view.system.map((item) => ROLE_LABELS[item.role] || item.role).join(" + ") }), copyButton(() => text, "Copy system prompt", "System prompt copied")), longProse(text)),
      }));
    }
    if (view.tools.length) {
      node.append(fold({
        title: `Tools offered`,
        meta: `${view.tools.length}`,
        open: false,
        build: (body) => {
          body.classList.add("tool-list");
          for (const tool of view.tools) {
            const schema = h("div", { class: "schema" });
            const item = h("details", { class: "tool-item" },
              h("summary", null, chevron(),
                h("span", { class: "name", text: tool.name }),
                h("span", { class: "desc", text: tool.description || (tool.kind === "function" ? "No description." : `Hosted tool (${tool.kind}).`) })),
              schema);
            item.addEventListener("toggle", () => {
              if (!item.open || schema.firstChild) return;
              if (tool.parameters === undefined) schema.append(h("span", { class: "dim", text: "No parameter schema." }));
              else schema.append(new JsonTree(tool.parameters, { expandDepth: 3 }).el);
            });
            body.append(item);
          }
        },
      }));
    }
    const items = view.items;
    const hiddenCount = Math.max(0, items.length - TRANSCRIPT_TAIL);
    const list = h("div", { class: "transcript-flow" });
    const renderRange = (from, to) => items.slice(from, to).map(itemElement);
    if (hiddenCount) {
      let shownFrom = hiddenCount;
      const earlier = h("button", { class: "btn", type: "button" });
      const label = () => { earlier.textContent = `Show ${core.formatCount(Math.min(TRANSCRIPT_TAIL, shownFrom))} earlier of ${core.formatCount(shownFrom)} entries`; };
      label();
      earlier.addEventListener("click", () => {
        const from = Math.max(0, shownFrom - TRANSCRIPT_TAIL);
        const nodes = renderRange(from, shownFrom);
        earlier.after(...nodes);
        shownFrom = from;
        if (shownFrom === 0) earlier.remove(); else label();
      });
      list.append(earlier);
    }
    append(list, renderRange(hiddenCount, items.length));
    node.append(list);
    if (!view.source && !view.notice && !request.segments.length) {
      node.append(h("div", { class: "empty" }, h("p", { text: "Nothing is retained for this request yet." })));
    }
  }

  // Bring the response blocks in line with the stream. Only the last block
  // of a running response changes, so earlier ones are left alone.
  renderResponse(request, view) {
    const blocks = view.response;
    if (blocks.length && !this.responseNode.firstChild) {
      this.responseNode.className = "transcript-response transcript-flow";
      this.responseNode.append(h("div", { class: "divider", text: "Response" }));
    }
    for (let index = 0; index < blocks.length; index++) {
      const block = blocks[index];
      const last = index === blocks.length - 1;
      let entry = this.blocks[index];
      if (entry && (entry.kind !== block.kind || entry.callId !== (block.call_id || ""))) {
        for (const stale of this.blocks.splice(index)) stale.el.remove();
        entry = undefined;
      }
      if (!entry) {
        entry = this.makeBlock(block, this.live && last);
        this.blocks[index] = entry;
        this.responseNode.append(entry.el);
      }
      if (entry.text !== block.text || entry.name !== (block.name || "")) {
        entry.text = block.text;
        entry.name = block.name || "";
        entry.set(block, this.live && last);
      }
      const caret = this.live && last && block.kind === "output";
      if (entry.caret !== caret) {
        entry.caret = caret;
        entry.el.classList.toggle("cursor-caret", caret);
      }
    }
    for (const stale of this.blocks.splice(blocks.length)) stale.el.remove();
  }

  makeBlock(block, open) {
    const entry = { kind: block.kind, callId: block.call_id || "", text: null, name: null, caret: false };
    if (block.kind === "reasoning") {
      entry.el = reasoningElement(block.text, open);
      entry.set = (next) => entry.el.setReasoning(next.text);
    } else if (block.kind === "tool_call") {
      entry.el = toolCard({ name: block.name, callId: block.call_id, argumentsText: prettyArguments(block.text) });
      entry.set = (next) => {
        entry.el.setArguments(prettyArguments(next.text));
        setText(entry.el.querySelector(".name"), next.name || "tool call");
      };
    } else if (block.kind === "note") {
      entry.el = h("div", { class: "note-line" });
      entry.set = (next) => setText(entry.el, next.text.replace(/\n+$/, ""));
    } else {
      const body = h("div", { class: "prose" });
      entry.el = h("article", { class: "msg", dataset: { role: "assistant" } },
        h("header", { class: "msg-head" },
          h("span", { class: "role", text: "Assistant" }),
          copyButton(() => entry.text || "", "Copy message", "Message copied")),
        body);
      entry.set = (next) => renderProse(body, next.text);
    }
    return entry;
  }
}

// ---------------------------------------------------------------------------
// Request detail: wire tab
// ---------------------------------------------------------------------------

class WireTab {
  constructor(detail) {
    this.detail = detail;
    this.selectedKey = null;
    this.renderedKey = null;
    this.tree = null;
    this.hits = [];
    this.hitIndex = -1;
    this.nav = h("nav", { class: "wire-nav", attrs: { "aria-label": "Payloads" } });
    this.modes = h("div", { class: "segmented", attrs: { role: "group", "aria-label": "View" } });
    this.modeButtons = {};
    for (const [mode, label, title] of [
      ["tree", "Tree", "Collapsible JSON tree"],
      ["raw", "Text", "The payload as text"],
      ["diff", "Diff", "What the gateway changed between the client's request and this one"],
      ["side", "Split", "The client's request and this one side by side"],
    ]) {
      const button = h("button", { type: "button", text: label, title, on: { click: () => this.setMode(mode) } });
      this.modeButtons[mode] = button;
      this.modes.append(button);
    }
    this.searchInput = h("input", { type: "search", placeholder: "Find in payload…", attrs: { "aria-label": "Find in payload", spellcheck: "false" } });
    let timer = 0;
    this.searchInput.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => this.runSearch(), 120); });
    this.searchInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); this.stepHit(event.shiftKey ? -1 : 1); }
    });
    this.hitsNode = h("span", { class: "hits" });
    this.prevButton = h("button", { class: "icon-btn", type: "button", title: "Previous match (Shift+Enter)", text: "↑", on: { click: () => this.stepHit(-1) } });
    this.nextButton = h("button", { class: "icon-btn", type: "button", title: "Next match (Enter)", text: "↓", on: { click: () => this.stepHit(1) } });
    this.expandButton = h("button", { class: "btn", type: "button", text: "Expand", title: "Expand all", on: { click: () => { if (this.tree && !this.tree.expandAll()) toast("Expanded the first levels; open the rest as needed"); } } });
    this.collapseButton = h("button", { class: "btn", type: "button", text: "Collapse", title: "Collapse all", on: { click: () => this.tree?.collapseAll() } });
    this.copyButton = h("button", { class: "btn", type: "button", title: "Copy the whole payload", on: { click: () => this.copyPayload() } }, icon("copy"), "Copy");
    this.metaNode = h("span", { class: "hits" });
    this.bar = h("div", { class: "wire-bar" },
      this.modes,
      h("label", { class: "search" }, icon("search"), this.searchInput),
      this.prevButton, this.nextButton, this.hitsNode,
      h("span", { class: "spacer" }),
      this.metaNode, this.expandButton, this.collapseButton, this.copyButton);
    this.view = h("div", { class: "wire-view" });
    this.el = h("div", { class: "tab-body" }, h("div", { class: "wire" }, this.nav, h("div", { class: "wire-main" }, this.bar, this.view)));
    this.tools = [];
  }

  reset() {
    this.selectedKey = null;
    this.renderedKey = null;
    this.tree = null;
    this.searchInput.value = "";
    this.hits = [];
    this.hitIndex = -1;
    setText(this.hitsNode, "");
  }

  select(key, fromRoute = false) {
    this.selectedKey = key;
    if (!fromRoute) this.detail.app.setDetailItem(key);
    this.update(this.detail.request);
  }

  entryMode(entry, entries) {
    if (entry.kind !== "upstream_request") return prefs.plainMode;
    const client = entries.find((candidate) => candidate.kind === "request_payload" && candidate.available);
    const comparable = Boolean(client) && core.payloadsComparable(this.detail.request);
    const allowed = ["tree", "raw", ...(client ? ["side"] : []), ...(comparable ? ["diff"] : [])];
    if (allowed.includes(prefs.upstreamMode)) return prefs.upstreamMode;
    return comparable ? "diff" : (client ? "side" : "tree");
  }

  setMode(mode) {
    const entry = this.current;
    if (!entry) return;
    if (entry.kind === "upstream_request") prefs.upstreamMode = mode;
    else prefs.plainMode = mode;
    savePrefs();
    this.renderedKey = null;
    this.update(this.detail.request);
  }

  update(request) {
    if (!request) return;
    const entries = core.wirePayloads(request);
    if (!entries.some((entry) => entry.key === this.selectedKey)) {
      this.selectedKey = entries.length ? entries[0].key : null;
    }
    // The payload list.
    const navKey = entries.map((entry) => `${entry.key}:${entry.available}`).join(",") + `|${this.selectedKey}`;
    if (navKey !== this.navKey) {
      this.navKey = navKey;
      clear(this.nav);
      for (const entry of entries) {
        this.nav.append(h("button", {
          class: "wire-item", type: "button", dataset: { kind: entry.kind },
          attrs: { "aria-selected": String(entry.key === this.selectedKey) },
          on: { click: () => this.select(entry.key) },
        },
        h("span", { class: "t", text: entry.label }),
        entry.detail ? h("span", { class: "d", text: entry.detail, title: entry.detail }) : null,
        h("span", { class: "m", text: entry.available ? `${core.formatBytes(entry.chars)} · ${core.formatClock(entry.event.timestamp_ms, true)}` : "body not retained" })));
      }
      if (!entries.length) this.nav.append(h("div", { class: "empty" }, h("p", { text: "No payload has been reported yet." })));
    }
    const entry = entries.find((candidate) => candidate.key === this.selectedKey) || null;
    this.current = entry;
    const mode = entry ? this.entryMode(entry, entries) : "tree";
    const client = entries.find((candidate) => candidate.kind === "request_payload" && candidate.available) || null;
    const renderedKey = entry ? `${request.response_id}|${entry.key}|${entry.available}|${mode}|${client?.key}` : "none";
    if (renderedKey === this.renderedKey) return;
    this.renderedKey = renderedKey;
    this.mode = mode;
    this.render(request, entry, client, entries, mode);
  }

  render(request, entry, client, entries, mode) {
    this.tree = null;
    clear(this.view);
    const upstream = entry?.kind === "upstream_request";
    const comparable = upstream && Boolean(client) && core.payloadsComparable(request);
    for (const [name, button] of Object.entries(this.modeButtons)) {
      button.setAttribute("aria-pressed", String(name === mode));
      button.hidden = (name === "diff" || name === "side") && !upstream;
      button.disabled = (name === "diff" && !comparable) || (name === "side" && !client);
      if (name === "diff") {
        button.title = comparable
          ? "What the gateway changed between the client's request and this one"
          : "The client's request is in another protocol, so a diff would compare unlike shapes. Side by side shows both.";
      }
    }
    const searchable = mode === "tree" || mode === "side";
    this.searchInput.disabled = !searchable;
    this.prevButton.disabled = this.nextButton.disabled = !searchable;
    this.expandButton.disabled = this.collapseButton.disabled = !searchable;
    setText(this.metaNode, "");
    if (!entry) {
      this.view.append(h("div", { class: "empty" }, h("p", { text: "Select a payload." })));
      return;
    }
    if (!entry.available) {
      this.view.append(h("div", { class: "empty" },
        h("h2", { text: "The body of this payload is no longer retained" }),
        h("p", { text: `It was ${core.formatCount(entry.chars)} characters. The hub keeps payload bodies within a per-request and a total budget and drops the oldest first.` })));
      return;
    }
    const value = core.parsePayload(entry.event);
    const notes = [];
    if (entry.event.payload_truncated) notes.push("long values shortened by the hub");
    if (entry.event.images?.length) notes.push(`${entry.event.images.length} image${entry.event.images.length === 1 ? "" : "s"} extracted`);
    setText(this.metaNode, notes.join(" · "));
    if (mode === "raw" || value === undefined) {
      this.view.append(h("pre", { class: "raw mono", text: entry.event.payload_preview }));
      return;
    }
    if (mode === "diff") {
      this.view.append(diffView(core.diffJson(core.parsePayload(client.event), value)));
      return;
    }
    this.tree = new JsonTree(value, { expandDepth: mode === "side" ? 2 : 3 });
    if (mode === "side") {
      this.view.append(h("div", { class: "side-by-side" },
        h("div", null, h("h3", { text: `Client request · ${client.detail || "as sent"}` }), new JsonTree(core.parsePayload(client.event), { expandDepth: 2 }).el),
        h("div", null, h("h3", { text: `Upstream request · ${entry.detail || "as sent"}` }), this.tree.el)));
    } else {
      this.view.append(this.tree.el);
    }
    if (this.searchInput.value) this.runSearch();
  }

  runSearch() {
    const query = this.searchInput.value.trim();
    if (!this.tree || !query) {
      this.hits = [];
      this.hitIndex = -1;
      this.tree?.setHits([]);
      setText(this.hitsNode, "");
      return;
    }
    const found = core.searchJson(this.tree.value, query);
    this.hits = found.matches.map((match) => match.path);
    this.hitIndex = this.hits.length ? 0 : -1;
    this.tree.setHits(this.hits, this.hitIndex);
    this.showHitCount(found.truncated);
  }

  showHitCount(truncated = false) {
    setText(this.hitsNode, this.hits.length ? `${this.hitIndex + 1} of ${core.formatCount(this.hits.length)}${truncated ? "+" : ""}` : "no match");
  }

  stepHit(delta) {
    if (!this.tree || !this.hits.length) return;
    this.hitIndex = (this.hitIndex + delta + this.hits.length) % this.hits.length;
    this.tree.setHits(this.hits, this.hitIndex);
    this.showHitCount();
  }

  copyPayload() {
    if (this.current?.event.payload_preview) copyText(this.current.event.payload_preview, "Payload copied");
  }
}

// ---------------------------------------------------------------------------
// Request detail: timeline tab
// ---------------------------------------------------------------------------

const STATE_ICONS = { ok: "check", failed: "x", retry: "retry", running: "running", info: "ring" };
const STATE_LABELS = { ok: "succeeded", failed: "failed", retry: "failed, another attempt follows", running: "in progress", info: "" };

function outcomeText(row) {
  const outcome = row.outcome;
  if (!outcome) return row.kind === "wait" && row.state === "running" ? "waiting for response headers" : "";
  const parts = [];
  if (outcome.status) parts.push(`HTTP ${outcome.status}`);
  // A status failure is its status; any other kind is named.
  if (outcome.failure && !(outcome.failure === "status" && outcome.status)) parts.push(outcome.failure.replaceAll("_", " "));
  return parts.join(" · ");
}

class TimelineTab {
  constructor(detail) {
    this.detail = detail;
    this.open = new Set();
    this.renderedKey = null;
    this.card = h("div", { class: "tl-card" });
    this.el = h("div", { class: "tab-body" }, h("div", { class: "tab-panel" }, h("div", { class: "timeline" }, this.card)));
    this.tools = [];
  }

  reset() {
    this.open = new Set();
    this.renderedKey = null;
  }

  update(request, now = Date.now()) {
    if (!request) return;
    const running = request.status === "running";
    // A finished request redraws only when its events change; a running one
    // also once a second, as its open spans grow.
    const key = `${request.response_id}|${request.eventsVersion}|${request.status}|${request.first_token_at_ms || 0}|${running ? Math.floor(now / 1000) : 0}|${[...this.open].join(",")}`;
    if (key === this.renderedKey) return;
    this.renderedKey = key;
    const timeline = core.buildTimeline(request, now);
    const ticks = core.timelineTicks(timeline.totalMs, 6);
    const position = (ms) => `${Math.min(100, (ms / timeline.totalMs) * 100)}%`;
    clear(this.card);

    this.card.append(h("div", { class: "tl-legend" },
      h("span", { class: "key" }, h("i", { class: "tl-swatch tl-bar-static", dataset: { kind: "wait" } }), "Waiting for upstream headers"),
      h("span", { class: "key" }, h("i", { class: "tl-swatch tl-bar-static", dataset: { kind: "stream" } }), "Response stream"),
      h("span", { class: "key" }, h("i", { class: "tl-swatch tl-bar-static", dataset: { kind: "tool" } }), "Server tool"),
      h("span", { class: "key" }, h("i", { class: "tl-swatch tl-bar-static", dataset: { kind: "wait", state: "failed" } }), icon("x"), "Failed attempt"),
      h("span", { class: "key" }, h("i", { class: "point" }), "Event")));

    const grid = h("div", { class: "tl-grid" });
    const axisLane = h("div", { class: "tl-lane" });
    for (const tick of ticks) {
      const mark = h("div", { class: "tl-tick" }, h("span", { text: core.formatTick(tick) }));
      mark.style.left = position(tick);
      axisLane.append(mark);
    }
    grid.append(h("div", { class: "tl-axis" },
      h("span", { class: "head", text: "Step" }),
      h("span", { class: "head right", text: "Took · start" }),
      axisLane));

    for (const row of timeline.rows) {
      const expandable = Boolean(row.event?.payload_preview || row.outcome?.message || row.attempt?.base_url);
      const open = expandable && this.open.has(row.key);
      const sub = h("div", { class: "sub" });
      const outcome = outcomeText(row);
      if (row.detail) sub.append(row.detail);
      if (outcome) {
        if (row.detail) sub.append(" · ");
        sub.append(h("span", { class: row.state === "failed" ? "fail" : (row.state === "retry" ? "retry" : ""), text: outcome }));
      }
      if (row.state === "retry" && row.outcome) sub.append(h("span", { class: "retry", text: " → next attempt" }));
      const label = h("div", { class: "tl-label" },
        chevron(),
        h("span", { class: "state", dataset: { state: row.state }, title: STATE_LABELS[row.state] }, icon(STATE_ICONS[row.state], row.state === "running" ? "spin" : "")),
        h("div", { class: "text" }, h("div", { class: "name", text: row.label, title: row.label }), sub));
      const duration = row.endMs !== null && row.kind !== "point" ? row.endMs - row.startMs : null;
      const time = h("div", { class: "tl-time" },
        duration !== null ? h("span", { class: "dur", text: core.formatDuration(duration) }) : null,
        h("span", { text: `+${core.formatDuration(row.startMs)}` }));
      const lane = h("div", { class: "tl-lane" });
      for (const tick of ticks) {
        const mark = h("div", { class: "tl-tick" });
        mark.style.left = position(tick);
        lane.append(mark);
      }
      if (row.kind === "point") {
        const point = h("div", { class: "tl-point", dataset: { state: row.state } });
        point.style.left = position(row.startMs);
        lane.append(point);
      } else {
        const bar = h("div", { class: "tl-bar", dataset: { kind: row.kind, state: row.state } });
        bar.style.left = position(row.startMs);
        bar.style.width = `${Math.max(0, ((row.endMs - row.startMs) / timeline.totalMs) * 100)}%`;
        lane.append(bar);
      }
      attachTooltip(lane, () => [
        row.label,
        row.detail,
        `starts +${core.formatDuration(row.startMs)}${duration !== null ? `, takes ${core.formatDuration(duration)}` : ""}`,
        outcome,
        row.outcome?.message || "",
      ].filter(Boolean).join("\n"));
      const rowNode = h("div", { class: `tl-row${expandable ? " expandable" : ""}` }, label, time, lane);
      const item = h("div", { class: "tl-item", dataset: { open: String(open) } }, rowNode);
      if (expandable) {
        rowNode.tabIndex = 0;
        rowNode.setAttribute("role", "button");
        rowNode.setAttribute("aria-expanded", String(open));
        const toggle = () => {
          if (this.open.has(row.key)) this.open.delete(row.key); else this.open.add(row.key);
          this.update(this.detail.request);
        };
        rowNode.addEventListener("click", toggle);
        rowNode.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); toggle(); } });
      }
      if (open) item.append(this.rowDetail(row));
      grid.append(item);
    }
    this.card.append(grid);
  }

  rowDetail(row) {
    const detail = h("div", { class: "tl-detail" });
    const facts = h("div", { class: "facts" });
    const fact = (key, value) => { if (value !== undefined && value !== null && value !== "") facts.append(h("span", null, h("span", { class: "k", text: key }), h("span", { text: String(value) }))); };
    const attempt = row.attempt;
    if (attempt) {
      fact("upstream", attempt.upstream);
      fact("base URL", attempt.base_url);
      fact("model sent", attempt.model);
      fact("round", attempt.round);
      fact("attempt", attempt.attempt);
    }
    const outcome = row.outcome;
    if (outcome) {
      fact("status", outcome.status);
      fact("time to headers", outcome.elapsed_ms !== undefined ? core.formatDuration(outcome.elapsed_ms) : "");
      fact("failure", outcome.failure);
      fact("another attempt follows", outcome.failure ? (outcome.will_retry ? "yes" : "no") : "");
    }
    if (facts.firstChild) detail.append(facts);
    if (outcome?.message) detail.append(h("pre", { class: "message mono", text: outcome.message }));
    if (row.event?.payload_preview) {
      const value = core.parsePayload(row.event);
      detail.append(value === undefined
        ? h("pre", { class: "mono", text: row.event.payload_preview })
        : new JsonTree(value, { expandDepth: 1 }).el);
    }
    return detail;
  }
}

// ---------------------------------------------------------------------------
// Request detail pane
// ---------------------------------------------------------------------------

const TAB_LABELS = { conversation: "Conversation", wire: "Wire", timeline: "Timeline" };

class RequestDetail {
  constructor(app) {
    this.app = app;
    this.request = null;
    this.requestId = null;
    this.tab = prefs.tab;
    this.tabs = {
      conversation: new ConversationTab(this),
      wire: new WireTab(this),
      timeline: new TimelineTab(this),
    };
    this.head = h("header", { class: "detail-head" });
    this.tabButtons = {};
    this.tabCounts = {};
    this.toolsNode = h("div", { class: "tools" });
    const tablist = h("div", { class: "tabs", attrs: { role: "tablist" } });
    for (const name of core.DETAIL_TABS) {
      this.tabCounts[name] = h("span", { class: "count" });
      this.tabButtons[name] = h("button", { class: "tab", type: "button", attrs: { role: "tab" }, on: { click: () => this.app.setDetailTab(name) } },
        TAB_LABELS[name], this.tabCounts[name]);
      tablist.append(this.tabButtons[name]);
    }
    tablist.append(this.toolsNode);
    this.body = h("div", { class: "tab-host" });
    this.el = h("section", { class: "detail", hidden: true, attrs: { "aria-label": "Request detail" } }, this.head, tablist, this.body);
    this.tablist = tablist;
  }

  // Show the request `id` on `tab`, with `item` selecting a payload.
  show(id, tab, item) {
    this.el.hidden = !id;
    if (!id) {
      this.requestId = null;
      this.request = null;
      return;
    }
    const request = store.get(id) || null;
    const changed = id !== this.requestId || request !== this.request;
    this.requestId = id;
    this.request = request;
    if (changed) {
      for (const view of Object.values(this.tabs)) view.reset();
      this.headKey = null;
    }
    if (tab && core.DETAIL_TABS.includes(tab)) this.tab = tab;
    if (this.tab === "wire" && item) this.tabs.wire.selectedKey = item;
    for (const [name, button] of Object.entries(this.tabButtons)) button.setAttribute("aria-selected", String(name === this.tab));
    const active = this.tabs[this.tab];
    if (this.body.firstChild !== active.el) {
      clear(this.body).append(active.el);
      clear(this.toolsNode);
      append(this.toolsNode, active.tools);
    }
    this.update(true);
  }

  update(force = false) {
    if (!this.requestId) return;
    const request = store.get(this.requestId) || null;
    if (request !== this.request) {
      // The record was rebuilt by a snapshot, or removed.
      this.request = request;
      for (const view of Object.values(this.tabs)) view.reset();
      if (this.tab === "wire" && this.app.route.item) this.tabs.wire.selectedKey = this.app.route.item;
      this.headKey = null;
    }
    if (!request) {
      this.renderMissing();
      return;
    }
    this.tablist.hidden = false;
    this.body.hidden = false;
    this.renderHead(request);
    setText(this.tabCounts.wire, String(core.wirePayloads(request).length));
    setText(this.tabCounts.timeline, String(request.events.length));
    setText(this.tabCounts.conversation, "");
    if (force || request.version !== this.renderedVersion) {
      this.renderedVersion = request.version;
      this.tabs[this.tab].update(request);
    }
  }

  tick(now) {
    const request = this.request;
    if (!request || request.status !== "running") return;
    this.renderMetrics(request, now);
    if (this.tab === "timeline") this.tabs.timeline.update(request, now);
  }

  renderMissing() {
    clear(this.head).append(h("div", { class: "detail-top" },
      this.backButton(),
      h("span", { class: "spacer" })));
    this.head.append(h("div", { class: "empty" },
      h("h2", { text: store.ready ? "This request is not retained" : "Loading…" }),
      h("p", { class: "mono", text: this.requestId }),
      store.ready ? h("p", { text: "The hub keeps a bounded number of requests for a limited time; this one has expired or was sent before the gateway started." }) : null));
    this.tablist.hidden = true;
    this.body.hidden = true;
  }

  backButton() {
    return h("button", { class: "btn back-btn", type: "button", on: { click: () => this.app.closeDetail() } }, icon("back"), "Requests");
  }

  renderHead(request) {
    const origin = request.origin || null;
    const served = core.servedModel(request);
    const key = [
      request.response_id, request.status, request.http_status, origin?.protocol, origin?.path, origin?.stream, origin?.client,
      request.model, served, request.upstream?.name, request.upstream?.base_url, request.error, request.finish_reason,
      request.events_omitted, request.payload_previews_omitted, request.segments_omitted_chars,
      request.local_payload_previews_omitted, request.local_segments_omitted_chars,
    ].join("|");
    if (key !== this.headKey) {
      this.headKey = key;
      const httpStatus = request.http_status;
      const top = h("div", { class: "detail-top" },
        this.backButton(),
        statusMark(request.status, { pill: true }),
        httpStatus ? h("span", { class: "badge", dataset: { tone: httpStatus >= 400 ? "err" : "ok" }, text: `HTTP ${httpStatus}`, title: "Status of the response sent to the client" }) : null,
        protocolBadge(origin?.protocol),
        pathBadge(origin?.path),
        origin ? h("span", { class: "badge quiet", text: origin.stream ? "stream" : "no stream", title: origin.stream ? "The client asked for a streamed response" : "The client asked for a single response body" }) : null,
        h("span", { class: "spacer" }),
        h("button", { class: "btn", type: "button", title: request.response_id, on: { click: () => copyText(request.response_id, "Request id copied") } }, icon("copy"), "ID"),
        h("button", { class: "btn", type: "button", title: "Copy the client's request as a curl command against this gateway", on: { click: () => this.copyCurl() } }, icon("terminal"), "curl"),
        h("button", { class: "btn", type: "button", title: "Download everything retained for this request as one JSON file", on: { click: () => this.download() } }, icon("download"), "JSON"),
        h("button", { class: "icon-btn", type: "button", title: "Close (Esc)", attrs: { "aria-label": "Close the request" }, on: { click: () => this.app.closeDetail() } }, icon("x")));
      const title = h("h1", null);
      if (request.model && served && request.model !== served) {
        title.append(h("span", { class: "requested", text: request.model, title: "The model the client named" }), h("span", { class: "arrow", text: "→" }), served);
      } else {
        title.textContent = served || "Unknown model";
      }
      const client = core.clientFamily(origin?.client);
      const sub = h("div", { class: "detail-sub" },
        request.upstream ? kv("Upstream", `${request.upstream.name}${request.upstream.base_url ? `  ${request.upstream.base_url}` : ""}`) : kv("Upstream", "none reached"),
        origin?.client ? kv("Client", client.label, origin.client) : null,
        kv("Received", core.formatClock(request.started_at_ms, true), new Date(Number(request.started_at_ms || 0)).toLocaleString()),
        kv("Id", request.response_id));
      this.metricsNode = h("div", { class: "metrics" });
      clear(this.head).append(top, h("div", { class: "detail-title" }, title), sub, this.metricsNode);
      if (request.error) {
        this.head.append(h("div", { class: "banner", dataset: { tone: "err" }, attrs: { role: "alert" } }, icon("x"), h("div", { class: "body", text: request.error })));
      }
      const losses = [];
      if (request.events_omitted) losses.push(`${core.formatCount(request.events_omitted)} older events`);
      const bodies = Number(request.payload_previews_omitted || 0) + Number(request.local_payload_previews_omitted || 0);
      if (bodies) losses.push(`${core.formatCount(bodies)} payload bodies`);
      const chars = Number(request.segments_omitted_chars || 0) + Number(request.local_segments_omitted_chars || 0);
      if (chars) losses.push(`${core.formatCount(chars)} characters of older streamed text`);
      if (losses.length) {
        this.head.append(h("div", { class: "banner", dataset: { tone: "info" } }, icon("warn"),
          h("div", { class: "body", text: `Not retained within the history budgets: ${losses.join(", ")}.` })));
      }
      this.metricCells = null;
    }
    this.renderMetrics(request, Date.now());
  }

  renderMetrics(request, now) {
    if (!this.metricsNode) return;
    if (!this.metricCells) {
      this.metricCells = {};
      for (const [name, label] of [["ttft", "First token"], ["total", "Total"], ["in", "Tokens in"], ["out", "Tokens out"], ["rate", "Speed"], ["finish", "Finish"], ["attempts", "Upstream"]]) {
        const value = h("div", { class: "v" });
        const note = h("div", { class: "s" });
        this.metricCells[name] = { value, note };
        this.metricsNode.append(h("div", { class: "metric" }, h("div", { class: "k", text: label }), value, note));
      }
    }
    const metrics = core.requestMetrics(request, now);
    const cells = this.metricCells;
    const set = (name, value, note = "") => { setText(cells[name].value, value || "—"); setText(cells[name].note, note || " "); };
    set("ttft", core.formatDuration(metrics.ttftMs), metrics.ttftMs === null ? (metrics.running ? "waiting" : "none arrived") : `at ${core.formatClock(request.first_token_at_ms, true)}`);
    set("total", core.formatDuration(metrics.totalMs), metrics.running ? "running" : `done ${core.formatClock(request.completed_at_ms, true)}`);
    // A count of zero may mean the upstream does not report the figure, so
    // only a positive one is shown.
    set("in", metrics.tokensIn === null ? "" : core.formatCount(metrics.tokensIn),
      metrics.tokensIn === null ? "not reported" : (metrics.tokensCached ? `${core.formatCount(metrics.tokensCached)} cached` : "prompt"));
    set("out", metrics.tokensOut === null ? "" : `${metrics.estimated ? "~" : ""}${core.formatCount(metrics.tokensOut)}`,
      metrics.tokensOut === null ? "not reported" : (metrics.estimated ? "estimated from text" : (metrics.tokensReasoning ? `${core.formatCount(metrics.tokensReasoning)} reasoning` : "completion")));
    set("rate", metrics.tokensPerSecond === null ? "" : `${metrics.estimated ? "~" : ""}${core.formatTokensPerSecond(metrics.tokensPerSecond)}`,
      metrics.tokensPerSecond === null ? "" : "tokens per second");
    set("finish", request.finish_reason || (request.status === "running" ? "" : (request.status === "failed" ? "error" : "")), request.status === "running" ? "in progress" : core.STATUS_LABELS[request.status].toLowerCase());
    const attempts = Number(request.upstream_requests || 0);
    set("attempts", String(attempts), attempts === 1 ? "request sent" : "requests sent");
  }

  copyCurl() {
    const command = core.curlCommand(this.request, location.origin);
    if (command) copyText(command, "curl command copied");
    else toast("The client request body is not retained");
  }

  download() {
    if (!this.request) return;
    downloadJson(`${this.request.response_id}.json`, core.requestBundle(this.request));
    toast("Download started");
  }
}

// ---------------------------------------------------------------------------
// Live view
// ---------------------------------------------------------------------------

// How long a finished request stays in the live view, and how many do.
const LINGER_MS = 90_000;
const LINGER_LIMIT = 6;
const TAIL_CHARS = 1400;

class LiveCard {
  constructor(id, app) {
    this.id = id;
    this.status = null;
    this.textVersion = -1;
    this.statusNode = statusMark("running");
    this.model = h("span", { class: "model" });
    this.elapsed = h("span", { class: "elapsed" });
    this.badges = h("span", { class: "card-badges" });
    this.upstream = h("span", { class: "upstream" });
    this.rate = h("span", { class: "rate" });
    this.body = h("div", { class: "card-body" });
    this.main = h("div", { class: "card-main" }, this.body);
    this.prompt = h("span", { class: "prompt" });
    this.tokens = h("span", { class: "tokens" });
    this.el = h("a", { class: "card", href: core.formatHash({ view: "requests", id }) },
      h("div", { class: "card-head" }, this.statusNode, this.model, this.elapsed),
      h("div", { class: "card-sub" }, this.badges, this.upstream, this.rate),
      this.main,
      h("div", { class: "card-foot" }, this.prompt, this.tokens));
    this.el.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
      event.preventDefault();
      app.openRequest(id);
    });
  }

  update(request, now) {
    if (this.status !== request.status) {
      this.status = request.status;
      this.el.dataset.status = request.status;
      this.el.classList.toggle("finished", request.status !== "running");
      this.statusNode = updateStatusMark(this.statusNode, request.status);
      this.textVersion = -1;
    }
    const origin = request.origin;
    const originKey = origin ? `${origin.protocol}/${origin.path}` : "";
    if (originKey !== this.originKey) {
      this.originKey = originKey;
      clear(this.badges).append(protocolBadge(origin?.protocol), " ", pathBadge(origin?.path));
    }
    setText(this.model, core.servedModel(request) || "—");
    setText(this.upstream, request.upstream ? `→ ${request.upstream.name}` : "no upstream yet");
    setText(this.prompt, request.preview || "");
    this.prompt.title = request.preview || "";
    if (request.textVersion !== this.textVersion) {
      this.textVersion = request.textVersion;
      this.renderTail(request);
    }
    this.tick(request, now);
  }

  tick(request, now) {
    const metrics = core.requestMetrics(request, now);
    setText(this.elapsed, core.formatDuration(metrics.totalMs));
    clear(this.rate);
    if (metrics.tokensPerSecond !== null) {
      this.rate.append(h("strong", { text: `${metrics.estimated ? "~" : ""}${core.formatTokensPerSecond(metrics.tokensPerSecond)}` }), " tok/s");
    } else if (metrics.ttftMs === null && metrics.running) {
      this.rate.append("waiting for the first token");
    } else if (metrics.ttftMs !== null) {
      this.rate.append(`first token ${core.formatDuration(metrics.ttftMs)}`);
    }
    setText(this.tokens, tokensText(metrics));
  }

  renderTail(request) {
    clear(this.body);
    const blocks = core.liveTail(request, TAIL_CHARS);
    for (const block of blocks) {
      const node = h("p", { class: "blk", dataset: { kind: block.kind } });
      if (block.kind === "tool_call") {
        node.append(h("span", { class: "tool-name" }, icon("tool"), block.name || "tool call"), block.text);
      } else {
        node.textContent = block.text.replace(/^\n+|\n+$/g, "");
      }
      this.body.append(node);
    }
    if (request.status === "failed" && request.error) {
      this.body.append(h("p", { class: "blk err", text: request.error }));
    } else if (!blocks.length) {
      this.body.append(h("p", { class: "waiting", text: request.status === "running" ? "Waiting for the upstream…" : "No streamed text." }));
    }
    if (request.status === "running" && blocks.length && blocks[blocks.length - 1].kind === "output") {
      this.body.lastChild.classList.add("cursor-caret");
    }
    // Keep the end of the text in view.
    this.body.scrollTop = this.body.scrollHeight;
    this.main.classList.toggle("overflowing", this.body.scrollTop > 0);
  }
}

class LiveView {
  constructor(app) {
    this.app = app;
    this.cards = new Map();
    this.runningHead = h("h2", { class: "live-section" });
    this.runningGrid = h("div", { class: "live-grid" });
    this.finishedHead = h("h2", { class: "live-section", text: "Just finished" });
    this.finishedGrid = h("div", { class: "live-grid" });
    this.guide = h("div", { class: "guide" });
    this.el = h("section", { class: "view live", attrs: { "aria-label": "Live requests" } },
      this.runningHead, this.runningGrid, this.finishedHead, this.finishedGrid, this.guide);
    this.guideKey = null;
  }

  // Which requests have a card: everything running, and the latest finished.
  membership(now) {
    const running = [];
    const finished = [];
    for (const id of store.order) {
      const request = store.get(id);
      if (request.status === "running") running.push(id);
      else if (now - Number(request.completed_at_ms || 0) < LINGER_MS && finished.length < LINGER_LIMIT) finished.push(id);
    }
    finished.sort((a, b) => Number(store.get(b).completed_at_ms || 0) - Number(store.get(a).completed_at_ms || 0));
    return { running, finished };
  }

  refresh(dirty = null) {
    const now = Date.now();
    const { running, finished } = this.membership(now);
    const wanted = new Set([...running, ...finished]);
    for (const [id, card] of this.cards) {
      if (!wanted.has(id)) { card.el.remove(); this.cards.delete(id); }
    }
    const place = (grid, ids) => {
      let previous = null;
      for (const id of ids) {
        let card = this.cards.get(id);
        const fresh = !card;
        if (fresh) { card = new LiveCard(id, this.app); this.cards.set(id, card); }
        if (fresh || !dirty || dirty.has(id)) card.update(store.get(id), now);
        const anchor = previous ? previous.nextSibling : grid.firstChild;
        if (anchor !== card.el) grid.insertBefore(card.el, anchor);
        previous = card.el;
      }
    };
    place(this.runningGrid, running);
    place(this.finishedGrid, finished);
    this.runningHead.hidden = !running.length;
    this.runningGrid.hidden = !running.length;
    setText(this.runningHead, `In flight · ${running.length}`);
    this.finishedHead.hidden = !finished.length;
    this.finishedGrid.hidden = !finished.length;
    this.renderGuide(running.length, finished.length);
  }

  tick(now) {
    for (const card of this.cards.values()) {
      const request = store.get(card.id);
      if (request && request.status === "running") card.tick(request, now);
    }
  }

  renderGuide(running, finished) {
    const show = !running;
    this.guide.hidden = !show;
    const key = `${show}|${finished}|${store.requests.size > 0}|${store.ready}|${store.historyLimit}|${store.retentionMs}`;
    if (!show || key === this.guideKey) return;
    this.guideKey = key;
    clear(this.guide);
    const origin = location.origin;
    const retained = store.requests.size;
    this.guide.append(
      h("h2", { text: store.ready ? "Nothing in flight" : "Connecting to the gateway…" }),
      h("p", null,
        retained
          ? h("span", null, `${core.formatCount(retained)} finished ${retained === 1 ? "request is" : "requests are"} retained. `, h("a", { href: "#/requests", text: "Browse them" }), ".")
          : "A request appears here the moment a client sends one, and streams as the model answers."),
      h("p", { text: "Point a client at this gateway with the base URL for its protocol:" }));
    const rows = [
      ["Claude Code", "Anthropic Messages", `ANTHROPIC_BASE_URL=${origin}`],
      ["codex", "OpenAI Responses", `base_url = "${origin}/v1"`],
      ["Chat clients", "OpenAI Chat Completions", `${origin}/v1`],
    ];
    this.guide.append(h("div", { class: "guide-table" }, rows.map(([who, protocol, value]) => h("div", { class: "guide-row" },
      h("div", { class: "who" }, who, h("small", { text: protocol })),
      h("code", { text: value }),
      copyButton(() => value, `Copy the ${who} setting`, "Copied")))));
    const limit = store.historyLimit ? `up to ${core.formatCount(store.historyLimit)} requests, each for ${Math.round(store.retentionMs / 60_000)} minutes after its last event` : "a bounded number of recent requests";
    this.guide.append(h("p", { class: "dim", text: `This page shows traffic since the gateway started with --with-debug-ui. History is held in memory only: ${limit}.` }));
  }
}

// ---------------------------------------------------------------------------
// Upstreams view
// ---------------------------------------------------------------------------

class UpstreamsView {
  constructor(app) {
    this.app = app;
    this.title = h("h1", { text: "Upstreams" });
    this.meta = h("span", { class: "meta" });
    this.refreshed = h("span", { class: "refreshed" });
    this.list = h("div", { class: "upstreams-list upstreams-inner" });
    this.el = h("section", { class: "view upstreams", attrs: { "aria-label": "Upstreams" } },
      h("div", { class: "upstreams-inner" },
        h("div", { class: "upstreams-head" }, this.title, this.meta, this.refreshed),
        this.list));
    this.renderedKey = null;
  }

  render(report, fetchedAt, error) {
    setText(this.refreshed, error ? `Could not load: ${error}` : (fetchedAt ? `updated ${core.formatClock(fetchedAt)}` : "loading…"));
    if (!report) return;
    const upstreams = report.upstreams || [];
    const summary = core.upstreamHealthSummary(report);
    setText(this.meta, [
      `${summary.total} ${summary.total === 1 ? "endpoint" : "endpoints"}`,
      summary.unreachable ? `${summary.unreachable} unreachable` : "all reachable",
      `probed every ${report.probe_interval_secs} s`,
      report.strict_routing ? "strict routing" : null,
      report.discovery ? "Flare discovery on" : null,
    ].filter(Boolean).join(" · "));
    // Ages advance with every report, so the list is redrawn on each.
    clear(this.list);
    if (!upstreams.length) {
      this.list.append(h("div", { class: "empty" }, h("p", { text: "No upstream is configured." })));
      return;
    }
    let group = null;
    for (const upstream of upstreams) {
      if (upstream.role !== "fallback" || !group) {
        group = h("div", { class: "up-group" });
        this.list.append(group);
      }
      group.append(this.upstream(upstream, report.generated_at_ms));
    }
  }

  upstream(up, generatedAt) {
    const reachable = up.reachable;
    const name = h("div", { class: "up-name" },
      h("span", { class: "status", dataset: { status: reachable ? "completed" : "failed" } }, icon(reachable ? "check" : "x")),
      h("span", { class: "n", text: up.name }),
      up.role === "fallback" ? h("span", { class: "badge quiet", text: "fallback" }) : null,
      up.role === "route" ? h("span", { class: "badge quiet", text: "model route" }) : null,
      up.discovered ? h("span", { class: "badge", dataset: { path: "native" }, text: "discovered", title: "Found by mDNS discovery" }) : null,
      up.load_balance_group ? h("span", { class: "badge quiet", text: `group ${up.load_balance_group}`, title: "Load-balance group" }) : null,
      up.backing_off ? h("span", { class: "badge", dataset: { tone: "warn" }, text: "backing off", title: "Tried last after consecutive failures" }) : null);
    const relations = [];
    if (up.fallbacks.length) relations.push(`Falls back to ${up.fallbacks.join(", then ")}`);
    if (up.fallback_of) relations.push(`Tried after ${up.fallback_of} fails before its first chunk`);
    if (up.routes.length) relations.push(`Serves requests for ${up.routes.join(", ")}`);
    if (up.upstream_model) relations.push(`Always sent model ${up.upstream_model}`);
    if (up.role === "primary" && !up.in_catalog) relations.push("Left out of the model catalog while unreachable");
    const id = h("div", { class: "up-id" }, name,
      h("div", { class: "up-url mono", text: up.base_url }),
      relations.map((text) => h("div", { class: "up-rel", text })));

    const health = h("div", { class: "up-health" },
      h("div", null, h("span", { class: "status", dataset: { status: reachable ? "completed" : "failed" } },
        reachable ? "Reachable" : `Unreachable since ${core.formatClock(generatedAt - (up.unreachable_for_ms || 0))}`)));
    if (!reachable && up.unreachable_for_ms !== null) {
      health.append(h("div", { class: "line", text: `went down ${core.formatAge(up.unreachable_for_ms)}` }));
    }
    health.append(h("div", { class: "line", text: up.last_probe_age_ms === null ? "Not probed yet" : `Last probe ${core.formatAge(up.last_probe_age_ms)}` }));
    if (up.outstanding !== null) {
      health.append(h("div", { class: "line", text: `${up.outstanding} ${up.outstanding === 1 ? "request" : "requests"} outstanding` }));
    }
    health.append(h("div", { class: "line" }, "Native APIs: ",
      up.native_apis.length ? up.native_apis.map((api) => [h("span", { class: "badge quiet", text: api }), " "]) : h("span", { class: "dim", text: "none (engine path)" })));
    if (up.last_error) health.append(h("div", { class: "error", text: up.last_error }));

    const models = h("div", { class: "up-models" },
      h("div", { class: "label", text: up.models.length ? `Models · ${up.models.length}` : "Models" }),
      up.models.length
        ? h("div", { class: "model-list" }, up.models.map((model) => h("span", { class: "model-chip" },
          model.id,
          model.context_limit ? h("span", { class: "ctx", text: `${core.formatContext(model.context_limit)} ctx`, title: `${core.formatCount(model.context_limit)} token context window` }) : null)))
        : h("span", { class: "dim", text: "No model list has been fetched." }));
    return h("div", { class: "up", dataset: { role: up.role } }, id, health, models);
  }
}

// ---------------------------------------------------------------------------
// App frame: top bar, routing, keyboard, timers
// ---------------------------------------------------------------------------

const THEME_ICONS = { auto: "auto", light: "sun", dark: "moon" };
const UPSTREAMS_POLL_MS = 4000;

class App {
  constructor(root) {
    this.root = root;
    this.route = core.parseHash(location.hash);
    this.dirtyIds = new Set();
    this.listDirty = true;
    this.upstreams = { report: null, fetchedAt: 0, error: "" };

    this.navLinks = {};
    this.navCounts = {};
    const nav = h("nav", { class: "nav", attrs: { "aria-label": "Views" } });
    for (const [view, label] of [["live", "Live"], ["requests", "Requests"], ["upstreams", "Upstreams"]]) {
      this.navCounts[view] = h("span", { class: "count", hidden: view === "upstreams" });
      this.navLinks[view] = h("a", { href: core.formatHash({ view }) }, label, this.navCounts[view]);
      nav.append(this.navLinks[view]);
    }
    this.statRunning = h("span", { class: "stat", title: "Requests in flight" });
    this.statRate = h("span", { class: "stat optional", title: "Requests received in the last minute" });
    this.statFailed = h("a", { class: "stat", href: "#/requests", hidden: true, dataset: { tone: "err" }, title: "Requests that failed in the last five minutes" });
    this.statFailed.addEventListener("click", () => {
      Object.assign(this.list.filters, core.emptyFilters(), { status: ["failed"] });
      this.list.searchInput.value = "";
      this.list.filtersChanged();
    });
    this.statUpstreams = h("a", { class: "stat", href: "#/upstreams" });
    this.statSocket = h("span", { class: "stat" });
    this.themeButton = h("button", { class: "icon-btn", type: "button", on: { click: () => this.cycleTheme() } });
    const topbar = h("header", { class: "topbar" },
      h("a", { class: "brand", href: "#/live" }, h("span", { text: "llmconduit" }), h("span", { class: "brand-tag", text: "debug" })),
      nav,
      h("div", { class: "topbar-stats" }, this.statRunning, this.statRate, this.statFailed, this.statUpstreams, this.statSocket, this.themeButton));

    this.live = new LiveView(this);
    this.list = new RequestList(this);
    this.detail = new RequestDetail(this);
    this.requestsEl = h("section", { class: "view requests" }, this.list.el, this.detail.el);
    this.upstreamsView = new UpstreamsView(this);
    this.views = { live: this.live.el, requests: this.requestsEl, upstreams: this.upstreamsView.el };
    this.main = h("main", { class: "view" }, this.live.el, this.requestsEl, this.upstreamsView.el);
    root.append(topbar, this.main);

    store.addEventListener("list-changed", () => { this.listDirty = true; this.schedule(); });
    store.addEventListener("snapshot", () => { this.listDirty = true; this.snapshotApplied = true; this.schedule(); });
    store.addEventListener("request-changed", (event) => { this.dirtyIds.add(event.detail.id); this.schedule(); });
    socket.addEventListener("state", () => this.renderSocket());
    window.addEventListener("hashchange", () => this.applyRoute());
    document.addEventListener("keydown", (event) => this.onKey(event));
    document.addEventListener("visibilitychange", () => { if (!document.hidden) { this.pollUpstreams(); this.schedule(); } });

    this.renderTheme();
    this.applyRoute();
    this.renderSocket();
    this.renderStats();
    setInterval(() => this.tick(), 1000);
    setInterval(() => store.pruneExpired(), 30_000);
    this.pollUpstreams();
    setInterval(() => { if (!document.hidden) this.pollUpstreams(); }, UPSTREAMS_POLL_MS);
  }

  schedule() {
    onNextFrame(this.flush);
  }

  flush = () => {
    const dirty = this.dirtyIds;
    this.dirtyIds = new Set();
    const view = this.route.view;
    if (view === "requests") {
      if (this.listDirty || this.list.filters.q) this.list.refresh();
      this.list.updateRows(dirty);
      if (this.snapshotApplied || (this.route.id && dirty.has(this.route.id))) this.detail.update(this.snapshotApplied);
    } else if (view === "live") {
      this.live.refresh(this.listDirty ? null : dirty);
    }
    this.listDirty = false;
    this.snapshotApplied = false;
    this.renderStats();
  };

  tick() {
    if (document.hidden) return;
    const now = Date.now();
    if (this.route.view === "requests") {
      this.list.tick(now);
      this.detail.tick(now);
    } else if (this.route.view === "live") {
      // Finished cards leave after their linger time.
      this.live.refresh(new Set());
      this.live.tick(now);
    }
    this.renderStats();
    this.renderSocket();
  }

  applyRoute() {
    this.route = core.parseHash(location.hash);
    const { view, id } = this.route;
    for (const [name, el] of Object.entries(this.views)) el.hidden = name !== view;
    for (const [name, link] of Object.entries(this.navLinks)) {
      if (name === view) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
    }
    document.title = id ? `${id} · llmconduit debug` : `${view[0].toUpperCase()}${view.slice(1)} · llmconduit debug`;
    if (view === "requests") {
      this.requestsEl.classList.toggle("has-detail", Boolean(id));
      this.list.refresh();
      this.list.setSelected(id);
      this.detail.show(id, this.route.tab || prefs.tab, this.route.item);
      if (id) this.list.rows.get(id)?.el.scrollIntoView({ block: "nearest" });
    } else if (view === "live") {
      this.live.refresh();
    } else {
      this.upstreamsView.render(this.upstreams.report, this.upstreams.fetchedAt, this.upstreams.error);
    }
  }

  openRequest(id) {
    navigate({ view: "requests", id, tab: prefs.tab });
  }

  closeDetail() {
    navigate({ view: "requests" });
  }

  setDetailTab(tab) {
    prefs.tab = tab;
    savePrefs();
    navigate({ view: "requests", id: this.route.id, tab });
  }

  // Record the payload selected on the wire tab in the URL without a history
  // entry per click.
  setDetailItem(item) {
    const route = { view: "requests", id: this.route.id, tab: "wire", item };
    this.route = { ...route };
    history.replaceState(null, "", core.formatHash(route));
  }

  cycleTheme() {
    prefs.theme = { auto: "light", light: "dark", dark: "auto" }[prefs.theme];
    savePrefs();
    applyTheme();
    this.renderTheme();
  }

  renderTheme() {
    clear(this.themeButton).append(icon(THEME_ICONS[prefs.theme]));
    const label = `Theme: ${prefs.theme === "auto" ? "follows the system" : prefs.theme}. Click to change.`;
    this.themeButton.title = label;
    this.themeButton.setAttribute("aria-label", label);
  }

  renderStats() {
    const summary = core.gatewaySummary(store, Date.now());
    clear(this.statRunning).append(icon(summary.running ? "running" : "ring", summary.running ? "spin" : ""), h("strong", { text: String(summary.running) }), h("span", { text: "running" }));
    this.statRunning.dataset.tone = summary.running ? "run" : "";
    clear(this.statRate).append(h("strong", { text: String(summary.lastMinute) }), h("span", { text: "/ min" }));
    this.statFailed.hidden = !summary.failedRecently;
    clear(this.statFailed).append(icon("x"), h("strong", { text: String(summary.failedRecently) }), h("span", { text: "failed" }), h("span", { class: "long", text: "in 5 min" }));
    setText(this.navCounts.live, String(summary.running));
    this.navCounts.live.dataset.live = String(summary.running > 0);
    setText(this.navCounts.requests, String(summary.retained));
    const health = core.upstreamHealthSummary(this.upstreams.report);
    clear(this.statUpstreams);
    if (!this.upstreams.report) {
      this.statUpstreams.append(icon("server"), h("span", { text: this.upstreams.error ? "upstreams unknown" : "upstreams…" }));
      this.statUpstreams.dataset.tone = this.upstreams.error ? "warn" : "";
    } else {
      this.statUpstreams.append(icon(health.unreachable ? "warn" : "check"),
        h("strong", { text: `${health.reachable}/${health.total}` }),
        h("span", { class: "long", text: "upstreams" }), h("span", { text: "up" }));
      this.statUpstreams.dataset.tone = health.unreachable ? (health.reachable ? "warn" : "err") : "ok";
      this.statUpstreams.title = health.unreachable ? `Unreachable: ${health.down.join(", ")}` : "Every upstream is reachable";
    }
  }

  renderSocket() {
    const state = socket.state;
    clear(this.statSocket);
    if (state === "open") {
      this.statSocket.append(icon("dot"), h("span", { text: "live" }));
      this.statSocket.dataset.tone = "ok";
      this.statSocket.title = "Connected to the gateway's event stream";
    } else if (state === "connecting") {
      this.statSocket.append(icon("running", "spin"), h("span", { text: "connecting" }));
      this.statSocket.dataset.tone = "warn";
      this.statSocket.title = "Connecting to the gateway's event stream";
    } else {
      const seconds = Math.max(0, Math.ceil((socket.retryAt - Date.now()) / 1000));
      this.statSocket.append(icon("x"), h("span", { text: `offline, retry in ${seconds}s` }));
      this.statSocket.dataset.tone = "err";
      this.statSocket.title = "The event stream is disconnected; what is shown may be stale";
    }
  }

  async pollUpstreams() {
    try {
      const response = await fetch("/debug/upstreams", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      this.upstreams = { report: await response.json(), fetchedAt: Date.now(), error: "" };
    } catch (error) {
      this.upstreams = { report: this.upstreams.report, fetchedAt: this.upstreams.fetchedAt, error: String(error.message || error) };
    }
    this.renderStats();
    if (this.route.view === "upstreams") {
      this.upstreamsView.render(this.upstreams.report, this.upstreams.fetchedAt, this.upstreams.error);
    }
  }

  onKey(event) {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    const typing = target instanceof HTMLElement && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable);
    if (event.key === "Escape") {
      if (typing) {
        if (target === this.list.searchInput && this.list.searchInput.value) {
          this.list.searchInput.value = "";
          this.list.setFilter("q", "");
        }
        target.blur();
      } else if (this.route.view === "requests" && this.route.id) {
        this.closeDetail();
      } else if (this.route.view === "requests" && core.filtersActive(this.list.filters)) {
        this.list.clearFilters();
      }
      return;
    }
    if (typing) return;
    if (event.key === "/") {
      event.preventDefault();
      if (this.route.view !== "requests") navigate({ view: "requests" });
      setTimeout(() => this.list.focusSearch(), 0);
      return;
    }
    if (this.route.view !== "requests") return;
    const step = { j: 1, ArrowDown: 1, k: -1, ArrowUp: -1 }[event.key];
    if (step) {
      event.preventDefault();
      const id = this.list.moveCursor(step);
      // With a request open, moving the cursor opens the one it lands on.
      if (id && this.route.id) navigate({ view: "requests", id, tab: this.route.tab || prefs.tab });
      return;
    }
    if (event.key === "Enter" && this.list.cursorId && !(target instanceof HTMLElement && target.closest("button, a, summary, [role=button]"))) {
      event.preventDefault();
      this.openRequest(this.list.cursorId);
      return;
    }
    const tab = { 1: "conversation", 2: "wire", 3: "timeline" }[event.key];
    if (tab && this.route.id) {
      event.preventDefault();
      this.setDetailTab(tab);
    }
  }
}

loadPrefs();
applyTheme();
const app = new App(document.getElementById("app"));
socket.start();
// A handle for inspection from the browser console.
window.llmconduitDebug = { app, store, core };
