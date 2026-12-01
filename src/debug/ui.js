// DOM building blocks of the /debug page: element construction, icons,
// clipboard and toast, status and protocol marks, prose with fenced code, the
// JSON tree and the JSON diff. Every piece of untrusted content enters the
// document as a text node or through an attribute setter.

import {
  PATH_LABELS, PROTOCOL_LABELS, STATUS_LABELS,
  commonAffixes, diffCounts, formatCount, imageReferenceHash, imageUrl, isContainer, jsonKind, jsonPathString, jsonSummary,
  splitFences,
} from "./core.js";

// ---------------------------------------------------------------------------
// Elements
// ---------------------------------------------------------------------------

// h("div", { class, text, title, href, hidden, dataset: {}, attrs: {}, on: {} }, ...children)
export function h(tag, props, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key === "attrs") for (const [name, v] of Object.entries(value)) node.setAttribute(name, v);
      else if (key === "on") for (const [type, handler] of Object.entries(value)) node.addEventListener(type, handler);
      else node[key] = value;
    }
  }
  append(node, children);
  return node;
}

export function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child);
  }
  return node;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

// Set a node's text only when it differs, so unchanged cells cost nothing.
export function setText(node, text) {
  const value = text ?? "";
  if (node.textContent !== value) node.textContent = value;
}

const SVG_NS = "http://www.w3.org/2000/svg";

// Icon outlines on a 16 by 16 grid. An entry is a list of shapes: a path
// string, or [tag, attributes].
const ICONS = {
  check: ["M3.2 8.6l3 3 6.6-7.2"],
  x: ["M4 4l8 8M12 4l-8 8"],
  running: ["M8 2.2a5.8 5.8 0 1 0 5.8 5.8"],
  incomplete: [["circle", { cx: 8, cy: 8, r: 5.6 }], ["path", { d: "M8 2.4a5.6 5.6 0 0 0 0 11.2z", fill: "currentColor", stroke: "none" }]],
  dot: [["circle", { cx: 8, cy: 8, r: 3.6, fill: "currentColor", stroke: "none" }]],
  ring: [["circle", { cx: 8, cy: 8, r: 4.2 }]],
  chevron: ["M6 3.5L10.5 8 6 12.5"],
  search: [["circle", { cx: 7, cy: 7, r: 4.4 }], "M10.4 10.4L14 14"],
  copy: ["M6 6h7.5v7.5H6z", "M3.5 10V2.5H10"],
  download: ["M8 2.5v8M4.6 7.4L8 10.8l3.4-3.4M3 13.5h10"],
  native: ["M2.5 8h11M9.6 4.2L13.4 8l-3.8 3.8"],
  engine: ["M2.5 4.8h2.2c3.2 0 3.6 6.4 6.8 6.4h2M11.6 9.3l1.9 1.9-1.9 1.9", "M2.5 11.2h2.2c.9 0 1.6-.5 2.2-1.3M8.9 6.3c.7-.9 1.5-1.5 2.6-1.5h2M11.6 2.9l1.9 1.9-1.9 1.9"],
  tool: ["M10.3 2.6a3.1 3.1 0 0 0-3.7 4L2.7 10.5v2.8h2.8l3.9-3.9a3.1 3.1 0 0 0 4-3.7l-2 2-1.9-.5-.5-1.9z"],
  warn: ["M8 2.6l5.8 10.6H2.2z", "M8 6.6v3.2M8 11.6v.2"],
  sun: [["circle", { cx: 8, cy: 8, r: 2.8 }], "M8 1.6v1.6M8 12.8v1.6M1.6 8h1.6M12.8 8h1.6M3.5 3.5l1.1 1.1M11.4 11.4l1.1 1.1M3.5 12.5l1.1-1.1M11.4 4.6l1.1-1.1"],
  moon: ["M13.2 9.6A5.6 5.6 0 1 1 6.4 2.8a4.5 4.5 0 0 0 6.8 6.8z"],
  auto: [["circle", { cx: 8, cy: 8, r: 5.6 }], ["path", { d: "M8 2.4a5.6 5.6 0 0 1 0 11.2z", fill: "currentColor", stroke: "none" }]],
  back: ["M13.5 8h-11M6.4 4.2L2.6 8l3.8 3.8"],
  down: ["M8 2.5v11M4.2 9.6L8 13.4l3.8-3.8"],
  terminal: ["M2.6 4.4L6.2 8l-3.6 3.6M8 12h5.4"],
  server: ["M2.5 3h11v4h-11zM2.5 9h11v4h-11z", "M5 5h.2M5 11h.2"],
  expand: ["M4 6l4 4 4-4"],
  image: ["M2.5 3h11v10h-11z", "M2.5 10.5l3.2-3 3 2.6 2-1.6 2.8 2.4"],
  clock: [["circle", { cx: 8, cy: 8, r: 5.6 }], "M8 4.8V8l2.2 1.6"],
  retry: ["M13 8a5 5 0 1 1-1.6-3.7M13.2 2.6v2.6h-2.6"],
};

export function icon(name, extraClass = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", `icon${extraClass ? ` ${extraClass}` : ""}`);
  for (const shape of ICONS[name] || ICONS.dot) {
    const [tag, attrs] = typeof shape === "string" ? ["path", { d: shape }] : shape;
    const el = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    svg.append(el);
  }
  return svg;
}

export const chevron = () => icon("chevron", "chev");

// ---------------------------------------------------------------------------
// Frame scheduling: views mark themselves dirty and repaint once per frame.
// ---------------------------------------------------------------------------

const pendingFrames = new Set();
let frameRequested = false;

export function onNextFrame(callback) {
  pendingFrames.add(callback);
  if (frameRequested) return;
  frameRequested = true;
  requestAnimationFrame(() => {
    frameRequested = false;
    const callbacks = [...pendingFrames];
    pendingFrames.clear();
    for (const run of callbacks) {
      try { run(); } catch (error) { console.error(error); }
    }
  });
}

// ---------------------------------------------------------------------------
// Clipboard, toast, tooltip, download
// ---------------------------------------------------------------------------

let toastTimer = 0;
let toastNode = null;

export function toast(message) {
  if (!toastNode) {
    toastNode = h("div", { class: "toast", hidden: true, attrs: { role: "status", "aria-live": "polite" } });
    document.body.append(toastNode);
  }
  toastNode.textContent = message;
  toastNode.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastNode.hidden = true; }, 1600);
}

// Copy text. The async clipboard API exists only in a secure context, so a
// page reached over plain HTTP on a LAN address falls back to a selection.
export async function copyText(text, what = "Copied") {
  let done = false;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      done = true;
    }
  } catch (_) { /* fall through */ }
  if (!done) {
    const area = h("textarea", { value: text, attrs: { readonly: "", "aria-hidden": "true" } });
    area.className = "clipboard-area";
    document.body.append(area);
    area.select();
    try { done = document.execCommand("copy"); } catch (_) { done = false; }
    area.remove();
  }
  toast(done ? what : "Copy failed");
  return done;
}

export function copyButton(getText, label = "Copy", what = "Copied") {
  return h("button", {
    class: "icon-btn copy",
    type: "button",
    title: label,
    attrs: { "aria-label": label },
    on: { click: (event) => { event.preventDefault(); event.stopPropagation(); copyText(getText(), what); } },
  }, icon("copy"));
}

export function downloadJson(filename, value) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = h("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

let tooltipNode = null;

// Show `text` in a tooltip that follows the pointer over `target`.
export function attachTooltip(target, getText) {
  const move = (event) => {
    if (!tooltipNode) {
      tooltipNode = h("div", { class: "tooltip", hidden: true });
      document.body.append(tooltipNode);
    }
    tooltipNode.textContent = getText();
    tooltipNode.hidden = false;
    const width = tooltipNode.offsetWidth;
    const height = tooltipNode.offsetHeight;
    const x = Math.min(event.clientX + 14, window.innerWidth - width - 8);
    const y = event.clientY + 18 + height > window.innerHeight ? event.clientY - height - 10 : event.clientY + 18;
    tooltipNode.style.left = `${Math.max(8, x)}px`;
    tooltipNode.style.top = `${Math.max(8, y)}px`;
  };
  target.addEventListener("pointermove", move);
  target.addEventListener("pointerleave", () => { if (tooltipNode) tooltipNode.hidden = true; });
}

// ---------------------------------------------------------------------------
// Status, protocol and path marks
// ---------------------------------------------------------------------------

const STATUS_ICONS = { running: "running", completed: "check", incomplete: "incomplete", failed: "x" };

// The mark of a request status: an icon and, unless `iconOnly`, its label.
// An icon-only mark carries the label for assistive technology.
export function statusMark(status, { pill = false, iconOnly = false } = {}) {
  const label = STATUS_LABELS[status] || status;
  const node = h("span", { class: `status${pill ? " pill" : ""}${iconOnly ? " icon-only" : ""}`, dataset: { status }, title: iconOnly ? label : undefined },
    icon(STATUS_ICONS[status] || "dot", status === "running" ? "spin" : ""),
    h("span", { class: "status-label", text: label }));
  return node;
}

export function updateStatusMark(node, status, options) {
  if (node.dataset.status === status) return node;
  const next = statusMark(status, options);
  node.replaceWith(next);
  return next;
}

export function protocolBadge(protocol) {
  return h("span", { class: "badge c-proto", text: PROTOCOL_LABELS[protocol] || "—", title: protocol ? `Client protocol: ${PROTOCOL_LABELS[protocol]}` : "Client protocol unknown" });
}

export function pathBadge(path) {
  if (!path) return h("span", { class: "badge quiet c-path", text: "—" });
  return h("span", {
    class: "badge c-path",
    dataset: { path },
    title: path === "native" ? "Forwarded to the upstream in the client's own protocol" : "Converted and run by the engine against chat completions",
  }, icon(path), PATH_LABELS[path] || path);
}

// ---------------------------------------------------------------------------
// Prose: text with whitespace preserved and fenced code set in monospace
// ---------------------------------------------------------------------------

function codeBlock(block) {
  const pre = h("pre", { text: block.text });
  return h("div", { class: "codeblock" },
    h("div", { class: "codeblock-head" },
      h("span", { text: block.lang || "code" }),
      copyButton(() => block.text, "Copy code", "Code copied")),
    pre);
}

// Replace the contents of `container` with `text` as paragraphs and code
// blocks.
export function renderProse(container, text) {
  clear(container);
  for (const block of splitFences(text)) {
    container.append(block.type === "code" ? codeBlock(block) : h("p", { text: block.text }));
  }
  return container;
}

export function prose(text) {
  return renderProse(h("div", { class: "prose" }), text);
}

// An image the hub extracted from a payload, shown inline.
export function inlineImage(hash, className = "inline-image") {
  return h("a", { href: imageUrl(hash), target: "_blank", rel: "noreferrer", title: "Open the image" },
    h("img", { class: className, src: imageUrl(hash), alt: "image from the payload", loading: "lazy" }));
}

// A message whose text is interleaved with images and image links.
export function proseParts(parts) {
  const container = h("div", { class: "prose" });
  for (const part of parts) {
    if (part.image) container.append(inlineImage(part.image));
    else if (part.link) container.append(h("p", null, h("a", { href: part.link, target: "_blank", rel: "noreferrer", text: part.link })));
    else if (part.text) for (const child of [...prose(part.text).childNodes]) container.append(child);
  }
  return container;
}

// A collapsible section. `build` fills the body the first time it opens.
export function fold({ title, meta = "", open = false, className = "", build }) {
  const body = h("div", { class: "fold-body" });
  const metaNode = h("span", { class: "meta", text: meta });
  const details = h("details", { class: `fold ${className}`.trim(), open },
    h("summary", null, chevron(), h("span", { text: title }), metaNode),
    body);
  let built = false;
  const ensure = () => {
    if (built || !details.open) return;
    built = true;
    build(body);
  };
  details.addEventListener("toggle", ensure);
  ensure();
  details.setMeta = (text) => setText(metaNode, text);
  return details;
}

// ---------------------------------------------------------------------------
// JSON tree: collapsible, rendered lazily as nodes open
// ---------------------------------------------------------------------------

const STRING_PREVIEW_CHARS = 280;
const CHILD_PAGE = 200;
const EXPAND_ALL_NODE_LIMIT = 4000;
const AUTO_OPEN_CHILD_LIMIT = 60;
const pathKey = (path) => path.map((part) => (typeof part === "number" ? `#${part}` : `.${part}`)).join("\u0001");

function valueText(value) {
  if (typeof value === "string") return value;
  try { return JSON.stringify(value, null, 2); } catch (_) { return String(value); }
}

export class JsonTree {
  // `expandDepth`: containers above this depth start open.
  constructor(value, { expandDepth = 2, rootKey = null } = {}) {
    this.value = value;
    this.expandDepth = expandDepth;
    this.nodes = new Map();
    this.hits = new Set();
    this.currentHit = null;
    this.rendered = 0;
    this.el = h("div", { class: "json" });
    this.el.append(this.node(rootKey, value, [], 0, true));
  }

  // One node: a line, and for a container a lazily filled child list.
  node(key, value, path, depth, isRoot = false) {
    this.rendered++;
    const container = isContainer(value);
    const line = h("div", { class: `jn-line${container ? "" : " leaf"}` });
    const el = h("div", { class: "jn" }, line);
    const record = { el, line, value, path, depth, container, children: null, shown: 0, open: false };
    this.nodes.set(pathKey(path), record);
    if (key !== null) {
      line.append(typeof key === "number"
        ? h("span", { class: "jn-index", text: String(key) })
        : h("span", { class: "jn-key", text: JSON.stringify(key) }));
      line.append(h("span", { class: "jn-sep", text: ": " }));
    }
    if (container) {
      const empty = (Array.isArray(value) ? value.length : Object.keys(value).length) === 0;
      record.summary = h("span", { class: "jn-summary" });
      line.append(record.summary);
      if (!empty) {
        line.prepend(h("button", {
          class: "jn-toggle", type: "button", attrs: { "aria-label": "Expand or collapse" },
          on: { click: (event) => { event.stopPropagation(); this.toggle(record); } },
        }, icon("chevron")));
        line.addEventListener("click", (event) => {
          if (event.target.closest("button") || window.getSelection()?.toString()) return;
          this.toggle(record);
        });
      }
      const size = Array.isArray(value) ? value.length : Object.keys(value).length;
      const open = !empty && (isRoot || (depth < this.expandDepth && size <= AUTO_OPEN_CHILD_LIMIT));
      this.setOpen(record, open);
    } else {
      this.renderScalar(record);
    }
    line.append(this.actions(record));
    this.markHit(record);
    return el;
  }

  renderScalar(record) {
    const { line, value } = record;
    const kind = jsonKind(value);
    if (kind !== "string") {
      line.append(h("span", { class: "jn-value", dataset: { kind }, text: String(value) }));
      return;
    }
    const long = value.length > STRING_PREVIEW_CHARS;
    const shown = h("span", { class: "jn-value", dataset: { kind } });
    const setShown = (full) => {
      shown.textContent = full ? JSON.stringify(value) : `${JSON.stringify(value.slice(0, STRING_PREVIEW_CHARS)).slice(0, -1)}…"`;
    };
    setShown(!long);
    line.append(shown);
    if (long) {
      let full = false;
      const more = h("button", { class: "jn-more", type: "button", text: `${formatCount(value.length)} chars` });
      more.addEventListener("click", (event) => {
        event.stopPropagation();
        full = !full;
        setShown(full);
        more.textContent = full ? "less" : `${formatCount(value.length)} chars`;
      });
      line.append(more);
    }
    const hash = imageReferenceHash(value);
    if (hash) record.el.append(inlineImage(hash, "jn-thumb"));
  }

  actions(record) {
    return h("span", { class: "jn-actions" },
      h("button", {
        type: "button", text: "copy", title: "Copy this value",
        on: { click: (event) => { event.stopPropagation(); copyText(valueText(record.value), "Value copied"); } },
      }),
      h("button", {
        type: "button", text: "path", title: "Copy the path of this value",
        on: { click: (event) => { event.stopPropagation(); copyText(jsonPathString(record.path), "Path copied"); } },
      }));
  }

  setOpen(record, open) {
    if (!record.container) return;
    record.open = open;
    record.el.dataset.open = String(open);
    const array = Array.isArray(record.value);
    if (open) {
      record.summary.textContent = array ? "[" : "{";
      if (!record.children) {
        record.children = h("div", { class: "jn-children" });
        record.closer = h("div", { class: "jn-line" }, h("span", { class: "jn-summary", text: array ? "]" : "}" }));
        record.el.append(record.children, record.closer);
        this.showMore(record);
      }
      record.children.hidden = false;
      record.closer.hidden = false;
    } else {
      record.summary.textContent = `${array ? "[" : "{"} ${jsonSummary(record.value)} ${array ? "]" : "}"}`;
      if (record.children) {
        record.children.hidden = true;
        record.closer.hidden = true;
      }
    }
  }

  // Render the next page of a container's children.
  showMore(record, upTo = null) {
    const keys = Array.isArray(record.value) ? [...record.value.keys()] : Object.keys(record.value);
    const target = Math.min(keys.length, Math.max(record.shown + CHILD_PAGE, upTo === null ? 0 : upTo + 1));
    record.more?.remove();
    for (let index = record.shown; index < target; index++) {
      const key = keys[index];
      record.children.append(this.node(key, record.value[key], [...record.path, key], record.depth + 1));
    }
    record.shown = target;
    if (target < keys.length) {
      record.more = h("div", { class: "jn" }, h("button", {
        class: "jn-more", type: "button", text: `show ${formatCount(Math.min(CHILD_PAGE, keys.length - target))} more of ${formatCount(keys.length - target)}`,
        on: { click: () => this.showMore(record) },
      }));
      record.children.append(record.more);
    }
  }

  toggle(record) {
    this.setOpen(record, !record.open);
  }

  // Open every container, breadth first, until the node budget is spent.
  // Returns whether everything is open.
  expandAll() {
    const queue = [this.nodes.get("")];
    while (queue.length) {
      const record = queue.shift();
      if (!record || !record.container) continue;
      if (this.rendered > EXPAND_ALL_NODE_LIMIT) return false;
      if (!record.open) this.setOpen(record, true);
      const keys = Array.isArray(record.value) ? [...record.value.keys()] : Object.keys(record.value);
      for (const key of keys.slice(0, record.shown)) queue.push(this.nodes.get(pathKey([...record.path, key])));
    }
    return true;
  }

  collapseAll() {
    for (const record of this.nodes.values()) {
      if (record.container && record.depth > 0 && record.open) this.setOpen(record, false);
    }
  }

  // Open the ancestors of `path` and return its node record.
  reveal(path) {
    let record = this.nodes.get("");
    for (let depth = 0; depth < path.length && record; depth++) {
      if (!record.container) return null;
      if (!record.open) this.setOpen(record, true);
      const keys = Array.isArray(record.value) ? null : Object.keys(record.value);
      const index = keys ? keys.indexOf(path[depth]) : path[depth];
      if (index >= record.shown) this.showMore(record, index);
      record = this.nodes.get(pathKey(path.slice(0, depth + 1)));
    }
    return record || null;
  }

  markHit(record) {
    const key = pathKey(record.path);
    record.line.classList.toggle("hit", this.hits.has(key));
    record.line.classList.toggle("current", this.currentHit === key);
  }

  // Highlight the nodes at `paths`; scroll the one at `current` into view.
  setHits(paths, current = -1) {
    this.hits = new Set(paths.map(pathKey));
    this.currentHit = current >= 0 && paths[current] ? pathKey(paths[current]) : null;
    if (this.currentHit !== null) this.reveal(paths[current]);
    for (const record of this.nodes.values()) this.markHit(record);
    if (this.currentHit !== null) {
      this.nodes.get(this.currentHit)?.line.scrollIntoView({ block: "center", inline: "nearest" });
    }
  }
}

// ---------------------------------------------------------------------------
// JSON diff view
// ---------------------------------------------------------------------------

const DIFF_MARKS = { added: "+", removed: "−", changed: "~" };
// Longest changed value shown on one line with its replacement.
const DIFF_INLINE_CHARS = 48;
// Characters of unchanged context kept on each side of a changed stretch,
// and the longest changed stretch shown.
const DIFF_CONTEXT_CHARS = 60;
const DIFF_CHANGE_CHARS = 1600;

function jsonText(value) {
  let text;
  try { text = JSON.stringify(value); } catch (_) { text = String(value); }
  return text === undefined ? "undefined" : text;
}

// One side of a changed value: the stretch that differs is marked, and long
// unchanged context around it is cut.
function changeSide(status, text, affixes) {
  const head = text.slice(0, affixes.prefix);
  const tail = affixes.suffix ? text.slice(text.length - affixes.suffix) : "";
  const middle = text.slice(affixes.prefix, text.length - affixes.suffix);
  const shownMiddle = middle.length > DIFF_CHANGE_CHARS ? `${middle.slice(0, DIFF_CHANGE_CHARS)}… (${formatCount(middle.length)} chars)` : middle;
  return h("div", { class: "jn-side", dataset: { diff: status } },
    h("span", { class: "jn-side-mark", text: DIFF_MARKS[status] }),
    h("span", { class: "jn-side-text" },
      head.length > DIFF_CONTEXT_CHARS * 2 ? `${head.slice(0, 12)}…${head.slice(-DIFF_CONTEXT_CHARS)}` : head,
      shownMiddle ? h("mark", { text: shownMiddle }) : null,
      tail.length > DIFF_CONTEXT_CHARS * 2 ? `${tail.slice(0, DIFF_CONTEXT_CHARS)}…${tail.slice(-12)}` : tail));
}

function keyLabel(key) {
  if (key === null) return [];
  return [
    typeof key === "number" ? h("span", { class: "jn-index", text: String(key) }) : h("span", { class: "jn-key", text: JSON.stringify(key) }),
    h("span", { class: "jn-sep", text: ": " }),
  ];
}

function countsText(counts) {
  const parts = [];
  if (counts.changed) parts.push(`${counts.changed} changed`);
  if (counts.added) parts.push(`${counts.added} added`);
  if (counts.removed) parts.push(`${counts.removed} removed`);
  return parts.join(", ");
}

// A subtree that is all on one side, or unchanged: an ordinary tree node.
function plainNode(key, value, status) {
  const tree = new JsonTree(value, { expandDepth: status ? 1 : 0, rootKey: key });
  const node = tree.el.firstChild;
  if (status) {
    node.dataset.diff = status;
    node.querySelector(".jn-line").prepend(h("span", { class: "jn-mark", text: DIFF_MARKS[status], title: status }));
    // The marker takes the toggle's place in the gutter.
    node.querySelector(":scope > .jn-line > .jn-toggle")?.remove();
  }
  return node;
}

function diffNodeElement(node) {
  if (node.status === "same") return plainNode(node.key, node.b, null);
  if (node.status === "added") return plainNode(node.key, node.b, "added");
  if (node.status === "removed") return plainNode(node.key, node.a, "removed");
  const el = h("div", { class: "jn", dataset: { diff: "changed", open: "true" } });
  if (!node.children) {
    const before = jsonText(node.a);
    const after = jsonText(node.b);
    const mark = h("span", { class: "jn-mark", text: DIFF_MARKS.changed, title: "changed" });
    if (before.length + after.length <= DIFF_INLINE_CHARS) {
      el.append(h("div", { class: "jn-line leaf" }, mark, keyLabel(node.key),
        h("span", { class: "jn-old", text: before }),
        h("span", { class: "jn-arrow", text: "  →  " }),
        h("span", { class: "jn-new", text: after })));
    } else {
      // A long value: both versions in full width, the differing stretch marked.
      const affixes = commonAffixes(before, after);
      el.append(h("div", { class: "jn-line" }, mark, keyLabel(node.key)),
        h("div", { class: "jn-change" }, changeSide("removed", before, affixes), changeSide("added", after, affixes)));
    }
    return el;
  }
  const array = node.kind === "array";
  el.append(h("div", { class: "jn-line" },
    keyLabel(node.key),
    h("span", { class: "jn-summary", text: `${array ? "[" : "{"}  ${countsText(diffCounts(node))}` })));
  const children = h("div", { class: "jn-children" });
  // Runs of unchanged siblings fold into one line.
  let run = [];
  const flush = () => {
    if (!run.length) return;
    const nodes = run;
    run = [];
    if (nodes.length <= 2 && nodes.every((child) => !isContainer(child.b))) {
      for (const child of nodes) children.append(diffNodeElement(child));
      return;
    }
    const placeholder = h("div", { class: "jn" });
    placeholder.append(h("button", {
      class: "jn-unchanged", type: "button",
      text: `… ${formatCount(nodes.length)} unchanged ${array ? (nodes.length === 1 ? "item" : "items") : (nodes.length === 1 ? "key" : "keys")}`,
      on: { click: () => placeholder.replaceWith(...nodes.map(diffNodeElement)) },
    }));
    children.append(placeholder);
  };
  for (const child of node.children) {
    if (child.status === "same") { run.push(child); continue; }
    flush();
    children.append(diffNodeElement(child));
  }
  flush();
  el.append(children, h("div", { class: "jn-line" }, h("span", { class: "jn-summary", text: array ? "]" : "}" })));
  return el;
}

// The element for a diff built by core.diffJson.
export function diffView(diff) {
  const counts = diffCounts(diff);
  const total = counts.added + counts.removed + counts.changed;
  const legend = (status, label, count) => h("span", { class: "legend" },
    h("span", { class: "swatch", dataset: { diff: status }, text: DIFF_MARKS[status] }),
    `${formatCount(count)} ${label}`);
  const summary = h("div", { class: "diff-summary" },
    h("strong", { text: total ? `${formatCount(total)} ${total === 1 ? "difference" : "differences"}` : "No differences" }),
    legend("changed", "changed", counts.changed),
    legend("added", "added by the gateway", counts.added),
    legend("removed", "removed by the gateway", counts.removed));
  return h("div", null, summary, h("div", { class: "json" }, diffNodeElement(diff)));
}
