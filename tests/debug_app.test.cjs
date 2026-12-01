"use strict";

// Behavior tests for the DOM-free part of src/debug_app.js: everything above
// the WebSocket section (conversation extraction, payload cache, budgets and
// the message store). Run by the Rust test `debug_ui::tests::debug_app_behavior`.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("src/debug_app.js", "utf8");
const end = source.indexOf(
  "  // ------------------------------------------------------------------------\n  // WebSocket connection",
);
assert.ok(end > 0, "DOM-free section found");

// Every JSON.parse the page code performs, by input text.
const parses = [];
const countingJson = {
  parse(text, ...rest) {
    parses.push(text);
    return JSON.parse(text, ...rest);
  },
  stringify: JSON.stringify,
};
const parseCount = (text) => parses.filter((parsed) => parsed === text).length;

function loadPage() {
  return vm.runInNewContext(
    `(function () {
${source.slice(0, end)}
return {
  DASHBOARD_KEY, IMAGE_REFERENCE_PREFIX, Store,
  collectImageHashes, computeLiveSegmentsFrom, conversationFromPayload, conversationView,
  omitPayloadPreview, reconnectDelayMs,
};
})()`,
    { EventTarget, CustomEvent, document: { hidden: false }, console, JSON: countingJson },
  );
}

const page = loadPage();
// Values built inside the vm context have that context's prototypes; compare
// them by JSON so `deepEqual` sees plain host objects.
const plain = (value) => JSON.parse(JSON.stringify(value));

const HASH_A = "a".repeat(64);
const HASH_B = "b".repeat(64);
const reference = (hash) => `${page.IMAGE_REFERENCE_PREFIX}${hash}`;

// ---------------------------------------------------------------------------
// Conversation extraction
// ---------------------------------------------------------------------------

{
  const conversation = page.conversationFromPayload({
    messages: [
      { role: "system", content: "system-1" },
      { role: "user", content: "user-1" },
      { role: "developer", content: "developer-2" },
      { role: "user", content: "user-2" },
      { role: "system", content: "system-3" },
    ],
  });
  assert.deepEqual(
    Array.from(conversation.items, (item) => `${item.role}:${item.content}`),
    ["system:system-1", "user:user-1", "developer:developer-2", "user:user-2", "system:system-3"],
  );
}

{
  const conversation = page.conversationFromPayload({
    input: [
      { type: "custom_tool_call", call_id: "c1", name: "exec", input: "pwd" },
      { type: "custom_tool_call_output", call_id: "c1", output: "ok" },
      { type: "tool_search_call", call_id: "s1", execution: "client", arguments: { q: "x" } },
      { type: "tool_search_output", call_id: "s1", status: "completed", execution: "client", tools: [{ name: "x" }] },
      { type: "local_shell_call", call_id: "l1", status: "completed", action: { type: "exec", command: ["pwd"] } },
    ],
  });
  assert.deepEqual(
    Array.from(conversation.items, (item) => item.kind),
    ["tool_call", "tool_result", "tool_call", "tool_result", "tool_call"],
  );
  assert.equal(conversation.items[0].arguments, "pwd");
  assert.equal(conversation.items[4].arguments.command[0], "pwd");
}

assert.equal(page.conversationFromPayload({ _llmconduit_debug_preview: { omitted: true } }), null);

// Images: an extracted image and a remote URL take the place of the `[image]`
// marker; a block that names neither stays a marker.
{
  const conversation = page.conversationFromPayload({
    input: [
      {
        role: "user",
        content: [
          { type: "input_text", text: "look at these" },
          { type: "input_image", image_url: reference(HASH_A) },
          { type: "input_text", text: "and" },
          { type: "image_url", image_url: { url: "https://example.com/cat.png?sig=1" } },
          { type: "image", source: { type: "base64", media_type: "image/png", data: reference(HASH_B) } },
          { type: "image", source: { type: "url", url: "javascript:alert(1)" } },
        ],
      },
      { role: "user", content: [{ type: "input_image", file_id: "file_1" }] },
    ],
  });
  assert.equal(conversation.items.length, 2);
  const [withImages, withoutSource] = conversation.items;
  assert.equal(withImages.content, "look at these\n[image]\nand\n[image]\n[image]\n[image]");
  assert.deepEqual(plain(withImages.parts), [
    { text: "look at these" },
    { image: HASH_A },
    { text: "and" },
    { link: "https://example.com/cat.png?sig=1" },
    { image: HASH_B },
    { text: "[image]" },
  ]);
  assert.equal(withoutSource.content, "[image]");
  assert.equal(withoutSource.parts, undefined);
}

assert.deepEqual(
  plain(page.collectImageHashes({
    output: [{ type: "input_image", image_url: reference(HASH_A) }, reference(HASH_B), reference(HASH_A)],
    note: `${page.IMAGE_REFERENCE_PREFIX}not-a-hash`,
  })),
  [HASH_A, HASH_B],
);

// ---------------------------------------------------------------------------
// Live watermark and reconnect delay
// ---------------------------------------------------------------------------

assert.equal(
  page.computeLiveSegmentsFrom({
    events: [
      { kind: "request_payload", sequence: 2, payload_preview: "{}" },
      { kind: "upstream_request", sequence: 5, payload_retention_omitted: true },
    ],
    segments: [
      { kind: "output", payload_sequence: 2, text: "old" },
      { kind: "output", payload_sequence: 5, text: "new" },
    ],
  }),
  1,
);
assert.equal(
  page.computeLiveSegmentsFrom({ events: [], segments: [{ kind: "output", text: "only" }] }),
  0,
);

assert.deepEqual(
  [0, 1, 2, 3, 4, 5, 6, 40].map(page.reconnectDelayMs),
  [500, 1000, 2000, 4000, 8000, 15000, 15000, 15000],
);

// ---------------------------------------------------------------------------
// Message store
// ---------------------------------------------------------------------------

// Frame builders shaped like the server's `/debug/ws` messages.
let nextSequence = 1;
const upsert = (id, startedAt, extra = {}) => ({
  type: "request_upsert",
  request: {
    response_id: id,
    model: `model-of-${id}`,
    started_at_ms: startedAt,
    updated_at_ms: startedAt,
    completed_at_ms: null,
    status: "running",
    stats: { input_items: 1, tool_count: 0 },
    error: null,
    ...extra,
  },
});
const eventFrame = (id, kind, fields = {}) => ({
  type: "event_append",
  response_id: id,
  event: {
    sequence: nextSequence++,
    timestamp_ms: Date.now(),
    kind,
    summary: kind,
    payload_preview: null,
    images: [],
    ...fields,
  },
});
const payloadFrame = (id, kind, body, fields = {}) =>
  eventFrame(id, kind, { payload_preview: JSON.stringify(body, null, 2), ...fields });
const segmentFrame = (id, kind, text, payloadSequence) => ({
  type: "segment_append",
  response_id: id,
  segment: {
    sequence: nextSequence++,
    timestamp_ms: Date.now(),
    payload_sequence: payloadSequence,
    kind,
    text,
  },
});
const HELLO = { type: "hello", protocol_version: 3, history_limit: 8, history_retention_ms: 60_000 };
const SNAPSHOT_DONE = { type: "snapshot_done" };

function newStore() {
  const store = new page.Store();
  const emitted = [];
  for (const type of ["list-changed", "selection-changed", "request-changed"]) {
    store.addEventListener(type, (event) => emitted.push(event.detail?.id ? `${type}:${event.detail.id}` : type));
  }
  return { store, emitted, apply: (...frames) => frames.forEach((frame) => store.applyMessage(frame)) };
}

const userTurn = (text) => ({ role: "user", content: [{ type: "input_text", text }] });
const now = Date.now();

// A snapshot followed by live frames.
{
  const { store, emitted, apply } = newStore();
  const clientPayload = payloadFrame("resp_1", "request_payload", { input: [userTurn("first question")] });
  const upstreamPayload = payloadFrame("resp_1", "upstream_request", {
    temperature: 0.25,
    messages: [{ role: "user", content: "first question" }],
  });
  const upstreamSequence = upstreamPayload.event.sequence;
  apply(
    HELLO,
    upsert("resp_1", now - 5000, { status: "completed", completed_at_ms: now - 4000, events_omitted: 3 }),
    { type: "usage", response_id: "resp_1", prompt: 100, completion: 40, total: 140, cached: 10, reasoning: 7 },
    eventFrame("resp_1", "request_started"),
    clientPayload,
    upstreamPayload,
    // One run of output stored as two chunks, then a run of another kind.
    segmentFrame("resp_1", "output", "stored chunk one, ", upstreamSequence),
    segmentFrame("resp_1", "output", "stored chunk two", upstreamSequence),
    segmentFrame("resp_1", "tool", "\ntool line\n", upstreamSequence),
    eventFrame("resp_1", "completed"),
    { type: "request_status", response_id: "resp_1", status: "completed", completed_at_ms: now - 4000, error: null },
    upsert("resp_0", now - 9000, { status: "failed", error: "boom" }),
  );
  assert.deepEqual(emitted, [], "views are not notified while a snapshot loads");
  apply(SNAPSHOT_DONE);
  assert.deepEqual(emitted, ["list-changed"]);
  assert.deepEqual(Array.from(store.order), ["resp_1", "resp_0"], "newest first");

  const first = store.get("resp_1");
  assert.equal(first.status, "completed");
  assert.equal(first.events_omitted, 3);
  assert.deepEqual(plain(first.usage), { prompt: 100, completion: 40, total: 140, cached: 10, reasoning: 7 });
  assert.deepEqual(
    Array.from(first.segments, (segment) => `${segment.kind}:${segment.text}`),
    ["output:stored chunk one, stored chunk two", "tool:\ntool line\n"],
  );
  assert.equal(first.segmentChars, "stored chunk one, stored chunk two\ntool line\n".length);
  assert.equal(first.liveSegmentsFrom, 0, "all text follows the newest payload");
  assert.equal(first.events.length, 4);
  assert.equal(first.temperature, 0.25);
  assert.equal(first.payload.event, upstreamPayload.event);
  assert.equal(first.payload.lastUserMessage, "first question");
  assert.equal(
    store.payloadChars,
    clientPayload.event.payload_preview.length + upstreamPayload.event.payload_preview.length,
  );
  assert.equal(store.get("resp_0").error, "boom");

  // Live frames for a new request.
  emitted.length = 0;
  const livePayload = payloadFrame("resp_2", "request_payload", { input: [userTurn("second question")] });
  apply(upsert("resp_2", now), eventFrame("resp_2", "request_started"), livePayload);
  for (const delta of ["Hel", "lo", " there"]) {
    apply(segmentFrame("resp_2", "output", delta, livePayload.event.sequence));
  }
  apply(
    segmentFrame("resp_2", "reasoning", "hm", livePayload.event.sequence),
    { type: "usage", response_id: "resp_2", prompt: 5, completion: 2, total: 7, cached: 0, reasoning: 0 },
    { type: "request_status", response_id: "resp_2", status: "completed", completed_at_ms: now + 10, error: null },
  );
  const second = store.get("resp_2");
  assert.deepEqual(Array.from(store.order), ["resp_2", "resp_1", "resp_0"]);
  assert.deepEqual(
    Array.from(second.segments, (segment) => `${segment.kind}:${segment.text}`),
    ["output:Hello there", "reasoning:hm"],
  );
  assert.equal(second.liveSegmentsFrom, 0);
  assert.equal(second.payload.lastUserMessage, "second question");
  assert.equal(second.usage.total, 7);
  assert.equal(second.status, "completed");
  assert.ok(emitted.includes("list-changed"));
  assert.equal(emitted.filter((entry) => entry === "request-changed:resp_2").length, 9);

  // An announced removal drops the request and its share of the totals.
  apply({ type: "request_remove", response_id: "resp_1", reason: "capacity" });
  assert.equal(store.get("resp_1"), undefined);
  assert.deepEqual(Array.from(store.order), ["resp_2", "resp_0"]);
  assert.equal(store.payloadChars, livePayload.event.payload_preview.length);
}

// A repeated `hello` replaces what the store holds instead of adding to it.
{
  const { store, emitted, apply } = newStore();
  const payload = payloadFrame("resp_keep", "request_payload", { input: [userTurn("question")] });
  const snapshot = (text) => [
    HELLO,
    upsert("resp_keep", now - 1000),
    payload,
    segmentFrame("resp_keep", "output", text, payload.event.sequence),
    SNAPSHOT_DONE,
  ];
  apply(...snapshot("partial"), upsert("resp_gone", now - 500));
  store.selectRequest("resp_gone");
  const before = store.get("resp_keep");
  before.detailToggles.set("c0", false);
  before.reasoningUserToggles.set("3", true);
  assert.deepEqual(Array.from(store.order), ["resp_gone", "resp_keep"]);

  emitted.length = 0;
  const resynchronized = snapshot("partial and the rest");
  apply(...resynchronized.slice(0, -1));
  assert.deepEqual(emitted, [], "a resynchronization does not blank the views");
  apply(SNAPSHOT_DONE);

  const after = store.get("resp_keep");
  assert.notEqual(after, before, "the record is rebuilt, so views drop what they rendered from the old one");
  assert.deepEqual(Array.from(store.order), ["resp_keep"]);
  assert.deepEqual(Array.from(after.segments, (segment) => segment.text), ["partial and the rest"]);
  assert.equal(after.segmentChars, "partial and the rest".length);
  assert.equal(after.events.length, 1);
  assert.equal(store.payloadChars, payload.event.payload_preview.length);
  assert.equal(after.detailToggles.get("c0"), false, "open/closed choices survive");
  assert.equal(after.reasoningUserToggles.get("3"), true);
  assert.equal(store.selectedId, page.DASHBOARD_KEY, "a selection the snapshot no longer holds is cleared");
  assert.deepEqual(emitted, ["selection-changed", "list-changed"]);

  // With a selection the snapshot still holds, the detail view is woken.
  store.selectRequest("resp_keep");
  emitted.length = 0;
  apply(...snapshot("third"));
  assert.deepEqual(emitted, ["list-changed", "request-changed:resp_keep"]);
  assert.equal(store.selectedId, "resp_keep");
}

// Each payload is parsed once, however much streams after it.
{
  const { store, apply } = newStore();
  apply(HELLO, SNAPSHOT_DONE, upsert("resp_p", now));
  const request = store.get("resp_p");
  const firstRound = payloadFrame("resp_p", "upstream_request", {
    messages: [
      { role: "user", content: "question" },
      { role: "assistant", content: null, tool_calls: [{ id: "call_1", function: { name: "lookup", arguments: "{\"q\":1}" } }] },
    ],
  });
  apply(payloadFrame("resp_p", "request_payload", { input: [userTurn("question")] }), firstRound);
  const firstText = firstRound.event.payload_preview;
  assert.equal(parseCount(firstText), 1);

  for (let i = 0; i < 50; i++) {
    apply(segmentFrame("resp_p", "output", `delta ${i} `, firstRound.event.sequence));
    // What the sidebar row and the Messages tab read on every delta.
    assert.equal(request.payload.lastUserMessage, "question");
    assert.equal(page.conversationView(request).items.length, 2);
  }
  assert.equal(parseCount(firstText), 1, "streaming does not re-parse the payload");
  let view = page.conversationView(request);
  assert.equal(view.key, request.payload);
  assert.equal(view.carriedItems, 0, "the first upstream round carries nothing over");
  assert.equal(view.notice, "");
  assert.equal(view.truncated, false);
  assert.deepEqual(Array.from(view.items, (item) => item.kind), ["message", "tool_call"]);
  assert.equal(view.items[1].arguments.q, 1);

  // The next round's payload replaces the cached conversation.
  const secondRound = payloadFrame("resp_p", "upstream_request", {
    messages: [
      { role: "user", content: "question" },
      { role: "assistant", content: null, tool_calls: [{ id: "call_1", function: { name: "lookup", arguments: "{\"q\":1}" } }] },
      { role: "tool", tool_call_id: "call_1", content: "found" },
    ],
  }, { payload_truncated: true });
  apply(secondRound);
  assert.equal(parseCount(secondRound.event.payload_preview), 1);
  assert.equal(parseCount(firstText), 1);
  view = page.conversationView(request);
  assert.equal(view.items.length, 3);
  assert.equal(view.carriedItems, 2, "items of the previous upstream round start collapsed");
  assert.equal(view.truncated, true);
  assert.equal(request.liveSegmentsFrom, request.segments.length, "earlier text belongs to the earlier round");

  // A payload that is not a conversation leaves the cached one in place.
  const cached = request.payload;
  apply(payloadFrame("resp_p", "upstream_request", { _llmconduit_debug_preview: { omitted: true } }, { payload_truncated: true }));
  assert.equal(request.payload, cached);
  view = page.conversationView(request);
  assert.equal(view.items.length, 3);
  assert.match(view.notice, /newer payload/);

  // Dropping the cached payload's body drops the conversation with it.
  const charsBefore = store.payloadChars;
  assert.equal(page.omitPayloadPreview(store, request, secondRound.event), true);
  assert.equal(request.payload, null);
  assert.equal(store.payloadChars, charsBefore - secondRound.event.payload_original_chars);
  assert.equal(secondRound.event.payload_retention_omitted, true);
  view = page.conversationView(request);
  assert.equal(view.items.length, 0);
  assert.match(view.notice, /not retained/);
}

// A payload whose body the server already dropped is not parsed, and the
// Messages tab says why it has nothing to show.
{
  const { store, apply } = newStore();
  apply(
    HELLO,
    upsert("resp_o", now, { payload_previews_omitted: 1 }),
    eventFrame("resp_o", "upstream_request", { payload_retention_omitted: true, payload_entry_count: 12 }),
    SNAPSHOT_DONE,
  );
  const request = store.get("resp_o");
  assert.equal(request.payload, null);
  const view = page.conversationView(request);
  assert.equal(view.items.length, 0);
  assert.match(view.notice, /of 12 entries/);
  assert.equal(page.conversationView(store.get("resp_o")).key, request.events[0]);

  apply(upsert("resp_empty", now));
  assert.deepEqual(plain(page.conversationView(store.get("resp_empty"))), {
    key: null, items: [], carriedItems: 0, truncated: false, notice: "",
  });
}
