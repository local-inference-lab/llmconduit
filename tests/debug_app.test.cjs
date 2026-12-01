"use strict";

// Behavior tests for the DOM-free logic of the /debug page, src/debug/core.js:
// the request store, derived metrics, filters and search, conversation
// extraction, the JSON tree and diff models, the timeline model and URL-hash
// routing. Run by the Rust test `debug_ui::tests::page_logic_behavior`.

const assert = require("node:assert/strict");
const fs = require("node:fs");

// Every JSON.parse the page code performs, by input text.
const parses = [];
const nativeParse = JSON.parse;
JSON.parse = function (text, ...rest) {
  parses.push(text);
  return nativeParse.call(JSON, text, ...rest);
};
const parseCount = (text) => parses.filter((parsed) => parsed === text).length;
const plain = (value) => nativeParse(JSON.stringify(value));

async function main() {
  // The module has no imports, so it loads from a data URL on any node that
  // supports ES modules, whatever a package.json says about `.js` files.
  const source = fs.readFileSync("src/debug/core.js", "utf8");
  assert.ok(!/^\s*import\s/m.test(source), "core.js imports nothing");
  assert.ok(!/\b(document|window|localStorage|navigator)\b\s*[.[]/.test(source), "core.js does not touch the DOM");
  const page = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

  const HASH_A = "a".repeat(64);
  const HASH_B = "b".repeat(64);
  const reference = (hash) => `${page.IMAGE_REFERENCE_PREFIX}${hash}`;

  // -------------------------------------------------------------------------
  // Formatting
  // -------------------------------------------------------------------------

  assert.deepEqual(
    [0, 12.4, 999, 1000, 1234, 9999, 12_345, 59_900, 65_000, 3_725_000].map(page.formatDuration),
    ["0 ms", "12 ms", "999 ms", "1.00 s", "1.23 s", "10.00 s", "12.3 s", "59.9 s", "1m 05s", "1h 02m"],
  );
  assert.equal(page.formatDuration(null), "");
  assert.deepEqual([400, 2_100, 59_400, 125_000, 3_725_000].map(page.formatAge), ["just now", "2s ago", "59s ago", "2m 05s ago", "1h 02m ago"]);
  assert.deepEqual(
    [1_000, 8_000, 65_000, 3_725_000].map((age) => page.formatRelativeTime(10_000_000 - age, 10_000_000)),
    ["now", "8s ago", "1m ago", "1h 02m ago"],
  );
  assert.deepEqual([0, 950, 1500, 12_345, 2_500_000].map(page.formatCompact), ["0", "950", "1.5k", "12k", "2.5M"]);
  assert.deepEqual([512, 2048, 5 * 1024 * 1024].map(page.formatBytes), ["512 B", "2.0 KiB", "5.0 MiB"]);
  assert.deepEqual([131072, 262144, 1048576, 8000, 0].map(page.formatContext), ["128K", "256K", "1M", "8K", ""]);
  assert.deepEqual([3.14159, 62.04, 250.6].map(page.formatTokensPerSecond), ["3.1", "62.0", "251"]);
  assert.deepEqual(
    [
      "claude-cli/2.1.87 (external, cli)",
      "codex_cli_rs/0.145.0 (Linux 6.12; x86_64) kitty",
      "Python/3.12 aiohttp/3.11.11",
      "curl/8.11.1",
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
      "OpenAI/Python 1.51.0",
      "",
    ].map((agent) => page.clientFamily(agent).label),
    ["claude-cli 2.1.87", "codex 0.145.0", "aiohttp 3.11.11", "curl 8.11.1", "Chrome 141.0.0", "OpenAI Python", ""],
  );
  assert.deepEqual(
    [0, 1, 2, 3, 4, 5, 6, 40].map(page.reconnectDelayMs),
    [500, 1000, 2000, 4000, 8000, 15000, 15000, 15000],
  );

  // -------------------------------------------------------------------------
  // URL-hash routing
  // -------------------------------------------------------------------------

  assert.deepEqual(plain(page.parseHash("")), { view: "live", id: null, tab: null, item: null });
  assert.deepEqual(plain(page.parseHash("#/upstreams")), { view: "upstreams", id: null, tab: null, item: null });
  assert.deepEqual(plain(page.parseHash("#/nowhere/x")), { view: "live", id: null, tab: null, item: null });
  assert.deepEqual(plain(page.parseHash("#/requests")), { view: "requests", id: null, tab: null, item: null });
  assert.deepEqual(
    plain(page.parseHash("#/requests/resp_1/wire/42")),
    { view: "requests", id: "resp_1", tab: "wire", item: "42" },
  );
  assert.deepEqual(
    plain(page.parseHash("#/requests/resp_1/bogus/42")),
    { view: "requests", id: "resp_1", tab: null, item: null },
    "an unknown tab and what follows it are dropped",
  );
  assert.deepEqual(plain(page.parseHash("#/live/resp_1")).id, null, "only the requests view selects a request");
  for (const route of [
    { view: "live", id: null, tab: null, item: null },
    { view: "requests", id: "resp a/b%", tab: null, item: null },
    { view: "requests", id: "resp_1", tab: "timeline", item: null },
    { view: "requests", id: "resp_1", tab: "wire", item: "17" },
  ]) {
    assert.deepEqual(plain(page.parseHash(page.formatHash(route))), route, "a route survives a round trip");
  }
  assert.equal(page.formatHash({ view: "requests", id: "resp_1", tab: "conversation" }), "#/requests/resp_1/conversation");
  assert.equal(page.formatHash({ view: "upstreams", id: "ignored" }), "#/upstreams");

  // -------------------------------------------------------------------------
  // Conversation extraction, for the three protocols' request shapes
  // -------------------------------------------------------------------------

  // Chat Completions: roles keep their order; tool calls and results; tools.
  {
    const conversation = page.conversationFromPayload({
      tools: [{ type: "function", function: { name: "lookup", description: "Find it.", parameters: { type: "object" } } }],
      messages: [
        { role: "system", content: "system-1" },
        { role: "user", content: "user-1" },
        { role: "developer", content: "developer-2" },
        { role: "assistant", content: null, reasoning_content: "think", tool_calls: [{ id: "call_1", function: { name: "lookup", arguments: "{\"q\":1}" } }] },
        { role: "tool", tool_call_id: "call_1", content: "found" },
        { role: "system", content: "system-3" },
      ],
    });
    assert.deepEqual(
      Array.from(conversation.items, (item) => item.kind === "message" ? `${item.role}:${item.content}` : `${item.kind}:${item.call_id}`),
      ["system:system-1", "user:user-1", "developer:developer-2", "reasoning:think", "tool_call:call_1", "tool_result:call_1", "system:system-3"],
    );
    assert.equal(conversation.items[4].name, "lookup");
    assert.equal(conversation.items[4].arguments.q, 1);
    assert.deepEqual(plain(conversation.tools), [
      { name: "lookup", description: "Find it.", parameters: { type: "object" }, kind: "function" },
    ]);
    const { system, rest } = page.splitSystem(conversation.items);
    assert.deepEqual(Array.from(system, (item) => item.content), ["system-1"], "only leading system entries");
    assert.equal(rest.length, 6);
    const paired = page.attachToolResults(rest);
    assert.deepEqual(Array.from(paired, (item) => item.kind), ["message", "message", "message", "tool_call", "message"]);
    assert.equal(paired[3].result.output, "found");
  }

  // Anthropic Messages: system outside messages, thinking, tool_use and
  // tool_result blocks, tools with input_schema and a hosted tool.
  {
    const conversation = page.conversationFromPayload({
      system: [{ type: "text", text: "be terse" }],
      tools: [
        { name: "read_file", description: "Read.", input_schema: { type: "object", properties: { path: { type: "string" } } } },
        { type: "web_search_20250305", name: "web_search", max_uses: 3 },
      ],
      messages: [
        { role: "user", content: "read it" },
        { role: "assistant", content: [
          { type: "thinking", thinking: "plan" },
          { type: "text", text: "On it." },
          { type: "tool_use", id: "tu_1", name: "read_file", input: { path: "a.rs" } },
        ] },
        { role: "user", content: [
          { type: "tool_result", tool_use_id: "tu_1", content: [{ type: "text", text: "fn main() {}" }], is_error: true },
          { type: "tool_result", tool_use_id: "tu_unknown", content: "orphan" },
        ] },
      ],
    });
    assert.deepEqual(
      Array.from(conversation.items, (item) => `${item.kind}:${item.role || item.name || item.call_id}`),
      ["message:system", "message:user", "message:reasoning", "message:assistant", "tool_call:read_file", "tool_result:tu_1", "tool_result:tu_unknown"],
    );
    assert.deepEqual(Array.from(conversation.tools, (tool) => `${tool.name}/${tool.kind}`), ["read_file/function", "web_search/web_search_20250305"]);
    assert.equal(conversation.tools[0].parameters.properties.path.type, "string");
    const paired = page.attachToolResults(page.splitSystem(conversation.items).rest);
    const call = paired.find((item) => item.kind === "tool_call");
    assert.equal(call.result.is_error, true);
    assert.equal(page.toolOutputText(call.result.output), "fn main() {}");
    assert.equal(paired[paired.length - 1].kind, "tool_result", "a result without its call stays in the flow");
  }

  // Responses: instructions, typed input items.
  {
    const conversation = page.conversationFromPayload({
      instructions: "be exact",
      tools: [{ type: "function", name: "exec", description: "Run.", parameters: { type: "object" } }],
      input: [
        { type: "message", role: "user", content: [{ type: "input_text", text: "go" }] },
        { type: "reasoning", summary: [{ type: "summary_text", text: "why" }] },
        { type: "function_call", call_id: "f1", name: "exec", arguments: "{\"cmd\":\"ls\"}" },
        { type: "function_call_output", call_id: "f1", output: "[1,2]" },
        { type: "custom_tool_call", call_id: "c1", name: "exec", input: "pwd" },
        { type: "custom_tool_call_output", call_id: "c1", output: "ok" },
        { type: "tool_search_call", call_id: "s1", execution: "client", arguments: { q: "x" } },
        { type: "tool_search_output", call_id: "s1", status: "completed", execution: "client", tools: [{ name: "x" }] },
        { type: "local_shell_call", call_id: "l1", status: "completed", action: { type: "exec", command: ["pwd"] } },
        { type: "something_new", value: 1 },
      ],
    });
    assert.deepEqual(
      Array.from(conversation.items, (item) => item.kind === "message" ? item.role : item.kind),
      ["instructions", "user", "reasoning", "tool_call", "tool_result", "tool_call", "tool_result", "tool_call", "tool_result", "tool_call", "meta"],
    );
    assert.equal(conversation.items[3].arguments.cmd, "ls");
    assert.deepEqual(plain(conversation.items[4].output), [1, 2]);
    assert.equal(conversation.items[5].arguments, "pwd");
    assert.equal(conversation.items[9].arguments.command[0], "pwd");
    assert.equal(conversation.tools[0].name, "exec");
    assert.equal(page.splitSystem(conversation.items).system[0].role, "instructions");
  }
  assert.equal(page.conversationFromPayload({ input: "just text" }).items[0].content, "just text");
  assert.equal(page.conversationFromPayload({ prompt: "Once upon" }).items[0].content, "Once upon");
  assert.equal(page.conversationFromPayload({ _llmconduit_debug_preview: { omitted: true } }), null);
  assert.equal(page.conversationFromPayload("not an object"), null);

  // Images: an extracted image and a remote URL take the place of the
  // `[image]` marker; a block that names neither stays a marker.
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

  // Complete responses in the three protocols' shapes.
  assert.deepEqual(
    Array.from(page.responseItemsFromPayload({
      choices: [{ message: { content: "391", reasoning_content: "17*23", tool_calls: [{ id: "c", function: { name: "calc", arguments: "{}" } }] } }],
    }), (item) => `${item.kind}:${item.role || item.name}`),
    ["message:reasoning", "message:assistant", "tool_call:calc"],
  );
  assert.deepEqual(
    Array.from(page.responseItemsFromPayload({
      role: "assistant",
      content: [{ type: "thinking", thinking: "t" }, { type: "text", text: "A title" }, { type: "tool_use", id: "x", name: "f", input: {} }],
    }), (item) => `${item.kind}:${item.role || item.name}`),
    ["message:reasoning", "message:assistant", "tool_call:f"],
  );
  assert.deepEqual(
    Array.from(page.responseItemsFromPayload({
      output: [
        { type: "reasoning", summary: [{ text: "r" }] },
        { type: "message", role: "assistant", content: [{ type: "output_text", text: "done" }] },
        { type: "function_call", call_id: "c", name: "g", arguments: "{}" },
      ],
    }), (item) => `${item.kind}:${item.role || item.name}`),
    ["message:reasoning", "message:assistant", "tool_call:g"],
  );
  assert.equal(page.responseItemsFromPayload({ choices: [{ text: " ever after" }] })[0].content, " ever after");
  assert.deepEqual(plain(page.responseItemsFromPayload({ error: { message: "no" } })), []);

  // Fenced code.
  assert.deepEqual(plain(page.splitFences("Intro\n\n```rust\nfn a() {}\n```\nafter\n~~~\nplain\n~~~")), [
    { type: "text", text: "Intro\n" },
    { type: "code", text: "fn a() {}", lang: "rust", open: false },
    { type: "text", text: "after" },
    { type: "code", text: "plain", lang: "", open: false },
  ]);
  assert.deepEqual(plain(page.splitFences("so:\n```sh\ncargo te")), [
    { type: "text", text: "so:" },
    { type: "code", text: "cargo te", lang: "sh", open: true },
  ], "a fence still streaming is an open code block");
  assert.deepEqual(plain(page.splitFences("````md\n```\ninner\n```\n````")), [
    { type: "code", text: "```\ninner\n```", lang: "md", open: false },
  ], "a shorter fence inside a longer one is content");
  assert.deepEqual(plain(page.splitFences("no code here")), [{ type: "text", text: "no code here" }]);
  assert.deepEqual(plain(page.splitFences("")), []);

  // -------------------------------------------------------------------------
  // Message store
  // -------------------------------------------------------------------------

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
  const segmentFrame = (id, kind, text, payloadSequence, extra = {}) => ({
    type: "segment_append",
    response_id: id,
    segment: {
      sequence: nextSequence++,
      timestamp_ms: Date.now(),
      payload_sequence: payloadSequence,
      kind,
      text,
      ...extra,
    },
  });
  const usageFrame = (id, prompt, completion, cached = 0, reasoning = 0) =>
    ({ type: "usage", response_id: id, prompt, completion, total: prompt + completion, cached, reasoning });
  const statusFrame = (id, status, completedAt, error = null) =>
    ({ type: "request_status", response_id: id, status, completed_at_ms: completedAt, error });
  const HELLO = { type: "hello", protocol_version: 4, history_limit: 8, history_retention_ms: 60_000 };
  const SNAPSHOT_DONE = { type: "snapshot_done" };

  function newStore() {
    const store = new page.Store();
    const emitted = [];
    for (const type of ["list-changed", "request-changed", "snapshot"]) {
      store.addEventListener(type, (event) => emitted.push(event.detail?.id ? `${type}:${event.detail.id}` : type));
    }
    return { store, emitted, apply: (...frames) => frames.forEach((frame) => store.applyMessage(frame)) };
  }

  const userTurn = (text) => ({ role: "user", content: [{ type: "input_text", text }] });
  const now = Date.now();
  const origin = (protocol, path, client = "curl/8.11.1", stream = true) => ({ protocol, path, client, stream });

  // A snapshot followed by live frames.
  {
    const { store, emitted, apply } = newStore();
    const clientPayload = payloadFrame("resp_1", "request_payload", { input: [userTurn("first question")] });
    const upstreamPayload = payloadFrame("resp_1", "upstream_request", {
      temperature: 0.25,
      messages: [{ role: "user", content: "first question" }],
    }, { attempt: { upstream: "flare", base_url: "http://flare/v1", model: "served", round: 1, attempt: 1 } });
    const upstreamSequence = upstreamPayload.event.sequence;
    apply(
      HELLO,
      upsert("resp_1", now - 5000, {
        status: "completed", completed_at_ms: now - 4000, events_omitted: 3,
        origin: origin("responses", "engine", "codex_cli_rs/0.145.0"), preview: "first question",
        upstream: { name: "flare", base_url: "http://flare/v1", model: "served" }, upstream_requests: 1,
        first_token_at_ms: now - 4800, http_status: 200, finish_reason: "stop",
      }),
      usageFrame("resp_1", 100, 40, 10, 7),
      eventFrame("resp_1", "request_started"),
      clientPayload,
      upstreamPayload,
      // One run of output stored as two chunks, then a run of another kind.
      segmentFrame("resp_1", "output", "stored chunk one, ", upstreamSequence),
      segmentFrame("resp_1", "output", "stored chunk two", upstreamSequence),
      segmentFrame("resp_1", "tool", "tool line\n", upstreamSequence),
      eventFrame("resp_1", "completed"),
      statusFrame("resp_1", "completed", now - 4000),
      upsert("resp_0", now - 9000, { status: "failed", error: "boom" }),
    );
    assert.deepEqual(emitted, [], "views are not notified while a snapshot loads");
    assert.equal(store.ready, false);
    apply(SNAPSHOT_DONE);
    assert.deepEqual(emitted, ["list-changed", "snapshot"]);
    assert.equal(store.ready, true);
    assert.equal(store.protocolVersion, 4);
    assert.equal(store.historyLimit, 8);
    assert.equal(store.retentionMs, 60_000);
    assert.deepEqual(Array.from(store.order), ["resp_1", "resp_0"], "newest first");

    const first = store.get("resp_1");
    assert.equal(first.status, "completed");
    assert.equal(first.events_omitted, 3);
    assert.equal(first.origin.protocol, "responses");
    assert.equal(first.upstream.name, "flare");
    assert.equal(first.http_status, 200);
    assert.equal(first.finish_reason, "stop");
    assert.equal(first.preview, "first question");
    assert.deepEqual(plain(first.usage), { prompt: 100, completion: 40, total: 140, cached: 10, reasoning: 7 });
    assert.deepEqual(
      Array.from(first.segments, (segment) => `${segment.kind}:${segment.text}`),
      ["output:stored chunk one, stored chunk two", "tool:tool line\n"],
    );
    assert.equal(first.segmentChars, "stored chunk one, stored chunk twotool line\n".length);
    assert.equal(first.events.length, 4);
    assert.equal(
      store.payloadChars,
      clientPayload.event.payload_preview.length + upstreamPayload.event.payload_preview.length,
    );
    assert.equal(store.get("resp_0").error, "boom");

    // Live frames for a new request, including summaries sent again.
    emitted.length = 0;
    const livePayload = payloadFrame("resp_2", "request_payload", { input: [userTurn("second question")] });
    apply(upsert("resp_2", now, { origin: origin("chat", "native") }), eventFrame("resp_2", "request_started"), livePayload);
    apply(upsert("resp_2", now, { origin: origin("chat", "native"), first_token_at_ms: now + 2 }));
    for (const delta of ["Hel", "lo", " there"]) {
      apply(segmentFrame("resp_2", "output", delta, livePayload.event.sequence));
    }
    apply(
      segmentFrame("resp_2", "reasoning", "hm", livePayload.event.sequence),
      // Arguments of two tool calls: one run each, named once the name is known.
      segmentFrame("resp_2", "tool_call", "{\"a\"", livePayload.event.sequence, { call_id: "call_a" }),
      segmentFrame("resp_2", "tool_call", ":1}", livePayload.event.sequence, { call_id: "call_a", name: "lookup" }),
      segmentFrame("resp_2", "tool_call", "{}", livePayload.event.sequence, { call_id: "call_b", name: "read_file" }),
      usageFrame("resp_2", 5, 2),
      statusFrame("resp_2", "completed", now + 10),
    );
    const second = store.get("resp_2");
    assert.deepEqual(Array.from(store.order), ["resp_2", "resp_1", "resp_0"]);
    assert.deepEqual(
      Array.from(second.segments, (segment) => `${segment.kind}:${segment.name || ""}:${segment.text}`),
      ["output::Hello there", "reasoning::hm", "tool_call:lookup:{\"a\":1}", "tool_call:read_file:{}"],
    );
    assert.equal(second.first_token_at_ms, now + 2);
    assert.equal(second.usage.total, 7);
    assert.equal(second.status, "completed");
    assert.equal(second.streamedChars, "Hello therehm{\"a\":1}{}".length);
    assert.ok(emitted.includes("list-changed"));
    assert.equal(emitted.filter((entry) => entry === "request-changed:resp_2").length, 13, "one per frame");
    assert.ok(second.textVersion >= 7 && second.eventsVersion === 2 && second.version === 13);

    // An announced removal drops the request and its share of the totals.
    apply({ type: "request_remove", response_id: "resp_1", reason: "capacity" });
    assert.equal(store.get("resp_1"), undefined);
    assert.deepEqual(Array.from(store.order), ["resp_2", "resp_0"]);
    assert.equal(store.payloadChars, livePayload.event.payload_preview.length);

    // Expiry by age.
    store.retentionMs = 1000;
    assert.equal(store.pruneExpired(now + 5000), true);
    assert.deepEqual(Array.from(store.order), []);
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
    const before = store.get("resp_keep");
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
    assert.equal(after.events.length, 1);
    assert.equal(store.payloadChars, payload.event.payload_preview.length);
    assert.deepEqual(emitted, ["list-changed", "snapshot"]);
  }

  // -------------------------------------------------------------------------
  // The conversation view: one parse per payload, rounds, sources, fallbacks
  // -------------------------------------------------------------------------
  {
    const { store, apply } = newStore();
    apply(HELLO, SNAPSHOT_DONE, upsert("resp_p", now, { origin: origin("messages", "engine") }));
    const request = store.get("resp_p");
    const client = payloadFrame("resp_p", "request_payload", {
      system: "be terse",
      tools: [{ name: "lookup", description: "Find.", input_schema: { type: "object" } }],
      messages: [{ role: "user", content: "question" }],
    });
    const firstRound = payloadFrame("resp_p", "upstream_request", {
      messages: [
        { role: "system", content: "prefix\n\nbe terse" },
        { role: "user", content: "question" },
      ],
      tools: [{ type: "function", function: { name: "lookup", description: "Find.", parameters: { type: "object" } } }],
    }, { attempt: { upstream: "a", round: 1, attempt: 1 } });
    apply(client, firstRound);
    assert.equal(parseCount(firstRound.event.payload_preview), 0, "a payload is not parsed until a view needs it");

    for (let i = 0; i < 50; i++) {
      apply(segmentFrame("resp_p", "output", `delta ${i} `, firstRound.event.sequence));
      assert.equal(page.conversationView(request).items.length, 1);
    }
    assert.equal(parseCount(firstRound.event.payload_preview), 1, "streaming does not re-parse the payload");
    let view = page.conversationView(request);
    assert.equal(view.source.key, String(firstRound.event.sequence), "the newest upstream request is the default source");
    assert.deepEqual(Array.from(view.system, (item) => item.content), ["prefix\n\nbe terse"]);
    assert.deepEqual(Array.from(view.tools, (tool) => tool.name), ["lookup"]);
    assert.deepEqual(Array.from(view.items, (item) => item.role), ["user"]);
    assert.equal(view.response.length, 1);
    assert.equal(view.response[0].kind, "output");
    assert.ok(view.response[0].text.startsWith("delta 0 delta 1 "));
    assert.equal(view.notice, "");
    assert.deepEqual(Array.from(view.sources, (entry) => entry.kind), ["upstream_request", "request_payload"]);

    // The client's own request can be chosen instead; the whole response follows it.
    view = page.conversationView(request, String(client.event.sequence));
    assert.equal(view.source.kind, "request_payload");
    assert.deepEqual(Array.from(view.system, (item) => item.content), ["be terse"]);
    assert.equal(view.response.length, 1);

    // The next round's payload carries the first round structurally, so only
    // the text that follows it is the live response.
    apply(
      segmentFrame("resp_p", "tool_call", "{\"q\":1}", firstRound.event.sequence, { call_id: "call_1", name: "lookup" }),
      segmentFrame("resp_p", "tool", "searching\n", firstRound.event.sequence),
    );
    const secondRound = payloadFrame("resp_p", "upstream_request", {
      messages: [
        { role: "user", content: "question" },
        { role: "assistant", content: null, tool_calls: [{ id: "call_1", function: { name: "lookup", arguments: "{\"q\":1}" } }] },
        { role: "tool", tool_call_id: "call_1", content: "found" },
      ],
    }, { payload_truncated: true, attempt: { upstream: "a", round: 2, attempt: 1 } });
    apply(secondRound, segmentFrame("resp_p", "output", "second answer", secondRound.event.sequence));
    view = page.conversationView(request);
    assert.equal(view.source.key, String(secondRound.event.sequence));
    assert.deepEqual(Array.from(view.items, (item) => item.kind), ["message", "tool_call"]);
    assert.equal(view.items[1].result.output, "found", "the result is attached to its call");
    assert.deepEqual(plain(view.response), [{ kind: "output", text: "second answer" }]);
    assert.equal(view.truncated, true);
    // All rounds follow the client request.
    assert.deepEqual(
      Array.from(page.conversationView(request, String(client.event.sequence)).response, (block) => block.kind),
      ["output", "tool_call", "note", "output"],
    );
    assert.deepEqual(
      plain(page.responseBlocks(request).find((block) => block.kind === "tool_call")),
      { kind: "tool_call", name: "lookup", call_id: "call_1", text: "{\"q\":1}" },
    );

    // A payload that is not a conversation falls back to the newest that is.
    apply(payloadFrame("resp_p", "upstream_request", { _llmconduit_debug_preview: { omitted: true } }, { payload_truncated: true }));
    view = page.conversationView(request);
    assert.equal(view.source.key, String(secondRound.event.sequence));
    assert.match(view.notice, /newest payload cannot be shown/);

    // The live tail keeps the end of the stream within its budget.
    assert.deepEqual(plain(page.liveTail({ segments: [], events: [], status: "running" }, 100)), []);
    const tail = page.liveTail(request, 20);
    assert.equal(tail.reduce((total, block) => total + block.text.length, 0), 20);
    assert.equal(tail[tail.length - 1].text, "second answer");
    assert.equal(tail[0].clipped, true);
  }

  // A payload whose body the server already dropped is not parsed, and the
  // view says why it has nothing to show. A response that was not streamed is
  // read from its final payload.
  {
    const { store, apply } = newStore();
    apply(
      HELLO,
      upsert("resp_o", now, { payload_previews_omitted: 1 }),
      eventFrame("resp_o", "upstream_request", { payload_retention_omitted: true, payload_entry_count: 12 }),
      SNAPSHOT_DONE,
    );
    let view = page.conversationView(store.get("resp_o"));
    assert.equal(view.source, null);
    assert.equal(view.items.length, 0);
    assert.match(view.notice, /of 12 entries/);

    apply(upsert("resp_empty", now));
    view = page.conversationView(store.get("resp_empty"));
    assert.deepEqual(
      plain({ source: view.source, items: view.items, system: view.system, tools: view.tools, response: view.response, notice: view.notice }),
      { source: null, items: [], system: [], tools: [], response: [], notice: "" },
    );

    apply(
      upsert("resp_n", now, { origin: origin("chat", "native", "curl/8", false) }),
      payloadFrame("resp_n", "request_payload", { messages: [{ role: "user", content: "17 * 23?" }] }),
      payloadFrame("resp_n", "final_response", { choices: [{ message: { content: "391", reasoning_content: "multiply" } }] }),
    );
    view = page.conversationView(store.get("resp_n"));
    assert.deepEqual(plain(view.response), [{ kind: "reasoning", text: "multiply" }, { kind: "output", text: "391" }]);
    // The live view reads a response that was not streamed the same way.
    apply(statusFrame("resp_n", "completed", now + 5));
    assert.deepEqual(
      Array.from(page.liveTail(store.get("resp_n"), 100), (block) => `${block.kind}:${block.text}`),
      ["reasoning:multiply", "output:391"],
    );
  }

  // The client-side payload budget drops the oldest bodies first.
  {
    const { store, apply } = newStore();
    apply(HELLO, SNAPSHOT_DONE, upsert("resp_big", now));
    const body = { messages: [{ role: "user", content: "x".repeat(9 * 1024 * 1024) }] };
    const frames = [0, 1, 2].map(() => payloadFrame("resp_big", "upstream_request", body));
    apply(...frames);
    const request = store.get("resp_big");
    assert.equal(frames[0].event.payload_preview, null, "the oldest body went");
    assert.equal(frames[0].event.payload_retention_omitted, true);
    assert.ok(frames[1].event.payload_preview && frames[2].event.payload_preview);
    assert.equal(request.local_payload_previews_omitted, 1);
    assert.equal(request.payloadChars, store.payloadChars);
    assert.deepEqual(
      Array.from(page.wirePayloads(request), (entry) => entry.available),
      [false, true, true],
    );
  }

  // -------------------------------------------------------------------------
  // Derived metrics
  // -------------------------------------------------------------------------
  {
    const base = { started_at_ms: 1_000_000, segments: [], events: [], streamedChars: 0, status: "completed" };
    // Reported usage: 120 completion tokens over 2 s of generation.
    let metrics = page.requestMetrics({
      ...base, first_token_at_ms: 1_000_400, completed_at_ms: 1_002_400,
      usage: { prompt: 900, completion: 120, total: 1020, cached: 300, reasoning: 30 },
    });
    assert.equal(metrics.ttftMs, 400);
    assert.equal(metrics.totalMs, 2400);
    assert.equal(metrics.generationMs, 2000);
    assert.equal(metrics.tokensPerSecond, 60);
    assert.equal(metrics.estimated, false);
    assert.deepEqual(
      [metrics.tokensIn, metrics.tokensCached, metrics.tokensOut, metrics.tokensReasoning, metrics.tokensTotal],
      [900, 300, 120, 30, 1020],
    );

    // Still running with no usage yet: output is estimated from the stream.
    metrics = page.requestMetrics({ ...base, status: "running", first_token_at_ms: 1_000_500, streamedChars: 400 }, 1_001_500);
    assert.equal(metrics.running, true);
    assert.equal(metrics.totalMs, 1500);
    assert.equal(metrics.tokensOut, 100);
    assert.equal(metrics.estimated, true);
    assert.equal(metrics.tokensPerSecond, 100);
    assert.equal(metrics.tokensIn, null);

    // No first token: no time to first token and no rate.
    metrics = page.requestMetrics({ ...base, status: "failed", completed_at_ms: 1_000_030 });
    assert.deepEqual([metrics.ttftMs, metrics.generationMs, metrics.tokensPerSecond, metrics.tokensOut], [null, null, null, null]);
    assert.equal(metrics.totalMs, 30);

    // A response delivered in one piece has no generation span to rate.
    metrics = page.requestMetrics({
      ...base, first_token_at_ms: 1_003_000, completed_at_ms: 1_003_001,
      usage: { prompt: 5, completion: 50, total: 55, cached: 0, reasoning: 0 },
    });
    assert.equal(metrics.tokensPerSecond, null);

    assert.equal(page.servedModel({ model: "alias", upstream: { model: "served" } }), "served");
    assert.equal(page.servedModel({ model: "alias" }), "alias");
  }

  // -------------------------------------------------------------------------
  // Filters, search and the gateway summary
  // -------------------------------------------------------------------------
  {
    const { store, apply } = newStore();
    const at = 2_000_000;
    apply(
      HELLO,
      upsert("resp_a", at - 400_000, {
        model: "claude-sonnet", status: "completed", completed_at_ms: at - 399_000, preview: "explain load balancing",
        origin: origin("messages", "native", "claude-cli/2.1"), upstream: { name: "flare", model: "DeepSeek" },
      }),
      upsert("resp_b", at - 30_000, {
        model: "Kimi", status: "failed", completed_at_ms: at - 29_000, error: "upstream closed the socket",
        origin: origin("chat", "engine", "aiohttp/3"), upstream: { name: "vllm", model: "Kimi" },
      }),
      upsert("resp_c", at - 5_000, {
        model: "Kimi", status: "running", origin: origin("responses_ws", "engine", "codex_cli_rs/0.1"),
        upstream: { name: "vllm", model: "Kimi" },
      }),
      upsert("resp_d", at - 2_000, { model: "DeepSeek", status: "incomplete", completed_at_ms: at - 1_000, origin: origin("chat", "native") }),
      payloadFrame("resp_a", "request_payload", { messages: [{ role: "user", content: "needle in the payload" }] }),
      segmentFrame("resp_c", "output", "streamed haystack text", 0),
      eventFrame("resp_b", "upstream_response", { attempt: { upstream: "vllm", round: 1, attempt: 1, message: "connection reset by peer" } }),
      SNAPSHOT_DONE,
    );
    const ids = (filters) => page.filterRequests(store, { ...page.emptyFilters(), ...filters });
    assert.deepEqual(ids({}), ["resp_d", "resp_c", "resp_b", "resp_a"]);
    assert.deepEqual(ids({ status: ["failed", "running"] }), ["resp_c", "resp_b"]);
    assert.deepEqual(ids({ status: ["incomplete"] }), ["resp_d"]);
    assert.deepEqual(ids({ protocol: "chat" }), ["resp_d", "resp_b"]);
    assert.deepEqual(ids({ protocol: "responses_ws" }), ["resp_c"]);
    assert.deepEqual(ids({ path: "native" }), ["resp_d", "resp_a"]);
    assert.deepEqual(ids({ model: "Kimi" }), ["resp_c", "resp_b"]);
    assert.deepEqual(ids({ model: "DeepSeek" }), ["resp_d", "resp_a"], "the served model, not the requested one");
    assert.deepEqual(ids({ upstream: "flare" }), ["resp_a"]);
    assert.deepEqual(ids({ path: "engine", status: ["running"], model: "Kimi" }), ["resp_c"]);
    // Free text: summary fields, payload bodies, streamed text, attempt messages.
    assert.deepEqual(ids({ q: "LOAD BAL" }), ["resp_a"]);
    assert.deepEqual(ids({ q: "needle" }), ["resp_a"]);
    assert.deepEqual(ids({ q: "haystack" }), ["resp_c"]);
    assert.deepEqual(ids({ q: "reset by peer" }), ["resp_b"]);
    assert.deepEqual(ids({ q: "closed the socket" }), ["resp_b"]);
    assert.deepEqual(ids({ q: "claude-cli" }), ["resp_a"]);
    assert.deepEqual(ids({ q: "resp_d" }), ["resp_d"]);
    assert.deepEqual(ids({ q: "needle", path: "engine" }), []);
    assert.equal(page.filtersActive(page.emptyFilters()), false);
    assert.equal(page.filtersActive({ ...page.emptyFilters(), status: ["failed"] }), true);
    assert.equal(page.filtersActive({ ...page.emptyFilters(), q: "x" }), true);

    assert.deepEqual(plain(page.filterOptions(store)), {
      models: ["DeepSeek", "Kimi"],
      upstreams: ["flare", "vllm"],
      protocols: ["messages", "responses_ws", "chat"],
      paths: ["native", "engine"],
      statuses: { running: 1, completed: 1, incomplete: 1, failed: 1 },
    });
    assert.deepEqual(plain(page.gatewaySummary(store, at)), { running: 1, lastMinute: 3, failedRecently: 1, retained: 4 });
    assert.deepEqual(
      plain(page.upstreamHealthSummary({ upstreams: [{ name: "a", reachable: true }, { name: "b", reachable: false }, { name: "c", reachable: true }] })),
      { total: 3, reachable: 2, unreachable: 1, down: ["b"] },
    );
    assert.deepEqual(plain(page.upstreamHealthSummary(null)), { total: 0, reachable: 0, unreachable: 0, down: [] });
  }

  // -------------------------------------------------------------------------
  // JSON tree model
  // -------------------------------------------------------------------------
  {
    assert.deepEqual(
      [null, [], {}, "s", 1, true].map(page.jsonKind),
      ["null", "array", "object", "string", "number", "boolean"],
    );
    assert.equal(page.jsonPathString([]), "$");
    assert.equal(page.jsonPathString(["messages", 0, "content", "weird key", "a.b"]), "$.messages[0].content[\"weird key\"][\"a.b\"]");
    assert.deepEqual([[1], [1, 2], { a: 1 }, {}].map(page.jsonSummary), ["1 item", "2 items", "1 key", "0 keys"]);
    const doc = {
      model: "DeepSeek",
      messages: [
        { role: "user", content: "Find the Needle" },
        { role: "assistant", content: null, tool_calls: [{ function: { name: "needle_tool", arguments: "{}" } }] },
      ],
      max_tokens: 300,
      needle_key: { nested: true },
    };
    assert.equal(page.jsonAt(doc, ["messages", 1, "tool_calls", 0, "function", "name"]), "needle_tool");
    assert.equal(page.jsonAt(doc, ["messages", 9, "x"]), undefined);
    const found = page.searchJson(doc, "needle");
    assert.deepEqual(
      Array.from(found.matches, (match) => `${page.jsonPathString(match.path)}${match.inKey ? " key" : ""}${match.inValue ? " value" : ""}`),
      [
        "$.messages[0].content value",
        "$.messages[1].tool_calls[0].function.name value",
        "$.needle_key key",
      ],
    );
    assert.equal(found.truncated, false);
    assert.deepEqual(Array.from(page.searchJson(doc, "300").matches, (match) => match.path.join(".")), ["max_tokens"]);
    assert.deepEqual(plain(page.searchJson(doc, "")), { matches: [], truncated: false });
    const capped = page.searchJson(Array.from({ length: 50 }, () => "hit"), "hit", 10);
    assert.equal(capped.matches.length, 10);
    assert.equal(capped.truncated, true);
  }

  // -------------------------------------------------------------------------
  // JSON diff: what the gateway changed in a forwarded request
  // -------------------------------------------------------------------------
  {
    const client = {
      model: "alias",
      store: true,
      stream: true,
      messages: [
        { role: "user", content: "first" },
        { role: "assistant", content: "second" },
        { role: "user", content: "third" },
      ],
      tools: [{ type: "web_search" }, { type: "function", name: "exec" }],
      metadata: { session: "s1" },
    };
    const upstream = {
      model: "served-model",
      store: false,
      stream: true,
      messages: [
        { role: "system", content: "PREFIX" },
        { role: "user", content: "first" },
        { role: "assistant", content: "second" },
        { role: "user", content: "third" },
      ],
      tools: [{ type: "function", name: "exec" }],
      temperature: 0.6,
    };
    const diff = page.diffJson(client, upstream);
    assert.equal(diff.status, "changed");
    assert.deepEqual(plain(page.diffCounts(diff)), { added: 2, removed: 2, changed: 2 });
    const byKey = Object.fromEntries(diff.children.map((child) => [child.key, child]));
    assert.equal(byKey.model.status, "changed");
    assert.deepEqual([byKey.model.a, byKey.model.b], ["alias", "served-model"]);
    assert.equal(byKey.stream.status, "same");
    assert.equal(byKey.metadata.status, "removed");
    assert.equal(byKey.temperature.status, "added");
    // The inserted system message does not make the later messages "changed".
    assert.deepEqual(
      Array.from(byKey.messages.children, (child) => `${child.key}:${child.status}`),
      ["0:added", "1:same", "2:same", "3:same"],
    );
    assert.equal(byKey.messages.children[1].indexA, 0, "an aligned element remembers where it was");
    assert.deepEqual(Array.from(byKey.tools.children, (child) => `${child.key}:${child.status}`), ["0:removed", "0:same"]);
    assert.deepEqual(
      Array.from(page.diffChanges(diff), (change) => `${change.status} ${page.jsonPathString(change.path)}`),
      [
        "changed $.model",
        "changed $.store",
        "added $.messages[0]",
        "removed $.tools[0]",
        "removed $.metadata",
        "added $.temperature",
      ],
    );

    // Elements that face each other in a gap are compared, not replaced whole.
    const edited = page.diffJson(
      { messages: [{ role: "user", content: "a" }, { role: "user", content: "b" }] },
      { messages: [{ role: "user", content: "a" }, { role: "user", content: "B", name: "x" }] },
    );
    const second = edited.children[0].children[1];
    assert.equal(second.status, "changed");
    assert.deepEqual(Array.from(second.children, (child) => `${child.key}:${child.status}`), ["role:same", "content:changed", "name:added"]);
    assert.deepEqual(plain(page.diffCounts(edited)), { added: 1, removed: 0, changed: 1 });

    // The stretch of two texts that differs, by what they share at each end.
    assert.deepEqual(plain(page.commonAffixes("\"be terse\"", "\"PREFIX\\n\\nbe terse\"")), { prefix: 1, suffix: 9 });
    assert.deepEqual(plain(page.commonAffixes("abc", "abc")), { prefix: 3, suffix: 0 });
    assert.deepEqual(plain(page.commonAffixes("aaa", "aa")), { prefix: 2, suffix: 0 }, "the ends never overlap");
    assert.deepEqual(plain(page.commonAffixes("", "x")), { prefix: 0, suffix: 0 });

    // Key order and equal documents.
    assert.equal(page.diffJson({ a: 1, b: [1, { c: 2 }] }, { b: [1, { c: 2 }], a: 1 }).status, "same");
    assert.deepEqual(plain(page.diffCounts(page.diffJson({ a: 1 }, { a: 1 }))), { added: 0, removed: 0, changed: 0 });
    // A change of type is one changed leaf.
    const retyped = page.diffJson({ content: "text" }, { content: [{ type: "text", text: "text" }] });
    assert.equal(retyped.children[0].status, "changed");
    assert.equal(retyped.children[0].children, undefined);
    // Arrays beyond the alignment budget still diff, element by element.
    const long = Array.from({ length: 800 }, (_, i) => i);
    const shifted = [...long.slice(1), 9999];
    const big = page.diffJson(long, shifted);
    assert.equal(big.children.length, 800);
    assert.ok(page.diffCounts(big).changed > 0);
  }
  {
    const { store, apply } = newStore();
    apply(HELLO, SNAPSHOT_DONE);
    for (const [id, protocol, path, comparable] of [
      ["r1", "messages", "native", true], ["r2", "chat", "engine", true],
      ["r3", "messages", "engine", false], ["r4", "responses_ws", "engine", false],
    ]) {
      apply(upsert(id, now, { origin: origin(protocol, path) }));
      assert.equal(page.payloadsComparable(store.get(id)), comparable, `${protocol} on the ${path} path`);
    }
    apply(upsert("r5", now));
    assert.equal(page.payloadsComparable(store.get("r5")), false);
  }

  // -------------------------------------------------------------------------
  // Timeline model
  // -------------------------------------------------------------------------
  {
    const { store, apply } = newStore();
    const t0 = 5_000_000;
    const timed = (frame, offset) => { frame.event.timestamp_ms = t0 + offset; return frame; };
    apply(
      HELLO,
      upsert("resp_t", t0, {
        status: "completed", completed_at_ms: t0 + 2000, first_token_at_ms: t0 + 700,
        origin: origin("chat", "engine"), finish_reason: "stop",
      }),
      timed(eventFrame("resp_t", "request_started", { summary: "model=m input_items=1 tools=0" }), 0),
      timed(payloadFrame("resp_t", "request_payload", { messages: [] }), 1),
      timed(payloadFrame("resp_t", "upstream_request", { messages: [] }, { attempt: { upstream: "a", model: "m", round: 1, attempt: 1 } }), 10),
      timed(eventFrame("resp_t", "upstream_response", {
        attempt: { upstream: "a", round: 1, attempt: 1, status: 503, elapsed_ms: 40, failure: "status", message: "loading", will_retry: true },
      }), 50),
      timed(payloadFrame("resp_t", "upstream_request", { messages: [] }, { attempt: { upstream: "b", model: "m", round: 1, attempt: 2 } }), 55),
      timed(eventFrame("resp_t", "upstream_response", { attempt: { upstream: "b", round: 1, attempt: 2, status: 200, elapsed_ms: 500 } }), 555),
      timed(eventFrame("resp_t", "provider_tool_running", { summary: "web_search: rust" }), 900),
      timed(eventFrame("resp_t", "provider_tool_completed", { summary: "web_search: 5 results" }), 1300),
      timed(payloadFrame("resp_t", "upstream_request", { messages: [] }, { attempt: { upstream: "b", model: "m", round: 2, attempt: 1 } }), 1310),
      timed(eventFrame("resp_t", "upstream_response", { attempt: { upstream: "b", round: 2, attempt: 1, status: 200, elapsed_ms: 90 } }), 1400),
      timed(eventFrame("resp_t", "upstream_response", {
        attempt: { upstream: "b", round: 2, attempt: 1, failure: "stream_error", message: "broke", will_retry: false },
      }), 1450),
      timed(payloadFrame("resp_t", "final_response", { output: [] }), 1990),
      timed(eventFrame("resp_t", "completed"), 2000),
      SNAPSHOT_DONE,
    );
    const timeline = page.buildTimeline(store.get("resp_t"), t0 + 99_000);
    assert.equal(timeline.totalMs, 2000);
    assert.equal(timeline.running, false);
    assert.deepEqual(
      Array.from(timeline.rows, (row) => `${row.kind}|${row.label}|${row.startMs}|${row.endMs}|${row.state}`),
      [
        "point|Request received|0|null|info",
        "wait|Upstream request → a|10|50|retry",
        "wait|Upstream request → b|55|555|ok",
        "stream|Response stream|700|2000|ok",
        "tool|Server tool|900|1300|ok",
        "wait|Upstream request → b|1310|1400|failed",
        "point|Stream failed before the first token|1450|null|failed",
        "point|Final response|1990|null|info",
        "point|Completed|2000|null|ok",
      ],
    );
    const [received, firstAttempt] = timeline.rows;
    assert.equal(received.event.kind, "request_payload", "the receipt row opens the client request");
    assert.equal(firstAttempt.detail, "round 1 · attempt 1");
    assert.equal(firstAttempt.attempt.model, "m");
    assert.equal(firstAttempt.outcome.status, 503);
    assert.equal(firstAttempt.outcome.will_retry, true);
    assert.equal(firstAttempt.event.kind, "upstream_request");
    assert.equal(timeline.rows[4].detail, "web_search: 5 results");
    assert.equal(timeline.rows[8].detail, "finish reason stop");

    // A running request: open spans run to now.
    apply(
      upsert("resp_r", t0, { status: "running", first_token_at_ms: t0 + 300 }),
      timed(eventFrame("resp_r", "request_started"), 0),
      timed(payloadFrame("resp_r", "upstream_request", { messages: [] }, { attempt: { upstream: "a", round: 1, attempt: 1 } }), 20),
    );
    const running = page.buildTimeline(store.get("resp_r"), t0 + 4000);
    assert.equal(running.running, true);
    assert.equal(running.totalMs, 4000);
    assert.deepEqual(
      Array.from(running.rows, (row) => `${row.kind}|${row.startMs}|${row.endMs}|${row.state}`),
      ["point|0|null|info", "wait|20|4000|running", "stream|300|4000|running"],
    );

    assert.deepEqual(Array.from(page.timelineTicks(2000)), [0, 500, 1000, 1500, 2000]);
    assert.deepEqual([0, 50, 500, 1000, 2500, 120_000].map(page.formatTick), ["0", "50 ms", "500 ms", "1 s", "2.5 s", "2 min"]);
    assert.deepEqual(Array.from(page.timelineTicks(130, 5)), [0, 50, 100]);
    assert.ok(page.timelineTicks(87_000).length <= 7);
  }

  // -------------------------------------------------------------------------
  // Wire payload list, curl command and JSON bundle
  // -------------------------------------------------------------------------
  {
    const { store, apply } = newStore();
    const body = { model: "alias", stream: true, messages: [{ role: "user", content: "it's 'quoted'" }] };
    const client = payloadFrame("resp_w", "request_payload", body);
    apply(
      HELLO,
      upsert("resp_w", now, { origin: origin("messages", "native"), status: "completed", completed_at_ms: now + 5 }),
      client,
      payloadFrame("resp_w", "upstream_request", body, { attempt: { upstream: "flare", round: 1, attempt: 2 } }),
      eventFrame("resp_w", "upstream_request", { payload_retention_omitted: true, payload_original_chars: 77, attempt: { upstream: "spare", round: 2, attempt: 1 } }),
      payloadFrame("resp_w", "final_response", { status: "completed" }, { summary: "status=completed" }),
      segmentFrame("resp_w", "output", "hello", client.event.sequence),
      SNAPSHOT_DONE,
    );
    const request = store.get("resp_w");
    assert.deepEqual(
      Array.from(page.wirePayloads(request), (entry) => `${entry.label} | ${entry.detail} | ${entry.available}`),
      [
        "Client request | Messages | true",
        "Upstream request | round 1 · attempt 2 → flare | true",
        "Upstream request | round 2 · attempt 1 → spare | false",
        "Final response | status=completed | true",
      ],
    );
    assert.equal(page.wirePayloads(request)[2].chars, 77);

    const curl = page.curlCommand(request, "http://127.0.0.1:4000/");
    const lines = curl.split("\n");
    assert.equal(lines[0], "curl -sS -N 'http://127.0.0.1:4000/v1/messages' \\");
    assert.ok(lines.includes("  -H 'anthropic-version: 2023-06-01' \\"));
    assert.equal(lines[lines.length - 1], "LLMCONDUIT_REQUEST_BODY");
    const heredoc = curl.slice(curl.indexOf("<<'LLMCONDUIT_REQUEST_BODY'\n") + 28, curl.lastIndexOf("\nLLMCONDUIT_REQUEST_BODY"));
    assert.deepEqual(nativeParse(heredoc), body, "the body is the client's own, unquoted by the shell");
    assert.equal(page.curlCommand({ events: [], origin: origin("chat", "engine") }, "http://x"), null);
    const chatCurl = page.curlCommand(
      { events: [{ kind: "request_payload", payload_preview: "{}" }], origin: origin("chat", "engine", "", false) },
      "http://x",
    );
    assert.ok(chatCurl.startsWith("curl -sS 'http://x/v1/chat/completions'"));
    assert.ok(!chatCurl.includes("anthropic-version"));

    const bundle = page.requestBundle(request, now + 100);
    assert.equal(bundle.exported_at_ms, now + 100);
    assert.equal(bundle.request.response_id, "resp_w");
    assert.equal(bundle.request.origin.protocol, "messages");
    assert.equal(bundle.request.segments, undefined);
    assert.equal(bundle.request.version, undefined);
    assert.deepEqual(bundle.events[0].payload, body, "payload bodies are embedded as JSON");
    assert.equal(bundle.events[0].payload_preview, undefined);
    assert.equal(bundle.events[2].payload, undefined);
    assert.equal(bundle.segments[0].text, "hello");
    assert.equal(bundle.metrics.totalMs, 5);
    assert.doesNotThrow(() => JSON.stringify(bundle));
  }

  console.log("debug page logic: ok");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
