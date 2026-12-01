//! Builders for the chat-completion chunks an upstream streams.

use super::upstream::ChunkBatch;
use llmconduit::error::AppError;
use llmconduit::models::chat::ChatChunkChoice;
use llmconduit::models::chat::ChatCompletionChunk;
use llmconduit::models::chat::ChatDelta;
use llmconduit::models::chat::ChatFunctionCall;
use llmconduit::models::chat::ChatToolCall;
use llmconduit::models::chat::ChunkUsage;
use llmconduit::models::chat::CompletionTokensDetails;
use llmconduit::models::chat::PromptTokensDetails;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeMap;

fn empty_delta() -> ChatDelta {
    ChatDelta {
        content: None,
        reasoning_content: None,
        tool_calls: None,
        function_call: None,
        refusal: None,
        extra: Default::default(),
    }
}

fn delta_chunk(id: &str, delta: ChatDelta, finish_reason: Option<&str>) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: id.to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason: finish_reason.map(str::to_string),
            stop_reason: None,
        }],
        usage: None,
    }
}

/// A chunk carrying a text delta.
pub fn content_chunk(id: &str, content: &str) -> ChatCompletionChunk {
    let delta = ChatDelta {
        content: Some(content.to_string()),
        ..empty_delta()
    };
    delta_chunk(id, delta, None)
}

/// A chunk carrying only a finish reason.
pub fn finish_chunk(id: &str, finish_reason: &str) -> ChatCompletionChunk {
    delta_chunk(id, empty_delta(), Some(finish_reason))
}

/// A chunk carrying a `reasoning_content` delta.
pub fn reasoning_chunk(id: &str, reasoning: &str) -> ChatCompletionChunk {
    let delta = ChatDelta {
        reasoning_content: Some(reasoning.to_string()),
        ..empty_delta()
    };
    delta_chunk(id, delta, None)
}

/// A chunk carrying reasoning as a nested `thinking` object with a signature.
pub fn nested_thinking_chunk(id: &str, thinking: &str, signature: &str) -> ChatCompletionChunk {
    let delta = ChatDelta {
        extra: BTreeMap::from([(
            "thinking".to_string(),
            json!({ "content": thinking, "signature": signature }),
        )]),
        ..empty_delta()
    };
    delta_chunk(id, delta, None)
}

/// A chunk carrying one tool-call delta at `index`. A streamed call sends its
/// id and name on the first delta and argument fragments on the following
/// ones, so each part is optional.
pub fn tool_call_delta_chunk(
    id: &str,
    index: usize,
    call_id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> ChatCompletionChunk {
    let delta = ChatDelta {
        tool_calls: Some(vec![ChatToolCall {
            id: call_id.map(str::to_string),
            index: Some(index),
            kind: "function".to_string(),
            function: ChatFunctionCall {
                name: name.map(str::to_string),
                arguments: arguments.map(|fragment| Value::String(fragment.to_string())),
            },
        }]),
        ..empty_delta()
    };
    delta_chunk(id, delta, None)
}

/// A chunk carrying a whole call in the deprecated `function_call` delta.
pub fn legacy_function_call_chunk(id: &str, name: &str, arguments: &str) -> ChatCompletionChunk {
    let delta = ChatDelta {
        function_call: Some(ChatFunctionCall {
            name: Some(name.to_string()),
            arguments: Some(Value::String(arguments.to_string())),
        }),
        ..empty_delta()
    };
    delta_chunk(id, delta, None)
}

/// A usage-only chunk without token details.
pub fn usage_chunk(
    id: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
) -> ChatCompletionChunk {
    usage_chunk_with_details(
        id,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        None,
        None,
    )
}

/// A usage-only chunk. `cached_tokens` and `reasoning_tokens` populate
/// `prompt_tokens_details` and `completion_tokens_details` when given.
pub fn usage_chunk_with_details(
    id: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    cached_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: id.to_string(),
        usage: Some(ChunkUsage {
            prompt_tokens: prompt_tokens.try_into().expect("prompt_tokens fits in i64"),
            completion_tokens: completion_tokens
                .try_into()
                .expect("completion_tokens fits in i64"),
            total_tokens: total_tokens.try_into().expect("total_tokens fits in i64"),
            reasoning_tokens: None,
            prompt_tokens_details: cached_tokens.map(|cached_tokens| PromptTokensDetails {
                cached_tokens: cached_tokens as i64,
            }),
            completion_tokens_details: reasoning_tokens.map(|reasoning_tokens| {
                CompletionTokensDetails {
                    reasoning_tokens: reasoning_tokens as i64,
                }
            }),
        }),
        choices: Vec::new(),
    }
}

/// How a [`MockResponse`] ends.
enum Finish {
    /// `tool_calls` after a tool call, `function_call` after a deprecated
    /// function call, otherwise `stop`.
    Inferred,
    Reason(String),
    Absent,
}

/// One upstream chat response, built delta by delta.
///
/// The stream ends the way an OpenAI-compatible upstream ends it: a chunk
/// carrying only `finish_reason` follows the last delta and precedes any
/// trailing usage-only chunk. A tool call sends its id and name once, on a
/// delta with empty arguments, and its arguments on the deltas after it.
///
/// No finish chunk is added to a response that already carries a finish
/// reason, that ends in an error, or that opted out through
/// [`MockResponse::without_finish_reason`].
pub struct MockResponse {
    id: String,
    chunks: ChunkBatch,
    tool_calls: usize,
    finish: Finish,
}

impl MockResponse {
    /// An empty response whose chunks carry the completion id `id`.
    pub fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            chunks: Vec::new(),
            tool_calls: 0,
            finish: Finish::Inferred,
        }
    }

    /// Append a text delta.
    pub fn text(self, text: &str) -> Self {
        let chunk = content_chunk(&self.id, text);
        self.chunk(chunk)
    }

    /// Append a `reasoning_content` delta.
    pub fn reasoning(self, reasoning: &str) -> Self {
        let chunk = reasoning_chunk(&self.id, reasoning);
        self.chunk(chunk)
    }

    /// Append reasoning as a nested `thinking` object with a signature.
    pub fn thinking(self, thinking: &str, signature: &str) -> Self {
        let chunk = nested_thinking_chunk(&self.id, thinking, signature);
        self.chunk(chunk)
    }

    /// Append a tool call at the next index: one delta with the id and name,
    /// then one delta with the arguments.
    pub fn tool_call(mut self, call_id: &str, name: &str, arguments: &str) -> Self {
        let index = self.tool_calls;
        self.tool_calls += 1;
        let header = tool_call_delta_chunk(&self.id, index, Some(call_id), Some(name), Some(""));
        self.chunk(header).more_arguments(arguments)
    }

    /// Append a further argument fragment to the most recent tool call.
    pub fn more_arguments(self, fragment: &str) -> Self {
        let index = self
            .tool_calls
            .checked_sub(1)
            .expect("more_arguments follows tool_call");
        let chunk = tool_call_delta_chunk(&self.id, index, None, None, Some(fragment));
        self.chunk(chunk)
    }

    /// Append a whole call in the deprecated `function_call` delta.
    pub fn legacy_function_call(self, name: &str, arguments: &str) -> Self {
        let chunk = legacy_function_call_chunk(&self.id, name, arguments);
        self.chunk(chunk)
    }

    /// Append a usage-only chunk without token details.
    pub fn usage(self, prompt_tokens: u64, completion_tokens: u64, total_tokens: u64) -> Self {
        let chunk = usage_chunk(&self.id, prompt_tokens, completion_tokens, total_tokens);
        self.chunk(chunk)
    }

    /// Append a usage-only chunk with cached-prompt and reasoning token
    /// details.
    pub fn usage_with_details(
        self,
        prompt_tokens: u64,
        completion_tokens: u64,
        total_tokens: u64,
        cached_tokens: Option<u64>,
        reasoning_tokens: Option<u64>,
    ) -> Self {
        let chunk = usage_chunk_with_details(
            &self.id,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
            reasoning_tokens,
        );
        self.chunk(chunk)
    }

    /// Append an arbitrary chunk.
    pub fn chunk(mut self, chunk: ChatCompletionChunk) -> Self {
        self.chunks.push(Ok(chunk));
        self
    }

    /// End the stream with `error` in place of a finish reason.
    pub fn error(mut self, error: AppError) -> Self {
        self.chunks.push(Err(error));
        self
    }

    /// End the stream with `reason` in place of the inferred finish reason.
    pub fn finish_reason(mut self, reason: &str) -> Self {
        self.finish = Finish::Reason(reason.to_string());
        self
    }

    /// End the stream after its last delta, with no finish reason, as an
    /// upstream connection that closes early does.
    pub fn without_finish_reason(mut self) -> Self {
        self.finish = Finish::Absent;
        self
    }

    /// The chunks in stream order.
    pub fn build(self) -> ChunkBatch {
        let Self {
            id,
            mut chunks,
            finish,
            ..
        } = self;
        let delivered = || chunks.iter().filter_map(|chunk| chunk.as_ref().ok());
        let has_choice =
            |test: fn(&ChatChunkChoice) -> bool| delivered().flat_map(|c| &c.choices).any(test);
        let reason = match finish {
            Finish::Absent => None,
            Finish::Reason(reason) => Some(reason),
            Finish::Inferred if chunks.iter().any(Result::is_err) => None,
            Finish::Inferred if has_choice(|choice| choice.finish_reason.is_some()) => None,
            Finish::Inferred if has_choice(|choice| choice.delta.tool_calls.is_some()) => {
                Some("tool_calls".to_string())
            }
            Finish::Inferred if has_choice(|choice| choice.delta.function_call.is_some()) => {
                Some("function_call".to_string())
            }
            Finish::Inferred => Some("stop".to_string()),
        };
        if let Some(reason) = reason {
            let after_last_delta = chunks
                .iter()
                .rposition(|chunk| chunk.as_ref().is_ok_and(|c| !c.choices.is_empty()))
                .map_or(0, |position| position + 1);
            chunks.insert(after_last_delta, Ok(finish_chunk(&id, &reason)));
        }
        chunks
    }
}

/// A response that streams `text` and finishes with `stop`.
pub fn text_response(id: &str, text: &str) -> MockResponse {
    MockResponse::new(id).text(text)
}

/// A response that streams one tool call and finishes with `tool_calls`.
pub fn tool_call_response(id: &str, call_id: &str, name: &str, arguments: &str) -> MockResponse {
    MockResponse::new(id).tool_call(call_id, name, arguments)
}
