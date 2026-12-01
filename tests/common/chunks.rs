//! Builders for the chat-completion chunks an upstream streams.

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

/// A chunk carrying a whole tool call at index 0 together with
/// `finish_reason: "tool_calls"`.
pub fn tool_call_chunk(
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
) -> ChatCompletionChunk {
    let delta = ChatDelta {
        tool_calls: Some(vec![ChatToolCall {
            id: Some(call_id.to_string()),
            index: Some(0),
            kind: "function".to_string(),
            function: ChatFunctionCall {
                name: Some(name.to_string()),
                arguments: Some(Value::String(arguments.to_string())),
            },
        }]),
        ..empty_delta()
    };
    delta_chunk(id, delta, Some("tool_calls"))
}

/// A chunk carrying a whole call in the deprecated `function_call` delta
/// together with `finish_reason: "function_call"`.
pub fn legacy_function_call_chunk(id: &str, name: &str, arguments: &str) -> ChatCompletionChunk {
    let delta = ChatDelta {
        function_call: Some(ChatFunctionCall {
            name: Some(name.to_string()),
            arguments: Some(Value::String(arguments.to_string())),
        }),
        ..empty_delta()
    };
    delta_chunk(id, delta, Some("function_call"))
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
