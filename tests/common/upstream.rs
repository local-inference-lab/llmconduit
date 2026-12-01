//! In-process upstream and search doubles.

use super::chunks::MockResponse;
use super::chunks::content_chunk;
use async_trait::async_trait;
use futures::stream;
use llmconduit::error::AppError;
use llmconduit::models::chat::ChatCompletionChunk;
use llmconduit::models::chat::ChatCompletionRequest;
use llmconduit::search::SearchClient;
use llmconduit::search::SearchOutcome;
use llmconduit::search::SearchSource;
use llmconduit::upstream::BackendCandidate;
use llmconduit::upstream::BackendCandidatePlan;
use llmconduit::upstream::BackendChatRequest;
use llmconduit::upstream::BackendFinalizationPolicies;
use llmconduit::upstream::UpstreamClient;
use llmconduit::upstream::UpstreamModelEntry;
use llmconduit::upstream::UpstreamStream;
use llmconduit::upstream::finalize_request_for_backend;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use tokio::sync::Mutex;
use tokio::sync::Notify;

/// The ordered chunk results one `stream_chat_completion` call yields.
pub type ChunkBatch = Vec<Result<ChatCompletionChunk, AppError>>;

/// An upstream that replays queued responses in order and records every
/// request it receives.
///
/// A recorded request is the request after
/// [`finalize_request_for_backend`], the step a network-backed upstream client
/// applies before sending, so it carries the per-model kwargs, template-family
/// kwargs and reasoning-effort mapping of the gateway's configuration.
#[derive(Clone, Default)]
pub struct MockUpstream {
    requests: Arc<Mutex<Vec<ChatCompletionRequest>>>,
    responses: Arc<Mutex<VecDeque<ChunkBatch>>>,
    supported_models: Arc<Mutex<Vec<String>>>,
    supported_model_queries: Arc<Mutex<usize>>,
    context_limits: Arc<Mutex<Vec<(String, i64)>>>,
    finalization_policies: Arc<std::sync::Mutex<BackendFinalizationPolicies>>,
    token_count: Arc<Mutex<Option<u64>>>,
}

impl MockUpstream {
    /// Queue one upstream response.
    pub async fn push_response(&self, response: MockResponse) {
        self.responses.lock().await.push_back(response.build());
    }

    /// Set the answer `count_tokens` gives. `None` is an upstream without a
    /// tokenize API.
    pub async fn set_token_count(&self, count: Option<u64>) {
        *self.token_count.lock().await = count;
    }

    /// Set the policies applied to each request before it is recorded.
    pub fn set_finalization_policies(&self, policies: BackendFinalizationPolicies) {
        *self.finalization_policies.lock().expect("policies lock") = policies;
    }

    /// Every request received so far, chat and token-count calls alike.
    pub async fn requests(&self) -> Vec<ChatCompletionRequest> {
        self.requests.lock().await.clone()
    }

    pub async fn set_supported_models<I, S>(&self, models: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        *self.supported_models.lock().await = models.into_iter().map(Into::into).collect();
    }

    /// How many times the model catalog has been read.
    pub async fn supported_model_queries(&self) -> usize {
        *self.supported_model_queries.lock().await
    }

    /// Set the context-window length the catalog reports per model.
    pub async fn set_context_limits<I, S>(&self, limits: I)
    where
        I: IntoIterator<Item = (S, i64)>,
        S: Into<String>,
    {
        *self.context_limits.lock().await =
            limits.into_iter().map(|(id, n)| (id.into(), n)).collect();
    }

    async fn record(&self, backend: &BackendChatRequest) {
        let mut backend = backend.clone();
        let policies = self
            .finalization_policies
            .lock()
            .expect("policies lock")
            .clone();
        finalize_request_for_backend(&mut backend, &policies);
        self.requests.lock().await.push(backend.request);
    }
}

#[async_trait]
impl UpstreamClient for MockUpstream {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> Result<UpstreamStream, AppError> {
        self.record(backend).await;
        let chunks = self
            .responses
            .lock()
            .await
            .pop_front()
            .expect("queued upstream response");
        Ok(Box::pin(stream::iter(chunks)))
    }

    async fn list_models(&self) -> Result<reqwest::Response, AppError> {
        Err(AppError::internal("unused in this test"))
    }

    async fn count_tokens(&self, backend: &BackendChatRequest) -> Result<Option<u64>, AppError> {
        self.record(backend).await;
        Ok(*self.token_count.lock().await)
    }

    async fn supported_model_catalog(&self) -> Result<Vec<UpstreamModelEntry>, AppError> {
        *self.supported_model_queries.lock().await += 1;
        let limits = self.context_limits.lock().await.clone();
        Ok(self
            .supported_models
            .lock()
            .await
            .iter()
            .map(|id| UpstreamModelEntry {
                id: id.clone(),
                context_limit: limits
                    .iter()
                    .find(|(limit_id, _)| limit_id == id)
                    .map(|(_, limit)| *limit),
            })
            .collect())
    }

    // One candidate carrying the context limit set through
    // `set_context_limits` for `requested_model`. The trait default reports no
    // limit, which turns context budgeting off.
    async fn backend_candidate_plan(&self, requested_model: &str) -> BackendCandidatePlan {
        let limits = self.context_limits.lock().await.clone();
        let context_limit = limits
            .iter()
            .find(|(id, _)| id == requested_model)
            .map(|(_, limit)| *limit);
        BackendCandidatePlan {
            candidates: vec![BackendCandidate { context_limit }],
        }
    }
}

/// Notifies its waiters when dropped, so a test can observe a stream being
/// dropped.
pub struct NotifyOnDrop {
    pub notify: Arc<Notify>,
}

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.notify.notify_waiters();
    }
}

fn single_model_catalog() -> Vec<UpstreamModelEntry> {
    vec![UpstreamModelEntry {
        id: "glm-5.1".to_string(),
        context_limit: None,
    }]
}

/// An upstream whose stream never yields a chunk. `stream_polled` fires when
/// the stream is first polled and `stream_dropped` when it is dropped.
#[derive(Clone)]
pub struct PendingChunkUpstream {
    requests: Arc<Mutex<Vec<ChatCompletionRequest>>>,
    pub stream_polled: Arc<Notify>,
    pub stream_dropped: Arc<Notify>,
}

impl PendingChunkUpstream {
    pub fn new() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            stream_polled: Arc::new(Notify::new()),
            stream_dropped: Arc::new(Notify::new()),
        }
    }

    pub async fn requests(&self) -> Vec<ChatCompletionRequest> {
        self.requests.lock().await.clone()
    }
}

#[async_trait]
impl UpstreamClient for PendingChunkUpstream {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> Result<UpstreamStream, AppError> {
        self.requests.lock().await.push(backend.request.clone());
        let stream_polled = Arc::clone(&self.stream_polled);
        let stream_dropped = Arc::clone(&self.stream_dropped);
        let stream = async_stream::stream! {
            let _drop_guard = NotifyOnDrop {
                notify: stream_dropped,
            };
            stream_polled.notify_waiters();
            std::future::pending::<()>().await;
            yield Ok(content_chunk("chat-1", "unreachable"));
        };
        Ok(Box::pin(stream))
    }

    async fn list_models(&self) -> Result<reqwest::Response, AppError> {
        Err(AppError::internal("unused in this test"))
    }

    async fn supported_model_catalog(&self) -> Result<Vec<UpstreamModelEntry>, AppError> {
        Ok(single_model_catalog())
    }
}

/// An upstream that yields `prefix` and then never yields again.
/// `stream_polled` fires once the prefix has been yielded and `stream_dropped`
/// when the stream is dropped.
#[derive(Clone)]
pub struct ChunkThenPendingUpstream {
    requests: Arc<Mutex<Vec<ChatCompletionRequest>>>,
    prefix: Arc<Vec<ChatCompletionChunk>>,
    pub stream_polled: Arc<Notify>,
    pub stream_dropped: Arc<Notify>,
}

impl ChunkThenPendingUpstream {
    pub fn new(prefix: Vec<ChatCompletionChunk>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            prefix: Arc::new(prefix),
            stream_polled: Arc::new(Notify::new()),
            stream_dropped: Arc::new(Notify::new()),
        }
    }
}

#[async_trait]
impl UpstreamClient for ChunkThenPendingUpstream {
    async fn stream_chat_completion(
        &self,
        backend: &BackendChatRequest,
    ) -> Result<UpstreamStream, AppError> {
        self.requests.lock().await.push(backend.request.clone());
        let prefix = Arc::clone(&self.prefix);
        let stream_polled = Arc::clone(&self.stream_polled);
        let stream_dropped = Arc::clone(&self.stream_dropped);
        let stream = async_stream::stream! {
            let _drop_guard = NotifyOnDrop { notify: stream_dropped };
            for chunk in prefix.iter() {
                yield Ok(chunk.clone());
            }
            stream_polled.notify_waiters();
            std::future::pending::<()>().await;
            yield Ok(content_chunk("chat-1", "unreachable"));
        };
        Ok(Box::pin(stream))
    }

    async fn list_models(&self) -> Result<reqwest::Response, AppError> {
        Err(AppError::internal("unused in this test"))
    }

    async fn supported_model_catalog(&self) -> Result<Vec<UpstreamModelEntry>, AppError> {
        Ok(single_model_catalog())
    }
}

/// An upstream that yields `flood` content chunks and then never yields again.
///
/// The events of a large enough flood overflow the engine's event channel, so
/// a client that does not read leaves the engine blocked while sending an
/// event. `yielded` counts the chunks handed to the engine. On a
/// current-thread runtime that count stops changing exactly when the engine is
/// blocked on the full channel, which a test can wait for without sleeping.
#[derive(Clone)]
pub struct FloodThenParkUpstream {
    flood: usize,
    pub yielded: Arc<AtomicUsize>,
    pub stream_dropped: Arc<Notify>,
}

impl FloodThenParkUpstream {
    pub fn new(flood: usize) -> Self {
        Self {
            flood,
            yielded: Arc::new(AtomicUsize::new(0)),
            stream_dropped: Arc::new(Notify::new()),
        }
    }
}

#[async_trait]
impl UpstreamClient for FloodThenParkUpstream {
    async fn stream_chat_completion(
        &self,
        _backend: &BackendChatRequest,
    ) -> Result<UpstreamStream, AppError> {
        let flood = self.flood;
        let yielded = Arc::clone(&self.yielded);
        let stream_dropped = Arc::clone(&self.stream_dropped);
        let stream = async_stream::stream! {
            let _drop_guard = NotifyOnDrop { notify: stream_dropped };
            for i in 0..flood {
                yielded.fetch_add(1, Ordering::SeqCst);
                yield Ok(content_chunk("chat-1", &format!("tok{i} ")));
            }
            // Reached only when the client kept reading. The stream stays open
            // so that a later hang-up still has a stream to drop.
            std::future::pending::<()>().await;
            yield Ok(content_chunk("chat-1", "unreachable"));
        };
        Ok(Box::pin(stream))
    }

    async fn list_models(&self) -> Result<reqwest::Response, AppError> {
        Err(AppError::internal("unused in this test"))
    }

    async fn supported_model_catalog(&self) -> Result<Vec<UpstreamModelEntry>, AppError> {
        Ok(single_model_catalog())
    }
}

/// A search backend that records each query and answers with one result
/// derived from it.
#[derive(Clone, Default)]
pub struct MockSearch {
    queries: Arc<Mutex<Vec<String>>>,
}

impl MockSearch {
    pub async fn queries(&self) -> Vec<String> {
        self.queries.lock().await.clone()
    }
}

#[async_trait]
impl SearchClient for MockSearch {
    async fn search(&self, query: &str) -> Result<SearchOutcome, AppError> {
        self.queries.lock().await.push(query.to_string());
        Ok(SearchOutcome {
            formatted: format!("Search result for {query}"),
            sources: vec![SearchSource {
                title: format!("Result for {query}"),
                url: "https://example.com/result".to_string(),
            }],
        })
    }
}
