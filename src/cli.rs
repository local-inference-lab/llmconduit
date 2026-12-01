use crate::config::PersistedConfig;
use crate::config::default_config_path;
use crate::config::ensure_config_path_is_writable;
use crate::config::load_persisted_config;
use crate::config::write_persisted_config;
use clap::Parser;
use clap::Subcommand;
use dialoguer::Confirm;
use dialoguer::Input;
use dialoguer::Password;
use dialoguer::theme::ColorfulTheme;
use serde_json::Map as JsonMap;
use serde_json::Value as JsonValue;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "llmconduit",
    version = crate::VERSION,
    about = "LLM API gateway for translating, normalizing, and extending model traffic"
)]
pub struct Cli {
    /// Enable the embedded request debug UI at /debug.
    #[arg(long, global = true, default_value_t = false)]
    pub with_debug_ui: bool,
    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Start the gateway server.
    Start {
        /// Path to the config file. Defaults to ~/.config/llmconduit/config.yaml
        #[arg(long)]
        config: Option<PathBuf>,
        /// Dump raw model delta text to the terminal while the gateway is running.
        #[arg(long, default_value_t = false)]
        raw: bool,
        /// Ad-hoc model route `NAME=URL[,UPSTREAM_MODEL]`, repeatable. NAME may be
        /// a glob (e.g. `claude-opus-*`). Merged after the config file and env
        /// (CLI wins); a malformed spec is a clean startup error.
        #[arg(long = "model-route", value_name = "NAME=URL[,UPSTREAM_MODEL]")]
        model_route: Vec<String>,
    },
    /// Run the interactive configuration flow and write a config file.
    Configure {
        /// Path to the config file. Defaults to ~/.config/llmconduit/config.yaml
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Diff consecutive upstream request log entries and highlight unstable prefixes.
    AnalyzeLog {
        /// Path to the config file. Defaults to ~/.config/llmconduit/config.yaml
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to the JSONL request log. Defaults to upstream_request_log_path from config.
        #[arg(long)]
        path: Option<PathBuf>,
        /// Maximum number of consecutive pairs to report.
        #[arg(long, default_value_t = 10)]
        pairs: usize,
    },
}

pub fn resolve_config_path(path: Option<PathBuf>) -> Result<PathBuf, String> {
    path.map(Ok).unwrap_or_else(default_config_path)
}

/// The secret to store after a prompt that does not show the stored one: a
/// blank entry keeps `existing`, any other entry replaces it.
fn secret_after_prompt(existing: Option<String>, entered: String) -> Option<String> {
    if entered.trim().is_empty() {
        existing
    } else {
        Some(entered)
    }
}

pub fn run_configure_flow(path: PathBuf) -> Result<PersistedConfig, String> {
    // Checked before any prompt, so no answers are collected for a file that
    // cannot be written.
    ensure_config_path_is_writable(&path)?;
    let existing = load_persisted_config(&path)?;
    let theme = ColorfulTheme::default();

    println!("Configuring llmconduit");
    println!("Config file: {}", path.display());

    let bind_addr = Input::with_theme(&theme)
        .with_prompt("Bind address")
        .default(existing.bind_addr.clone())
        .interact_text()
        .map_err(|err| format!("failed to read bind address: {err}"))?;
    let upstream_base_url = Input::with_theme(&theme)
        .with_prompt("Upstream chat-completions base URL")
        .default(existing.upstream_base_url.clone())
        .interact_text()
        .map_err(|err| format!("failed to read upstream URL: {err}"))?;
    let upstream_api_key = match existing.upstream_api_key.clone() {
        Some(existing_api_key) => {
            let keep_existing = Confirm::with_theme(&theme)
                .with_prompt("Keep existing upstream API key?")
                .default(true)
                .interact()
                .map_err(|err| format!("failed to confirm upstream API key: {err}"))?;
            if keep_existing {
                Some(existing_api_key)
            } else {
                let value = Password::with_theme(&theme)
                    .with_prompt("Upstream API key (leave blank for local/no auth)")
                    .allow_empty_password(true)
                    .interact()
                    .map_err(|err| format!("failed to read upstream API key: {err}"))?;
                (!value.trim().is_empty()).then_some(value)
            }
        }
        None => {
            let value = Password::with_theme(&theme)
                .with_prompt("Upstream API key (leave blank for local/no auth)")
                .allow_empty_password(true)
                .interact()
                .map_err(|err| format!("failed to read upstream API key: {err}"))?;
            (!value.trim().is_empty()).then_some(value)
        }
    };
    let upstream_model = Input::with_theme(&theme)
        .with_prompt("Upstream model override (leave blank to pass through request model)")
        .allow_empty(true)
        .default(existing.upstream_model.clone().unwrap_or_default())
        .interact_text()
        .map_err(|err| format!("failed to read upstream model override: {err}"))?;
    let upstream_request_log_path = Input::with_theme(&theme)
        .with_prompt("Upstream request JSONL log path (leave blank to disable)")
        .allow_empty(true)
        .default(
            existing
                .upstream_request_log_path
                .clone()
                .unwrap_or_default(),
        )
        .interact_text()
        .map_err(|err| format!("failed to read upstream request log path: {err}"))?;
    let upstream_chat_kwargs = Input::with_theme(&theme)
        .with_prompt("Extra upstream chat kwargs as JSON object (leave blank for none)")
        .allow_empty(true)
        .default(if existing.upstream_chat_kwargs.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&existing.upstream_chat_kwargs)
                .map_err(|err| format!("failed to encode upstream chat kwargs: {err}"))?
        })
        .interact_text()
        .map_err(|err| format!("failed to read upstream chat kwargs: {err}"))?;
    let brave_base_url = Input::with_theme(&theme)
        .with_prompt("Brave Search base URL")
        .default(existing.brave_base_url.clone())
        .interact_text()
        .map_err(|err| format!("failed to read Brave URL: {err}"))?;
    let existing_brave_api_key = existing
        .brave_api_key
        .clone()
        .filter(|key| !key.trim().is_empty());
    let brave_api_key = Password::with_theme(&theme)
        .with_prompt(if existing_brave_api_key.is_some() {
            "Brave Search API key (leave blank to keep the existing key)"
        } else {
            "Brave Search API key (leave blank to disable provider-side web_search)"
        })
        .allow_empty_password(true)
        .interact()
        .map_err(|err| format!("failed to read Brave API key: {err}"))?;
    let brave_api_key = secret_after_prompt(existing_brave_api_key, brave_api_key);
    let brave_max_results = Input::with_theme(&theme)
        .with_prompt("Brave max results")
        .default(existing.brave_max_results)
        .interact_text()
        .map_err(|err| format!("failed to read Brave max results: {err}"))?;
    let request_timeout_secs = Input::with_theme(&theme)
        .with_prompt("Request timeout (seconds)")
        .default(existing.request_timeout_secs)
        .interact_text()
        .map_err(|err| format!("failed to read timeout: {err}"))?;

    let upstream_chat_kwargs = if upstream_chat_kwargs.trim().is_empty() {
        JsonMap::new()
    } else {
        serde_json::from_str::<JsonMap<String, JsonValue>>(&upstream_chat_kwargs)
            .map_err(|err| format!("invalid upstream chat kwargs JSON: {err}"))?
    };

    let config = PersistedConfig {
        bind_addr,
        upstream_base_url,
        upstream_api_key,
        upstream_model: (!upstream_model.trim().is_empty()).then_some(upstream_model),
        system_prompt_prefix: existing.system_prompt_prefix.clone(),
        upstream_request_log_path: (!upstream_request_log_path.trim().is_empty())
            .then_some(upstream_request_log_path),
        upstream_chat_kwargs,
        native_apis: existing.native_apis.clone(),
        upstreams: existing.upstreams.clone(),
        fallback_upstreams: existing.fallback_upstreams.clone(),
        upstream_probe_interval_secs: existing.upstream_probe_interval_secs,
        strict_routing: existing.strict_routing,
        model_profile_templates: existing.model_profile_templates.clone(),
        model_profiles: existing.model_profiles.clone(),
        model_routes: existing.model_routes.clone(),
        template_family: existing.template_family.clone(),
        brave_base_url,
        brave_api_key,
        brave_max_results,
        request_timeout_secs,
        connect_timeout_secs: existing.connect_timeout_secs,
        max_web_search_rounds: existing.max_web_search_rounds,
        flatten_content: existing.flatten_content,
        debug_log_max_age_hours: existing.debug_log_max_age_hours,
        min_completion_tokens: existing.min_completion_tokens,
        max_sse_frame_bytes: existing.max_sse_frame_bytes,
        max_request_body_bytes: existing.max_request_body_bytes,
        discovery: existing.discovery.clone(),
    };

    let should_write = Confirm::with_theme(&theme)
        .with_prompt(format!("Write configuration to {}?", path.display()))
        .default(true)
        .interact()
        .map_err(|err| format!("failed to confirm config write: {err}"))?;
    if !should_write {
        return Err("configuration cancelled".to_string());
    }

    write_persisted_config(&path, &config)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::run_configure_flow;
    use super::secret_after_prompt;
    use std::path::PathBuf;

    #[test]
    fn a_blank_entry_keeps_the_stored_secret() {
        let stored = || Some("stored-key".to_string());
        assert_eq!(secret_after_prompt(stored(), String::new()), stored());
        assert_eq!(secret_after_prompt(stored(), "  \t".to_string()), stored());
        assert_eq!(
            secret_after_prompt(stored(), "new-key".to_string()).as_deref(),
            Some("new-key")
        );
        assert_eq!(secret_after_prompt(None, String::new()), None);
        assert_eq!(
            secret_after_prompt(None, "new-key".to_string()).as_deref(),
            Some("new-key")
        );
    }

    #[test]
    fn configure_refuses_a_toml_path_before_reading_or_prompting() {
        // The file holds invalid TOML and the test has no terminal, so reading
        // the file or issuing the first prompt would each fail with a different
        // error.
        let dir = std::env::temp_dir().join(format!(
            "llmconduit-configure-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir(&dir).expect("temp dir");
        let path: PathBuf = dir.join("config.TOML");
        std::fs::write(&path, "not = [valid").expect("write config");

        let error = run_configure_flow(path.clone()).expect_err("toml path must be refused");
        assert!(
            error.contains("`.toml` config files are read-only"),
            "unexpected error: {error}"
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("config kept"),
            "not = [valid"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
