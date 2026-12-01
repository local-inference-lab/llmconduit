//! Configuration loading: `model_routes`, the `--model-route` flag, TOML
//! files, and the resolved order of routes.
//!
//! - A `model_routes` entry maps a request-model name, literal or glob, to an
//!   upstream URL and an optional upstream model. Model resolution prefers an
//!   exact catalog id, then an exact route name, then a glob route, then a
//!   canonical-key match, then the default model.
//! - `--model-route NAME=URL[,UPSTREAM_MODEL]` is merged after the file and
//!   the environment and wins on a name conflict. A malformed spec is a startup
//!   error.
//! - A `.toml` file loads to the same `PersistedConfig` as the equivalent
//!   YAML. Configuration is written as YAML only.
//! - `template_family` resolves through the model-profile chain.
//!
//! These tests resolve configuration without starting a gateway. The tests
//! that send requests through configured routes are in `routing_config.rs`.

mod common;

use common::config_from_yaml;
use common::test_config;
use llmconduit::config::Config;
use llmconduit::config::OrderedModelRoutes;
use llmconduit::config::PersistedConfig;
use llmconduit::config::PersistedModelRoute;
use llmconduit::config::load_persisted_config;
use llmconduit::config::parse_model_route_spec;
use llmconduit::config::write_persisted_config;

#[test]
fn strict_routing_defaults_off_and_round_trips() {
    assert!(!PersistedConfig::default().strict_routing);
    assert!(!config_from_yaml("{}").strict_routing);
    for enabled in [false, true] {
        let yaml: PersistedConfig =
            serde_yaml::from_str(&format!("strict_routing: {enabled}\n")).unwrap();
        let toml: PersistedConfig =
            toml::from_str(&format!("strict_routing = {enabled}\n")).unwrap();
        assert_eq!(yaml, toml);
        assert_eq!(
            Config::from_persisted(&yaml).unwrap().strict_routing,
            enabled
        );
        let serialized = serde_yaml::to_string(&yaml).unwrap();
        let restored: PersistedConfig = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(restored, yaml);
    }
}

/// `NAME=URL,UPSTREAM_MODEL` parses into a route with the URL and the upstream
/// model.
#[test]
fn parses_model_route_cli_spec() {
    let (name, route) = parse_model_route_spec("claude-haiku=http://haiku:8000,Qwen2.5")
        .expect("valid model route spec");
    assert_eq!(name, "claude-haiku");
    assert_eq!(
        route.upstream_base_url.as_deref(),
        Some("http://haiku:8000")
    );
    assert_eq!(route.upstream_model.as_deref(), Some("Qwen2.5"));
}

/// The upstream model is optional: `NAME=URL` parses with no model rewrite.
#[test]
fn parses_model_route_cli_spec_without_upstream_model() {
    let (name, route) =
        parse_model_route_spec("claude-opus-*=http://opus:8000").expect("valid route spec");
    assert_eq!(name, "claude-opus-*");
    assert_eq!(route.upstream_base_url.as_deref(), Some("http://opus:8000"));
    assert_eq!(route.upstream_model, None);
}

/// A malformed `--model-route` spec is an `Err`: no `=`, a blank name, a blank
/// URL, or a URL that does not parse.
#[test]
fn malformed_model_route_specs_return_clean_errors() {
    // Missing `=`.
    assert!(parse_model_route_spec("claude-haiku").is_err());
    // Blank name.
    assert!(parse_model_route_spec("=http://haiku:8000").is_err());
    // Blank URL.
    assert!(parse_model_route_spec("claude-haiku=").is_err());
    // Unparseable URL.
    assert!(parse_model_route_spec("claude-haiku=not a url").is_err());
}

/// A malformed CLI route makes `Config::from_env_file_and_routes`, which
/// `main` calls at startup, return an `Err`.
#[test]
fn malformed_cli_route_fails_config_resolution_cleanly() {
    let path = std::env::temp_dir().join(format!(
        "llmconduit-absent-{}.yaml",
        uuid::Uuid::new_v4().simple()
    ));
    let result = Config::from_env_file_and_routes(Some(&path), &["bogus-no-equals".to_string()]);
    assert!(
        result.is_err(),
        "malformed --model-route must be a clean Err"
    );
}

/// A `model_routes` table entry without `upstream_base_url` is a configuration
/// error.
#[test]
fn route_missing_base_url_is_config_error() {
    let persisted = PersistedConfig {
        model_routes: OrderedModelRoutes(vec![(
            "claude-x".to_string(),
            // A table without a URL.
            serde_yaml::from_str("upstream_model: Kimi-K2.6").expect("route table"),
        )]),
        ..PersistedConfig::default()
    };
    assert!(Config::from_persisted(&persisted).is_err());
}

/// A route whose name is a glob pattern carries a compiled matcher; a literal
/// name does not.
#[test]
fn resolves_glob_and_literal_routes() {
    let config = config_from_yaml(
        r#"
model_routes:
  "claude-opus-*":
    upstream_base_url: "http://opus:8000/v1"
    upstream_model: "Kimi-K2.6"
  "claude-3-5-sonnet":
    upstream_base_url: "http://sonnet:8000/v1"
    upstream_model: "Qwen3.5"
"#,
    );
    assert_eq!(config.model_routes.len(), 2);
    let glob = config
        .model_routes
        .iter()
        .find(|route| route.name == "claude-opus-*")
        .expect("glob route");
    assert!(glob.glob.is_some(), "glob route must compile a matcher");
    assert_eq!(glob.upstream_model.as_deref(), Some("Kimi-K2.6"));
    let literal = config
        .model_routes
        .iter()
        .find(|route| route.name == "claude-3-5-sonnet")
        .expect("literal route");
    assert!(literal.glob.is_none(), "literal route has no glob matcher");
}

/// A route given as a bare string is a route with that URL and no upstream
/// model.
#[test]
fn route_bare_string_value_coerces_to_url() {
    let config = config_from_yaml(
        r#"
model_routes:
  "claude-haiku": "http://haiku:8000/v1"
"#,
    );
    assert_eq!(config.model_routes.len(), 1);
    let route = &config.model_routes[0];
    assert_eq!(route.name, "claude-haiku");
    assert_eq!(route.upstream_base_url.as_str(), "http://haiku:8000/v1");
    assert_eq!(route.upstream_model, None);
}

/// A `--model-route` is merged after the file and wins when the names
/// conflict.
#[test]
fn cli_route_overrides_file_route_with_same_name() {
    let yaml = r#"
model_routes:
  "claude-haiku":
    upstream_base_url: "http://from-file:8000/v1"
    upstream_model: "FileModel"
"#;
    let path = std::env::temp_dir().join(format!(
        "llmconduit-g7-{}.yaml",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&path, yaml).expect("write yaml");
    let config = Config::from_env_file_and_routes(
        Some(&path),
        &["claude-haiku=http://from-cli:8000/v1,CliModel".to_string()],
    )
    .expect("config");
    let _ = std::fs::remove_file(&path);

    let route = config
        .model_routes
        .iter()
        .find(|route| route.name == "claude-haiku")
        .expect("merged route");
    assert_eq!(route.upstream_base_url.as_str(), "http://from-cli:8000/v1");
    assert_eq!(route.upstream_model.as_deref(), Some("CliModel"));
}

/// A `--model-route` replaces a file route whose name differs only in case,
/// and the route keeps its position. Route names are compared the way routes
/// are matched: trimmed and ASCII-case-insensitively.
#[test]
fn cli_route_overrides_file_route_case_insensitively_in_place() {
    let yaml = r#"
model_routes:
  "alpha-model":
    upstream_base_url: "http://alpha:8000/v1"
  "Claude-*":
    upstream_base_url: "http://from-file:8000/v1"
    upstream_model: "FileModel"
"#;
    let path = std::env::temp_dir().join(format!(
        "llmconduit-g7-ci-{}.yaml",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&path, yaml).expect("write yaml");
    // The CLI route's name differs from the file route's only in case.
    let config = Config::from_env_file_and_routes(
        Some(&path),
        &["claude-*=http://from-cli:8000/v1,CliModel".to_string()],
    )
    .expect("config");
    let _ = std::fs::remove_file(&path);

    // The CLI route replaces the file route, so there are still two routes.
    assert_eq!(
        config.model_routes.len(),
        2,
        "a case-only-different CLI route must override in place, not duplicate"
    );
    // Positions are kept: `alpha-model` first, the replaced glob second.
    let names: Vec<&str> = config
        .model_routes
        .iter()
        .map(|route| route.name.as_str())
        .collect();
    assert_eq!(names, vec!["alpha-model", "claude-*"]);
    // The replaced route carries the CLI value.
    let glob = &config.model_routes[1];
    assert!(glob.glob.is_some(), "still a glob route");
    assert_eq!(glob.upstream_base_url.as_str(), "http://from-cli:8000/v1");
    assert_eq!(glob.upstream_model.as_deref(), Some("CliModel"));
}

/// A `.toml` file deserializes into the same `PersistedConfig` as the
/// equivalent YAML.
#[test]
fn toml_config_loads_identically_to_yaml() {
    let yaml = r#"
bind_addr: "127.0.0.1:4010"
upstream_base_url: "http://default:8000/v1"
request_timeout_secs: 120
flatten_content: false
model_routes:
  "claude-3-5-sonnet":
    upstream_base_url: "http://sonnet:8000/v1"
    upstream_model: "Qwen3.5"
  "claude-opus-*":
    upstream_base_url: "http://opus:8000/v1"
    upstream_model: "Kimi-K2.6"
"#;
    let toml = r#"
bind_addr = "127.0.0.1:4010"
upstream_base_url = "http://default:8000/v1"
request_timeout_secs = 120
flatten_content = false

[model_routes."claude-3-5-sonnet"]
upstream_base_url = "http://sonnet:8000/v1"
upstream_model = "Qwen3.5"

[model_routes."claude-opus-*"]
upstream_base_url = "http://opus:8000/v1"
upstream_model = "Kimi-K2.6"
"#;

    let from_yaml: PersistedConfig = serde_yaml::from_str(yaml).expect("yaml");
    let from_toml: PersistedConfig = toml::from_str(toml).expect("toml");
    assert_eq!(
        from_yaml, from_toml,
        "TOML and YAML must deserialize to an identical PersistedConfig"
    );
}

/// `load_persisted_config` reads a file with the `.toml` extension as TOML,
/// and the result equals loading the equivalent YAML file.
#[test]
fn toml_file_extension_is_detected_on_load() {
    let toml = r#"
upstream_base_url = "http://default:8000/v1"

[model_routes."claude-opus-*"]
upstream_base_url = "http://opus:8000/v1"
upstream_model = "Kimi-K2.6"
"#;
    let path = std::env::temp_dir().join(format!(
        "llmconduit-g7-{}.toml",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&path, toml).expect("write toml");
    let config = Config::from_env_and_file(Some(&path)).expect("load toml config");
    let _ = std::fs::remove_file(&path);

    assert_eq!(config.upstream_base_url.as_str(), "http://default:8000/v1");
    assert_eq!(config.model_routes.len(), 1);
    assert_eq!(config.model_routes[0].name, "claude-opus-*");
    assert_eq!(
        config.model_routes[0].upstream_model.as_deref(),
        Some("Kimi-K2.6")
    );
}

/// `template_family` resolves through the model-profile chain. A profile's
/// `template_family` wins over the global one, and a model without a profile
/// gets the global value. The profiled model's name matches no known family,
/// so the injected kwargs come from the profile and not from the name. The
/// result is observed through `finalize_request_for_backend`, where the
/// resolution is applied to each request.
#[test]
fn template_family_still_resolves_through_profile_chain() {
    let config = config_from_yaml(
        r#"
template_family: deepseek
model_profiles:
  "Router-X":
    template_family: kimi
"#,
    );
    // The profile's `kimi` family injects Kimi `chat_template_kwargs` for
    // `Router-X`, whose name is not a Kimi name.
    assert_eq!(
        leaf_family_chat_template_kwargs(&config, "Router-X"),
        serde_json::json!({"thinking": true, "preserve_thinking": true})
    );
    // Without a profile, the global `deepseek` family applies (`enable_thinking`).
    assert_eq!(
        leaf_family_chat_template_kwargs(&config, "plain-model"),
        serde_json::json!({"enable_thinking": true})
    );
}

/// The `chat_template_kwargs` that `finalize_request_for_backend` adds to an
/// empty request for `backend_model`, under the policies
/// `BackendFinalizationPolicies::from_config` builds from `config`.
fn leaf_family_chat_template_kwargs(config: &Config, backend_model: &str) -> serde_json::Value {
    use llmconduit::models::chat::ChatCompletionRequest;
    use llmconduit::upstream::BackendChatRequest;
    use llmconduit::upstream::BackendFinalizationPolicies;
    use llmconduit::upstream::finalize_request_for_backend;

    let request = ChatCompletionRequest {
        model: backend_model.to_string(),
        messages: Vec::new(),
        stream: true,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: Some(false),
        reasoning_effort: None,
        response_format: None,
        stream_options: None,
        temperature: None,
        top_p: None,
        max_output_tokens: None,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        extra_body: std::collections::BTreeMap::new(),
    };
    let policies = BackendFinalizationPolicies::from_config(config);
    let mut backend = BackendChatRequest::new(request, None, None, None);
    finalize_request_for_backend(&mut backend, &policies);
    backend
        .request
        .extra_body
        .get("chat_template_kwargs")
        .cloned()
        .unwrap_or(serde_json::Value::Null)
}

/// A configuration with neither `upstreams` nor `model_routes` is a single
/// provider, not a routing configuration.
#[test]
fn empty_model_routes_does_not_engage_routing_mode() {
    let config = test_config();
    assert!(config.model_routes.is_empty());
    assert!(config.upstreams.is_empty());
}

/// Resolved `model_routes` keep their declaration order. `claude-opus-*`
/// sorts after `claude-*` alphabetically, and reversing the YAML reverses the
/// resolved order.
#[test]
fn overlapping_glob_routes_preserve_declaration_order_not_alphabetical() {
    // `claude-opus-*` is declared first although it sorts after `claude-*`.
    let opus_first = config_from_yaml(
        r#"
model_routes:
  "claude-opus-*":
    upstream_base_url: "http://opus:8000/v1"
  "claude-*":
    upstream_base_url: "http://star:8000/v1"
"#,
    );
    let names: Vec<&str> = opus_first
        .model_routes
        .iter()
        .map(|route| route.name.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["claude-opus-*", "claude-*"],
        "declaration order must be preserved (a BTreeMap would sort claude-* first)"
    );

    // The reversed declaration gives the reversed resolved order.
    let star_first = config_from_yaml(
        r#"
model_routes:
  "claude-*":
    upstream_base_url: "http://star:8000/v1"
  "claude-opus-*":
    upstream_base_url: "http://opus:8000/v1"
"#,
    );
    let names: Vec<&str> = star_first
        .model_routes
        .iter()
        .map(|route| route.name.as_str())
        .collect();
    assert_eq!(names, vec!["claude-*", "claude-opus-*"]);
}

/// `model_routes` written by `write_persisted_config` are read back by
/// `load_persisted_config` with the same values in the same order. They are
/// serialized as a map, the only form the deserializer accepts.
#[test]
fn model_routes_round_trip_through_write_and_reload_as_map() {
    let config = PersistedConfig {
        // Declared in non-alphabetical order, to show that order survives the trip.
        model_routes: OrderedModelRoutes(vec![
            (
                "claude-opus-*".to_string(),
                PersistedModelRoute {
                    native_apis: Vec::new(),
                    upstream_base_url: Some("http://opus:8000/v1".to_string()),
                    upstream_model: Some("Kimi-K2.6".to_string()),
                    api_key: Some("opus-key".to_string()),
                },
            ),
            (
                "claude-haiku".to_string(),
                PersistedModelRoute {
                    native_apis: Vec::new(),
                    upstream_base_url: Some("http://haiku:8000/v1".to_string()),
                    upstream_model: None,
                    api_key: None,
                },
            ),
        ]),
        ..PersistedConfig::default()
    };

    // The serialized form is a map (`name: route`), not a sequence.
    let yaml = serde_yaml::to_string(&config).expect("serialize config");
    let parsed: serde_yaml::Value = serde_yaml::from_str(&yaml).expect("parse yaml");
    assert!(
        parsed["model_routes"].is_mapping(),
        "model_routes must serialize as a YAML map, not a sequence:\n{yaml}"
    );

    let path = std::env::temp_dir().join(format!(
        "llmconduit-g7-rt-{}.yaml",
        uuid::Uuid::new_v4().simple()
    ));
    write_persisted_config(&path, &config).expect("write config");
    let reloaded = load_persisted_config(&path).expect("reload config");
    let _ = std::fs::remove_file(&path);

    assert_eq!(
        reloaded, config,
        "routes must round-trip through write + reload unchanged"
    );
    let names: Vec<&str> = reloaded
        .model_routes
        .0
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["claude-opus-*", "claude-haiku"],
        "declaration order must survive the round trip"
    );
}

/// When a route key appears twice, the later value replaces the first and
/// keeps the first position.
#[test]
fn duplicate_route_keys_collapse_to_last_wins() {
    let config = config_from_yaml(
        r#"
model_routes:
  "claude-x":
    upstream_base_url: "http://first:8000/v1"
    upstream_model: "FirstModel"
  "claude-x":
    upstream_base_url: "http://second:8000/v1"
    upstream_model: "SecondModel"
"#,
    );

    assert_eq!(
        config.model_routes.len(),
        1,
        "duplicate keys must collapse to a single route"
    );
    let route = &config.model_routes[0];
    assert_eq!(route.name, "claude-x");
    assert_eq!(
        route.upstream_base_url.as_str(),
        "http://second:8000/v1",
        "the later duplicate value must win"
    );
    assert_eq!(route.upstream_model.as_deref(), Some("SecondModel"));
}

/// Writing a configuration to a `.toml` path is an error and creates no file.
#[test]
fn writing_config_to_toml_path_errors_and_creates_no_file() {
    let path = std::env::temp_dir().join(format!(
        "llmconduit-g7-write-{}.toml",
        uuid::Uuid::new_v4().simple()
    ));
    let config = PersistedConfig::default();
    let result = write_persisted_config(&path, &config);

    assert!(
        result.is_err(),
        "writing to a .toml path must be a clean Err"
    );
    let message = result.unwrap_err();
    assert!(
        message.contains("read-only") || message.contains(".toml"),
        "error must explain .toml is read-only: {message}"
    );
    assert!(
        !path.exists(),
        "a rejected .toml write must not leave a file behind"
    );
    let _ = std::fs::remove_file(&path);
}
