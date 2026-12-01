//! Zero-configuration discovery of model servers on the local network.
//!
//! A server advertises each HTTP listener as one DNS-SD instance of
//! [`SERVICE_TYPE`], following the DNS-SD profile of the Internet-Draft
//! `draft-su-ai-gateway-discovery-00`. Flare is one product that advertises
//! this way. The port of the instance's SRV record is the listener's port, and
//! its TXT record carries, under case-insensitive keys:
//! - `txtvers`, required: the version of the key set, `1`;
//! - `path`, required: the mount prefix the standard routes hang under. With
//!   `/` the chat route is `/v1/chat/completions`; with `/ai` it is
//!   `/ai/v1/chat/completions`;
//! - `tls`, required: `1` for an HTTPS listener, `0` for plain HTTP;
//! - `auth`, required: `1` when requests need a credential, else `0`;
//! - `protocols`, optional: a comma-separated list of the wire protocols the
//!   listener serves, of which `chat-completions`, `responses` and `messages`
//!   are read;
//! - `id`, optional: a short printable id of the server.
//!
//! An advertisement whose port is 0, or that lacks a required key or carries
//! an invalid value for one, is ignored. No required key has a default. Every
//! other key, `product`, `auth_type` and `role` among them, is not read, and
//! DNS-SD subtypes are not browsed.
//!
//! Three layers turn advertisements into upstreams:
//! - a [`DiscoverySource`] yields [`DiscoveryEvent`]s; [`MdnsSource`] is the
//!   mDNS browser;
//! - a browser task reduces the events to the set of valid servers, keyed by
//!   DNS-SD full name, and publishes that set on a watch channel after a
//!   debounce;
//! - [`overlay`] adds one upstream per usable server to a file configuration.
//!
//! A server is identified by its DNS-SD full name, compared without regard to
//! letter case. Two instances that advertise the same `id` are two servers. A
//! record under one full name whose `id` differs from the stored one describes
//! a restart of that server and changes the published set. A server that mDNS
//! conflict resolution renames is the removal of one full name and the
//! addition of another; while records of both names are cached, both servers
//! have the same base URL and [`overlay`] makes one upstream of them
//! ([`SkipReason::Duplicate`]).
//!
//! Discovery never contacts a server. Model lists and reachability of
//! discovered upstreams come from the endpoint probers, as for configured
//! upstreams. A server that is killed sends no goodbye and its records can
//! outlive it for over an hour, so a discovered upstream leaves the model
//! catalog once its endpoint has been unreachable for
//! [`UNREACHABLE_CATALOG_LIMIT`].

use crate::config::Config;
use crate::config::DiscoveryConfig;
use crate::config::NativeApi;
use crate::config::UpstreamConfig;
use futures::Stream;
use futures::StreamExt;
use mdns_sd::DaemonStatus;
use mdns_sd::Membership;
use mdns_sd::ServiceDaemon;
use mdns_sd::ServiceEvent;
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fmt;
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::SocketAddr;
use std::net::ToSocketAddrs;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::task::AbortOnDropHandle;
use url::Url;

/// DNS-SD service type of an HTTP listener that serves model APIs, as browsed
/// on the local link.
pub const SERVICE_TYPE: &str = "_ai-gateway._tcp.local.";

/// The TXT key-set version this gateway understands.
const TXT_VERSION: &str = "1";

/// Path of the versioned API root below a server's mount prefix. A discovered
/// upstream's base URL ends with it, as a configured `upstream_base_url` does.
const API_ROOT: &str = "/v1";

/// Name of the upstream for a server whose instance name is empty.
const UNNAMED_INSTANCE: &str = "ai-gateway";

/// Load-balance group every discovered upstream belongs to, so discovered
/// servers that report the same model id share its requests.
pub const LOAD_BALANCE_GROUP: &str = "discovered";

/// How long the browser task waits after the first change of a burst before it
/// publishes the server set.
pub(crate) const DEBOUNCE: Duration = Duration::from_millis(500);

/// How long a discovered upstream's endpoint may stay unreachable before the
/// upstream is left out of the model catalog and of routing.
pub(crate) const UNREACHABLE_CATALOG_LIMIT: Duration = Duration::from_secs(30);

/// Longest wait for the mDNS thread to report its interfaces.
const STATUS_TIMEOUT: Duration = Duration::from_secs(2);

/// An IPv4 or IPv6 network in CIDR notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpNetwork {
    /// The network address: every bit past the prefix is zero.
    address: IpAddr,
    prefix: u8,
}

impl IpNetwork {
    /// The network that holds `address` under a mask of `prefix` bits. `None`
    /// when `prefix` exceeds the width of the address family.
    pub fn new(address: IpAddr, prefix: u8) -> Option<Self> {
        let address = match address {
            IpAddr::V4(address) => {
                IpAddr::V4(Ipv4Addr::from(u32::from(address) & mask_v4(prefix)?))
            }
            IpAddr::V6(address) => {
                IpAddr::V6(Ipv6Addr::from(u128::from(address) & mask_v6(prefix)?))
            }
        };
        Some(Self { address, prefix })
    }

    /// Whether `address` lies inside this network. An IPv4-mapped IPv6 address
    /// is compared as the IPv4 address it maps.
    pub fn contains(&self, address: IpAddr) -> bool {
        Self::new(address.to_canonical(), self.prefix).is_some_and(|network| network == *self)
    }
}

fn mask_v4(prefix: u8) -> Option<u32> {
    match prefix {
        0 => Some(0),
        1..=32 => Some(u32::MAX << (32 - prefix)),
        _ => None,
    }
}

fn mask_v6(prefix: u8) -> Option<u128> {
    match prefix {
        0 => Some(0),
        1..=128 => Some(u128::MAX << (128 - prefix)),
        _ => None,
    }
}

impl FromStr for IpNetwork {
    type Err = String;

    /// Parse `address/prefix`. A bare address names that single host.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        let (address, prefix) = match value.split_once('/') {
            Some((address, prefix)) => (address, Some(prefix)),
            None => (value, None),
        };
        let address: IpAddr = address
            .parse()
            .map_err(|_| format!("{value:?} is not an IP network in CIDR notation"))?;
        let width = if address.is_ipv4() { 32 } else { 128 };
        let prefix = match prefix {
            Some(prefix) => prefix.parse().map_err(|_| {
                format!("{value:?} has an invalid prefix length; expected 0 to {width}")
            })?,
            None => width,
        };
        Self::new(address, prefix)
            .ok_or_else(|| format!("{value:?} has an invalid prefix length; expected 0 to {width}"))
    }
}

impl fmt::Display for IpNetwork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.address, self.prefix)
    }
}

/// One DNS-SD instance as the mDNS layer resolved it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedInstance {
    /// DNS-SD full name, `<instance>._ai-gateway._tcp.local.`, with a dot or
    /// backslash inside the instance name escaped by a backslash.
    pub fullname: String,
    /// Port of the instance's SRV record.
    pub port: u16,
    /// Addresses of the instance's SRV target host.
    pub addresses: Vec<IpAddr>,
    /// TXT record entries by key, in the letter case the record uses.
    pub txt: BTreeMap<String, String>,
}

/// One change reported by the mDNS layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryEvent {
    /// An instance's port, addresses and TXT record are known, or one of them
    /// changed.
    Resolved(ResolvedInstance),
    /// The instance with this full name said goodbye or its records expired.
    Removed(String),
}

/// The events of one browsing session. Dropping the stream ends the session.
pub type DiscoveryEvents = Pin<Box<dyn Stream<Item = DiscoveryEvent> + Send>>;

/// The layer that finds advertised instances.
pub trait DiscoverySource: Send + Sync {
    /// Start browsing for [`SERVICE_TYPE`] instances.
    fn browse(&self) -> Result<DiscoveryEvents, String>;
}

/// Browses mDNS on every network interface that is up.
#[derive(Debug, Clone, Copy, Default)]
pub struct MdnsSource;

/// Stops the mDNS thread when dropped.
struct MdnsDaemon(ServiceDaemon);

impl Drop for MdnsDaemon {
    fn drop(&mut self) {
        let _ = self.0.shutdown();
    }
}

impl DiscoverySource for MdnsSource {
    fn browse(&self) -> Result<DiscoveryEvents, String> {
        let daemon = MdnsDaemon(ServiceDaemon::new().map_err(|error| error.to_string())?);
        let events = daemon
            .0
            .browse(SERVICE_TYPE)
            .map_err(|error| error.to_string())?;
        Ok(Box::pin(async_stream::stream! {
            let daemon = daemon;
            if joined_multicast_group(&daemon.0).await == Some(false) {
                tracing::warn!(
                    "no network interface joined the mDNS multicast group; no server can be discovered until one does"
                );
            }
            while let Ok(event) = events.recv_async().await {
                match event {
                    ServiceEvent::ServiceResolved(service) => {
                        yield DiscoveryEvent::Resolved(ResolvedInstance {
                            fullname: service.fullname.clone(),
                            port: service.port,
                            addresses: without_loopback(
                                service.addresses.iter().map(|address| address.to_ip_addr()),
                            ),
                            txt: service
                                .txt_properties
                                .iter()
                                .map(|property| {
                                    (property.key().to_string(), property.val_str().to_string())
                                })
                                .collect(),
                        });
                    }
                    ServiceEvent::ServiceRemoved(_, fullname) => {
                        yield DiscoveryEvent::Removed(fullname);
                    }
                    _ => {}
                }
            }
        }))
    }
}

/// The addresses a record received from the network may name. A loopback
/// address is dropped: requests to it, and `discovery.api_key` with them,
/// would go to a port of the machine the gateway runs on.
fn without_loopback(addresses: impl Iterator<Item = IpAddr>) -> Vec<IpAddr> {
    addresses
        .filter(|address| !address.to_canonical().is_loopback())
        .collect()
}

/// Whether the mDNS thread of `daemon` has joined the multicast group on at
/// least one interface. `None` when the thread did not report its state.
async fn joined_multicast_group(daemon: &ServiceDaemon) -> Option<bool> {
    let reply = daemon.status().ok()?;
    let status = tokio::time::timeout(STATUS_TIMEOUT, reply.recv_async())
        .await
        .ok()?
        .ok()?;
    Some(match status {
        DaemonStatus::Running(state) => state
            .enabled_intfs()
            .iter()
            .flat_map(|interface| [interface.ipv4(), interface.ipv6()])
            .flatten()
            .any(Membership::is_joined),
        _ => false,
    })
}

/// A server whose advertisement is valid. The models it serves come from
/// probing its `/v1/models`; the advertisement names none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveredServer {
    /// TXT `id`, when the record carries one of non-empty printable ASCII.
    /// Flare advertises 16 hex digits that are unique per server start; other
    /// products advertise ids as short as four characters, or a constant. It
    /// does not identify the server: it tells one start of a server from
    /// another, and it supplies the suffix of an upstream name that is taken.
    pub(crate) id: Option<String>,
    /// The DNS-SD instance name. Flare registers `<hostname>:<port>`.
    pub(crate) instance: String,
    /// The DNS-SD full name in lower case, which identifies the server: the
    /// registry and the skipped map are keyed by it.
    fullname: String,
    /// Addresses of the server's host, in ascending order.
    pub(crate) addresses: Vec<IpAddr>,
    /// The port of the SRV record.
    pub(crate) port: u16,
    /// TXT `protocols`: the client protocols the server speaks itself.
    pub(crate) native_apis: Vec<NativeApi>,
    /// TXT `tls`: the listener speaks HTTPS.
    pub(crate) tls: bool,
    /// TXT `auth`: the server requires a bearer key.
    pub(crate) requires_key: bool,
    /// TXT `path`: the mount prefix the standard routes hang under, `/` or a
    /// path without a trailing slash.
    pub(crate) path: String,
}

impl DiscoveredServer {
    /// Validate one resolved instance. The error says why the advertisement is
    /// not usable.
    fn from_instance(instance: &ResolvedInstance) -> Result<Self, String> {
        let txt = |key: &str| {
            instance
                .txt
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(key))
                .map(|(_, value)| value.as_str())
        };
        match txt("txtvers") {
            Some(TXT_VERSION) => {}
            Some(version) => return Err(format!("unsupported TXT txtvers value {version:?}")),
            None => return Err("the TXT record has no txtvers".to_string()),
        }
        if instance.port == 0 {
            return Err("the port is 0".to_string());
        }
        let path = txt("path").ok_or("the TXT record has no path")?;
        if !is_mount_path(path) {
            return Err(format!("the TXT path {path:?} is not a mount path"));
        }
        let tls = txt_flag("tls", txt("tls"))?;
        let requires_key = txt_flag("auth", txt("auth"))?;
        let mut native_apis = Vec::new();
        for protocol in txt("protocols").unwrap_or_default().split(',') {
            let api = match protocol {
                "chat-completions" => NativeApi::Chat,
                "responses" => NativeApi::Responses,
                "messages" => NativeApi::Messages,
                _ => continue,
            };
            if !native_apis.contains(&api) {
                native_apis.push(api);
            }
        }
        let id = txt("id")
            .filter(|id| !id.is_empty() && id.bytes().all(|byte| matches!(byte, 0x20..=0x7e)));
        let mut addresses: Vec<IpAddr> = instance
            .addresses
            .iter()
            .map(IpAddr::to_canonical)
            .collect();
        addresses.sort_unstable();
        addresses.dedup();
        Ok(Self {
            id: id.map(str::to_string),
            instance: mdns_sd::instance_name_unescaped(&instance.fullname),
            fullname: instance.fullname.to_ascii_lowercase(),
            addresses,
            port: instance.port,
            native_apis,
            tls,
            requires_key,
            path: path.to_string(),
        })
    }

    /// The base URL of the server at `address`:
    /// `<scheme>://<address>:<port><path>/v1`, where the mount prefix `/`
    /// contributes nothing. A server that advertises `tls=1` is reached over
    /// HTTPS at the address, not at a host name, so its certificate has to
    /// cover the address.
    fn base_url(&self, address: IpAddr) -> Option<Url> {
        let scheme = if self.tls { "https" } else { "http" };
        let mount = self.path.trim_end_matches('/');
        Url::parse(&format!(
            "{scheme}://{}{mount}{API_ROOT}",
            SocketAddr::new(address, self.port)
        ))
        .ok()
    }
}

/// The value of a TXT attribute that is either `0` or `1`. The attribute has
/// no default: a record without it is as unusable as one with another value.
fn txt_flag(key: &str, value: Option<&str>) -> Result<bool, String> {
    match value {
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(value) => Err(format!("unsupported TXT {key} value {value:?}")),
        None => Err(format!("the TXT record has no {key}")),
    }
}

/// Whether `path` is a mount prefix: `/`, or one or more segments that each
/// follow a `/`, with no trailing `/`. A segment is non-empty, is neither `.`
/// nor `..`, and holds only visible ASCII without `?`, `#`, `\` and `%`. A
/// path that starts with `//` or contains `://` has an empty segment.
fn is_mount_path(path: &str) -> bool {
    let Some(segments) = path.strip_prefix('/') else {
        return false;
    };
    path == "/"
        || segments.split('/').all(|segment| {
            !matches!(segment, "" | "." | "..")
                && segment.bytes().all(|byte| {
                    byte.is_ascii_graphic() && !matches!(byte, b'?' | b'#' | b'\\' | b'%')
                })
        })
}

/// The valid servers currently advertised, reduced from discovery events.
#[derive(Debug, Default)]
struct Registry {
    /// The servers by lower-case full name.
    servers: BTreeMap<String, DiscoveredServer>,
    /// Lower-case full names of instances whose advertisement was rejected, so
    /// each rejection is logged once.
    rejected: HashSet<String>,
}

impl Registry {
    /// Apply one event. Returns whether the set of servers changed.
    fn apply(&mut self, event: DiscoveryEvent) -> bool {
        match event {
            DiscoveryEvent::Resolved(instance) => {
                let fullname = instance.fullname.to_ascii_lowercase();
                match DiscoveredServer::from_instance(&instance) {
                    Ok(server) => {
                        self.rejected.remove(&fullname);
                        let changed = self.servers.get(&fullname) != Some(&server);
                        self.servers.insert(fullname, server);
                        changed
                    }
                    Err(reason) => {
                        if self.rejected.insert(fullname.clone()) {
                            tracing::debug!(
                                instance = %instance.fullname,
                                %reason,
                                "ignoring AI gateway advertisement"
                            );
                        }
                        self.servers.remove(&fullname).is_some()
                    }
                }
            }
            DiscoveryEvent::Removed(fullname) => {
                let fullname = fullname.to_ascii_lowercase();
                self.rejected.remove(&fullname);
                self.servers.remove(&fullname).is_some()
            }
        }
    }

    /// The servers ordered by lower-case full name.
    fn snapshot(&self) -> Vec<DiscoveredServer> {
        self.servers.values().cloned().collect()
    }
}

/// A running browser task and the server set it publishes. Dropping the value
/// stops the task and its discovery source.
pub(crate) struct Browser {
    /// The valid servers currently advertised, ordered by lower-case full
    /// name. Updated at most once per [`DEBOUNCE`].
    pub(crate) servers: watch::Receiver<Arc<Vec<DiscoveredServer>>>,
    _task: AbortOnDropHandle<()>,
}

/// Start the task that reduces `events` to the published server set.
pub(crate) fn spawn_browser(events: DiscoveryEvents) -> Browser {
    let (published, servers) = watch::channel(Arc::new(Vec::new()));
    Browser {
        servers,
        _task: AbortOnDropHandle::new(tokio::spawn(reduce(events, published))),
    }
}

async fn reduce(mut events: DiscoveryEvents, published: watch::Sender<Arc<Vec<DiscoveredServer>>>) {
    let mut registry = Registry::default();
    // Set by the first change after a publication; later changes of the same
    // burst ride along.
    let mut publish_at: Option<Instant> = None;
    loop {
        tokio::select! {
            event = events.next() => {
                let Some(event) = event else {
                    break;
                };
                if registry.apply(event) && publish_at.is_none() {
                    publish_at = Some(Instant::now() + DEBOUNCE);
                }
            }
            () = tokio::time::sleep_until(publish_at.unwrap_or_else(Instant::now)),
                if publish_at.is_some() =>
            {
                publish_at = None;
                publish(&registry, &published);
            }
        }
    }
    publish(&registry, &published);
    tracing::warn!("the discovery source ended; the discovered servers no longer change");
    // Keep the last server set readable for as long as anyone holds it.
    published.closed().await;
}

/// Publish the registry's servers unless they equal the published set.
fn publish(registry: &Registry, published: &watch::Sender<Arc<Vec<DiscoveredServer>>>) {
    let servers = registry.snapshot();
    published.send_if_modified(|current| {
        if **current == servers {
            return false;
        }
        *current = Arc::new(servers);
        true
    });
}

/// One address of a local network interface and the network it is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalAddress {
    pub(crate) address: IpAddr,
    pub(crate) network: IpNetwork,
}

/// What the overlay needs to know about the machine the gateway runs on.
pub(crate) trait Host {
    /// The addresses of the local network interfaces.
    fn local_addresses(&self) -> Vec<LocalAddress>;

    /// The addresses a host name resolves to. Empty when it does not resolve.
    fn resolve(&self, name: &str) -> Vec<IpAddr>;
}

/// The operating system's interfaces and resolver. Both calls can block.
pub(crate) struct SystemHost;

impl Host for SystemHost {
    fn local_addresses(&self) -> Vec<LocalAddress> {
        if_addrs::get_if_addrs()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|interface| {
                let (address, prefix) = match interface.addr {
                    if_addrs::IfAddr::V4(v4) => (IpAddr::V4(v4.ip), v4.prefixlen),
                    if_addrs::IfAddr::V6(v6) => (IpAddr::V6(v6.ip), v6.prefixlen),
                };
                Some(LocalAddress {
                    address,
                    network: IpNetwork::new(address, prefix)?,
                })
            })
            .collect()
    }

    fn resolve(&self, name: &str) -> Vec<IpAddr> {
        (name, 0)
            .to_socket_addrs()
            .map(|addresses| addresses.map(|address| address.ip()).collect())
            .unwrap_or_default()
    }
}

/// A discovered server that the effective configuration serves as an upstream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveredUpstream {
    /// The upstream's name: the instance name, with a suffix when a configured
    /// upstream or another discovered one holds that name.
    pub(crate) name: String,
    pub(crate) instance: String,
    pub(crate) base_url: Url,
    pub(crate) native_apis: Vec<NativeApi>,
    /// Requests to it carry `discovery.api_key`.
    pub(crate) keyed: bool,
}

/// Why a discovered server is not an upstream of the effective configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SkipReason {
    /// It requires a bearer key and `discovery.api_key` is unset.
    KeyRequired,
    /// None of its addresses lies inside a `discovery.allow` network. The
    /// address is the one that would be used without the list.
    NotAllowed(IpAddr),
    /// It advertises no address a request can be sent to.
    NoUsableAddress,
    /// A configured upstream that is in service has the same host and port.
    Configured,
    /// Another discovered server has the same base URL.
    Duplicate,
}

/// A discovered server left out of the effective configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Skipped {
    pub(crate) instance: String,
    pub(crate) reason: SkipReason,
}

/// What discovery contributes to one effective configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    /// The discovered upstreams, in `upstreams` order.
    pub(crate) upstreams: Vec<DiscoveredUpstream>,
    /// The servers left out, by lower-case full name.
    pub(crate) skipped: BTreeMap<String, Skipped>,
    /// The file configuration has no `upstreams`, so the discovered upstreams
    /// took its top-level upstream and `fallback_upstreams` out of service.
    pub(crate) replaces_top_level: bool,
}

impl Outcome {
    /// Log what differs from `previous`: one line per upstream added or
    /// removed and per server newly left out.
    pub(crate) fn log_changes_since(&self, previous: &Outcome) {
        let same = |a: &DiscoveredUpstream, b: &DiscoveredUpstream| {
            a.name == b.name && a.base_url == b.base_url
        };
        for upstream in &self.upstreams {
            if !previous.upstreams.iter().any(|other| same(upstream, other)) {
                tracing::info!(
                    instance = %upstream.instance,
                    base_url = %upstream.base_url,
                    upstream = %upstream.name,
                    "discovered server added"
                );
            }
        }
        for upstream in &previous.upstreams {
            if !self.upstreams.iter().any(|other| same(upstream, other)) {
                tracing::info!(
                    instance = %upstream.instance,
                    base_url = %upstream.base_url,
                    upstream = %upstream.name,
                    "discovered server removed"
                );
            }
        }
        if self.replaces_top_level && !previous.replaces_top_level {
            tracing::info!(
                "discovered servers serve in place of the top-level upstream while they are advertised"
            );
        }
        for (fullname, skipped) in &self.skipped {
            if previous.skipped.get(fullname) == Some(skipped) {
                continue;
            }
            let instance = &skipped.instance;
            match &skipped.reason {
                SkipReason::KeyRequired => tracing::warn!(
                    %instance,
                    "discovered server requires a key and discovery.api_key is not set; not using it"
                ),
                SkipReason::NotAllowed(address) => tracing::info!(
                    %instance,
                    %address,
                    "discovered server is outside discovery.allow; not using it"
                ),
                SkipReason::NoUsableAddress => tracing::info!(
                    %instance,
                    "discovered server advertises no usable address; not using it"
                ),
                SkipReason::Configured => tracing::debug!(
                    %instance,
                    "discovered server is a configured upstream; using the configured one"
                ),
                SkipReason::Duplicate => tracing::debug!(
                    %instance,
                    "discovered server shares its address with another one; using the other"
                ),
            }
        }
    }
}

/// A file configuration with its discovered upstreams added.
pub(crate) struct Overlay {
    pub(crate) config: Config,
    pub(crate) outcome: Outcome,
}

/// Whether `address` is a loopback address or an address of a local interface.
fn is_own_address(address: IpAddr, local: &[LocalAddress]) -> bool {
    address.is_loopback()
        || local
            .iter()
            .any(|local| local.address.to_canonical() == address)
}

/// The address requests to a server go to.
///
/// A server bound to the wildcard address advertises every address of its
/// machine, including ones that mean something only there, such as a container
/// bridge's. The choice therefore ranks the advertised addresses, best first:
/// 1. An address that is not this machine's own. Another machine can hold the
///    same private address as this one, and from here that address leads back
///    here. A server on this machine advertises only own addresses, so one of
///    them is chosen for it.
/// 2. An address that is not IPv4 link-local.
/// 3. An IPv4 address.
/// 4. An address on a network a local interface is on.
/// 5. The lowest address.
///
/// An unspecified or multicast address is never chosen. Neither is an IPv6
/// link-local address: it is reachable only with a zone identifier, which a
/// URL cannot carry. Loopback addresses rank as this machine's own; none
/// arrives from mDNS, because [`MdnsSource`] drops them.
fn choose_address(addresses: &[IpAddr], local: &[LocalAddress]) -> Option<IpAddr> {
    addresses
        .iter()
        .map(IpAddr::to_canonical)
        .filter(|address| {
            let link_local_v6 =
                matches!(address, IpAddr::V6(v6) if (v6.segments()[0] & 0xffc0) == 0xfe80);
            !address.is_unspecified() && !address.is_multicast() && !link_local_v6
        })
        .min_by_key(|address| {
            let link_local_v4 = matches!(address, IpAddr::V4(v4) if v4.is_link_local());
            let on_local_network = local.iter().any(|local| local.network.contains(*address));
            (
                is_own_address(*address, local),
                link_local_v4,
                address.is_ipv6(),
                !on_local_network,
                *address,
            )
        })
}

/// A usable discovered server and the endpoint chosen for it.
struct Candidate<'a> {
    server: &'a DiscoveredServer,
    address: IpAddr,
    base_url: Url,
}

fn candidate<'a>(
    server: &'a DiscoveredServer,
    discovery: &DiscoveryConfig,
    local: &[LocalAddress],
) -> Result<Candidate<'a>, SkipReason> {
    // A server on several networks advertises an address on each; the allow list
    // selects among them before one is chosen.
    let address = match &discovery.allow {
        Some(allow) => {
            let allowed: Vec<IpAddr> = server
                .addresses
                .iter()
                .copied()
                .filter(|address| allow.iter().any(|network| network.contains(*address)))
                .collect();
            match choose_address(&allowed, local) {
                Some(address) => address,
                None => {
                    let preferred = choose_address(&server.addresses, local)
                        .ok_or(SkipReason::NoUsableAddress)?;
                    return Err(SkipReason::NotAllowed(preferred));
                }
            }
        }
        None => choose_address(&server.addresses, local).ok_or(SkipReason::NoUsableAddress)?,
    };
    if server.requires_key && discovery.api_key.is_none() {
        return Err(SkipReason::KeyRequired);
    }
    let base_url = server
        .base_url(address)
        .ok_or(SkipReason::NoUsableAddress)?;
    Ok(Candidate {
        server,
        address,
        base_url,
    })
}

/// The host addresses and port a configured upstream's base URL names.
struct ConfiguredEndpoint {
    addresses: Vec<IpAddr>,
    port: u16,
}

impl ConfiguredEndpoint {
    fn new(base_url: &Url, local: &[LocalAddress], host: &dyn Host) -> Option<Self> {
        let port = base_url.port_or_known_default()?;
        let mut addresses: Vec<IpAddr> = match base_url.host()? {
            url::Host::Ipv4(address) => vec![IpAddr::V4(address)],
            url::Host::Ipv6(address) => vec![IpAddr::V6(address)],
            url::Host::Domain(name) => host.resolve(name),
        };
        for address in &mut addresses {
            *address = address.to_canonical();
        }
        // A URL with one of this machine's addresses names this machine,
        // whichever of its addresses is chosen for a server running on it.
        if addresses
            .iter()
            .any(|address| address.is_unspecified() || is_own_address(*address, local))
        {
            addresses.extend(local.iter().map(|local| local.address.to_canonical()));
        }
        Some(Self { addresses, port })
    }

    /// Whether requests to `candidate` would go to this endpoint. Only the
    /// chosen address is compared: the other advertised addresses can be
    /// private ones that a different machine also holds.
    fn is(&self, candidate: &Candidate<'_>) -> bool {
        self.port == candidate.server.port && self.addresses.contains(&candidate.address)
    }
}

/// Base URLs of the configured upstreams that serve requests besides the model
/// route targets, mirroring how `build_app_generation` wires them: the
/// top-level upstream and its fallbacks when it is in service, otherwise the
/// `upstreams` entries and theirs.
fn urls_in_service(config: &Config) -> Vec<&Url> {
    if config.serves_top_level_upstream() {
        std::iter::once(&config.upstream_base_url)
            .chain(
                config
                    .fallback_upstreams
                    .iter()
                    .map(|fallback| &fallback.upstream_base_url),
            )
            .collect()
    } else {
        config
            .upstreams
            .iter()
            .flat_map(|upstream| {
                std::iter::once(&upstream.upstream_base_url).chain(
                    upstream
                        .fallback_upstreams
                        .iter()
                        .map(|fallback| &fallback.upstream_base_url),
                )
            })
            .collect()
    }
}

/// Every provider name the configuration assigns.
fn configured_names(config: &Config) -> HashSet<String> {
    let fallbacks = config.fallback_upstreams.iter().chain(
        config
            .upstreams
            .iter()
            .flat_map(|upstream| &upstream.fallback_upstreams),
    );
    config
        .upstreams
        .iter()
        .map(|upstream| upstream.name.clone())
        .chain(fallbacks.map(|fallback| fallback.name.clone()))
        .chain(
            config
                .model_routes
                .iter()
                .map(|route| format!("route-{}", route.name)),
        )
        .chain(std::iter::once("primary".to_string()))
        .collect()
}

/// Add one upstream per usable discovered server to the file configuration
/// `config`. Without `discovery.enabled` the configuration is returned
/// unchanged.
///
/// Each discovered upstream is appended to `upstreams` after the configured
/// ones, in [`LOAD_BALANCE_GROUP`], named after its instance, with the base URL
/// `<scheme>://<address>:<port><path>/v1`, the advertised native protocols, and
/// `discovery.api_key` when the server requires a key. Appending to `upstreams`
/// puts the gateway in routing mode, where `strict_routing` applies to
/// discovered upstreams as to configured ones.
///
/// An upstream whose instance name is already taken, by a configured provider
/// or by another discovered upstream, gets a suffix: the first eight
/// characters of the server's TXT `id`, then the whole `id`, then the lowest
/// free number from 2. A server without an `id` gets the number.
///
/// A discovered server at the host and port of a configured upstream that is
/// in service is left out. A route target is always in service. In a
/// configuration with `upstreams`, so are those entries and their fallbacks. In
/// a configuration without `upstreams`, the top-level upstream and its
/// fallbacks are in service only until an upstream is appended: when every
/// discovered server is at one of them or at a route target, nothing is
/// appended, and otherwise every discovered server that is not at a route
/// target becomes an upstream.
pub(crate) fn overlay(
    mut config: Config,
    servers: &[DiscoveredServer],
    host: &dyn Host,
) -> Overlay {
    let mut outcome = Outcome::default();
    if !config.discovery.enabled || servers.is_empty() {
        return Overlay { config, outcome };
    }
    fn skip(outcome: &mut Outcome, server: &DiscoveredServer, reason: SkipReason) {
        outcome.skipped.insert(
            server.fullname.clone(),
            Skipped {
                instance: server.instance.clone(),
                reason,
            },
        );
    }

    let local = host.local_addresses();
    let mut candidates: Vec<Candidate<'_>> = Vec::new();
    for server in servers {
        match candidate(server, &config.discovery, &local) {
            Ok(found)
                if candidates
                    .iter()
                    .any(|other| other.base_url == found.base_url) =>
            {
                skip(&mut outcome, server, SkipReason::Duplicate);
            }
            Ok(found) => candidates.push(found),
            Err(reason) => skip(&mut outcome, server, reason),
        }
    }
    if candidates.is_empty() {
        return Overlay { config, outcome };
    }

    let endpoints = |urls: Vec<&Url>| -> Vec<ConfiguredEndpoint> {
        urls.into_iter()
            .filter_map(|base_url| ConfiguredEndpoint::new(base_url, &local, host))
            .collect()
    };
    let providers = endpoints(urls_in_service(&config));
    let routes = endpoints(
        config
            .model_routes
            .iter()
            .map(|route| &route.upstream_base_url)
            .collect(),
    );
    let is_at = |endpoints: &[ConfiguredEndpoint], candidate: &Candidate<'_>| {
        endpoints.iter().any(|endpoint| endpoint.is(candidate))
    };
    // Appending an upstream takes the top-level upstream and its fallbacks out
    // of service, so a server at one of them then becomes an upstream as well.
    outcome.replaces_top_level = config.serves_top_level_upstream()
        && !candidates
            .iter()
            .all(|candidate| is_at(&providers, candidate) || is_at(&routes, candidate));
    let replaces_top_level = outcome.replaces_top_level;
    candidates.retain(|candidate| {
        let configured =
            is_at(&routes, candidate) || (!replaces_top_level && is_at(&providers, candidate));
        if configured {
            skip(&mut outcome, candidate.server, SkipReason::Configured);
        }
        !configured
    });

    let mut names = configured_names(&config);
    for Candidate {
        server, base_url, ..
    } in candidates
    {
        let instance = if server.instance.is_empty() {
            UNNAMED_INSTANCE
        } else {
            server.instance.as_str()
        };
        let mut name = instance.to_string();
        if let Some(id) = &server.id {
            if names.contains(&name) {
                name = format!("{instance}-{}", id.get(..8).unwrap_or(id));
            }
            if names.contains(&name) {
                name = format!("{instance}-{id}");
            }
        }
        let mut number = 2;
        while names.contains(&name) {
            name = format!("{instance}-{number}");
            number += 1;
        }
        names.insert(name.clone());
        config.discovery.discovered.insert(name.clone());
        config.upstreams.push(UpstreamConfig {
            name: name.clone(),
            load_balance_group: Some(LOAD_BALANCE_GROUP.to_string()),
            upstream_base_url: base_url.clone(),
            upstream_api_key: config
                .discovery
                .api_key
                .clone()
                .filter(|_| server.requires_key),
            upstream_model: None,
            upstream_chat_kwargs: serde_json::Map::new(),
            // Like a model route's upstream, a discovered one writes the
            // top-level request log.
            upstream_request_log_path: config.upstream_request_log_path.clone(),
            native_apis: server.native_apis.clone(),
            fallback_upstreams: Vec::new(),
        });
        outcome.upstreams.push(DiscoveredUpstream {
            name,
            instance: server.instance.clone(),
            base_url,
            native_apis: server.native_apis.clone(),
            keyed: server.requires_key,
        });
    }
    Overlay { config, outcome }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppOptions;
    use crate::build_app_generation;
    use crate::config::PersistedConfig;
    use crate::upstream::ModelList;
    use crate::upstream::ProbeOutcome;
    use mdns_sd::ServiceInfo;
    use pretty_assertions::assert_eq;
    use serde_json::Value;
    use serde_json::json;
    use std::collections::HashMap;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::UnboundedReceiverStream;

    const ID_A: &str = "a1b2c3d4e5f60718";
    const ID_B: &str = "b2c3d4e5f6071829";
    const ID_C: &str = "c3d4e5f60718293a";

    fn ip(address: &str) -> IpAddr {
        address.parse().unwrap()
    }

    /// A resolved instance with the TXT record a Flare server advertises: a
    /// plain HTTP listener mounted at `/` that speaks every protocol and
    /// requires no key.
    fn instance(name: &str, id: &str, addresses: &[&str], port: u16) -> ResolvedInstance {
        ResolvedInstance {
            fullname: format!("{name}.{SERVICE_TYPE}"),
            port,
            addresses: addresses.iter().map(|address| ip(address)).collect(),
            txt: [
                ("txtvers", "1"),
                ("path", "/"),
                ("tls", "0"),
                ("auth", "0"),
                (
                    "protocols",
                    "chat-completions,responses,messages,completions,count-tokens",
                ),
                ("product", "flare"),
                ("id", id),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
        }
    }

    /// `instance` with one TXT entry replaced, or removed when `value` is `None`.
    fn with_txt(
        mut instance: ResolvedInstance,
        key: &str,
        value: Option<&str>,
    ) -> ResolvedInstance {
        match value {
            Some(value) => instance.txt.insert(key.to_string(), value.to_string()),
            None => instance.txt.remove(key),
        };
        instance
    }

    fn server(name: &str, id: &str, addresses: &[&str], port: u16) -> DiscoveredServer {
        DiscoveredServer::from_instance(&instance(name, id, addresses, port)).unwrap()
    }

    fn fullname(name: &str) -> String {
        format!("{name}.{SERVICE_TYPE}")
    }

    fn config(value: Value) -> Config {
        let persisted: PersistedConfig = serde_json::from_value(value).unwrap();
        Config::from_persisted(&persisted).unwrap()
    }

    /// A machine with loopback, the LAN address 192.168.1.10/24, the container
    /// bridge address 172.17.0.1/16 and the given host names.
    struct FakeHost(HashMap<&'static str, Vec<IpAddr>>);

    impl FakeHost {
        fn new() -> Self {
            Self(HashMap::new())
        }

        fn with_name(mut self, name: &'static str, address: &str) -> Self {
            self.0.entry(name).or_default().push(ip(address));
            self
        }
    }

    impl Host for FakeHost {
        fn local_addresses(&self) -> Vec<LocalAddress> {
            [
                ("127.0.0.1", "127.0.0.0/8"),
                ("192.168.1.10", "192.168.1.0/24"),
                ("172.17.0.1", "172.17.0.0/16"),
            ]
            .into_iter()
            .map(|(address, network)| LocalAddress {
                address: ip(address),
                network: network.parse().unwrap(),
            })
            .collect()
        }

        fn resolve(&self, name: &str) -> Vec<IpAddr> {
            self.0.get(name).cloned().unwrap_or_default()
        }
    }

    fn upstream_urls(config: &Config) -> Vec<(&str, &str)> {
        config
            .upstreams
            .iter()
            .map(|upstream| (upstream.name.as_str(), upstream.upstream_base_url.as_str()))
            .collect()
    }

    /// The instance names of the servers left out, with the reasons.
    fn skip_reasons(outcome: &Outcome) -> Vec<(&str, &SkipReason)> {
        outcome
            .skipped
            .values()
            .map(|skipped| (skipped.instance.as_str(), &skipped.reason))
            .collect()
    }

    fn instances(servers: &[DiscoveredServer]) -> Vec<&str> {
        servers
            .iter()
            .map(|server| server.instance.as_str())
            .collect()
    }

    #[test]
    fn networks_parse_from_cidr_notation_and_contain_their_addresses() {
        let network: IpNetwork = "192.168.1.77/24".parse().unwrap();
        assert_eq!(network.to_string(), "192.168.1.0/24");
        assert!(network.contains(ip("192.168.1.200")));
        assert!(network.contains(ip("::ffff:192.168.1.200")));
        assert!(!network.contains(ip("192.168.2.1")));
        assert!(!network.contains(ip("fd00::1")));

        let host: IpNetwork = " 10.0.0.5 ".parse().unwrap();
        assert_eq!(host.to_string(), "10.0.0.5/32");
        assert!(host.contains(ip("10.0.0.5")));
        assert!(!host.contains(ip("10.0.0.6")));

        let v6: IpNetwork = "fd00:1::/32".parse().unwrap();
        assert!(v6.contains(ip("fd00:1:2::3")));
        assert!(!v6.contains(ip("fd00:2::1")));
        assert!(!v6.contains(ip("10.0.0.5")));

        let every_v4: IpNetwork = "0.0.0.0/0".parse().unwrap();
        assert!(every_v4.contains(ip("203.0.113.9")));
        assert!(!every_v4.contains(ip("fd00::1")));

        for invalid in [
            "",
            "lan",
            "192.168.1.0/33",
            "192.168.1.0/x",
            "192.168.1.0/24/1",
            "fd00::/129",
        ] {
            assert!(invalid.parse::<IpNetwork>().is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn the_registry_adds_updates_and_removes_servers_by_full_name() {
        let mut registry = Registry::default();
        let first = instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000);
        assert!(registry.apply(DiscoveryEvent::Resolved(first.clone())));
        assert!(!registry.apply(DiscoveryEvent::Resolved(first)));
        assert_eq!(
            registry.snapshot(),
            [server("maxwell:8000", ID_A, &["192.168.1.20"], 8000)]
        );

        // A changed record under the same full name describes the same server,
        // whatever the letter case of the name.
        let moved = instance("Maxwell:8000", ID_A, &["192.168.1.21", "fd00::21"], 8000);
        assert!(registry.apply(DiscoveryEvent::Resolved(moved)));
        let servers = registry.snapshot();
        assert_eq!(instances(&servers), ["Maxwell:8000"]);
        assert_eq!(servers[0].addresses, [ip("192.168.1.21"), ip("fd00::21")]);

        // A server without an id is identified the same way.
        let unnamed = || {
            with_txt(
                instance("faraday:8000", ID_B, &["192.168.1.30"], 8000),
                "id",
                None,
            )
        };
        assert!(registry.apply(DiscoveryEvent::Resolved(unnamed())));
        assert!(!registry.apply(DiscoveryEvent::Resolved(unnamed())));
        assert_eq!(
            instances(&registry.snapshot()),
            ["faraday:8000", "Maxwell:8000"]
        );

        assert!(!registry.apply(DiscoveryEvent::Removed(fullname("lorentz:8000"))));
        assert!(registry.apply(DiscoveryEvent::Removed(
            fullname("maxwell:8000").to_ascii_uppercase()
        )));
        assert!(registry.apply(DiscoveryEvent::Removed(fullname("faraday:8000"))));
        assert_eq!(registry.snapshot(), []);
    }

    #[test]
    fn a_record_with_another_id_under_the_same_full_name_is_a_change() {
        let mut registry = Registry::default();
        let start = |id: Option<&str>| {
            DiscoveryEvent::Resolved(with_txt(
                instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000),
                "id",
                id,
            ))
        };
        let ids = |registry: &Registry| -> Vec<Option<String>> {
            registry
                .snapshot()
                .into_iter()
                .map(|server| server.id)
                .collect()
        };
        assert!(registry.apply(start(Some(ID_A))));
        // The server restarted: one entry, with the id of the later start.
        assert!(registry.apply(start(Some(ID_B))));
        assert_eq!(ids(&registry), [Some(ID_B.to_string())]);
        assert!(!registry.apply(start(Some(ID_B))));
        // Losing and gaining the id are changes of the same entry too.
        assert!(registry.apply(start(None)));
        assert_eq!(ids(&registry), [None]);
        assert!(registry.apply(start(Some("8F3B"))));
        assert_eq!(ids(&registry), [Some("8F3B".to_string())]);
    }

    #[test]
    fn two_instances_that_share_an_id_are_two_servers() {
        let mut registry = Registry::default();
        for (name, address) in [
            ("maxwell:8317", "192.168.1.20"),
            ("faraday:8317", "192.168.1.30"),
        ] {
            assert!(registry.apply(DiscoveryEvent::Resolved(instance(
                name,
                "8F3B",
                &[address],
                8317,
            ))));
        }
        let servers = registry.snapshot();
        assert_eq!(instances(&servers), ["faraday:8317", "maxwell:8317"]);

        let file = config(json!({"discovery": {"enabled": true}, "upstreams": [
            {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
        ]}));
        let overlay = overlay(file, &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&overlay.config)[1..],
            [
                ("faraday:8317", "http://192.168.1.30:8317/v1"),
                ("maxwell:8317", "http://192.168.1.20:8317/v1"),
            ]
        );
        assert_eq!(overlay.outcome.skipped, BTreeMap::new());

        // Removing one leaves the other.
        assert!(registry.apply(DiscoveryEvent::Removed(fullname("maxwell:8317"))));
        assert_eq!(instances(&registry.snapshot()), ["faraday:8317"]);
    }

    #[test]
    fn a_renamed_server_is_one_upstream_while_both_names_are_cached() {
        let mut registry = Registry::default();
        assert!(registry.apply(DiscoveryEvent::Resolved(instance(
            "maxwell:8000",
            ID_A,
            &["192.168.1.20"],
            8000,
        ))));
        // Conflict resolution renamed the instance, and the records of the
        // earlier name have not expired.
        assert!(registry.apply(DiscoveryEvent::Resolved(instance(
            "maxwell:8000 (2)",
            ID_A,
            &["192.168.1.20"],
            8000,
        ))));
        let servers = registry.snapshot();
        assert_eq!(instances(&servers), ["maxwell:8000 (2)", "maxwell:8000"]);

        let file = || {
            config(json!({"discovery": {"enabled": true}, "upstreams": [
                {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
            ]}))
        };
        // The first of the two in full-name order is the upstream.
        let both = overlay(file(), &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&both.config)[1..],
            [("maxwell:8000 (2)", "http://192.168.1.20:8000/v1")]
        );
        assert_eq!(
            skip_reasons(&both.outcome),
            [("maxwell:8000", &SkipReason::Duplicate)]
        );

        assert!(registry.apply(DiscoveryEvent::Removed(fullname("maxwell:8000"))));
        let renamed = overlay(file(), &registry.snapshot(), &FakeHost::new());
        assert_eq!(
            upstream_urls(&renamed.config)[1..],
            [("maxwell:8000 (2)", "http://192.168.1.20:8000/v1")]
        );
        assert_eq!(renamed.outcome.skipped, BTreeMap::new());
    }

    #[test]
    fn an_id_is_any_printable_ascii_and_an_invalid_one_counts_as_absent() {
        let id_of = |id: Option<&str>| {
            DiscoveredServer::from_instance(&with_txt(
                instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000),
                "id",
                id,
            ))
            .expect("no id value makes an advertisement invalid")
            .id
        };
        for id in ["8F3B", "a", "CPA 8F3B", ID_A, "a1b2c3d4e5f6071829303132"] {
            assert_eq!(id_of(Some(id)).as_deref(), Some(id));
        }
        for id in [
            None,
            Some(""),
            Some("8F\u{7f}3B"),
            Some("8F\t3B"),
            Some("caf\u{e9}"),
        ] {
            assert_eq!(id_of(id), None, "{id:?}");
        }
    }

    #[test]
    fn records_with_bad_or_missing_required_fields_are_ignored() {
        let valid = || instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000);
        let mut rejected = vec![
            with_txt(valid(), "txtvers", None),
            with_txt(valid(), "txtvers", Some("")),
            with_txt(valid(), "txtvers", Some("2")),
            with_txt(valid(), "txtvers", Some("1.0")),
            with_txt(valid(), "path", None),
            // Neither required flag has a default.
            with_txt(valid(), "tls", None),
            with_txt(valid(), "tls", Some("")),
            with_txt(valid(), "tls", Some("2")),
            with_txt(valid(), "tls", Some("true")),
            with_txt(valid(), "auth", None),
            with_txt(valid(), "auth", Some("")),
            with_txt(valid(), "auth", Some("2")),
            with_txt(valid(), "auth", Some("false")),
            ResolvedInstance { port: 0, ..valid() },
        ];
        for path in [
            "",
            "ai",
            "v1/",
            "//",
            "//ai",
            "//host/ai",
            "http://host/ai",
            "/http://host",
            "/ai?key=1",
            "/ai#models",
            "/ai\\v1",
            "/ai gateway",
            "/ai\tgateway",
            "/ai\u{7f}",
            "/caf\u{e9}",
            "/ai/",
            "/ai//v1",
            "/.",
            "/..",
            "/ai/./v1",
            "/ai/../v1",
            "/ai%2Fv1",
        ] {
            rejected.push(with_txt(valid(), "path", Some(path)));
        }
        for record in rejected {
            let mut registry = Registry::default();
            assert!(
                !registry.apply(DiscoveryEvent::Resolved(record.clone())),
                "{record:?}"
            );
            assert_eq!(registry.snapshot(), [], "{record:?}");

            // A record that turns invalid withdraws the server it described.
            assert!(registry.apply(DiscoveryEvent::Resolved(valid())));
            assert!(registry.apply(DiscoveryEvent::Resolved(record.clone())));
            assert_eq!(registry.snapshot(), [], "{record:?}");
        }
    }

    #[test]
    fn a_valid_record_is_read_by_case_insensitive_key_and_optional_keys_may_be_absent() {
        let valid = || instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000);
        let parse = |record: ResolvedInstance| {
            DiscoveredServer::from_instance(&record).expect("the advertisement is valid")
        };

        let flare = parse(valid());
        assert_eq!(flare.id.as_deref(), Some(ID_A));
        assert_eq!(flare.instance, "maxwell:8000");
        assert_eq!(flare.port, 8000);
        assert_eq!(flare.path, "/");
        assert!(!flare.tls);
        assert!(!flare.requires_key);
        assert_eq!(
            flare.native_apis,
            [NativeApi::Chat, NativeApi::Responses, NativeApi::Messages]
        );

        let mut upper = valid();
        upper.txt = upper
            .txt
            .into_iter()
            .map(|(key, value)| (key.to_ascii_uppercase(), value))
            .collect();
        assert_eq!(parse(upper), flare);

        // Only the four required keys.
        let mut sparse = valid();
        sparse
            .txt
            .retain(|key, _| matches!(key.as_str(), "txtvers" | "path" | "tls" | "auth"));
        let sparse = parse(sparse);
        assert_eq!(sparse.id, None);
        assert_eq!(sparse.native_apis, []);

        // Keys the gateway does not read change nothing.
        let extra = with_txt(valid(), "auth_type", Some("api_key,oauth"));
        let extra = with_txt(extra, "role", Some("standalone"));
        let extra = with_txt(extra, "product", Some("cliproxyapi"));
        let extra = with_txt(extra, "model", Some("model-a"));
        assert_eq!(parse(extra), flare);

        assert!(parse(with_txt(valid(), "tls", Some("1"))).tls);
        assert!(parse(with_txt(valid(), "auth", Some("1"))).requires_key);
        for path in ["/", "/ai", "/ai/gateway", "/a.b/c-d_e~f"] {
            assert_eq!(parse(with_txt(valid(), "path", Some(path))).path, path);
        }
    }

    #[test]
    fn only_the_three_client_protocols_are_taken_from_the_protocols_list() {
        let apis = |protocols: Option<&str>| {
            DiscoveredServer::from_instance(&with_txt(
                instance("maxwell:8000", ID_A, &["192.168.1.20"], 8000),
                "protocols",
                protocols,
            ))
            .expect("no protocols value makes an advertisement invalid")
            .native_apis
        };
        assert_eq!(apis(None), []);
        assert_eq!(apis(Some("")), []);
        assert_eq!(apis(Some("completions,count-tokens")), []);
        assert_eq!(
            apis(Some(
                "messages,generate-content,chat-completions,responses-ws,grpc,messages"
            )),
            [NativeApi::Messages, NativeApi::Chat]
        );
        assert_eq!(apis(Some("responses")), [NativeApi::Responses]);
        // A token is matched whole and in the letter case the profile defines.
        assert_eq!(apis(Some("chat,Messages, responses,chat_completions")), []);
    }

    #[test]
    fn the_base_url_is_scheme_address_port_mount_prefix_and_v1() {
        let base_url = |txt: &[(&str, &str)], address: &str, port: u16| {
            let mut record = instance("maxwell:8000", ID_A, &[address], port);
            for (key, value) in txt {
                record = with_txt(record, key, Some(value));
            }
            DiscoveredServer::from_instance(&record)
                .unwrap()
                .base_url(ip(address))
                .unwrap()
                .to_string()
        };
        assert_eq!(
            base_url(&[], "192.168.1.20", 8000),
            "http://192.168.1.20:8000/v1"
        );
        assert_eq!(
            base_url(&[("path", "/ai")], "192.168.1.20", 8000),
            "http://192.168.1.20:8000/ai/v1"
        );
        assert_eq!(
            base_url(&[("path", "/ai/gateway")], "fd00::20", 8317),
            "http://[fd00::20]:8317/ai/gateway/v1"
        );
        assert_eq!(
            base_url(&[("tls", "1")], "192.168.1.20", 8443),
            "https://192.168.1.20:8443/v1"
        );
        assert_eq!(
            base_url(&[("tls", "1"), ("path", "/ai")], "fd00::20", 8443),
            "https://[fd00::20]:8443/ai/v1"
        );
    }

    #[test]
    fn the_mdns_source_drops_loopback_addresses() {
        let addresses = [
            "127.0.0.1",
            "192.168.1.20",
            "127.8.8.8",
            "::1",
            "fd00::20",
            "::ffff:127.0.0.1",
            "fe80::1",
        ];
        assert_eq!(
            without_loopback(addresses.into_iter().map(ip)),
            [ip("192.168.1.20"), ip("fd00::20"), ip("fe80::1")]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_browser_publishes_a_burst_of_events_once_after_the_debounce() {
        let (events, stream) = mpsc::unbounded_channel();
        let mut browser = spawn_browser(Box::pin(UnboundedReceiverStream::new(stream)));
        let names = |browser: &mut Browser| -> Vec<String> {
            browser
                .servers
                .borrow_and_update()
                .iter()
                .map(|server| server.instance.clone())
                .collect()
        };
        let resolved = |name: &str, id: &str, address: &str| {
            DiscoveryEvent::Resolved(instance(name, id, &[address], 8000))
        };

        events
            .send(resolved("maxwell:8000", ID_A, "192.168.1.20"))
            .unwrap();
        events
            .send(resolved("faraday:8000", ID_B, "192.168.1.30"))
            .unwrap();
        tokio::time::sleep(DEBOUNCE - Duration::from_millis(1)).await;
        assert!(!browser.servers.has_changed().unwrap());
        // A change inside the window is part of the same publication.
        events
            .send(DiscoveryEvent::Removed(fullname("maxwell:8000")))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(2)).await;
        assert!(browser.servers.has_changed().unwrap());
        assert_eq!(names(&mut browser), ["faraday:8000"]);
        tokio::time::sleep(DEBOUNCE * 2).await;
        assert!(!browser.servers.has_changed().unwrap());

        // A server that comes and goes within one window is never published.
        events
            .send(resolved("lorentz:8000", ID_C, "192.168.1.40"))
            .unwrap();
        events
            .send(DiscoveryEvent::Removed(fullname("lorentz:8000")))
            .unwrap();
        tokio::time::sleep(DEBOUNCE * 2).await;
        assert!(!browser.servers.has_changed().unwrap());

        events
            .send(DiscoveryEvent::Removed(fullname("faraday:8000")))
            .unwrap();
        tokio::time::sleep(DEBOUNCE + Duration::from_millis(1)).await;
        assert!(browser.servers.has_changed().unwrap());
        assert_eq!(names(&mut browser), Vec::<String>::new());
    }

    #[test]
    fn an_ipv4_address_is_preferred_and_a_local_network_breaks_ties() {
        let local = FakeHost::new().local_addresses();
        let choose = |addresses: &[&str]| {
            let addresses: Vec<IpAddr> = addresses.iter().map(|address| ip(address)).collect();
            choose_address(&addresses, &local)
        };
        assert_eq!(
            choose(&["fd00::5", "10.9.9.9", "192.168.1.20"]),
            Some(ip("192.168.1.20"))
        );
        assert_eq!(choose(&["fd00::5", "10.9.9.9"]), Some(ip("10.9.9.9")));
        assert_eq!(choose(&["10.9.9.9", "10.1.1.1"]), Some(ip("10.1.1.1")));
        assert_eq!(choose(&["fe80::1", "fd00::5"]), Some(ip("fd00::5")));
        assert_eq!(
            choose(&["::ffff:192.168.1.20", "fd00::5"]),
            Some(ip("192.168.1.20"))
        );
        // A link-local IPv6 address needs a zone, which a base URL cannot name.
        assert_eq!(choose(&["fe80::1"]), None);
        assert_eq!(choose(&[]), None);

        // A server on another machine advertises a bridge address this machine
        // holds too, and an IPv4 link-local address; neither leads to it.
        assert_eq!(
            choose(&["169.254.7.7", "172.17.0.1", "192.168.1.30"]),
            Some(ip("192.168.1.30"))
        );
        assert_eq!(
            choose(&["169.254.7.7", "172.17.0.1", "fd00::5"]),
            Some(ip("fd00::5"))
        );
        assert_eq!(
            choose(&["169.254.7.7", "172.17.0.1"]),
            Some(ip("169.254.7.7"))
        );
        // A server on this machine advertises only this machine's addresses.
        assert_eq!(
            choose(&["172.17.0.1", "192.168.1.10"]),
            Some(ip("172.17.0.1"))
        );
        assert_eq!(choose(&["127.0.0.1"]), Some(ip("127.0.0.1")));

        let file = config(json!({"discovery": {"enabled": true}, "upstreams": [
            {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
        ]}));
        let servers = [
            server("faraday:8000", ID_A, &["fd00::5", "192.168.1.30"], 8000),
            server("lorentz:9000", ID_B, &["fe80::7", "fd00::7"], 9000),
            server("maxwell:8000", ID_C, &["fe80::9"], 8000),
        ];
        let overlay = overlay(file, &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&overlay.config),
            [
                ("configured", "http://192.168.1.2:8000/v1"),
                ("faraday:8000", "http://192.168.1.30:8000/v1"),
                ("lorentz:9000", "http://[fd00::7]:9000/v1"),
            ]
        );
        assert_eq!(
            skip_reasons(&overlay.outcome),
            [("maxwell:8000", &SkipReason::NoUsableAddress)]
        );
    }

    #[test]
    fn allow_selects_among_the_addresses_a_server_advertises() {
        let file = |allow: Value| {
            config(
                json!({"discovery": {"enabled": true, "allow": allow}, "upstreams": [
                    {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
                ]}),
            )
        };
        let servers = [
            server("faraday:8000", ID_A, &["10.0.0.5"], 8000),
            server("lorentz:8000", ID_B, &["10.9.9.9", "192.168.1.40"], 8000),
            // The IPv4 address is preferred, but only the IPv6 one is allowed.
            server("maxwell:8000", ID_C, &["10.0.0.7", "fd00::7"], 8000),
        ];
        let overlay_for = |allow: Value| overlay(file(allow), &servers, &FakeHost::new());

        let filtered = overlay_for(json!(["192.168.1.0/24", "fd00::/8"]));
        assert_eq!(
            upstream_urls(&filtered.config)[1..],
            [
                ("lorentz:8000", "http://192.168.1.40:8000/v1"),
                ("maxwell:8000", "http://[fd00::7]:8000/v1"),
            ]
        );
        assert_eq!(
            skip_reasons(&filtered.outcome),
            [("faraday:8000", &SkipReason::NotAllowed(ip("10.0.0.5")))]
        );

        assert_eq!(upstream_urls(&overlay_for(json!([])).config).len(), 1);
        assert_eq!(upstream_urls(&overlay_for(Value::Null).config).len(), 4);
    }

    #[test]
    fn a_server_requiring_a_key_is_used_only_with_a_configured_key() {
        let file = |discovery: Value| {
            config(json!({"discovery": discovery, "upstreams": [
                {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
            ]}))
        };
        let keyed = DiscoveredServer::from_instance(&with_txt(
            instance("faraday:8000", ID_A, &["192.168.1.30"], 8000),
            "auth",
            Some("1"),
        ))
        .unwrap();
        let servers = [keyed, server("maxwell:8000", ID_B, &["192.168.1.20"], 8000)];

        let without_key = overlay(file(json!({"enabled": true})), &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&without_key.config)[1..],
            [("maxwell:8000", "http://192.168.1.20:8000/v1")]
        );
        assert_eq!(
            skip_reasons(&without_key.outcome),
            [("faraday:8000", &SkipReason::KeyRequired)]
        );

        let with_key = overlay(
            file(json!({"enabled": true, "api_key": "discovery-key"})),
            &servers,
            &FakeHost::new(),
        );
        let keys: Vec<(&str, Option<&str>)> = with_key
            .config
            .upstreams
            .iter()
            .map(|upstream| (upstream.name.as_str(), upstream.upstream_api_key.as_deref()))
            .collect();
        assert_eq!(
            keys,
            [
                ("configured", None),
                ("faraday:8000", Some("discovery-key")),
                ("maxwell:8000", None),
            ]
        );
        assert_eq!(with_key.outcome.skipped, BTreeMap::new());
    }

    #[test]
    fn discovered_upstreams_carry_the_advertised_protocols_in_one_balance_group() {
        let file = config(json!({
            "discovery": {"enabled": true},
            "strict_routing": true,
            "upstream_request_log_path": "/var/log/llmconduit/upstream.jsonl",
            "upstreams": [{
                "name": "configured",
                "upstream_base_url": "http://192.168.1.2:8000/v1",
                "load_balance_group": "manual",
            }],
        }));
        let servers = [
            DiscoveredServer::from_instance(&with_txt(
                instance("faraday:8000", ID_A, &["192.168.1.30"], 8000),
                "protocols",
                Some("chat-completions,messages"),
            ))
            .unwrap(),
            DiscoveredServer::from_instance(&with_txt(
                with_txt(
                    instance("maxwell:8000", ID_B, &["192.168.1.20"], 8443),
                    "path",
                    Some("/ai"),
                ),
                "tls",
                Some("1"),
            ))
            .unwrap(),
        ];
        let overlay = overlay(file, &servers, &FakeHost::new());
        let config = &overlay.config;
        assert!(config.strict_routing);
        assert_eq!(
            upstream_urls(config),
            [
                ("configured", "http://192.168.1.2:8000/v1"),
                ("faraday:8000", "http://192.168.1.30:8000/v1"),
                ("maxwell:8000", "https://192.168.1.20:8443/ai/v1"),
            ]
        );
        assert_eq!(
            config.upstreams[0].load_balance_group.as_deref(),
            Some("manual")
        );
        for discovered in &config.upstreams[1..] {
            assert_eq!(
                discovered.load_balance_group.as_deref(),
                Some(LOAD_BALANCE_GROUP)
            );
            assert_eq!(discovered.upstream_model, None);
            assert!(discovered.fallback_upstreams.is_empty());
            assert_eq!(
                discovered.upstream_request_log_path.as_deref(),
                Some(std::path::Path::new("/var/log/llmconduit/upstream.jsonl"))
            );
        }
        assert_eq!(
            config.upstreams[1].native_apis,
            [NativeApi::Chat, NativeApi::Messages]
        );
        assert_eq!(
            config.upstreams[2].native_apis,
            [NativeApi::Chat, NativeApi::Responses, NativeApi::Messages]
        );
        assert_eq!(
            config.discovery.discovered.iter().collect::<Vec<_>>(),
            ["faraday:8000", "maxwell:8000"]
        );
        assert_eq!(
            overlay.outcome.upstreams,
            [
                DiscoveredUpstream {
                    name: "faraday:8000".to_string(),
                    instance: "faraday:8000".to_string(),
                    base_url: Url::parse("http://192.168.1.30:8000/v1").unwrap(),
                    native_apis: vec![NativeApi::Chat, NativeApi::Messages],
                    keyed: false,
                },
                DiscoveredUpstream {
                    name: "maxwell:8000".to_string(),
                    instance: "maxwell:8000".to_string(),
                    base_url: Url::parse("https://192.168.1.20:8443/ai/v1").unwrap(),
                    native_apis: vec![NativeApi::Chat, NativeApi::Responses, NativeApi::Messages],
                    keyed: false,
                },
            ]
        );
        assert!(!overlay.outcome.replaces_top_level);
    }

    #[test]
    fn a_name_held_by_a_configured_upstream_gets_a_suffix_from_the_id() {
        let file = config(json!({"discovery": {"enabled": true}, "upstreams": [{
            "name": "maxwell:8000",
            "upstream_base_url": "http://192.168.1.2:8000/v1",
            "fallback_upstreams": [
                {"name": "faraday:8000", "upstream_base_url": "http://192.168.1.3:8000/v1"},
            ],
        }]}));
        let servers = [
            server("faraday:8000", ID_A, &["192.168.1.30"], 8000),
            server("lorentz:8000", ID_C, &["192.168.1.40"], 8000),
            server("maxwell:8000", ID_B, &["192.168.1.20"], 8000),
            // A second discovered server under a name already given out.
            server("lorentz:8000", ID_A, &["192.168.1.41"], 8000),
        ];
        let overlay = overlay(file, &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&overlay.config),
            [
                ("maxwell:8000", "http://192.168.1.2:8000/v1"),
                ("faraday:8000-a1b2c3d4", "http://192.168.1.30:8000/v1"),
                ("lorentz:8000", "http://192.168.1.40:8000/v1"),
                ("maxwell:8000-b2c3d4e5", "http://192.168.1.20:8000/v1"),
                ("lorentz:8000-a1b2c3d4", "http://192.168.1.41:8000/v1"),
            ]
        );
        assert_eq!(
            overlay
                .config
                .discovery
                .discovered
                .iter()
                .collect::<Vec<_>>(),
            [
                "faraday:8000-a1b2c3d4",
                "lorentz:8000",
                "lorentz:8000-a1b2c3d4",
                "maxwell:8000-b2c3d4e5",
            ]
        );
    }

    #[test]
    fn a_taken_name_gets_a_number_when_the_id_is_short_taken_or_absent() {
        let file = config(json!({"discovery": {"enabled": true}, "upstreams": [
            {"name": "maxwell:8000", "upstream_base_url": "http://192.168.1.2:8000/v1"},
            {"name": "faraday:8000", "upstream_base_url": "http://192.168.1.3:8000/v1"},
            {"name": "faraday:8000-8F3B", "upstream_base_url": "http://192.168.1.4:8000/v1"},
            {"name": "lorentz:8000", "upstream_base_url": "http://192.168.1.5:8000/v1"},
            {"name": "lorentz:8000-a1b2c3d4", "upstream_base_url": "http://192.168.1.6:8000/v1"},
            {"name": "planck:8000", "upstream_base_url": "http://192.168.1.7:8000/v1"},
        ]}));
        let with_id = |name: &str, id: Option<&str>, address: &str| {
            DiscoveredServer::from_instance(&with_txt(
                instance(name, ID_A, &[address], 8000),
                "id",
                id,
            ))
            .unwrap()
        };
        let servers = [
            // An id shorter than eight characters is the whole suffix.
            with_id("maxwell:8000", Some("8F3B"), "192.168.1.20"),
            with_id("maxwell:8000", Some("123456789"), "192.168.1.21"),
            // The short suffix is taken and the id has nothing more to add.
            with_id("faraday:8000", Some("8F3B"), "192.168.1.30"),
            // The short suffix is taken, so the whole id is used.
            with_id("lorentz:8000", Some(ID_A), "192.168.1.40"),
            // Without an id the suffix counts up from 2.
            with_id("planck:8000", None, "192.168.1.50"),
            with_id("planck:8000", None, "192.168.1.51"),
            // An empty instance name has a stand-in.
            with_id("", None, "192.168.1.60"),
            with_id("", Some("8F3B"), "192.168.1.61"),
        ];
        let overlay = overlay(file, &servers, &FakeHost::new());
        assert_eq!(
            upstream_urls(&overlay.config)[6..],
            [
                ("maxwell:8000-8F3B", "http://192.168.1.20:8000/v1"),
                ("maxwell:8000-12345678", "http://192.168.1.21:8000/v1"),
                ("faraday:8000-2", "http://192.168.1.30:8000/v1"),
                (
                    "lorentz:8000-a1b2c3d4e5f60718",
                    "http://192.168.1.40:8000/v1"
                ),
                ("planck:8000-2", "http://192.168.1.50:8000/v1"),
                ("planck:8000-3", "http://192.168.1.51:8000/v1"),
                ("ai-gateway", "http://192.168.1.60:8000/v1"),
                ("ai-gateway-8F3B", "http://192.168.1.61:8000/v1"),
            ]
        );
    }

    #[test]
    fn a_configured_upstream_at_the_same_host_and_port_wins() {
        let file = config(json!({
            "discovery": {"enabled": true},
            "upstreams": [
                {
                    "name": "by-address",
                    "upstream_base_url": "http://192.168.1.20:8000/v1",
                    "fallback_upstreams": [
                        {"name": "fallback", "upstream_base_url": "http://192.168.1.21:8000/v1"},
                    ],
                },
                {"name": "by-name", "upstream_base_url": "http://flare-c.lan:8000/v1"},
                {"name": "this-machine", "upstream_base_url": "http://localhost:9000/v1"},
                {"name": "this-address", "upstream_base_url": "http://192.168.1.10:9001/v1"},
                {"name": "default-port", "upstream_base_url": "http://192.168.1.24/v1"},
            ],
            "model_routes": {"claude-*": "http://192.168.1.23:8000/v1"},
        }));
        let host = FakeHost::new()
            .with_name("flare-c.lan", "192.168.1.22")
            .with_name("localhost", "127.0.0.1");
        let servers = [
            server("a:8000", "00000000000000a0", &["192.168.1.20"], 8000),
            server("b:8000", "00000000000000b0", &["192.168.1.21"], 8000),
            server(
                "c:8000",
                "00000000000000c0",
                &["fd00::22", "192.168.1.22"],
                8000,
            ),
            server("d:8000", "00000000000000d0", &["192.168.1.23"], 8000),
            // Servers on this machine advertise its interface addresses, which
            // the URLs of `this-machine` and `this-address` do not spell out.
            server(
                "e:9000",
                "00000000000000e0",
                &["172.17.0.1", "192.168.1.10"],
                9000,
            ),
            server(
                "e:9001",
                "00000000000000e1",
                &["172.17.0.1", "192.168.1.10"],
                9001,
            ),
            server("f:80", "00000000000000f0", &["192.168.1.24"], 80),
            // The same host on another port, and another host, are not configured.
            server("g:8001", "0000000000000001", &["192.168.1.20"], 8001),
            server("h:8000", "0000000000000002", &["192.168.1.25"], 8000),
            // A second advertisement of the endpoint already taken from `h`.
            server("i:8000", "0000000000000003", &["192.168.1.25"], 8000),
            // Another machine with the same bridge address as this one, on the
            // port of `this-machine`, is not this machine.
            server(
                "j:9000",
                "0000000000000004",
                &["172.17.0.1", "192.168.1.26"],
                9000,
            ),
        ];
        let overlay = overlay(file, &servers, &host);
        assert_eq!(
            upstream_urls(&overlay.config)[5..],
            [
                ("g:8001", "http://192.168.1.20:8001/v1"),
                ("h:8000", "http://192.168.1.25:8000/v1"),
                ("j:9000", "http://192.168.1.26:9000/v1"),
            ]
        );
        assert_eq!(
            skip_reasons(&overlay.outcome),
            [
                ("a:8000", &SkipReason::Configured),
                ("b:8000", &SkipReason::Configured),
                ("c:8000", &SkipReason::Configured),
                ("d:8000", &SkipReason::Configured),
                ("e:9000", &SkipReason::Configured),
                ("e:9001", &SkipReason::Configured),
                ("f:80", &SkipReason::Configured),
                ("i:8000", &SkipReason::Duplicate),
            ]
        );
    }

    #[test]
    fn discovered_servers_switch_a_single_upstream_configuration_to_routing_mode() {
        let file = || {
            config(json!({
                "discovery": {"enabled": true},
                "upstream_base_url": "http://192.168.1.20:8000/v1",
                "fallback_upstreams": [
                    {"name": "fallback", "upstream_base_url": "http://192.168.1.21:8000/v1"},
                ],
            }))
        };
        let at_top_level = server("maxwell:8000", ID_A, &["192.168.1.20"], 8000);
        let at_fallback = server("faraday:8000", ID_B, &["192.168.1.21"], 8000);
        let elsewhere = server("lorentz:8000", ID_C, &["192.168.1.40"], 8000);

        // Every discovered server is already configured: nothing changes.
        let unchanged = overlay(
            file(),
            &[at_top_level.clone(), at_fallback.clone()],
            &FakeHost::new(),
        );
        assert!(unchanged.config.upstreams.is_empty());
        assert!(unchanged.config.discovery.discovered.is_empty());
        assert!(!unchanged.outcome.replaces_top_level);
        assert_eq!(
            skip_reasons(&unchanged.outcome),
            [
                ("faraday:8000", &SkipReason::Configured),
                ("maxwell:8000", &SkipReason::Configured),
            ]
        );

        // One server elsewhere switches to routing mode, which takes the
        // top-level upstream out of service, so every server is an upstream.
        let routing = overlay(
            file(),
            &[at_top_level, at_fallback, elsewhere],
            &FakeHost::new(),
        );
        assert_eq!(
            upstream_urls(&routing.config),
            [
                ("maxwell:8000", "http://192.168.1.20:8000/v1"),
                ("faraday:8000", "http://192.168.1.21:8000/v1"),
                ("lorentz:8000", "http://192.168.1.40:8000/v1"),
            ]
        );
        assert!(routing.outcome.replaces_top_level);
        assert_eq!(routing.outcome.skipped, BTreeMap::new());

        // Without servers, and without `discovery.enabled`, the file
        // configuration is the effective one.
        let empty = overlay(file(), &[], &FakeHost::new());
        assert!(empty.config.upstreams.is_empty());
        let disabled = config(json!({"upstream_base_url": "http://192.168.1.20:8000/v1"}));
        let servers = [server("lorentz:8000", ID_C, &["192.168.1.40"], 8000)];
        let disabled = overlay(disabled, &servers, &FakeHost::new());
        assert!(disabled.config.upstreams.is_empty());
        assert_eq!(disabled.outcome, Outcome::default());
    }

    #[test]
    fn model_routes_keep_the_top_level_upstream_until_a_server_is_added() {
        let file = || {
            config(json!({
                "discovery": {"enabled": true},
                "upstream_base_url": "http://192.168.1.20:8000/v1",
                "fallback_upstreams": [
                    {"name": "fallback", "upstream_base_url": "http://192.168.1.21:8000/v1"},
                ],
                "model_routes": {"routed": "http://192.168.1.22:8000/v1"},
            }))
        };
        let at_top_level = server("maxwell:8000", ID_A, &["192.168.1.20"], 8000);
        let at_fallback = server("faraday:8000", ID_B, &["192.168.1.21"], 8000);
        let at_route = server("lorentz:8000", ID_C, &["192.168.1.22"], 8000);
        let elsewhere = server("planck:8000", "d4e5f60718293a4b", &["192.168.1.40"], 8000);

        // The top-level upstream, its fallback and the route target all serve,
        // so a server at any of them is already configured.
        let unchanged = overlay(
            file(),
            &[at_top_level.clone(), at_fallback.clone(), at_route.clone()],
            &FakeHost::new(),
        );
        assert!(unchanged.config.upstreams.is_empty());
        assert!(unchanged.config.serves_top_level_upstream());
        assert!(!unchanged.outcome.replaces_top_level);
        assert_eq!(
            skip_reasons(&unchanged.outcome),
            [
                ("faraday:8000", &SkipReason::Configured),
                ("lorentz:8000", &SkipReason::Configured),
                ("maxwell:8000", &SkipReason::Configured),
            ]
        );

        // A server elsewhere becomes an upstream, which takes the top-level
        // upstream and its fallback out of service: the servers at those two
        // become upstreams as well. The route target stays in service.
        let replaced = overlay(
            file(),
            &[at_top_level, at_fallback, at_route, elsewhere],
            &FakeHost::new(),
        );
        assert_eq!(
            upstream_urls(&replaced.config),
            [
                ("maxwell:8000", "http://192.168.1.20:8000/v1"),
                ("faraday:8000", "http://192.168.1.21:8000/v1"),
                ("planck:8000", "http://192.168.1.40:8000/v1"),
            ]
        );
        assert!(!replaced.config.serves_top_level_upstream());
        assert!(replaced.outcome.replaces_top_level);
        assert_eq!(
            skip_reasons(&replaced.outcome),
            [("lorentz:8000", &SkipReason::Configured)]
        );
    }

    async fn catalog_ids(gateway: &crate::engine::Gateway) -> Vec<String> {
        let Ok((_, body, _)) = gateway.list_models().await else {
            return Vec::new();
        };
        body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["id"].as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_discovered_upstream_leaves_the_catalog_after_thirty_unreachable_seconds() {
        let file = config(json!({"discovery": {"enabled": true}, "upstreams": [
            {"name": "configured", "upstream_base_url": "http://192.168.1.2:8000/v1"}
        ]}));
        let servers = [server("maxwell:8000", ID_A, &["192.168.1.20"], 8000)];
        let overlay = overlay(file, &servers, &FakeHost::new());
        let (_router, gateway) =
            build_app_generation(overlay.config, None, AppOptions::default(), None);
        let endpoint = |base_url: &str| {
            gateway
                .upstream_health()
                .endpoint(None, &Url::parse(base_url).unwrap(), None)
        };
        let models = |id: &str| {
            ProbeOutcome::Models(ModelList {
                body: json!({"object": "list", "data": [{"id": id}]}),
                etag: None,
            })
        };
        let configured = endpoint("http://192.168.1.2:8000/v1");
        let discovered = endpoint("http://192.168.1.20:8000/v1");
        configured.record_probe(models("model-a"));
        discovered.record_probe(models("model-b"));
        assert_eq!(catalog_ids(&gateway).await, ["model-a", "model-b"]);

        // Both keep their last good model list while briefly unreachable.
        configured.mark_unreachable("connection refused");
        discovered.mark_unreachable("connection refused");
        tokio::time::advance(UNREACHABLE_CATALOG_LIMIT - Duration::from_millis(1)).await;
        assert_eq!(catalog_ids(&gateway).await, ["model-a", "model-b"]);

        // Past the limit only the configured upstream's list is still served.
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(catalog_ids(&gateway).await, ["model-a"]);
        tokio::time::advance(Duration::from_secs(3600)).await;
        assert_eq!(catalog_ids(&gateway).await, ["model-a"]);

        // The first successful probe brings the discovered upstream back.
        discovered.record_probe(models("model-b"));
        assert_eq!(catalog_ids(&gateway).await, ["model-a", "model-b"]);
    }

    #[tokio::test]
    async fn the_mdns_browser_reports_a_registered_ai_gateway_service() {
        const TEST: &str = "the_mdns_browser_reports_a_registered_ai_gateway_service";
        let advertiser = match ServiceDaemon::new() {
            Ok(daemon) => MdnsDaemon(daemon),
            Err(error) => {
                eprintln!("NOT RUN: {TEST}: the mDNS daemon did not start: {error}");
                return;
            }
        };
        if joined_multicast_group(&advertiser.0).await != Some(true) {
            eprintln!("NOT RUN: {TEST}: no network interface joined the mDNS multicast group");
            return;
        }

        // The held listener reserves the port, and the random id makes the
        // instance and host names unique on the link.
        let listener = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let id = format!("{:016x}", uuid::Uuid::new_v4().as_u128() as u64);
        let name = format!("llmconduit-test-{id}:{port}");
        let host = format!("llmconduit-test-{id}.local.");
        let txt = [
            ("txtvers", "1"),
            ("path", "/"),
            ("tls", "0"),
            ("auth", "1"),
            ("protocols", "chat-completions,messages,count-tokens"),
            ("product", "llmconduit-test"),
            ("id", id.as_str()),
        ];
        let service = ServiceInfo::new(SERVICE_TYPE, &name, &host, (), port, &txt[..])
            .unwrap()
            .enable_addr_auto();
        let registered = service.get_fullname().to_string();
        advertiser.0.register(service).unwrap();

        let mut browser = spawn_browser(MdnsSource.browse().unwrap());
        let found = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                browser.servers.changed().await.unwrap();
                let servers = browser.servers.borrow_and_update().clone();
                if let Some(server) = servers
                    .iter()
                    .find(|server| server.fullname == registered.to_ascii_lowercase())
                {
                    break server.clone();
                }
            }
        })
        .await
        .expect("the browser reports the registered service within 15 seconds");
        assert_eq!(found.instance, name);
        assert_eq!(found.port, port);
        assert_eq!(found.native_apis, [NativeApi::Chat, NativeApi::Messages]);
        assert!(found.requires_key);
        assert!(!found.tls);
        assert_eq!(found.path, "/");
        assert!(!found.addresses.is_empty());
        assert!(found.addresses.iter().all(|address| !address.is_loopback()));

        // The goodbye removes the server.
        let _ = advertiser.0.unregister(&registered).unwrap();
        tokio::time::timeout(Duration::from_secs(15), async {
            while browser
                .servers
                .borrow_and_update()
                .iter()
                .any(|server| server.fullname == registered.to_ascii_lowercase())
            {
                browser.servers.changed().await.unwrap();
            }
        })
        .await
        .expect("the browser drops the unregistered service within 15 seconds");
    }
}
