//! Hop-by-hop header filter shared by both directions of a forwarded request.
//!
//! A request forwarded to an upstream drops hop-by-hop headers twice: from the
//! client's request (`upstream::should_proxy_request_header`) and from the
//! upstream's response (`http::should_proxy_response_header`). Both directions
//! use the one RFC 7230 §6.1 set defined here, so they cannot diverge. Each
//! direction adds its own filters at its call site: the request also drops
//! credential headers, `host` and `content-length`; the response drops
//! `content-length`.

use http::HeaderName;

/// `true` when `name` is one of the RFC 7230 §6.1 hop-by-hop headers, which a
/// proxy must not forward.
pub(crate) fn is_hop_by_hop_header(name: &HeaderName) -> bool {
    [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ]
    .iter()
    .any(|header| header_name_eq(name, header))
}

/// ASCII-case-insensitive compare of a header name against a lowercase literal.
pub(crate) fn header_name_eq(name: &HeaderName, other: &str) -> bool {
    name.as_str().eq_ignore_ascii_case(other)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full RFC 7230 §6.1 hop-by-hop set every proxy direction strips.
    const HOP_BY_HOP: [&str; 8] = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ];

    #[test]
    fn canonical_strips_full_hop_by_hop_set() {
        for header in HOP_BY_HOP {
            let name = HeaderName::from_bytes(header.as_bytes()).unwrap();
            assert!(
                is_hop_by_hop_header(&name),
                "{header} must be classified hop-by-hop",
            );
        }
    }

    #[test]
    fn canonical_is_ascii_case_insensitive() {
        let name = HeaderName::from_static("transfer-encoding");
        assert!(is_hop_by_hop_header(&name));
        // Mixed and upper-case spellings of the same header match.
        assert!(header_name_eq(&name, "Transfer-Encoding"));
        assert!(header_name_eq(&name, "TRANSFER-ENCODING"));
    }

    #[test]
    fn canonical_passes_representative_passthrough_header() {
        let name = HeaderName::from_static("content-type");
        assert!(!is_hop_by_hop_header(&name));
    }
}
