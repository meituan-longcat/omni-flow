use omni_flow_data_flow_v2::{service::{config::{ServiceConfig, TransportConfig}, server}, transfer_engine::Protocol, DataFlowError, Result};
use std::{env, fs::{self, File}, io::Read, net::{Ipv4Addr, Ipv6Addr}, path::Path};

struct ActiveRoceHca {
    device: String,
    rate_gbps: u64,
    ipv4_gids: Vec<(Ipv4Addr, u32)>,
}

fn parse_rate_gbps(raw: &str) -> u64 {
    raw.split_whitespace()
        .next()
        .and_then(|token| token.parse::<u64>().ok())
        .unwrap_or(0)
}

fn parse_peer_ipv4s(raw: Option<&str>) -> Vec<Ipv4Addr> {
    raw.into_iter()
        .flat_map(|text| text.split(','))
        .filter_map(|token| {
            token
                .trim()
                .trim_matches(|ch| ch == '[' || ch == ']')
                .parse::<Ipv4Addr>()
                .ok()
        })
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
        .collect()
}

fn collect_active_roce_v2_hcas(sysfs_root: &Path) -> Vec<ActiveRoceHca> {
    let Ok(read_dir) = fs::read_dir(sysfs_root) else {
        return Vec::new();
    };
    let mut devices = read_dir
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect::<Vec<_>>();
    devices.sort();
    let mut hcas = Vec::new();
    for device in devices {
        let ports_dir = sysfs_root.join(&device).join("ports");
        let Ok(ports) = fs::read_dir(&ports_dir) else { continue; };
        let mut rate_gbps = 0u64;
        let mut ipv4_gids: Vec<(Ipv4Addr, u32)> = Vec::new();
        for port in ports.filter_map(|entry| entry.ok()) {
            let port_path = port.path();
            let Ok(state) = fs::read_to_string(port_path.join("state")) else { continue; };
            if !state.trim().starts_with("4:") { continue; }
            if let Ok(rate_text) = fs::read_to_string(port_path.join("rate")) {
                rate_gbps = rate_gbps.max(parse_rate_gbps(&rate_text));
            }
            let Ok(gids) = fs::read_dir(port_path.join("gids")) else { continue; };
            for gid_entry in gids.filter_map(|entry| entry.ok()) {
                let Ok(gid_text) = fs::read_to_string(gid_entry.path()) else { continue; };
                let Ok(gid_v6) = gid_text.trim().parse::<Ipv6Addr>() else { continue; };
                let Some(ipv4) = gid_v6.to_ipv4_mapped() else { continue; };
                if ipv4.is_loopback() || ipv4.is_unspecified() { continue; }
                let Ok(gid_type) = fs::read_to_string(port_path.join("gid_attrs/types").join(gid_entry.file_name())) else { continue; };
                if gid_type.trim() == "RoCE v2" {
                    if let Some(idx) = gid_entry.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) {
                        ipv4_gids.push((ipv4, idx));
                    }
                }
            }
        }
        if !ipv4_gids.is_empty() {
            ipv4_gids.sort_unstable();
            ipv4_gids.dedup();
            hcas.push(ActiveRoceHca { device, rate_gbps, ipv4_gids });
        }
    }
    hcas
}

fn common_or_union_gids(per_hca_gids: &[Vec<u32>]) -> Vec<u32> {
    if per_hca_gids.is_empty() {
        return Vec::new();
    }
    let mut common: Vec<u32> = per_hca_gids[0].clone();
    for gids in &per_hca_gids[1..] {
        common.retain(|idx| gids.contains(idx));
    }
    if !common.is_empty() {
        common.sort_unstable();
        common.dedup();
        return common;
    }
    let mut union = Vec::new();
    for gids in per_hca_gids {
        union.extend_from_slice(gids);
    }
    union.sort_unstable();
    union.dedup();
    union
}

#[cfg(test)]
fn resolve_rdma_hca_and_gid(
    sysfs_root: &Path,
    host: &str,
    ib_device_override: Option<&str>,
    configured_gid: Option<&str>,
) -> (Option<String>, Option<String>) {
    resolve_rdma_hca_and_gid_with_peers(sysfs_root, host, ib_device_override, configured_gid, &[])
}

fn resolve_rdma_hca_and_gid_with_peers(
    sysfs_root: &Path,
    host: &str,
    ib_device_override: Option<&str>,
    configured_gid: Option<&str>,
    peer_ips: &[Ipv4Addr],
) -> (Option<String>, Option<String>) {
    let explicit_override = ib_device_override
        .map(str::trim)
        .filter(|val| !val.is_empty() && !val.eq_ignore_ascii_case("auto"))
        .map(ToString::to_string);
    let Ok(host_ipv4) = host.trim().trim_matches(|ch| ch == '[' || ch == ']').parse::<Ipv4Addr>() else {
        return (explicit_override, None);
    };
    if host_ipv4.is_loopback() || host_ipv4.is_unspecified() {
        return (explicit_override, None);
    }
    let hcas = collect_active_roce_v2_hcas(sysfs_root);
    let explicit_set: Option<std::collections::HashSet<&str>> = explicit_override
        .as_deref()
        .map(|raw| raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect());
    let mut matched = Vec::new();
    let mut per_hca_gids: Vec<Vec<u32>> = Vec::new();
    if let Some(set) = explicit_set.as_ref() {
        for hca in &hcas {
            if !set.contains(hca.device.as_str()) {
                continue;
            }
            let host_gids: Vec<u32> = hca
                .ipv4_gids
                .iter()
                .filter(|(ip, _)| *ip == host_ipv4)
                .map(|(_, idx)| *idx)
                .collect();
            let gids = if !host_gids.is_empty() {
                host_gids
            } else {
                hca.ipv4_gids.iter().map(|(_, idx)| *idx).collect()
            };
            if !gids.is_empty() {
                matched.push(hca.device.clone());
                per_hca_gids.push(gids);
            }
        }
    } else {
        let mut host_max_rate = 0u64;
        let mut host_matched = Vec::new();
        let mut host_per_hca_gids = Vec::new();
        let mut local_ips: std::collections::HashSet<Ipv4Addr> = std::collections::HashSet::new();
        local_ips.insert(host_ipv4);
        for hca in &hcas {
            for &(ip, _) in &hca.ipv4_gids {
                local_ips.insert(ip);
            }
            let gids: Vec<u32> = hca
                .ipv4_gids
                .iter()
                .filter(|(ip, _)| *ip == host_ipv4)
                .map(|(_, idx)| *idx)
                .collect();
            if !gids.is_empty() {
                host_max_rate = host_max_rate.max(hca.rate_gbps);
                host_matched.push(hca.device.clone());
                host_per_hca_gids.push(gids);
            }
        }
        let remote_peers: Vec<Ipv4Addr> = peer_ips
            .iter()
            .copied()
            .filter(|ip| !ip.is_loopback() && !ip.is_unspecified() && !local_ips.contains(ip))
            .collect();
        let mut best_fast_rate = host_max_rate;
        let mut fast_candidates: Vec<(&ActiveRoceHca, Vec<u32>)> = Vec::new();
        if !remote_peers.is_empty() {
            for hca in &hcas {
                if hca.rate_gbps <= host_max_rate || hca.rate_gbps == 0 {
                    continue;
                }
                let gids: Vec<u32> = hca
                    .ipv4_gids
                    .iter()
                    .filter(|(ip, _)| {
                        let prefix = &ip.octets()[..2];
                        remote_peers.iter().any(|peer| &peer.octets()[..2] == prefix)
                    })
                    .map(|(_, idx)| *idx)
                    .collect();
                if !gids.is_empty() {
                    best_fast_rate = best_fast_rate.max(hca.rate_gbps);
                    fast_candidates.push((hca, gids));
                }
            }
        }
        if best_fast_rate > host_max_rate {
            for (hca, gids) in fast_candidates {
                if hca.rate_gbps == best_fast_rate {
                    matched.push(hca.device.clone());
                    per_hca_gids.push(gids);
                }
            }
        } else {
            matched = host_matched;
            per_hca_gids = host_per_hca_gids;
        }
    }
    let filters = explicit_override.or_else(|| (!matched.is_empty()).then(|| matched.join(",")));
    let matched_gids = common_or_union_gids(&per_hca_gids);
    let configured_valid = configured_gid
        .map(str::trim)
        .and_then(|raw| raw.parse::<u32>().ok())
        .is_some_and(|idx| matched_gids.contains(&idx));
    let resolved_gid = if configured_valid {
        None
    } else {
        matched_gids.first().map(u32::to_string)
    };
    (filters, resolved_gid)
}

fn apply_rdma_transport_defaults(config: &ServiceConfig) {
    let TransportConfig::Mooncake { host, protocol: Protocol::Rdma, .. } = &config.transport else {
        return;
    };
    let ib_override = env::var("OMNI_FLOW_IB_DEVICE").ok();
    let configured_gid = env::var("MC_GID_INDEX").ok();
    let peer_ips = parse_peer_ipv4s(env::var("OMNI_FLOW_V2_REMOTE_PEER_IPS").ok().as_deref());
    let (filters, resolved_gid) = resolve_rdma_hca_and_gid_with_peers(
        Path::new("/sys/class/infiniband"),
        host,
        ib_override.as_deref(),
        configured_gid.as_deref(),
        &peer_ips,
    );
    if env::var_os("MC_TE_FILTERS").is_none_or(|val| val.is_empty()) {
        if let Some(filters) = filters {
            unsafe { env::set_var("MC_TE_FILTERS", filters); }
        }
    }
    if let Some(gid) = resolved_gid {
        unsafe { env::set_var("MC_GID_INDEX", gid); }
    }
    for (key, value) in [
        ("MC_PATH_ROUNDROBIN", "1"),
        ("MC_SLICE_SIZE", "1048576"),
        ("MC_NUM_QP_PER_EP", "4"),
    ] {
        if env::var_os(key).is_none() {
            unsafe { env::set_var(key, value); }
        }
    }
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or_else(|| DataFlowError::Invalid("usage: omni-data-flow-v2 <config.json>".into()))?;
    if args.next().is_some() { return Err(DataFlowError::Invalid("expected exactly one configuration file".into())); }
    let mut bytes = Vec::new();
    File::open(path)?.take(1024 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 { return Err(DataFlowError::Invalid("configuration file too large".into())); }
    let config: ServiceConfig = serde_json::from_slice(&bytes)?;
    apply_rdma_transport_defaults(&config);
    server::run(config)
}

#[cfg(test)]
mod tests {
    use super::{resolve_rdma_hca_and_gid, resolve_rdma_hca_and_gid_with_peers};
    use std::{fs, net::Ipv4Addr};

    fn write_port(root: &std::path::Path, dev: &str, state: &str, gid_idx: &str, gid: &str, gid_type: &str) {
        write_port_with_rate(root, dev, state, None, gid_idx, gid, gid_type);
    }

    fn write_port_with_rate(
        root: &std::path::Path,
        dev: &str,
        state: &str,
        rate: Option<&str>,
        gid_idx: &str,
        gid: &str,
        gid_type: &str,
    ) {
        let port = root.join(dev).join("ports/1");
        fs::create_dir_all(port.join("gids")).unwrap();
        fs::create_dir_all(port.join("gid_attrs/types")).unwrap();
        fs::write(port.join("state"), state).unwrap();
        if let Some(rate) = rate {
            fs::write(port.join("rate"), rate).unwrap();
        }
        fs::write(port.join("gids").join(gid_idx), gid).unwrap();
        fs::write(port.join("gid_attrs/types").join(gid_idx), gid_type).unwrap();
    }

    #[test]
    fn rdma_device_filters_match_active_roce_v2_hca_for_host_ip() {
        let tmp = tempfile::tempdir().unwrap();
        write_port(tmp.path(), "mlx5_0", "4: ACTIVE\n", "7", "0000:0000:0000:0000:0000:ffff:211d:0848\n", "RoCE v2\n");
        write_port(tmp.path(), "mlx5_2", "4: ACTIVE\n", "7", "0000:0000:0000:0000:0000:ffff:2121:89cd\n", "RoCE v2\n");
        write_port(tmp.path(), "mlx5_3", "4: ACTIVE\n", "7", "0000:0000:0000:0000:0000:ffff:2121:8aec\n", "RoCE v2\n");
        write_port(tmp.path(), "mlx5_4", "1: DOWN\n", "7", "0000:0000:0000:0000:0000:ffff:2121:8aec\n", "RoCE v2\n");
        write_port(tmp.path(), "mlx5_5", "4: ACTIVE\n", "6", "0000:0000:0000:0000:0000:ffff:2121:8aec\n", "IB/RoCE v1\n");
        write_port(tmp.path(), "mlx5_7", "4: ACTIVE\n", "11", "0000:0000:0000:0000:0000:ffff:211d:1586\n", "RoCE v2\n");

        assert_eq!(
            resolve_rdma_hca_and_gid(tmp.path(), "33.33.138.236", None, Some("7")),
            (Some("mlx5_3".into()), None)
        );
        assert_eq!(
            resolve_rdma_hca_and_gid(tmp.path(), "33.29.8.72", Some("auto"), None),
            (Some("mlx5_0".into()), Some("7".into()))
        );
        assert_eq!(
            resolve_rdma_hca_and_gid(tmp.path(), "33.33.138.236", Some("mlx5_2,mlx5_3"), Some("7")),
            (Some("mlx5_2,mlx5_3".into()), None)
        );
        assert_eq!(
            resolve_rdma_hca_and_gid(tmp.path(), "33.29.21.134", None, Some("7")),
            (Some("mlx5_7".into()), Some("11".into()))
        );
        assert_eq!(resolve_rdma_hca_and_gid(tmp.path(), "127.0.0.1", None, Some("7")), (None, None));
    }

    #[test]
    fn rdma_auto_prefers_highest_rate_peer_routable_roce_v2_hcas() {
        let tmp = tempfile::tempdir().unwrap();
        write_port_with_rate(
            tmp.path(),
            "mlx5_8",
            "4: ACTIVE\n",
            Some("100 Gb/sec (2X HDR)\n"),
            "7",
            "0000:0000:0000:0000:0000:ffff:0a0a:0001\n",
            "RoCE v2\n",
        );
        write_port_with_rate(
            tmp.path(),
            "mlx5_6",
            "4: ACTIVE\n",
            Some("400 Gb/sec (4X NDR)\n"),
            "7",
            "0000:0000:0000:0000:0000:ffff:0a14:0101\n",
            "RoCE v2\n",
        );
        write_port_with_rate(
            tmp.path(),
            "mlx5_9",
            "4: ACTIVE\n",
            Some("400 Gb/sec (4X NDR)\n"),
            "7",
            "0000:0000:0000:0000:0000:ffff:0a14:0102\n",
            "RoCE v2\n",
        );
        let peers_with_400g = vec![
            Ipv4Addr::new(10, 10, 0, 1),
            Ipv4Addr::new(10, 10, 0, 2),
            Ipv4Addr::new(10, 20, 1, 1),
            Ipv4Addr::new(10, 20, 1, 2),
            Ipv4Addr::new(10, 20, 2, 1),
            Ipv4Addr::new(10, 20, 2, 2),
        ];
        assert_eq!(
            resolve_rdma_hca_and_gid_with_peers(
                tmp.path(),
                "10.10.0.1",
                None,
                Some("7"),
                &peers_with_400g,
            ),
            (Some("mlx5_6,mlx5_9".into()), None)
        );
        let peers_only_100g = vec![
            Ipv4Addr::new(10, 10, 0, 1),
            Ipv4Addr::new(10, 10, 0, 2),
            Ipv4Addr::new(10, 20, 1, 1),
            Ipv4Addr::new(10, 20, 1, 2),
        ];
        assert_eq!(
            resolve_rdma_hca_and_gid_with_peers(
                tmp.path(),
                "10.10.0.1",
                None,
                Some("7"),
                &peers_only_100g,
            ),
            (Some("mlx5_8".into()), None)
        );
    }
}
