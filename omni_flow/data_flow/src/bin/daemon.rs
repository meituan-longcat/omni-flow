use omni_flow_data_flow_v2::{service::{config::{ServiceConfig, TransportConfig}, server}, transfer_engine::Protocol, DataFlowError, Result};
use std::{env, fs::{self, File}, io::Read, net::{Ipv4Addr, Ipv6Addr}, path::Path};

fn resolve_rdma_hca_and_gid(
    sysfs_root: &Path,
    host: &str,
    ib_device_override: Option<&str>,
    configured_gid: Option<&str>,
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
    let Ok(read_dir) = fs::read_dir(sysfs_root) else {
        return (explicit_override, None);
    };
    let mut devices = read_dir
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect::<Vec<_>>();
    devices.sort();
    let explicit_set: Option<std::collections::HashSet<&str>> = explicit_override
        .as_deref()
        .map(|raw| raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect());
    let mut matched = Vec::new();
    let mut matched_gids = Vec::new();
    for device in devices {
        if explicit_set.as_ref().is_some_and(|set| !set.contains(device.as_str())) {
            continue;
        }
        let ports_dir = sysfs_root.join(&device).join("ports");
        let Ok(ports) = fs::read_dir(&ports_dir) else { continue; };
        let mut device_gids: Vec<u32> = Vec::new();
        for port in ports.filter_map(|entry| entry.ok()) {
            let port_path = port.path();
            let Ok(state) = fs::read_to_string(port_path.join("state")) else { continue; };
            if !state.trim().starts_with("4:") { continue; }
            let Ok(gids) = fs::read_dir(port_path.join("gids")) else { continue; };
            for gid_entry in gids.filter_map(|entry| entry.ok()) {
                let Ok(gid_text) = fs::read_to_string(gid_entry.path()) else { continue; };
                let Ok(gid_v6) = gid_text.trim().parse::<Ipv6Addr>() else { continue; };
                if gid_v6.to_ipv4_mapped() != Some(host_ipv4) { continue; }
                let Ok(gid_type) = fs::read_to_string(port_path.join("gid_attrs/types").join(gid_entry.file_name())) else { continue; };
                if gid_type.trim() == "RoCE v2" {
                    if let Some(idx) = gid_entry.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) {
                        device_gids.push(idx);
                    }
                }
            }
        }
        if !device_gids.is_empty() {
            device_gids.sort_unstable();
            device_gids.dedup();
            matched.push(device);
            matched_gids.extend(device_gids);
        }
    }
    let filters = explicit_override.or_else(|| (!matched.is_empty()).then(|| matched.join(",")));
    matched_gids.sort_unstable();
    matched_gids.dedup();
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
    let (filters, resolved_gid) = resolve_rdma_hca_and_gid(
        Path::new("/sys/class/infiniband"),
        host,
        ib_override.as_deref(),
        configured_gid.as_deref(),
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
    use super::resolve_rdma_hca_and_gid;
    use std::fs;

    fn write_port(root: &std::path::Path, dev: &str, state: &str, gid_idx: &str, gid: &str, gid_type: &str) {
        let port = root.join(dev).join("ports/1");
        fs::create_dir_all(port.join("gids")).unwrap();
        fs::create_dir_all(port.join("gid_attrs/types")).unwrap();
        fs::write(port.join("state"), state).unwrap();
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
}
