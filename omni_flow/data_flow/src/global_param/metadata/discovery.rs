//! Discover physical metadata in this namespace, including resources not loaded
//! by the surviving MM. Redis keys are the inventory; no second all-node index
//! or cached configuration is needed to invalidate a dead descriptor.
use super::*;
use std::collections::BTreeMap;

#[derive(Default, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SweepProgress {
    pub cursor: u64,
    pub pages: u64,
    pub cleanup: CleanupResult,
    /// Invalid keys or rejected same-resource batches, not a physical IO count.
    pub failures: u64,
}

/// High-bit tags encoding multi-phase SCAN cursors inside the single opaque
/// `u64` cursor returned by `sweep_namespace_step`:
///   phase 0 (`0 << 62`): legacy `:page:*`
///   phase 1 (`1 << 62`): per-page `:gpage:*`
///   phase 2 (`2 << 62`): bucketed `:gb:*`
const GPAGE_CURSOR_TAG: u64 = 1u64 << 62;
const GBUCKET_CURSOR_TAG: u64 = 2u64 << 62;
const CURSOR_PHASE_MASK: u64 = 3u64 << 62;

impl RedisMetadata {
    fn namespace_page_pattern(&self) -> Result<String> {
        if let Some(domain)=&self.domain {return Ok(format!("{}:resource:*:page:*",domain_prefix(&self.namespace,domain)));}
        // A complete namespace fragment ends at a delimiter outside the
        // alphabet; no partial base64 quantum or foreign namespace can match.
        Ok(format!("{}*}}:page:*",resource_scope_prefix(&self.namespace)))
    }
    fn namespace_group_page_pattern(&self) -> Result<String> {
        if let Some(domain) = &self.domain {
            return Ok(format!("{}:resource:*:gpage:*", domain_prefix(&self.namespace, domain)));
        }
        Ok(format!("{}*}}:gpage:*", resource_scope_prefix(&self.namespace)))
    }
    fn namespace_group_bucket_pattern(&self) -> Result<String> {
        if let Some(domain) = &self.domain {
            return Ok(format!("{}:resource:*:gb:*", domain_prefix(&self.namespace, domain)));
        }
        Ok(format!("{}*}}:gb:*", resource_scope_prefix(&self.namespace)))
    }
    fn decode_group_page_prefix(&self, key: &str) -> Result<String> {
        let invalid = || DataFlowError::Metadata("invalid discovered group page key".into());
        if key.len() > 32 * 1024 { return Err(invalid()); }
        let (prefix_part, page_id_str) = key.rsplit_once(":gpage:").ok_or_else(invalid)?;
        if page_id_str.parse::<u64>().is_err() { return Err(invalid()); }
        if let Some(domain) = &self.domain {
            let expected_head = format!("{}:resource:", domain_prefix(&self.namespace, domain));
            if !prefix_part.starts_with(&expected_head) { return Err(invalid()); }
        } else {
            let expected_head = resource_scope_prefix(&self.namespace);
            if !prefix_part.starts_with(&expected_head) || !prefix_part.ends_with('}') {
                return Err(invalid());
            }
        }
        Ok(prefix_part.to_owned())
    }
    fn decode_group_bucket_prefix(&self, key: &str) -> Result<String> {
        let invalid = || DataFlowError::Metadata("invalid discovered group bucket key".into());
        if key.len() > 32 * 1024 { return Err(invalid()); }
        let (prefix_part, bucket_hex) = key.rsplit_once(":gb:").ok_or_else(invalid)?;
        if bucket_hex.is_empty() || bucket_hex.len() > 8 || !bucket_hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(invalid());
        }
        if let Some(domain) = &self.domain {
            let expected_head = format!("{}:resource:", domain_prefix(&self.namespace, domain));
            if !prefix_part.starts_with(&expected_head) { return Err(invalid()); }
        } else {
            let expected_head = resource_scope_prefix(&self.namespace);
            if !prefix_part.starts_with(&expected_head) || !prefix_part.ends_with('}') {
                return Err(invalid());
            }
        }
        Ok(prefix_part.to_owned())
    }

    pub(super) fn decode_page_key(&self, key: &str) -> Result<PageIdentity> {
        let invalid=||DataFlowError::Metadata("invalid discovered physical page key".into());
        if key.len()>32*1024 {return Err(invalid());}
        let decode=|value:&str|decode_key_fragment(value).ok_or_else(invalid);
        let (resource,page)=if let Some(domain)=&self.domain {
            let prefix=format!("{}:resource:",domain_prefix(&self.namespace,domain));
            key.strip_prefix(&prefix).and_then(|s|s.split_once(":page:")).ok_or_else(invalid)?
        } else {
            let prefix=resource_scope_prefix(&self.namespace);
            key.strip_prefix(&prefix).and_then(|s|s.split_once("}:page:")).ok_or_else(invalid)?
        };
        let (parameter,revision,schema):(String,String,String)=serde_json::from_slice(&decode(resource)?).map_err(|_|invalid())?;
        let (component,id):(String,String)=serde_json::from_slice(&decode(page)?).map_err(|_|invalid())?;
        let page=PageIdentity {parameter:parameter.into(),revision:revision.into(),schema:schema.into(),component:component.into(),
            page_id:id.parse().map_err(|_|invalid())?};
        // Also rejects padding, alternate spellings, wrong domains and role
        // delimiters; cleanup only consumes the one canonical key projection.
        if self.page_keys(&page)?[2]!=key {return Err(invalid());}Ok(page)
    }

    pub(super) async fn scan_keys(&self, pattern: &str, cursor: u64) -> Result<(u64, Vec<String>)> {
        let mut command = redis::cmd("SCAN");
        command.arg(cursor).arg("MATCH").arg(pattern).arg("COUNT").arg(64);
        let value = self.run_commands(vec![command]).await?.remove(0).extract_error()
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        let (next, mut keys): (u64, Vec<String>) = redis::from_redis_value(&value)
            .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        // COUNT is a hint; duplicate keys are permitted during a SCAN cycle.
        keys.sort_unstable(); keys.dedup();
        Ok((next, keys))
    }

    /// One SCAN step, followed by independent same-resource Lua batches of at
    /// most 64 pages. Validation failures leave that batch intact; lost cleanup
    /// replies may already have applied. Both retry on a later cycle instead of
    /// holding the cursor forever and starving unrelated resources. SCAN errors
    /// return Err without advancing the caller's cursor.
    pub async fn sweep_namespace_step(&self, cursor: u64, grace_ms: u64) -> Result<SweepProgress> {
        if !(1..=600000).contains(&grace_ms) { return Err(DataFlowError::Invalid("cleanup grace bounds".into())); }
        if self.is_local() {return Ok(SweepProgress::default());}
        let mut progress = SweepProgress::default();
        let phase = cursor & CURSOR_PHASE_MASK;
        let raw_cursor = cursor & !CURSOR_PHASE_MASK;
        let mut run_gpage_from: Option<u64> = if phase == GPAGE_CURSOR_TAG {
            Some(raw_cursor)
        } else {
            None
        };
        let mut run_gbucket_from: Option<u64> = if phase == GBUCKET_CURSOR_TAG {
            Some(raw_cursor)
        } else {
            None
        };
        if phase == 0 {
            let (next_page_cursor, keys) = self.scan_keys(&self.namespace_page_pattern()?, cursor).await?;
            let mut resources = BTreeMap::<(String, String, String), (PageIdentity, Vec<String>)>::new();
            for key in keys {
                match self.decode_page_key(&key) {
                    Ok(page) => {
                        progress.pages += 1;
                        resources.entry((page.parameter.to_string(), page.revision.to_string(), page.schema.to_string()))
                            .or_insert_with(|| (page, Vec::new())).1.push(key);
                    }
                    Err(_) => { progress.failures += 1; }
                }
            }
            let mut commands = Vec::new(); let mut bytes = 0;
            for (_, (resource, pages)) in resources {
                for batch in pages.chunks(64) {
                    match self.cleanup_command(&resource, batch, grace_ms) {
                        Ok(command) => {
                            let size = command.get_packed_command().len();
                            if size > MAX_PIPELINE_BYTES { progress.failures += 1; continue; }
                            if commands.len() == 64 || bytes + size > MAX_PIPELINE_BYTES {
                                self.cleanup_wave(std::mem::take(&mut commands), &mut progress).await; bytes = 0;
                            }
                            bytes += size; commands.push(command);
                        }
                        Err(_) => { progress.failures += 1; }
                    }
                }
            }
            if !commands.is_empty() { self.cleanup_wave(commands, &mut progress).await; }
            if next_page_cursor != 0 {
                progress.cursor = next_page_cursor;
            } else if Self::group_directory_enabled() {
                run_gpage_from = Some(0);
            } else {
                progress.cursor = 0;
            }
        }
        if let Some(gpage_cursor) = run_gpage_from {
            if !Self::group_directory_enabled() {
                progress.cursor = 0;
                return Ok(progress);
            }
            let (next_gpage_cursor, gkeys) = self.scan_keys(&self.namespace_group_page_pattern()?, gpage_cursor).await?;
            let mut by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for key in gkeys {
                if let Ok(prefix) = self.decode_group_page_prefix(&key) {
                    progress.pages += 1;
                    by_prefix.entry(prefix).or_default().push(key);
                }
            }
            let mut gcmds = Vec::new();
            for (prefix, keys) in by_prefix {
                let live_key = format!("{prefix}:live");
                let rgroups_key = Self::group_catalog_key(&prefix);
                for batch in keys.chunks(64) {
                    let mut cmd = redis::cmd("EVALSHA");
                    cmd.arg(pool::group_cleanup_script().get_hash())
                        .arg(2 + batch.len())
                        .arg(&live_key)
                        .arg(&rgroups_key);
                    for k in batch { cmd.arg(k); }
                    cmd.arg(grace_ms);
                    gcmds.push(cmd);
                    if gcmds.len() == 64 {
                        self.cleanup_wave(std::mem::take(&mut gcmds), &mut progress).await;
                    }
                }
            }
            if !gcmds.is_empty() {
                self.cleanup_wave(gcmds, &mut progress).await;
            }
            if next_gpage_cursor != 0 {
                progress.cursor = GPAGE_CURSOR_TAG | next_gpage_cursor;
            } else {
                run_gbucket_from = Some(0);
            }
        }
        if let Some(gbucket_cursor) = run_gbucket_from {
            if !Self::group_directory_enabled() {
                progress.cursor = 0;
                return Ok(progress);
            }
            let (next_gbucket_cursor, bkeys) = self.scan_keys(&self.namespace_group_bucket_pattern()?, gbucket_cursor).await?;
            let mut by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for key in bkeys {
                if let Ok(prefix) = self.decode_group_bucket_prefix(&key) {
                    progress.pages += 1;
                    by_prefix.entry(prefix).or_default().push(key);
                }
            }
            let mut bcmds = Vec::new();
            for (prefix, keys) in by_prefix {
                let live_key = format!("{prefix}:live");
                let rgroups_key = Self::group_catalog_key(&prefix);
                for batch in keys.chunks(64) {
                    let mut cmd = redis::cmd("EVALSHA");
                    cmd.arg(pool::group_cleanup_script().get_hash())
                        .arg(2 + batch.len())
                        .arg(&live_key)
                        .arg(&rgroups_key);
                    for k in batch { cmd.arg(k); }
                    cmd.arg(grace_ms).arg("bucket");
                    bcmds.push(cmd);
                    if bcmds.len() == 64 {
                        self.cleanup_wave(std::mem::take(&mut bcmds), &mut progress).await;
                    }
                }
            }
            if !bcmds.is_empty() {
                self.cleanup_wave(bcmds, &mut progress).await;
            }
            if next_gbucket_cursor != 0 {
                progress.cursor = GBUCKET_CURSOR_TAG | next_gbucket_cursor;
            } else {
                progress.cursor = 0;
            }
        }
        Ok(progress)
    }

    // Pipeline already discovered work, without waiting to form a batch. Each
    // Lua command remains an independent resource transaction; one server error
    // does not discard the other replies or roll back their confirmed cleanup.
    async fn cleanup_wave(&self, commands: Vec<redis::Cmd>, progress: &mut SweepProgress) {
        let count=commands.len();
        match self.run_commands(commands).await {
            Ok(values) if values.len() == count => {
                for value in values {
                    match Self::cleanup_reply(value) {
                        Ok(result) => {
                            progress.cleanup.removed += result.removed;
                            progress.cleanup.readers += result.readers;
                            progress.cleanup.fenced += result.fenced;
                        }
                        Err(_) => { progress.failures += 1; }
                    }
                }
            }
            // Lost replies are unknown, not safe failures. Cleanup is idempotent
            // and Redis revalidates liveness when the next scan retries it.
            _ => { progress.failures += count as u64; }
        }
    }
}

#[cfg(test)]
#[path="../../../tests/support/redis.rs"]
mod fixture;
#[cfg(test)]
mod compact_key_tests {
    use super::*;
    #[test]
    fn compact_scope_roundtrips_and_scan_never_crosses_namespace_or_domain() {omni_native_runtime::task::block_on(async {
        let server=fixture::Server::new();let mut cases=Vec::new();
        for namespace in ["abc","abcX","space:*?{雪}\"\\\n"] {
            for domain in [None,Some("domain"),Some("[\"p\",\"r\",\"s\"]")] {
                let metadata=match domain {
                    Some(domain)=>RedisMetadata::with_domain(&server.url,namespace,domain,1,Duration::from_secs(2)).unwrap(),
                    None=>RedisMetadata::new(&server.url,namespace,1,Duration::from_secs(2)).unwrap(),
                };
                let page=PageIdentity {parameter:"parameter:雪".into(),revision:"rev".into(),schema:"schema{}*".into(),
                    component:"component:雪".into(),page_id:u64::MAX};
                let key=metadata.page_keys(&page).unwrap()[2].clone();
                redis::cmd("HSET").arg(&key).arg("__ledger").arg("0").query::<()>(&mut server.raw()).unwrap();
                assert_eq!(metadata.decode_page_key(&key).unwrap(),page);
                assert!(metadata.decode_page_key(&(key.clone()+"=")).is_err());
                assert!(metadata.decode_page_key("dfv2:{00}:page:00").is_err());
                cases.push((metadata,page,key));
            }
        }
        for (metadata,page,key) in &cases {
            let mut cursor=0;let mut found=Vec::new();
            loop {
                let (next,keys)=metadata.scan_keys(&metadata.namespace_page_pattern().unwrap(),cursor).await.unwrap();
                found.extend(keys);cursor=next;if cursor==0 {break;}
            }
            found.sort();found.dedup();assert_eq!(found,vec![key.clone()]);
            assert_eq!(metadata.decode_page_key(&found[0]).unwrap(),*page);
            for (_,_,foreign) in &cases {if foreign!=key {assert!(metadata.decode_page_key(foreign).is_err());}}
        }
    });}
}
