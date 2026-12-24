//! Idempotent dead-provider cleanup, not withdrawal or restart recovery.
//! Lua rechecks Redis-time liveness and fences the exact old incarnation before
//! removing descriptors. A stale scan can never delete a live replacement.
use super::*;

#[derive(Default, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupResult { pub removed: u64, pub readers: u64, pub fenced: u64 }

impl RedisMetadata {
    /// Trusted MM maintenance API. Only metadata for dead provider descriptors
    /// is removed. No allocation, native pin, or remote memory is freed here.
    pub async fn cleanup_dead_batch(&self, pages: &[PageIdentity], grace_ms: u64) -> Result<CleanupResult> {
        if pages.is_empty() || pages.len() > 64 { return Err(DataFlowError::Invalid("cleanup needs 1..64 pages".into())); }
        let resource = self.resource_keys(&pages[0])?;
        let mut page_keys = Vec::with_capacity(pages.len());
        for page in pages {
            if self.resource_keys(page)? != resource { return Err(DataFlowError::Invalid("cleanup spans resources".into())); }
            page_keys.push(self.page_keys(page)?[2].clone());
        }
        self.cleanup_keys(&pages[0], &page_keys, grace_ms).await
    }

    pub(super) async fn cleanup_keys(&self, resource: &PageIdentity, pages: &[String], grace_ms: u64) -> Result<CleanupResult> {
        let command = self.cleanup_command(resource, pages, grace_ms)?;
        if self.is_local() {return Ok(CleanupResult::default());}
        Self::cleanup_reply(self.run_commands(vec![command]).await?.remove(0))
    }

    pub(super) fn cleanup_reply(value: redis::Value) -> Result<CleanupResult> {
        let value = value.extract_error().map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        let raw: String = redis::from_redis_value(&value).map_err(|e| DataFlowError::Metadata(e.to_string()))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub(super) fn cleanup_command(&self, resource: &PageIdentity, pages: &[String], grace_ms: u64) -> Result<redis::Cmd> {
        if !(1..=600000).contains(&grace_ms) || pages.is_empty() || pages.len() > 64 {
            return Err(DataFlowError::Invalid("cleanup batch/grace bounds".into()));
        }
        let prefix = self.prefix(resource)?;
        let page_prefix = format!("{prefix}:page:");
        let mut keys = self.resource_keys(resource)?;
        let mut seen = HashSet::new();
        for page in pages {
            let suffix=page.strip_prefix(&page_prefix).ok_or_else(||DataFlowError::Metadata("invalid cleanup page key".into()))?;
            self.decode_page_key(page).map_err(|_|DataFlowError::Metadata("invalid cleanup page key".into()))?;
            if !seen.insert(page) { return Err(DataFlowError::Invalid("duplicate cleanup page".into())); }
            keys.push(page.clone()); keys.push(format!("{prefix}:locks:{suffix}"));
        }
        Self::command("cleanup_dead", &keys, json!({"grace_ms":grace_ms}))
    }

    /// One incremental cursor step in a configured resource, not a full Redis
    /// scan on an allocation path. Repeating a step after reply loss is safe.
    /// Subscriptions/discovery are not represented by this physical schema yet.
    pub async fn sweep_dead_step(&self, resource: &PageIdentity, cursor: u64, grace_ms: u64) -> Result<(u64, CleanupResult)> {
        if !(1..=600000).contains(&grace_ms) { return Err(DataFlowError::Invalid("cleanup grace bounds".into())); }
        let (next, pages) = self.scan_keys(&format!("{}:page:*", self.prefix(resource)?), cursor).await?;
        let mut total = CleanupResult::default();
        for batch in pages.chunks(64) {
            let result = self.cleanup_keys(resource, batch, grace_ms).await?;
            total.removed += result.removed; total.readers += result.readers; total.fenced += result.fenced;
        }
        Ok((next, total))
    }
}
