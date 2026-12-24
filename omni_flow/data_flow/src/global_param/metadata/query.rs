//! Bounded strict lookup. Discovery is not a read lease: acquire the exact
//! returned descriptor before exposing or submitting any physical read.
use super::*;
impl RedisMetadata {
    /// Read the authoritative directory for a source whose local promotion
    /// callback has not run yet. A cached miss must not authorize staged data.
    pub(crate) async fn confirm_published_row(&self,page:&PageIdentity,expected:&PublishedReplica)->Result<()> {
        if self.is_local() {
            return if self.query_ready_batch(std::slice::from_ref(page)).await?[0].contains(expected) {Ok(())}
                else {Err(DataFlowError::Stale("source descriptor is not published".into()))};
        }
        // Check aligned-group logical-page index first when enabled; fall back
        // to strict per-page query for legacy or staged descriptors.
        if Self::group_directory_enabled() {
            let prefix = self.prefix(page)?;
            let read_buckets = self.effective_read_bucket_count(&prefix).await?;
            if read_buckets > 0 {
                let bkey = Self::group_bucket_key(&prefix, page.page_id, read_buckets);
                let mut bcmd = redis::cmd("HGET");
                bcmd.arg(&bkey).arg(page.page_id.to_be_bytes().as_slice());
                let bval = self.run_commands(vec![bcmd]).await?.remove(0)
                    .extract_error()
                    .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
                let raw_bytes: Option<Vec<u8>> = redis::from_owned_redis_value(bval)
                    .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
                if let Some(raw) = raw_bytes {
                    if !raw.is_empty() {
                        let entries = decode_packed_group_replicas(&raw)?;
                        let gidxs: Vec<u64> = entries.iter().map(|&(g, _, _)| g).collect();
                        let imap = self.resolve_group_indices(&prefix, &gidxs).await?;
                        let gids: Vec<String> = entries.iter()
                            .filter_map(|&(g, _, _)| imap.get(&g).cloned())
                            .collect();
                        let gcat = self.resolve_group_catalog_ids(&prefix, &gids).await?;
                        for (gidx, gen, slot) in entries {
                            if let Some(gid) = imap.get(&gidx) {
                                if let Some(spec) = gcat.get(gid) {
                                    let gen_str = gen.to_string();
                                    let slot_str = slot.to_string();
                                    if spec.expand_component(page.component.as_ref(), &gen_str, &slot_str).as_ref() == Some(expected) {
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let gkey = Self::group_page_key(&prefix, page.page_id);
            let mut gcmd = redis::cmd("HGETALL");
            gcmd.arg(&gkey);
            let gval = self.run_commands(vec![gcmd]).await?.remove(0)
                .extract_error()
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            let pairs: Vec<String> = redis::from_owned_redis_value(gval)
                .map_err(|e| DataFlowError::Metadata(e.to_string()))?;
            if !pairs.is_empty() {
                let gids: Vec<String> = pairs.chunks_exact(2)
                    .filter(|p| is_group_replica_id(&p[0]))
                    .map(|p| p[0].clone())
                    .collect();
                let gcat = self.resolve_group_catalog_ids(&prefix, &gids).await?;
                for pair in pairs.chunks_exact(2) {
                    if let Some(spec) = gcat.get(&pair[0]) {
                        if let Some((gen, slot)) = parse_group_gen_slot(&pair[1]) {
                            if spec.expand_component(page.component.as_ref(), gen, slot).as_ref() == Some(expected) {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
        let command=Self::command("query",&self.page_keys(page)?,json!({}))?;
        let value=self.run_commands(vec![command]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        let rows:Vec<Vec<String>>=redis::from_owned_redis_value(value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        if rows.len()!=1 {return Err(DataFlowError::Metadata("published source query coverage".into()));}
        for row in PublishedReplica::decode_stored_pairs(rows.into_iter().next().unwrap())? {if row==*expected {return Ok(());}}
        Err(DataFlowError::Stale("source descriptor is not published".into()))
    }

    pub async fn query_ready_batch(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        if pages.len()>65536 {return Err(DataFlowError::Invalid("metadata query page bound".into()));}
        if !self.is_local() && self.is_strict_testing() {
            return self.query_strict_batch(pages).await;
        }
        for page in pages {page.validate()?;}
        self.query_directory(pages).await
    }
    async fn query_strict_batch(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        let mut groups:std::collections::BTreeMap<(&str,&str,&str),Vec<(usize,String)>>=std::collections::BTreeMap::new();
        let mut seen=HashMap::with_capacity_and_hasher(pages.len(),ahash::RandomState::new());
        let mut duplicates=Vec::new();
        let mut encoder=PageSuffixEncoder::new();
        for (index,page) in pages.iter().enumerate() {
            page.validate()?;
            if let Some(&first)=seen.get(page) {duplicates.push((index,first));continue;}
            seen.insert(page,index);
            let mut suffix = String::with_capacity(48);
            encoder.encode_suffix_into(page, &mut suffix)?;
            groups.entry((&page.parameter,&page.revision,&page.schema)).or_default().push((index,suffix));
        }
        let mut commands=Vec::new();let mut indices=Vec::new();
        for ((parameter,revision,schema),rows) in groups {
            let prefix=self.prefix(&PageIdentity {parameter:parameter.into(),revision:revision.into(),schema:schema.into(),component:"c".into(),page_id:0})?;
            let (config,live)=(format!("{prefix}:config"),format!("{prefix}:live"));
            for chunk in rows.chunks(256) {
                let mut keys=Vec::with_capacity(2+2*chunk.len());keys.push(config.clone());keys.push(live.clone());
                for (_,suffix) in chunk {keys.push(format!("{prefix}:page:{suffix}"));keys.push(format!("{prefix}:locks:{suffix}"));}
                commands.push(Self::command_raw_payload("query",&keys,"{}")?);indices.push(chunk.iter().map(|(i,_)|*i).collect::<Vec<_>>());
            }
        }
        let mut output=vec![Vec::new();pages.len()];
        let mut commands=commands.into_iter();
        let mut id_cache=HashMap::with_hasher(ahash::RandomState::new());
        let mut row_cache=HashMap::with_hasher(ahash::RandomState::new());
        for indices in indices.chunks(64) {
            let commands=commands.by_ref().take(64).collect();
            let results=self.run_commands(commands).await?;
            for (result,indices) in results.into_iter().zip(indices) {
                let value=result.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let rows:Vec<Vec<String>>=redis::from_owned_redis_value(value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                if rows.len()!=indices.len() {return Err(DataFlowError::Metadata("metadata query response coverage".into()));}
                for (index,rows) in indices.iter().zip(rows) {
                    let mut descriptors=PublishedReplica::decode_stored_pairs_with_catalog(rows,None,&mut id_cache,&mut row_cache)?;
                    descriptors.sort_by(|a,b|a.id.cmp(&b.id));output[*index]=descriptors;
                }
            }
        }
        for (index,first) in duplicates {output[index]=output[first].clone();}
        Ok(output)
    }

    /// Authoritative Redis lookup bypassing the advisory local discovery cache
    /// while still overlaying any locally pending directory mutations. Used by
    /// strict joint-snapshot discovery (e.g. checkpoints) where a single stale
    /// cached replica would otherwise cause a false `MissingReplica` miss.
    pub async fn query_ready_batch_authoritative(&self,pages:&[PageIdentity])->Result<Vec<Vec<PublishedReplica>>> {
        if pages.len()>65536 {return Err(DataFlowError::Invalid("metadata query page bound".into()));}
        for page in pages {page.validate()?;}
        self.read_directory(pages).await
    }
}
