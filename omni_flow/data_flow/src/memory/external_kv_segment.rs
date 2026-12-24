//! Level-1 local deduplication index (`KnownPersistedIndex`) and 4 KiB-aligned
//! append-only `SegmentStore` for `ExternalKvStore`.
//!
//! `SegmentStore` eliminates small-file create/rename metadata storms on both
//! 3FS (FoundationDB) and local NVMe by packing immutable page/bundle payloads
//! into preallocated append-only `.dat` segments paired with fixed 64-byte
//! `.idx` manifest records.

use super::{
    external_kv_slab::BackingSlab,
    usrbio::{RegisteredUsrbioFile, UsrbioDriver},
    ExternalKvGcReport, ExternalKvKey,
};
use crate::types::Result;
use parking_lot::{Mutex, RwLock};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};

const SEGMENT_ALIGN: u64 = 4096;
const IDX_RECORD_LEN: usize = 64;
const IDX_MAGIC: &[u8; 4] = b"OMSG";

#[inline]
fn align_up(value: u64, align: u64) -> u64 {
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}

#[inline]
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Bounded Level-1 local dedup index + in-flight tracker.
pub(super) struct KnownPersistedIndex {
    state: Mutex<DedupState>,
}

struct DedupState {
    capacity: usize,
    known: HashMap<[u8; 32], u64>,
    order: VecDeque<([u8; 32], u64)>,
    inflight: HashSet<[u8; 32]>,
    generation: u64,
}

impl KnownPersistedIndex {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(DedupState {
                capacity,
                known: HashMap::with_capacity(capacity.min(4096)),
                order: VecDeque::with_capacity(capacity.min(4096)),
                inflight: HashSet::new(),
                generation: 1,
            }),
        }
    }

    pub(super) fn is_known_or_inflight(&self, digest: &[u8; 32]) -> bool {
        let state = self.state.lock();
        state.inflight.contains(digest) || state.known.contains_key(digest)
    }

    pub(super) fn try_begin_inflight(&self, digest: [u8; 32]) -> bool {
        let mut state = self.state.lock();
        if state.inflight.contains(&digest) || state.known.contains_key(&digest) {
            return false;
        }
        state.inflight.insert(digest);
        true
    }

    pub(super) fn finish_inflight(&self, digest: &[u8; 32], persisted: bool) {
        let mut state = self.state.lock();
        state.inflight.remove(digest);
        if persisted {
            Self::insert_known_locked(&mut state, *digest);
        }
    }

    pub(super) fn mark_known(&self, digest: [u8; 32]) {
        let mut state = self.state.lock();
        Self::insert_known_locked(&mut state, digest);
    }

    pub(super) fn invalidate(&self, digest: &[u8; 32]) {
        let mut state = self.state.lock();
        state.known.remove(digest);
    }

    pub(super) fn invalidate_many(&self, digests: &[[u8; 32]]) {
        if digests.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        for digest in digests {
            state.known.remove(digest);
        }
    }

    fn insert_known_locked(state: &mut DedupState, digest: [u8; 32]) {
        if state.capacity == 0 {
            return;
        }
        state.generation = state.generation.wrapping_add(1).max(1);
        let gen = state.generation;
        state.known.insert(digest, gen);
        state.order.push_back((digest, gen));
        while state.known.len() > state.capacity {
            let Some((old_digest, old_gen)) = state.order.pop_front() else {
                break;
            };
            if state.known.get(&old_digest) == Some(&old_gen) {
                state.known.remove(&old_digest);
            }
        }
        if state.order.len() > state.capacity.saturating_mul(2).max(1024) {
            let mut compacted = VecDeque::with_capacity(state.known.len());
            while let Some((entry_digest, entry_gen)) = state.order.pop_front() {
                if state.known.get(&entry_digest) == Some(&entry_gen) {
                    compacted.push_back((entry_digest, entry_gen));
                }
            }
            state.order = compacted;
        }
    }
}

#[derive(Clone, Debug)]
struct SegmentEntry {
    seg_name: Arc<str>,
    offset: u64,
    payload_len: u64,
    created_unix_secs: u64,
}

enum SegmentDataHandle {
    Posix(File),
    Usrbio(Arc<RegisteredUsrbioFile>),
}

impl SegmentDataHandle {
    fn file(&self) -> &File {
        match self {
            Self::Posix(file) => file,
            Self::Usrbio(reg) => &reg.file,
        }
    }

    fn raw_fd(&self) -> libc::c_int {
        self.file().as_raw_fd()
    }
}

struct ActiveSegment {
    seg_name: Arc<str>,
    data: SegmentDataHandle,
    idx_file: Mutex<File>,
}

struct WriterState {
    lane: usize,
    next_seg_id: u64,
    active: Option<Arc<ActiveSegment>>,
    write_offset: u64,
}

struct SegmentIndexState {
    entries: HashMap<[u8; 32], SegmentEntry>,
    scanned_idx_lens: HashMap<String, u64>,
}

pub(super) struct SegmentStore {
    segments_dir: PathBuf,
    instance_id: String,
    segment_bytes: u64,
    sync_data: bool,
    index: RwLock<SegmentIndexState>,
    writers: Vec<Mutex<WriterState>>,
    writer_cursor: AtomicUsize,
}

impl SegmentStore {
    pub(super) fn open(
        base_dir: &Path,
        instance_id: &str,
        segment_bytes: u64,
        sync_data: bool,
        writer_lanes: usize,
    ) -> Result<Self> {
        let segments_dir = base_dir.join("segments");
        fs::create_dir_all(&segments_dir)?;
        let aligned_segment_bytes = align_up(segment_bytes.max(64 * 1024), SEGMENT_ALIGN);
        let lanes = writer_lanes.clamp(1, 8);
        let writers = (0..lanes)
            .map(|lane| {
                Mutex::new(WriterState {
                    lane,
                    next_seg_id: 1,
                    active: None,
                    write_offset: 0,
                })
            })
            .collect();
        let store = Self {
            segments_dir,
            instance_id: instance_id.to_owned(),
            segment_bytes: aligned_segment_bytes,
            sync_data,
            index: RwLock::new(SegmentIndexState {
                entries: HashMap::new(),
                scanned_idx_lens: HashMap::new(),
            }),
            writers,
            writer_cursor: AtomicUsize::new(0),
        };
        store.refresh_indexes();
        Ok(store)
    }

    fn dat_path(&self, seg_name: &str) -> PathBuf {
        self.segments_dir.join(format!("{seg_name}.dat"))
    }

    fn idx_path(&self, seg_name: &str) -> PathBuf {
        self.segments_dir.join(format!("{seg_name}.idx"))
    }

    fn is_entry_expired(entry: &SegmentEntry, ttl_secs: Option<u64>, now_secs: u64) -> bool {
        let Some(ttl) = ttl_secs else {
            return false;
        };
        now_secs.saturating_sub(entry.created_unix_secs) >= ttl
    }

    fn parse_idx_records(
        seg_name: &Arc<str>,
        buf: &[u8],
        entries: &mut HashMap<[u8; 32], SegmentEntry>,
    ) {
        let record_count = buf.len() / IDX_RECORD_LEN;
        for idx in 0..record_count {
            let rec = &buf[idx * IDX_RECORD_LEN..(idx + 1) * IDX_RECORD_LEN];
            if &rec[0..4] != IDX_MAGIC {
                continue;
            }
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&rec[8..40]);
            let offset = u64::from_le_bytes(rec[40..48].try_into().unwrap());
            let payload_len = u64::from_le_bytes(rec[48..56].try_into().unwrap());
            let created_unix_secs = u64::from_le_bytes(rec[56..64].try_into().unwrap());
            entries.insert(
                digest,
                SegmentEntry {
                    seg_name: Arc::clone(seg_name),
                    offset,
                    payload_len,
                    created_unix_secs,
                },
            );
        }
    }

    fn encode_idx_record(
        digest: &[u8; 32],
        offset: u64,
        payload_len: u64,
        created_unix_secs: u64,
    ) -> [u8; IDX_RECORD_LEN] {
        let mut rec = [0u8; IDX_RECORD_LEN];
        rec[0..4].copy_from_slice(IDX_MAGIC);
        rec[8..40].copy_from_slice(digest);
        rec[40..48].copy_from_slice(&offset.to_le_bytes());
        rec[48..56].copy_from_slice(&payload_len.to_le_bytes());
        rec[56..64].copy_from_slice(&created_unix_secs.to_le_bytes());
        rec
    }

    pub(super) fn refresh_indexes(&self) {
        let Ok(dir_iter) = fs::read_dir(&self.segments_dir) else {
            return;
        };
        let mut candidates: Vec<(String, PathBuf, u64)> = Vec::new();
        for entry in dir_iter.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Some(stem) = name_str.strip_suffix(".idx") else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_file() && meta.len() >= IDX_RECORD_LEN as u64 {
                candidates.push((stem.to_owned(), entry.path(), meta.len()));
            }
        }
        if candidates.is_empty() {
            return;
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        let mut to_read: Vec<(String, PathBuf, u64, u64)> = Vec::new();
        {
            let index = self.index.read();
            for (stem, path, file_len) in candidates {
                let aligned_len = (file_len / IDX_RECORD_LEN as u64) * IDX_RECORD_LEN as u64;
                let prev_len = index.scanned_idx_lens.get(&stem).copied().unwrap_or(0);
                if aligned_len > prev_len {
                    to_read.push((stem, path, prev_len, aligned_len));
                }
            }
        }
        if to_read.is_empty() {
            return;
        }
        let mut loaded: Vec<(String, u64, Vec<u8>)> = Vec::with_capacity(to_read.len());
        for (stem, path, prev_len, target_len) in to_read {
            let Ok(mut file) = File::open(&path) else {
                continue;
            };
            if file.seek(SeekFrom::Start(prev_len)).is_err() {
                continue;
            }
            let delta = (target_len - prev_len) as usize;
            let mut buf = vec![0u8; delta];
            if file.read_exact(&mut buf).is_ok() {
                loaded.push((stem, target_len, buf));
            }
        }
        if loaded.is_empty() {
            return;
        }
        let mut index = self.index.write();
        for (stem, new_len, buf) in loaded {
            let prev = index.scanned_idx_lens.get(&stem).copied().unwrap_or(0);
            if new_len <= prev {
                continue;
            }
            let seg_name: Arc<str> = Arc::from(stem.as_str());
            Self::parse_idx_records(&seg_name, &buf, &mut index.entries);
            index.scanned_idx_lens.insert(stem, new_len);
        }
    }

    fn lookup_entry(
        &self,
        digest: &[u8; 32],
        expected_bytes: usize,
        ttl_secs: Option<u64>,
        allow_refresh: bool,
    ) -> Option<SegmentEntry> {
        let now = now_unix_secs();
        let fast = {
            let index = self.index.read();
            index.entries.get(digest).cloned()
        };
        if let Some(entry) = fast {
            if entry.payload_len == expected_bytes as u64
                && !Self::is_entry_expired(&entry, ttl_secs, now)
            {
                return Some(entry);
            }
            return None;
        }
        if !allow_refresh {
            return None;
        }
        self.refresh_indexes();
        let index = self.index.read();
        index
            .entries
            .get(digest)
            .filter(|entry| {
                entry.payload_len == expected_bytes as u64
                    && !Self::is_entry_expired(entry, ttl_secs, now)
            })
            .cloned()
    }

    pub(super) fn exists(
        &self,
        digest: &[u8; 32],
        expected_bytes: usize,
        ttl_secs: Option<u64>,
    ) -> bool {
        self.lookup_entry(digest, expected_bytes, ttl_secs, true)
            .is_some()
    }

    pub(super) fn exists_batch(
        &self,
        keys: &[(ExternalKvKey, usize)],
        ttl_secs: Option<u64>,
    ) -> Vec<bool> {
        let now = now_unix_secs();
        let mut results = vec![false; keys.len()];
        let mut missing = Vec::new();
        {
            let index = self.index.read();
            for (idx, (key, expected_bytes)) in keys.iter().enumerate() {
                if let Some(entry) = index.entries.get(&key.digest) {
                    if entry.payload_len == *expected_bytes as u64
                        && !Self::is_entry_expired(entry, ttl_secs, now)
                    {
                        results[idx] = true;
                    }
                } else {
                    missing.push(idx);
                }
            }
        }
        if !missing.is_empty() {
            self.refresh_indexes();
            let index = self.index.read();
            for idx in missing {
                let (ref key, expected_bytes) = keys[idx];
                if let Some(entry) = index.entries.get(&key.digest) {
                    if entry.payload_len == expected_bytes as u64
                        && !Self::is_entry_expired(entry, ttl_secs, now)
                    {
                        results[idx] = true;
                    }
                }
            }
        }
        results
    }

    fn create_segment(
        &self,
        lane: usize,
        seg_id: u64,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<Arc<ActiveSegment>> {
        let seg_name_str = format!("seg_{}_l{}_{:08}", self.instance_id, lane, seg_id);
        let dat_path = self.dat_path(&seg_name_str);
        let idx_path = self.idx_path(&seg_name_str);
        let dat_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&dat_path)?;
        let idx_file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .create_new(true)
            .open(&idx_path)?;
        let data = match usrbio {
            Some(driver) => SegmentDataHandle::Usrbio(driver.register_file(dat_file)?),
            None => SegmentDataHandle::Posix(dat_file),
        };
        Ok(Arc::new(ActiveSegment {
            seg_name: Arc::from(seg_name_str.as_str()),
            data,
            idx_file: Mutex::new(idx_file),
        }))
    }

    fn reserve_space(
        &self,
        total_aligned: u64,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<(Arc<ActiveSegment>, u64)> {
        let n = self.writers.len();
        let start = self.writer_cursor.fetch_add(1, Ordering::Relaxed) % n;
        let mut writer = (0..n)
            .find_map(|off| self.writers[(start + off) % n].try_lock())
            .unwrap_or_else(|| self.writers[start].lock());
        let needs_rollover = writer.active.is_none()
            || (writer.write_offset > 0
                && writer.write_offset.saturating_add(total_aligned) > self.segment_bytes);
        if needs_rollover {
            let seg_id = writer.next_seg_id;
            writer.next_seg_id = writer.next_seg_id.saturating_add(1);
            let seg = self.create_segment(writer.lane, seg_id, usrbio)?;
            writer.active = Some(Arc::clone(&seg));
            writer.write_offset = total_aligned;
            return Ok((seg, 0));
        }
        let seg = Arc::clone(writer.active.as_ref().expect("active segment"));
        let start_offset = writer.write_offset;
        writer.write_offset = start_offset.saturating_add(total_aligned);
        Ok((seg, start_offset))
    }

    fn commit_records(
        &self,
        seg: &ActiveSegment,
        records: &[([u8; 32], u64, u64, u64)],
    ) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let mut encoded = Vec::with_capacity(records.len() * IDX_RECORD_LEN);
        for &(digest, offset, payload_len, created) in records {
            encoded.extend_from_slice(&Self::encode_idx_record(&digest, offset, payload_len, created));
        }
        {
            let mut idx_file = seg.idx_file.lock();
            idx_file.write_all(&encoded)?;
            if self.sync_data {
                idx_file.sync_data()?;
            }
        }
        let mut index = self.index.write();
        for &(digest, offset, payload_len, created_unix_secs) in records {
            index.entries.insert(
                digest,
                SegmentEntry {
                    seg_name: Arc::clone(&seg.seg_name),
                    offset,
                    payload_len,
                    created_unix_secs,
                },
            );
        }
        let entry = index
            .scanned_idx_lens
            .entry(seg.seg_name.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(encoded.len() as u64);
        Ok(())
    }

    pub(super) fn put_bytes(
        &self,
        digest: [u8; 32],
        payload: &[u8],
        ttl_secs: Option<u64>,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<bool> {
        if self.exists(&digest, payload.len(), ttl_secs) {
            return Ok(false);
        }
        let aligned = align_up(payload.len().max(1) as u64, SEGMENT_ALIGN);
        let (seg, offset) = self.reserve_space(aligned, usrbio)?;
        match (&seg.data, usrbio) {
            (SegmentDataHandle::Usrbio(reg), Some(driver)) => {
                driver.write_all_registered(reg.raw_fd(), offset, payload)?;
            }
            _ => {
                seg.data.file().write_all_at(payload, offset)?;
            }
        }
        if self.sync_data {
            seg.data.file().sync_data()?;
        }
        self.commit_records(&seg, &[(digest, offset, payload.len() as u64, now_unix_secs())])?;
        Ok(true)
    }

    pub(super) fn put_batch_from_slab(
        &self,
        slab: &BackingSlab,
        entries: &[([u8; 32], usize, usize)],
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<Vec<bool>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = vec![false; entries.len()];
        let mut cursor = 0usize;
        while cursor < entries.len() {
            let mut batch_end = cursor;
            let mut batch_aligned = 0u64;
            while batch_end < entries.len() {
                let step = align_up(entries[batch_end].2.max(1) as u64, SEGMENT_ALIGN);
                if batch_end > cursor && batch_aligned.saturating_add(step) > self.segment_bytes {
                    break;
                }
                batch_aligned = batch_aligned.saturating_add(step);
                batch_end += 1;
            }
            let (seg, base_offset) = self.reserve_space(batch_aligned, usrbio)?;
            let mut rel_offset = 0u64;
            let mut ops: Vec<(libc::c_int, u64, usize, usize)> = Vec::with_capacity(batch_end - cursor);
            let mut commit = Vec::with_capacity(batch_end - cursor);
            let created = now_unix_secs();
            for &(digest, slab_off, len) in &entries[cursor..batch_end] {
                let file_off = base_offset + rel_offset;
                ops.push((seg.data.raw_fd(), file_off, slab_off, len));
                commit.push((digest, file_off, len as u64, created));
                rel_offset += align_up(len.max(1) as u64, SEGMENT_ALIGN);
            }
            let used_direct = match (&seg.data, usrbio) {
                (SegmentDataHandle::Usrbio(_), Some(driver)) => {
                    driver.try_direct_slab_io(slab, false, &ops)?
                }
                _ => false,
            };
            if !used_direct {
                let full_slice = slab.as_slice(slab.capacity());
                match (&seg.data, usrbio) {
                    (SegmentDataHandle::Usrbio(reg), Some(driver)) => {
                        for &(_, file_off, slab_off, len) in &ops {
                            driver.write_all_registered(
                                reg.raw_fd(),
                                file_off,
                                &full_slice[slab_off..slab_off + len],
                            )?;
                        }
                    }
                    _ => {
                        let file = seg.data.file();
                        for &(_, file_off, slab_off, len) in &ops {
                            file.write_all_at(&full_slice[slab_off..slab_off + len], file_off)?;
                        }
                    }
                }
            }
            if self.sync_data {
                seg.data.file().sync_data()?;
            }
            self.commit_records(&seg, &commit)?;
            for flag in &mut results[cursor..batch_end] {
                *flag = true;
            }
            cursor = batch_end;
        }
        Ok(results)
    }

    pub(super) fn read_into_vec(
        &self,
        digest: &[u8; 32],
        expected_bytes: usize,
        ttl_secs: Option<u64>,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<Option<Vec<u8>>> {
        let Some(entry) = self.lookup_entry(digest, expected_bytes, ttl_secs, true) else {
            return Ok(None);
        };
        let path = self.dat_path(&entry.seg_name);
        let mut buf = vec![0u8; expected_bytes];
        if let Some(driver) = usrbio {
            let Some(reg) = driver.open_cached_read_file(&path)? else {
                self.remove_stale_entry(digest);
                return Ok(None);
            };
            driver.read_exact_registered(reg.raw_fd(), entry.offset, &mut buf)?;
            return Ok(Some(buf));
        }
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.remove_stale_entry(digest);
                return Ok(None);
            }
            Err(err) => return Err(err.into()),
        };
        if let Err(err) = file.read_exact_at(&mut buf, entry.offset) {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(None);
            }
            return Err(err.into());
        }
        Ok(Some(buf))
    }

    pub(super) fn read_batch_into_vecs(
        &self,
        keys: &[(ExternalKvKey, usize)],
        ttl_secs: Option<u64>,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let entries = self.resolve_batch_entries(keys, ttl_secs);
        let mut results: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        if let Some(driver) = usrbio {
            let mut opened: HashMap<Arc<str>, Arc<RegisteredUsrbioFile>> = HashMap::new();
            let mut pending: Vec<(usize, libc::c_int, u64, Vec<u8>)> = Vec::new();
            for (idx, maybe_entry) in entries.into_iter().enumerate() {
                let Some(entry) = maybe_entry else { continue; };
                let reg = if let Some(existing) = opened.get(&entry.seg_name) {
                    Arc::clone(existing)
                } else {
                    let path = self.dat_path(&entry.seg_name);
                    let Some(opened_reg) = driver.open_cached_read_file(&path)? else {
                        self.remove_stale_entry(&keys[idx].0.digest);
                        continue;
                    };
                    opened.insert(Arc::clone(&entry.seg_name), Arc::clone(&opened_reg));
                    opened_reg
                };
                pending.push((idx, reg.raw_fd(), entry.offset, vec![0u8; keys[idx].1]));
            }
            if !pending.is_empty() {
                let mut ops: Vec<(libc::c_int, u64, &mut [u8])> = pending
                    .iter_mut()
                    .map(|(_, fd, off, buf)| (*fd, *off, buf.as_mut_slice()))
                    .collect();
                driver.batch_read(&mut ops, true)?;
                for (idx, _, _, buf) in pending {
                    results[idx] = Some(buf);
                }
            }
            return Ok(results);
        }
        let mut opened_files: HashMap<Arc<str>, File> = HashMap::new();
        for (idx, maybe_entry) in entries.into_iter().enumerate() {
            let Some(entry) = maybe_entry else { continue; };
            if !opened_files.contains_key(&entry.seg_name) {
                let path = self.dat_path(&entry.seg_name);
                match File::open(&path) {
                    Ok(file) => {
                        opened_files.insert(Arc::clone(&entry.seg_name), file);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        self.remove_stale_entry(&keys[idx].0.digest);
                        continue;
                    }
                    Err(err) => return Err(err.into()),
                }
            }
            let file = &opened_files[&entry.seg_name];
            let mut buf = vec![0u8; keys[idx].1];
            match file.read_exact_at(&mut buf, entry.offset) {
                Ok(()) => results[idx] = Some(buf),
                Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(results)
    }

    pub(super) fn read_batch_into_slab(
        &self,
        slab: &mut BackingSlab,
        requests: &[(ExternalKvKey, usize, usize)],
        ttl_secs: Option<u64>,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<Vec<bool>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let lookup_keys: Vec<(ExternalKvKey, usize)> = requests
            .iter()
            .map(|(k, _, bytes)| (k.clone(), *bytes))
            .collect();
        let entries = self.resolve_batch_entries(&lookup_keys, ttl_secs);
        let mut hits = vec![false; requests.len()];
        if let Some(driver) = usrbio {
            let mut opened: HashMap<Arc<str>, Arc<RegisteredUsrbioFile>> = HashMap::new();
            let mut direct_ops: Vec<(libc::c_int, u64, usize, usize)> = Vec::new();
            let mut op_indices: Vec<usize> = Vec::new();
            for (idx, maybe_entry) in entries.into_iter().enumerate() {
                let Some(entry) = maybe_entry else { continue; };
                let reg = if let Some(existing) = opened.get(&entry.seg_name) {
                    Arc::clone(existing)
                } else {
                    let path = self.dat_path(&entry.seg_name);
                    let Some(opened_reg) = driver.open_cached_read_file(&path)? else {
                        self.remove_stale_entry(&requests[idx].0.digest);
                        continue;
                    };
                    opened.insert(Arc::clone(&entry.seg_name), Arc::clone(&opened_reg));
                    opened_reg
                };
                direct_ops.push((reg.raw_fd(), entry.offset, requests[idx].1, requests[idx].2));
                op_indices.push(idx);
            }
            if !direct_ops.is_empty() {
                if driver.try_direct_slab_io(slab, true, &direct_ops)? {
                    for idx in op_indices {
                        hits[idx] = true;
                    }
                    return Ok(hits);
                }
                let cap = slab.capacity();
                let dst = slab.as_mut_slice(cap);
                for (op_pos, &(fd, file_off, slab_off, len)) in direct_ops.iter().enumerate() {
                    driver.read_exact_registered(fd, file_off, &mut dst[slab_off..slab_off + len])?;
                    hits[op_indices[op_pos]] = true;
                }
            }
            return Ok(hits);
        }
        let mut opened_files: HashMap<Arc<str>, File> = HashMap::new();
        let cap = slab.capacity();
        let dst = slab.as_mut_slice(cap);
        for (idx, maybe_entry) in entries.into_iter().enumerate() {
            let Some(entry) = maybe_entry else { continue; };
            if !opened_files.contains_key(&entry.seg_name) {
                let path = self.dat_path(&entry.seg_name);
                match File::open(&path) {
                    Ok(file) => {
                        opened_files.insert(Arc::clone(&entry.seg_name), file);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        self.remove_stale_entry(&requests[idx].0.digest);
                        continue;
                    }
                    Err(err) => return Err(err.into()),
                }
            }
            let file = &opened_files[&entry.seg_name];
            let (_, slab_off, len) = requests[idx];
            match file.read_exact_at(&mut dst[slab_off..slab_off + len], entry.offset) {
                Ok(()) => hits[idx] = true,
                Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(hits)
    }

    fn resolve_batch_entries(
        &self,
        keys: &[(ExternalKvKey, usize)],
        ttl_secs: Option<u64>,
    ) -> Vec<Option<SegmentEntry>> {
        let now = now_unix_secs();
        let mut out = vec![None; keys.len()];
        let mut missing = Vec::new();
        {
            let index = self.index.read();
            for (idx, (key, expected_bytes)) in keys.iter().enumerate() {
                if let Some(entry) = index.entries.get(&key.digest) {
                    if entry.payload_len == *expected_bytes as u64
                        && !Self::is_entry_expired(entry, ttl_secs, now)
                    {
                        out[idx] = Some(entry.clone());
                    }
                } else {
                    missing.push(idx);
                }
            }
        }
        if !missing.is_empty() {
            self.refresh_indexes();
            let index = self.index.read();
            for idx in missing {
                let (ref key, expected_bytes) = keys[idx];
                if let Some(entry) = index.entries.get(&key.digest) {
                    if entry.payload_len == expected_bytes as u64
                        && !Self::is_entry_expired(entry, ttl_secs, now)
                    {
                        out[idx] = Some(entry.clone());
                    }
                }
            }
        }
        out
    }

    fn remove_stale_entry(&self, digest: &[u8; 32]) {
        self.index.write().entries.remove(digest);
    }

    pub(super) fn run_gc(
        &self,
        ttl_secs: Option<u64>,
        max_capacity_bytes: Option<u64>,
        high_percent: u8,
        low_percent: u8,
        usrbio: Option<&UsrbioDriver>,
    ) -> Result<(ExternalKvGcReport, Vec<[u8; 32]>)> {
        self.refresh_indexes();
        let now = now_unix_secs();
        let active_names: HashSet<String> = self
            .writers
            .iter()
            .filter_map(|w| w.lock().active.as_ref().map(|seg| seg.seg_name.to_string()))
            .collect();
        let mut report = ExternalKvGcReport::default();

        let mut seg_newest: BTreeMap<String, u64> = BTreeMap::new();
        {
            let index = self.index.read();
            for entry in index.entries.values() {
                let newest = seg_newest.entry(entry.seg_name.to_string()).or_insert(0);
                if entry.created_unix_secs > *newest {
                    *newest = entry.created_unix_secs;
                }
            }
        }

        let dir_iter = match fs::read_dir(&self.segments_dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok((report, Vec::new())),
            Err(err) => return Err(err.into()),
        };

        let mut live_segments: Vec<(u64, u64, String, PathBuf, PathBuf)> = Vec::new();
        let mut removed_seg_names: HashSet<String> = HashSet::new();

        for entry in dir_iter {
            let Ok(entry) = entry else {
                report.errors += 1;
                continue;
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Some(stem) = name_str.strip_suffix(".dat") else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            report.scanned_files += 1;
            let dat_path = entry.path();
            let idx_path = self.idx_path(stem);
            let idx_size = fs::metadata(&idx_path).map_or(0, |m| m.len());
            let total_size = meta.len().saturating_add(idx_size);
            report.total_bytes_before = report.total_bytes_before.saturating_add(total_size);

            let newest_ts = seg_newest.get(stem).copied().unwrap_or_else(|| {
                meta.modified()
                    .ok()
                    .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs())
            });
            let is_active = active_names.contains(stem);
            let expired = !is_active
                && ttl_secs.is_some_and(|ttl| now.saturating_sub(newest_ts) >= ttl);
            if expired {
                if let Some(driver) = usrbio {
                    driver.evict_cached_file(&dat_path);
                }
                let ok_dat = fs::remove_file(&dat_path).is_ok();
                let _ = fs::remove_file(&idx_path);
                if ok_dat {
                    report.expired_removed += 1;
                    removed_seg_names.insert(stem.to_owned());
                } else {
                    report.errors += 1;
                    live_segments.push((newest_ts, total_size, stem.to_owned(), dat_path, idx_path));
                }
                continue;
            }
            live_segments.push((newest_ts, total_size, stem.to_owned(), dat_path, idx_path));
        }

        let mut remaining_bytes: u64 = live_segments.iter().map(|(_, sz, _, _, _)| *sz).sum();
        if let Some(max_bytes) = max_capacity_bytes {
            let high_bytes = max_bytes.saturating_mul(high_percent as u64) / 100;
            let low_bytes = max_bytes.saturating_mul(low_percent as u64) / 100;
            if remaining_bytes > high_bytes {
                live_segments.sort_by_key(|(ts, _, _, _, _)| *ts);
                for (_, sz, stem, dat_path, idx_path) in live_segments {
                    if remaining_bytes <= low_bytes {
                        break;
                    }
                    if active_names.contains(stem.as_str()) {
                        continue;
                    }
                    if let Some(driver) = usrbio {
                        driver.evict_cached_file(&dat_path);
                    }
                    match fs::remove_file(&dat_path) {
                        Ok(()) => {
                            let _ = fs::remove_file(&idx_path);
                            remaining_bytes = remaining_bytes.saturating_sub(sz);
                            report.capacity_removed += 1;
                            removed_seg_names.insert(stem);
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            let _ = fs::remove_file(&idx_path);
                            remaining_bytes = remaining_bytes.saturating_sub(sz);
                            removed_seg_names.insert(stem);
                        }
                        Err(_) => {
                            report.errors += 1;
                        }
                    }
                }
            }
        }

        let mut evicted_digests = Vec::new();
        if !removed_seg_names.is_empty() {
            let mut index = self.index.write();
            index.entries.retain(|digest, entry| {
                if removed_seg_names.contains(entry.seg_name.as_ref()) {
                    evicted_digests.push(*digest);
                    false
                } else {
                    true
                }
            });
            for seg in &removed_seg_names {
                index.scanned_idx_lens.remove(seg);
            }
        }
        report.total_bytes_after = remaining_bytes;
        Ok((report, evicted_digests))
    }
}
