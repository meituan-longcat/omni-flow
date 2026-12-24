//! Content identity from canonical history hash rows, NOT history storage IDs.
//! This is owned derived data, not a provider/manifest authority or a read lease.
//! Callers must bind it to the same model/schema/session version as the rows.
use crate::core::contract::ContractError;

fn page_id(previous: Option<u64>, rows: &[i128]) -> u64 {
    // Shared with Compute's native adapter. Keep the existing binary domain;
    // namespace/layout validation belongs to the resource binding, not this hash.
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"omni-flow/content-page/v2\0");
    match previous {
        Some(value) => {
            hasher.update(&[1]);
            hasher.update(&value.to_le_bytes());
        }
        None => { hasher.update(&[0]); }
    }
    hasher.update(&(rows.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe {
            std::slice::from_raw_parts(rows.as_ptr() as *const u8, std::mem::size_of_val(rows))
        };
        hasher.update(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for value in rows { hasher.update(&value.to_le_bytes()); }
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(digest.as_bytes()[..8].try_into().expect("eight-byte digest prefix"))
}

/// Append-only identity chain. Complete pages never need their hash rows
/// again; only the partial page is retained. No deserialization/import of
/// caller-supplied checkpoints: derive from validated rows first. Clone before
/// changing a chain held by an immutable session version. Clone/output remains
/// O(pages), even though incremental hashing touches only the changed suffix.
#[derive(Clone, Debug)]
pub struct ContentPageChain {
    page_size: usize,
    initial: Option<u64>,
    row_count: usize,
    ids: Vec<u64>,
    tail: Vec<i128>,
}

impl ContentPageChain {
    /// `previous` is a content ID at a complete page boundary, not the ID of
    /// a partial page being extended. Use append to extend partial pages.
    pub fn new(page_size: usize, previous: Option<u64>) -> Result<Self, ContractError> {
        if page_size == 0 { return Err(ContractError("page_size must be positive")); }
        Ok(Self { page_size, initial: previous, row_count: 0, ids: Vec::new(), tail: Vec::new() })
    }

    pub fn row_count(&self) -> usize { self.row_count }
    pub fn page_size(&self) -> usize { self.page_size }
    /// Includes a partial final page; this is NOT permission to publish it.
    /// The publication policy controls tail/PD visibility.
    pub fn page_ids(&self) -> &[u64] { &self.ids }
    pub fn complete_page_ids(&self) -> &[u64] { &self.ids[..self.row_count / self.page_size] }

    /// Fork an already derived complete prefix without reading/hash-computing
    /// its rows. Use append for a changed or shorter tail. Never import bare
    /// externally supplied IDs as a trusted checkpoint.
    pub fn prefix_complete(&self,pages:usize)->Result<Self,ContractError> {
        if pages>self.row_count/self.page_size {return Err(ContractError("content prefix exceeds complete pages"));}
        Ok(Self {page_size:self.page_size,initial:self.initial,row_count:pages*self.page_size,
            ids:self.ids[..pages].to_vec(),tail:Vec::new()})
    }

    /// Canonical per-row hash IDs (potentially i128 multimodal hashes), not
    /// necessarily token IDs. Input tensors/validation are a separate schema.
    pub fn append(&mut self, mut rows: &[i128]) -> Result<(), ContractError> {
        let total = self.row_count.checked_add(rows.len())
            .ok_or(ContractError("history content row count overflow"))?;
        if rows.is_empty() { return Ok(()); }
        if !self.tail.is_empty() {
            self.ids.pop(); // Replace the old partial identity; never chain from it.
            let take = rows.len().min(self.page_size - self.tail.len());
            self.tail.extend_from_slice(&rows[..take]);
            rows = &rows[take..];
            let previous = self.ids.last().copied().or(self.initial);
            self.ids.push(page_id(previous, &self.tail));
            if self.tail.len() == self.page_size { self.tail.clear(); }
        }
        for page in rows.chunks(self.page_size) {
            let previous = self.ids.last().copied().or(self.initial);
            self.ids.push(page_id(previous, page));
            if page.len() < self.page_size { self.tail.extend_from_slice(page); }
        }
        self.row_count = total;
        Ok(())
    }
}

pub fn derive_page_ids(rows: &[i128], page_size: usize, previous: Option<u64>) -> Result<Vec<u64>, ContractError> {
    if page_size == 0 { return Err(ContractError("page_size must be positive")); }
    // One-shot callers need no owned tail/checkpoint; keep their input borrowed.
    let mut previous = previous;
    Ok(rows.chunks(page_size).map(|page| {
        let current = page_id(previous, page);
        previous = Some(current);
        current
    }).collect())
}

/// Content rows with a declared bounded dependency on following input rows.
/// Missing lookahead has a distinct identity and must not be published as a
/// complete dependency. The caller limits matching/publication to known rows.
pub fn derive_lookahead_page_ids(rows:&[i128],page_size:usize,previous:Option<u64>,lookahead:usize,count:usize)
    -> Result<Vec<u64>,ContractError> {
    if count>rows.len() || lookahead>256 {return Err(ContractError("content lookahead bound"));}
    if lookahead==0 {return derive_page_ids(&rows[..count],page_size,previous);}
    let encoded=(0..count).map(|i| {
        let end=(i+lookahead+1).min(rows.len());
        let mut hash=blake3::Hasher::new();hash.update(b"omni-flow/content-lookahead/v1\0");
        hash.update(&(lookahead as u64).to_le_bytes());
        hash.update(&((end-i) as u64).to_le_bytes());
        for row in &rows[i..end] {hash.update(&row.to_le_bytes());}
        i128::from_le_bytes(hash.finalize().as_bytes()[..16].try_into().unwrap())
    }).collect::<Vec<_>>();
    derive_page_ids(&encoded,page_size,previous)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_dependency_crosses_page_boundary_and_matches_chunked_identity() {
        let rows=[1,2,3,4,5,6,7,8,9];
        let ids=derive_lookahead_page_ids(&rows,4,None,1,8).unwrap();
        let mut changed=rows;changed[8]=99;
        let other=derive_lookahead_page_ids(&changed,4,None,1,8).unwrap();
        assert_eq!(ids[0],other[0]);assert_ne!(ids[1],other[1]);
        changed=rows;changed[4]=99;
        assert_ne!(ids[0],derive_lookahead_page_ids(&changed,4,None,1,8).unwrap()[0]);
        assert_eq!(&ids[1..],derive_lookahead_page_ids(&rows[4..],4,Some(ids[0]),1,4).unwrap());
        assert_ne!(ids[1],derive_lookahead_page_ids(&rows[..8],4,None,1,8).unwrap()[1]);
        assert_eq!(derive_lookahead_page_ids(&rows,4,None,0,8).unwrap(),derive_page_ids(&rows[..8],4,None).unwrap());
    }

    #[test]
    fn existing_compute_binary_identity_vectors() {
        // Captured from the pre-migration installed native adapter, not
        // recomputed with the implementation under test.
        assert_eq!(derive_page_ids(&[i128::MIN, -1, 0, i128::MAX, 15, 22], 2, None).unwrap(),
            [17012247924398529526, 7068968295970819821, 10713408165512115119]);
        assert_eq!(derive_page_ids(&[1, 2, 3], 2, Some(0)).unwrap(),
            [10287056804752401172, 10728117068832241661]);
        assert_eq!(page_id(None, &[1, 2, 3]), page_id(None, &[1, 2, 3]));
        assert_ne!(page_id(None, &[1, 2, 3]), page_id(None, &[1, 2, 4]));
    }

    #[test]
    fn every_incremental_split_matches_one_shot() {
        let rows: Vec<_> = (0..35).map(|n| (n as i128 - 17) * (1i128 << 70)).collect();
        for size in [1, 2, 3, 8, 64, usize::MAX] {
            for initial in [None, Some(0), Some(u64::MAX)] {
                let expected = derive_page_ids(&rows, size, initial).unwrap();
                for first in 0..=rows.len() {
                    for second in first..=rows.len() {
                        let mut chain = ContentPageChain::new(size, initial).unwrap();
                        chain.append(&rows[..first]).unwrap();
                        let complete = chain.complete_page_ids().to_vec();
                        chain.append(&rows[first..second]).unwrap();
                        chain.append(&[]).unwrap();
                        chain.append(&rows[second..]).unwrap();
                        assert_eq!(chain.page_ids(), expected);
                        assert_eq!(&chain.complete_page_ids()[..complete.len()], complete);
                        assert_eq!(chain.row_count(), rows.len());
                        assert_eq!(chain.tail.len(), rows.len() % size);
                    }
                }
            }
        }
    }

    #[test]
    fn partial_page_is_replaced_not_used_as_parent() {
        let mut chain = ContentPageChain::new(4, None).unwrap();
        chain.append(&[1, 2, 3, 4, 5]).unwrap();
        let old = chain.clone();
        let partial = chain.page_ids()[1];
        chain.append(&[6, 7, 8, 9]).unwrap();
        assert_eq!(chain.page_ids()[0], old.page_ids()[0]);
        assert_eq!(chain.page_ids()[1], page_id(Some(old.page_ids()[0]), &[5, 6, 7, 8]));
        assert_ne!(chain.page_ids()[1], page_id(Some(partial), &[6, 7, 8]));
        assert_eq!(old.row_count(), 5);
        assert_eq!(old.page_ids()[1], partial);
    }

    #[test]
    fn shorter_or_rewritten_prefix_reuses_complete_ids_without_importing_checkpoints() {
        let rows:Vec<i128>=(0..35).collect();
        for size in [1,4,8,64] {
            let mut original=ContentPageChain::new(size,Some(0)).unwrap();original.append(&rows).unwrap();
            assert!(original.prefix_complete(rows.len()/size+1).is_err());
            for end in 0..=rows.len() {
                let mut prefix=original.prefix_complete(end/size).unwrap();
                prefix.append(&rows[(end/size)*size..end]).unwrap();
                assert_eq!(prefix.page_ids(),derive_page_ids(&rows[..end],size,Some(0)).unwrap());
                prefix.append(&[100,101]).unwrap();
                let mut changed=rows[..end].to_vec();changed.extend([100,101]);
                assert_eq!(prefix.page_ids(),derive_page_ids(&changed,size,Some(0)).unwrap());
            }
            assert_eq!(original.row_count(),35);
        }
    }

    #[test]
    fn complete_boundary_continuation_and_signed_rows() {
        let rows = [i128::MIN, -1, 0, i128::MAX, 15, 22];
        let full = derive_page_ids(&rows, 2, None).unwrap();
        assert_eq!(derive_page_ids(&rows[2..], 2, Some(full[0])).unwrap(), full[1..]);
        assert_ne!(page_id(None, &[1, 2]), page_id(Some(0), &[1, 2]));
        assert_ne!(page_id(None, &[1, 2]), page_id(None, &[2, 1]));
        assert_ne!(page_id(None, &[-1]), page_id(None, &[u64::MAX as i128]));
    }

    #[test]
    fn validation_and_empty_append_do_not_change_chain() {
        assert!(ContentPageChain::new(0, None).is_err());
        assert!(derive_page_ids(&[], 0, None).is_err());
        assert!(derive_page_ids(&[], 1, Some(4)).unwrap().is_empty());
        let mut chain = ContentPageChain::new(4, None).unwrap();
        chain.append(&[8, 9]).unwrap();
        let before = chain.page_ids().to_vec();
        chain.append(&[]).unwrap();
        assert_eq!(chain.page_ids(), before);
        // Overflow is checked before changing any partial-page state.
        chain.row_count = usize::MAX;
        assert!(chain.append(&[1]).is_err());
        assert_eq!(chain.page_ids(), before);
        assert_eq!(chain.tail, [8, 9]);
    }
}
