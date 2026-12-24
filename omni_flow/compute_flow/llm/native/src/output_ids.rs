//! Callback identity selection shared by the native frontend and compute
//! adapters. Tensor materialization stays at the compute boundary; this module
//! owns no tensor, publication cursor or MM resource.
use std::io;

pub fn delta<T>(ids: &[T], start: usize, count: usize) -> io::Result<Option<&[T]>> {
    let end = start.checked_add(count).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "output callback range overflow")
    })?;
    Ok(if ids.len() == count {
        Some(ids)
    } else if ids.len() >= end {
        Some(&ids[start..end])
    } else {
        None
    })
}

pub struct Resolved {
    pub ids: Vec<i128>,
    pub hashes: Vec<i128>,
    /// A completed shared buffer is authoritative, matching the existing
    /// adapter. Disagreement is reported, never silently swapped to engine IDs.
    pub mismatched_engine: Option<Vec<i128>>,
}
pub fn resolve(
    engine: &[i128],
    buffer: Option<&[i128]>,
    hashes: Option<&[i128]>,
    start: usize,
    count: usize,
) -> io::Result<Resolved> {
    let engine_delta = delta(engine, start, count)?;
    let ids = buffer.filter(|values| values.len() == count).or(engine_delta)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!(
            "engine output_ids cannot cover callback delta: raw_len={} output_start={start} output_len={count} output_end={}",
            engine.len(), start + count)))?;
    let hashes = hashes
        .filter(|values| values.len() == count)
        .map(<[i128]>::to_vec)
        .unwrap_or_else(|| ids.iter().map(|id| id & 0x7fff_ffff).collect());
    Ok(Resolved {
        ids: ids.to_vec(),
        hashes,
        mismatched_engine: engine_delta
            .filter(|engine| *engine != ids)
            .map(<[i128]>::to_vec),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_and_cumulative_callbacks_share_one_slice_rule() {
        assert_eq!(delta(&[21, 22], 3, 2).unwrap(), Some(&[21, 22][..]));
        assert_eq!(
            delta(&[18, 19, 20, 21, 22], 3, 2).unwrap(),
            Some(&[21, 22][..])
        );
        assert!(delta(&[18, 19, 20, 21], 3, 2).unwrap().is_none());
        assert!(delta(&[1], usize::MAX, 1).is_err());
    }
    #[test]
    fn completed_buffers_and_model_hashes_keep_authority() {
        let hash = [u64::MAX as i128, -7];
        let value = resolve(&[1, 2], Some(&[11, 12]), Some(&hash), 0, 2).unwrap();
        assert_eq!(value.ids, [11, 12]);
        assert_eq!(value.hashes, hash);
        assert_eq!(value.mismatched_engine, Some(vec![1, 2]));
        assert_eq!(
            resolve(&[], Some(&[11, 12]), None, 7, 2).unwrap().ids,
            [11, 12]
        );
    }
    #[test]
    fn short_buffers_fall_back_without_republishing_prior_ids() {
        let value = resolve(&[4, 5, 6], Some(&[]), Some(&[99]), 1, 2).unwrap();
        assert_eq!(value.ids, [5, 6]);
        assert_eq!(value.hashes, [5, 6]);
        assert!(value.mismatched_engine.is_none());
        assert!(resolve(&[4, 5, 6], Some(&[8]), None, 2, 2).is_err());
        let value = resolve(&[-1, 1i128 << 40], None, None, 0, 2).unwrap();
        assert_eq!(value.hashes, [0x7fff_ffff, 0]);
        assert!(resolve(&[], None, None, 0, 0).unwrap().ids.is_empty());
    }
}
