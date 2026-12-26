//! Prompt-order assembly independent of tensor layout and model identity.
use std::io::{Error, ErrorKind, Result};

pub enum Tokens {
    Scalar { model: i128, hash: i128 },
    Aligned { models: Vec<i128>, hashes: Vec<i128> },
    /// Processor text interleaved with rows from the original embedding.
    /// Each occurrence of `model` consumes exactly one embedding row.
    Interleaved { models: Vec<i128>, model: i128, hash: i128 },
}
pub struct Segment {
    pub offset: usize,
    pub length: usize,
    pub rows: usize,
    pub tokens: Tokens,
}
#[derive(Debug, PartialEq)]
pub struct Assembly {
    pub models: Vec<i128>,
    pub hashes: Vec<i128>,
    pub ranges: Vec<(usize, usize)>,
    /// Original facet indices, so tensor and business metadata stay associated.
    pub order: Vec<usize>,
    pub placements: Vec<Placement>,
}
#[derive(Debug, PartialEq)]
pub struct Placement {
    pub segment: usize,
    pub source_offset: usize,
    pub offset: usize,
    pub rows: usize,
}
impl Assembly {
    /// Apply the text-only append rule after the original history snapshot has
    /// been truncated. A cold/rollback-to-zero prompt keeps its leading token.
    pub fn strip_bos_on_append(&mut self, history_rows: usize, bos: Option<i128>) -> Result<()> {
        if history_rows == 0 || bos.is_none() || self.models.first().copied() != bos {
            return Ok(());
        }
        if !self.ranges.is_empty() {
            return Err(invalid("BOS stripping requires a text-only assembled input"));
        }
        if self.models.len() == 1 {
            return Err(invalid("empty input after removing repeated BOS"));
        }
        self.models.remove(0);
        self.hashes.remove(0);
        Ok(())
    }
}
fn invalid(message: &str) -> Error { Error::new(ErrorKind::InvalidInput, message) }

pub fn assemble(template: &[i128], segments: &[Segment], count: usize) -> Result<Assembly> {
    if count != segments.len() {
        return Err(invalid("join_input modality count mismatch"));
    }
    let mut order: Vec<_> = (0..segments.len()).collect();
    order.sort_by_key(|&index| segments[index].offset);
    // Validate all intervals before allocating expanded sequences.
    let mut cursor = 0;
    let mut size = template.len();
    for &index in &order {
        let segment = &segments[index];
        let end = segment.offset.checked_add(segment.length)
            .ok_or_else(|| invalid("join_input source span overflow"))?;
        if segment.offset < cursor || segment.length == 0 {
            return Err(invalid("join_input invalid/overlapping source span"));
        }
        if end > template.len() {
            return Err(invalid("join_input modality source span exceeds full_text_ids"));
        }
        match &segment.tokens {
            Tokens::Scalar { model, .. } => {
                if template[segment.offset..end].iter().any(|id| id != model) {
                    return Err(invalid("join_input source span contains token other than pad_token_id"));
                }
            }
            Tokens::Aligned { models, hashes } => {
                if models.len() != segment.rows || hashes.len() != segment.rows {
                    return Err(invalid("join_input aligned token length differs from embedding rows"));
                }
            }
            Tokens::Interleaved { models, model, .. } => {
                if models.iter().filter(|id|*id==model).count()!=segment.rows {
                    return Err(invalid("join_input interleaved token count differs from embedding rows"));
                }
            }
        }
        let output_rows=match &segment.tokens {Tokens::Interleaved {models,..}=>models.len(),_=>segment.rows};
        size = size.checked_sub(segment.length).and_then(|n| n.checked_add(output_rows))
            .ok_or_else(|| invalid("join_input output length overflow"))?;
        cursor = end;
    }
    let mut models = Vec::new();
    let mut hashes = Vec::new();
    models.try_reserve_exact(size).map_err(|e| invalid(&e.to_string()))?;
    hashes.try_reserve_exact(size).map_err(|e| invalid(&e.to_string()))?;
    let mut ranges = Vec::with_capacity(order.len());
    let mut placements=Vec::new();
    cursor = 0;
    for &index in &order {
        let segment = &segments[index];
        models.extend_from_slice(&template[cursor..segment.offset]);
        hashes.extend_from_slice(&template[cursor..segment.offset]);
        let start = models.len();
        match &segment.tokens {
            Tokens::Scalar { model, hash } => {
                models.extend(std::iter::repeat_n(*model, segment.rows));
                hashes.extend((0..segment.rows).map(|i|
                    (*hash ^ (i as i128).wrapping_mul(2654435761)) & 0x7fffffff));
            }
            Tokens::Aligned { models: ids, hashes: content } => {
                models.extend_from_slice(ids);
                hashes.extend_from_slice(content);
            }
            Tokens::Interleaved { models: ids, model, hash } => {
                let mut source_offset=0;
                let mut position=0;
                while position<ids.len() {
                    if ids[position]!=*model {
                        models.push(ids[position]);hashes.push(ids[position]);position+=1;
                        continue;
                    }
                    let first=position;
                    while position<ids.len() && ids[position]==*model {position+=1;}
                    let rows=position-first;
                    placements.push(Placement {segment:index,source_offset,offset:models.len(),rows});
                    models.extend_from_slice(&ids[first..position]);
                    hashes.extend((source_offset..source_offset+rows).map(|i|
                        (*hash ^ (i as i128).wrapping_mul(2654435761)) & 0x7fffffff));
                    source_offset+=rows;
                }
            }
        }
        if !matches!(&segment.tokens,Tokens::Interleaved {..}) && segment.rows>0 {
            placements.push(Placement {segment:index,source_offset:0,offset:start,rows:segment.rows});
        }
        ranges.push((start, models.len()));
        cursor = segment.offset + segment.length;
    }
    models.extend_from_slice(&template[cursor..]);
    hashes.extend_from_slice(&template[cursor..]);
    Ok(Assembly { models, hashes, ranges, order, placements })
}

/// Compute the uncached tail of a sparse input segment `[offset, offset + rows)`
/// after verified KV prefix coverage `[0, local_prefix)`.
///
/// Returns:
/// - `Ok(None)` when the entire segment is covered (`offset + rows <= local_prefix`) or empty;
/// - `Ok(Some((new_offset, trim_rows, keep_rows)))` for the surviving uncached slice.
pub fn clip_sparse_segment_after_prefix(
    offset: usize,
    rows: usize,
    local_prefix: usize,
) -> std::result::Result<Option<(usize, usize, usize)>, &'static str> {
    let end = offset
        .checked_add(rows)
        .ok_or("sparse input segment extent overflow")?;
    if rows == 0 || end <= local_prefix {
        return Ok(None);
    }
    if offset < local_prefix {
        let trim = local_prefix - offset;
        Ok(Some((local_prefix, trim, rows - trim)))
    } else {
        Ok(Some((offset, 0, rows)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bos_append_uses_post_truncation_history_and_preserves_identity_alignment() {
        for (history, bos, expected) in [(0, Some(1), vec![1, 2]),
            (3, Some(1), vec![2]), (3, None, vec![1, 2]), (3, Some(9), vec![1, 2])] {
            let mut value = assemble(&[1, 2], &[], 0).unwrap();
            value.strip_bos_on_append(history, bos).unwrap();
            assert_eq!(value.models, expected);
            assert_eq!(value.hashes, expected);
        }
        let mut empty = assemble(&[1], &[], 0).unwrap();
        assert!(empty.strip_bos_on_append(1, Some(1)).is_err());
        assert_eq!(empty.models, vec![1]);
        let mut modality = assemble(&[1, 9], &[Segment {offset: 1, length: 1, rows: 1,
            tokens: Tokens::Scalar {model: 9, hash: 17}}], 1).unwrap();
        assert!(modality.strip_bos_on_append(1, Some(1)).is_err());
        assert_eq!(modality.models, vec![1, 9]);
    }
    #[test]
    fn facet_order_and_content_identity_are_independent() {
        let result = assemble(&[1, 9, 9, 2, 8, 3], &[
            Segment { offset: 4, length: 1, rows: 2,
                tokens: Tokens::Aligned { models: vec![4, 5], hashes: vec![100, 101] } },
            Segment { offset: 1, length: 2, rows: 1,
                tokens: Tokens::Scalar { model: 9, hash: -2 } },
        ], 2).unwrap();
        assert_eq!(result, Assembly { models: vec![1, 9, 2, 4, 5, 3],
            hashes: vec![1, 2147483646, 2, 100, 101, 3],
            ranges: vec![(1, 2), (3, 5)], order: vec![1, 0],
            placements:vec![Placement {segment:1,source_offset:0,offset:1,rows:1},
                Placement {segment:0,source_offset:0,offset:3,rows:2}] });
    }
    #[test]
    fn rejects_invalid_span_and_alignment() {
        let mut segments = vec![Segment { offset: 0, length: 1, rows: 2,
            tokens: Tokens::Aligned { models: vec![3], hashes: vec![4, 5] } }];
        assert!(assemble(&[1], &segments, 1).is_err());
        segments[0].tokens = Tokens::Scalar { model: 1, hash: 0 };
        assert!(assemble(&[1], &segments, 0).is_err());
        segments[0].offset = usize::MAX;
        assert!(assemble(&[1], &segments, 1).is_err());
    }
    #[test]
    fn interleaved_text_retains_exact_tokens_and_embedding_row_identity() {
        let scalar=assemble(&[9],&[Segment {offset:0,length:1,rows:3,
            tokens:Tokens::Scalar {model:9,hash:71}}],1).unwrap();
        // The facet is supplied out of template order. Text inserted by a
        // processor has its ordinary token identity and consumes no embedding.
        let result=assemble(&[1,7,2,8,9,8,3],&[
            Segment {offset:3,length:3,rows:3,tokens:Tokens::Interleaved {
                models:vec![50,8,9,9,8,51,8,9,8],model:9,hash:71}},
            Segment {offset:1,length:1,rows:1,tokens:Tokens::Scalar {model:7,hash:10}},
        ],2).unwrap();
        assert_eq!(result.models,vec![1,7,2,50,8,9,9,8,51,8,9,8,3]);
        assert_eq!(result.hashes[3..5],[50,8]);
        assert_eq!([result.hashes[5],result.hashes[6],result.hashes[10]],scalar.hashes.as_slice());
        assert_eq!(result.placements,vec![
            Placement {segment:1,source_offset:0,offset:1,rows:1},
            Placement {segment:0,source_offset:0,offset:5,rows:2},
            Placement {segment:0,source_offset:2,offset:10,rows:1},
        ]);
        let wrong=Segment {offset:0,length:1,rows:2,
            tokens:Tokens::Interleaved {models:vec![9,50,9,9],model:9,hash:71}};
        assert!(assemble(&[9],&[wrong],1).is_err());
    }
    #[test]
    fn empty_modality_retains_text_and_empty_embedding_removes_placeholder() {
        assert_eq!(assemble(&[1, 2], &[], 0).unwrap().models, vec![1, 2]);
        let result = assemble(&[1, 9, 2], &[Segment { offset: 1, length: 1, rows: 0,
            tokens: Tokens::Scalar { model: 9, hash: 0 } }], 1).unwrap();
        assert_eq!(result.models, vec![1, 2]);
        assert_eq!(result.ranges, vec![(1, 1)]);
    }
    #[test]
    fn clip_sparse_segment_after_prefix_drops_covered_trims_straddling_and_keeps_tail() {
        assert_eq!(clip_sparse_segment_after_prefix(1, 2, 5).unwrap(), None);
        assert_eq!(clip_sparse_segment_after_prefix(3, 2, 5).unwrap(), None);
        assert_eq!(clip_sparse_segment_after_prefix(4, 3, 5).unwrap(), Some((5, 1, 2)));
        assert_eq!(clip_sparse_segment_after_prefix(5, 3, 5).unwrap(), Some((5, 0, 3)));
        assert_eq!(clip_sparse_segment_after_prefix(8, 2, 5).unwrap(), Some((8, 0, 2)));
        assert_eq!(clip_sparse_segment_after_prefix(0, 0, 0).unwrap(), None);
        assert!(clip_sparse_segment_after_prefix(usize::MAX, 1, 5).is_err());
    }
}
