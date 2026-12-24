//! Engine coordinate arithmetic only. These values select numerical rows;
//! the original NativeForwardBatch independently validates every resource grant.
use super::*;

pub(super) fn scheduled_ranges(
    mut begins: Vec<usize>, mut counts: Vec<usize>,
    encoder_lengths: Option<Vec<usize>>, encoder_cached: Option<Vec<bool>>,
    extend: bool,
) -> PyResult<Vec<(usize,usize)>> {
    if begins.len()!=counts.len() {return Err(authority_changed());}
    if let Some(lengths)=encoder_lengths {
        if lengths.len()!=begins.len() || (extend && encoder_cached.as_ref().is_none_or(|v|v.len()!=begins.len())) {
            return Err(PyValueError::new_err("encoder coordinates do not cover the scheduled batch"));
        }
        for index in 0..begins.len() {
            if extend && !encoder_cached.as_ref().unwrap()[index] {
                if begins[index]!=0 {return Err(PyValueError::new_err("uncached encoder requires a complete prefix write"));}
                counts[index]=checked_end(counts[index],lengths[index])?;
            } else {begins[index]=checked_end(begins[index],lengths[index])?;}
        }
    }
    begins.into_iter().zip(counts).map(|(begin,count)| {
        checked_end(begin,count)?;Ok((begin,count))
    }).collect()
}

pub(super) fn decode_ranges(lengths: Vec<usize>) -> PyResult<(Vec<usize>,Vec<usize>)> {
    let counts=vec![1;lengths.len()];
    let begins=lengths.into_iter().map(|length|length.checked_sub(1)
        .ok_or_else(||PyValueError::new_err("decode requires a nonempty scheduled sequence")))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((begins,counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoder_positions_preserve_cached_and_uncached_semantics() {
        assert_eq!(scheduled_ranges(vec![0,7],vec![4,3],Some(vec![5,9]),Some(vec![false,true]),true).unwrap(),vec![(0,9),(16,3)]);
        let (begins,counts)=decode_ranges(vec![8,10]).unwrap();
        assert_eq!(scheduled_ranges(begins,counts,Some(vec![5,9]),None,false).unwrap(),vec![(12,1),(18,1)]);
    }
    #[test]
    fn coordinates_fail_before_resource_selection() {
        assert!(decode_ranges(vec![0]).is_err());
        assert!(scheduled_ranges(vec![0],vec![],None,None,true).is_err());
        assert!(scheduled_ranges(vec![0],vec![1],Some(vec![4]),None,true).is_err());
        assert!(scheduled_ranges(vec![1],vec![1],Some(vec![4]),Some(vec![false]),true).is_err());
        assert!(scheduled_ranges(vec![usize::MAX],vec![1],None,None,false).is_err());
    }
}
