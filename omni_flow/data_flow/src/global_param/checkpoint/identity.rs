//! Exact content-prefix identities for independently captured state endpoints.
//! Logical session names and physical slot IDs are never content evidence.
use crate::types::{DataFlowError,Result};
use std::collections::BTreeMap;
pub fn checkpoint_prefixes(rows:&[String],ends:&[u64])->Result<BTreeMap<u64,String>> {
    checkpoint_prefixes_with_lookahead(rows,ends,0)
}
/// State may depend on successor rows beyond its restore cursor.
pub fn checkpoint_prefixes_with_lookahead(rows:&[String],ends:&[u64],lookahead:u64)->Result<BTreeMap<u64,String>> {
    if lookahead>1_048_576 || rows.len()>1_048_576 || ends.len()>65536 || ends.iter().any(|end|*end==0 || end.checked_add(lookahead).is_none_or(|limit|limit>rows.len() as u64))
        || ends.windows(2).any(|pair|pair[0]>=pair[1]) {
        return Err(DataFlowError::Invalid("checkpoint content identity coverage/bound".into()));
    }
    let mut hasher=blake3::Hasher::new();hasher.update(b"omni-flow/state-prefix/v1\0");
    let mut selected=ends.iter().peekable();let mut result=BTreeMap::new();
    for (index,row) in rows.iter().enumerate() {
        let row=row.parse::<i128>().map_err(|_|DataFlowError::Invalid("checkpoint hash row is not i128".into()))?;
        hasher.update(&row.to_le_bytes());
        if selected.peek().is_some_and(|end|**end+lookahead==index as u64+1) {
            let end=*selected.next().unwrap();
            let mut prefix=hasher.clone();prefix.update(&end.to_le_bytes());
            if lookahead!=0 {prefix.update(b"lookahead/v1\0");prefix.update(&lookahead.to_le_bytes());}
            result.insert(end,prefix.finalize().to_hex().to_string());
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn successor_content_is_part_of_state_identity_but_not_restore_cursor() {
        let a=vec!["1".into(),"2".into(),"3".into(),"4".into()];
        let b=vec!["1".into(),"2".into(),"9".into(),"4".into()];
        assert_eq!(checkpoint_prefixes(&a,&[2]).unwrap(),checkpoint_prefixes(&b,&[2]).unwrap());
        let dependent=checkpoint_prefixes_with_lookahead(&a,&[2],1).unwrap();
        assert_ne!(dependent,checkpoint_prefixes_with_lookahead(&b,&[2],1).unwrap());
        assert_ne!(dependent,checkpoint_prefixes(&a,&[2]).unwrap());
        assert_eq!(dependent.keys().copied().collect::<Vec<_>>(),vec![2]);
        assert!(checkpoint_prefixes_with_lookahead(&a[..2],&[2],1).is_err());
        assert!(checkpoint_prefixes_with_lookahead(&a,&[u64::MAX],1).is_err());
    }
}
