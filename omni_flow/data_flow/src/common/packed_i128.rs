//! Dense signed integer arrays: base64(width byte + little-endian elements).
//! Width is selected from the actual value range, never caller identity. The
//! surrounding protocol frame bounds allocation; no untrusted element count
//! is accepted. There is deliberately no decimal-array fallback.
use serde::{Serializer,Deserializer};
use serde::de::{Visitor,Error};
use std::fmt;
fn width(values:&[i128])->usize {
    let bits=values.iter().fold(0u128,|bits,&n|bits | if n<0 {(!n) as u128} else {n as u128});
    let signed_bits=129-bits.leading_zeros() as usize;
    [1,2,4,8,16].into_iter().find(|bytes|bytes*8>=signed_bits).unwrap()
}
pub fn serialize<S:Serializer>(values:&[i128],s:S)->Result<S::Ok,S::Error> {
    let width=width(values);
    let capacity=values.len().checked_mul(width).and_then(|n|n.checked_add(1))
        .ok_or_else(||serde::ser::Error::custom("integer array size overflow"))?;
    let mut bytes=Vec::with_capacity(capacity);bytes.push(width as u8);
    for value in values {bytes.extend_from_slice(&value.to_le_bytes()[..width]);}
    s.serialize_str(&base64::encode(bytes))
}
pub fn deserialize<'de,D:Deserializer<'de>>(d:D)->Result<Vec<i128>,D::Error> {
    struct Array;
    impl<'de> Visitor<'de> for Array {
        type Value=Vec<i128>;
        fn expecting(&self,f:&mut fmt::Formatter)->fmt::Result {f.write_str("a base64 packed signed integer array")}
        fn visit_str<E:Error>(self,value:&str)->Result<Self::Value,E> {
            let bytes=base64::decode(value).map_err(E::custom)?;
            let (&tag,body)=bytes.split_first().ok_or_else(||E::custom("missing integer width"))?;
            let size=tag as usize;
            if !matches!(size,1|2|4|8|16) || body.len()%size!=0 {return Err(E::custom("invalid integer array geometry"));}
            let values=body.chunks_exact(size).map(|chunk| {
                let mut row=if chunk[size-1]&0x80!=0 {[255;16]} else {[0;16]};
                row[..size].copy_from_slice(chunk);i128::from_le_bytes(row)
            }).collect::<Vec<_>>();
            if width(&values)!=size {return Err(E::custom("noncanonical integer width"));}
            Ok(values)
        }
    }
    d.deserialize_str(Array)
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Serialize,Deserialize};
    #[derive(Serialize,Deserialize,Debug,PartialEq)]
    struct Rows(#[serde(with="super")] Vec<i128>);
    #[test]
    fn full_domain_width_boundaries_and_empty_roundtrip() {
        for size in [1,2,4,8,16] {
            let max=if size==16 {i128::MAX} else {(1i128<<(size*8-1))-1};
            let min= -max-1;
            for values in [vec![min],vec![max],vec![min,-1,0,1,max]] {
                let wire=serde_json::to_string(&Rows(values.clone())).unwrap();
                let encoded:String=serde_json::from_str(&wire).unwrap();
                assert_eq!(base64::decode(encoded).unwrap()[0],size as u8);
                assert_eq!(serde_json::from_str::<Rows>(&wire).unwrap(),Rows(values));
            }
        }
        for values in [vec![],vec![-129,128],vec![i128::MIN,-1,0,1,u64::MAX as i128,i128::MAX]] {
            let value=serde_json::to_value(&Rows(values.clone())).unwrap();
            assert_eq!(serde_json::from_value::<Rows>(value).unwrap(),Rows(values));
        }
    }
    #[test]
    fn malformed_geometry_and_old_arrays_are_rejected() {
        for bytes in [vec![],vec![0],vec![3,0,0,0],vec![2,0],vec![16,0],vec![2,1,0],vec![16]] {
            let wire=serde_json::to_string(&base64::encode(bytes)).unwrap();
            assert!(serde_json::from_str::<Rows>(&wire).is_err(),"{wire}");
        }
        for wire in [r#"["1"]"#,r#"[1]"#,r#"null"#,r#"true"#,r#""!bad""#] {
            assert!(serde_json::from_str::<Rows>(wire).is_err(),"{wire}");
        }
    }
    #[test]
    fn small_integers_do_not_expand_to_full_width() {
        let rows=(0..16384).collect::<Vec<i128>>();
        let wire=serde_json::to_vec(&Rows(rows.clone())).unwrap();
        let decimal=serde_json::to_vec(&rows.iter().map(ToString::to_string).collect::<Vec<_>>()).unwrap();
        assert!(wire.len()<decimal.len()/2);
        assert_eq!(serde_json::from_slice::<Rows>(&wire).unwrap(),Rows(rows));
    }
}
