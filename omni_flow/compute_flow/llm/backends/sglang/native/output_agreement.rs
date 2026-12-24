//! Bounded exact batch identities for the successful collective case. Errors
//! and oversized identities require the caller's original detailed agreement.
//! No request ownership, completion proof or cancellation state lives here.
use pyo3::{prelude::*,types::PyBytes,exceptions::PyRuntimeError};
// Fixed wire bound amortizes exact batch identities without a size collective.
const FRAME_BYTES: usize = crate::hyperparams::OUTPUT_AGREEMENT_FRAME_BYTES;
const HEADER: usize = crate::hyperparams::OUTPUT_AGREEMENT_HEADER_BYTES;

fn frame(ids:&[String],failed:bool)->Vec<u8> {
    let mut bytes=vec![0;FRAME_BYTES];bytes[..4].copy_from_slice(b"OFA1");
    let size=ids.iter().try_fold(HEADER,|n,id|n.checked_add(4)?.checked_add(id.len()));
    if failed || size.is_none_or(|n|n>FRAME_BYTES) || ids.len()>u16::MAX as usize {
        bytes[4]=1;return bytes;
    }
    bytes[6..8].copy_from_slice(&(ids.len() as u16).to_le_bytes());
    let mut offset=HEADER;
    for id in ids {
        bytes[offset..offset+4].copy_from_slice(&(id.len() as u32).to_le_bytes());offset+=4;
        bytes[offset..offset+id.len()].copy_from_slice(id.as_bytes());offset+=id.len();
    }
    bytes
}
fn verify(bytes:&[u8],ranks:usize)->Result<bool,&'static str> {
    if ranks==0 || ranks.checked_mul(FRAME_BYTES)!=Some(bytes.len()) {
        return Err("native output publication collective coverage unconfirmed");
    }
    if bytes.chunks_exact(FRAME_BYTES).any(|f|&f[..4]!=b"OFA1" || f[4]>1 || f[5]!=0) {
        return Err("native output publication collective protocol unconfirmed");
    }
    if bytes.chunks_exact(FRAME_BYTES).any(|f|f[4]!=0) {return Ok(false);}
    let first=&bytes[..FRAME_BYTES];
    if bytes.chunks_exact(FRAME_BYTES).any(|f|f!=first) {
        return Err("native output publication batch coverage unconfirmed");
    }
    let mut offset=HEADER;
    let count=u16::from_le_bytes(first[6..8].try_into().unwrap());
    for _ in 0..count {
        let end=offset.checked_add(4).filter(|end|*end<=FRAME_BYTES)
            .ok_or("native output publication collective framing unconfirmed")?;
        let size=u32::from_le_bytes(first[offset..end].try_into().unwrap()) as usize;
        offset=end.checked_add(size).filter(|end|*end<=FRAME_BYTES)
            .ok_or("native output publication collective framing unconfirmed")?;
    }
    if first[offset..].iter().any(|byte|*byte!=0) {
        return Err("native output publication collective padding unconfirmed");
    }
    Ok(true)
}
#[pyfunction]
pub fn output_agreement_frame<'py>(py:Python<'py>,identities:Vec<String>,failed:bool)->Bound<'py,PyBytes> {
    PyBytes::new(py,&frame(&identities,failed))
}
#[pyfunction]
pub fn verify_output_agreement(bytes:&[u8],ranks:usize)->PyResult<bool> {
    verify(bytes,ranks).map_err(PyRuntimeError::new_err)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_order_and_lengths_are_required() {
        let a=frame(&["ab".into(),"c".into()],false);
        let b=frame(&["a".into(),"bc".into()],false);
        assert_eq!(verify(&[a.clone(),a.clone()].concat(),2),Ok(true));
        assert!(verify(&[a.clone(),b].concat(),2).is_err());
        assert!(verify(&a,2).is_err());
    }
    #[test] fn errors_and_overflow_request_detailed_agreement() {
        let a=frame(&["a".into()],false);
        for b in [frame(&["a".into()],true),frame(&["x".repeat(FRAME_BYTES)],false)] {
            assert_eq!(verify(&[a.clone(),b].concat(),2),Ok(false));
        }
    }
}
