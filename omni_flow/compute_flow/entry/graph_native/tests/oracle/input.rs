use crate::{tmp_param::TensorSpec,weight_share::Dtype,DataFlowError};
use serde::{Deserialize,Serialize};
use serde_json::Value;
use super::metadata::AllocationInfo;
type Result<T> = std::result::Result<T,DataFlowError>;
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
pub fn dtype(name:&str)->Result<Dtype> {
    Ok(match name.strip_prefix("torch.").unwrap_or(name) {
        "bool"=>Dtype::Bool,"uint8"|"u8"=>Dtype::U8,"int8"|"i8"=>Dtype::I8,
        "uint16"|"u16"=>Dtype::U16,"int16"|"i16"=>Dtype::I16,
        "uint32"|"u32"=>Dtype::U32,"int32"|"i32"=>Dtype::I32,
        "uint64"|"u64"=>Dtype::U64,"int64"|"long"|"i64"=>Dtype::I64,
        "float16"|"half"|"f16"=>Dtype::F16,"bfloat16"|"bf16"=>Dtype::Bf16,
        "float32"|"float"|"f32"=>Dtype::F32,"float64"|"double"|"f64"=>Dtype::F64,
        "float8_e4m3fn"=>Dtype::Float8E4m3fn,"float8_e5m2"=>Dtype::Float8E5m2,
        _=>return Err(invalid("unsupported inline tensor dtype")),
    })
}
// Positive encodings are monotonic. Include the next exponent step when
// rounding overflow; E4M3FN uses its NaN code instead of infinity.
fn small_float(value:f64,mantissa:u32,bias:i32,max_finite:u16,sign_bit:u32)->u16 {
    let sign=if value.is_sign_negative(){1u16<<sign_bit}else{0};let value=value.abs();
    fn decoded(bits:u16,m:u32,bias:i32)->f64 {
        let e=(bits as u32)>>m;let fraction=(bits as u32)&((1<<m)-1);
        if e==0 {(fraction as f64)*2f64.powi(1-bias-m as i32)}
        else {((1u32<<m)+fraction) as f64*2f64.powi(e as i32-bias-m as i32)}
    }
    let mut lo=0u16;let mut hi=max_finite+1;
    while lo<hi {let mid=lo+(hi-lo)/2;if decoded(mid,mantissa,bias)<value {lo=mid+1;}else{hi=mid;}}
    let upper=lo;
    let bits=if upper==0 {0} else {
        let lower=upper-1;let a=decoded(lower,mantissa,bias);let b=decoded(upper,mantissa,bias);
        let midpoint=a+(b-a)/2.;
        if value<midpoint || (value==midpoint && lower%2==0) {lower}else{upper}
    };sign|bits
}
/// Scalar E4M3FN overflow contract. This controls numeric conversion only;
/// transporting existing FP8 storage always preserves its original bytes.
#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize,PartialEq,Eq)]
#[serde(rename_all="snake_case")]
pub enum E4m3fnOverflow {#[default] NonFinite,SaturateFinite}
pub fn encode_inline(input:&AllocationInfo)->Result<(TensorSpec,Vec<u8>)> {
    encode_inline_with_e4m3fn_overflow(input,E4m3fnOverflow::NonFinite)
}
pub fn encode_inline_with_e4m3fn_overflow(input:&AllocationInfo,overflow:E4m3fnOverflow)->Result<(TensorSpec,Vec<u8>)> {
    let dtype=dtype(&input.dtype)?;let spec=TensorSpec::contiguous(dtype,input.shape.clone());
    let size=spec.byte_len()?;let count=size/spec.element_bytes();
    fn layout(value:&Value)->Result<(Vec<usize>,usize)> {
        if let Value::Array(items)=value {
            let mut shape=vec![items.len()];let mut count=0;
            if let Some(first)=items.first() {
                let (inner,n)=layout(first)?;count=n;
                for item in &items[1..] {let (other,n)=layout(item)?;if other!=inner {return Err(invalid("ragged inline tensor"));}count+=n;}
                shape.extend(inner);
            }
            Ok((shape,count))
        } else {Ok((vec![],1))}
    }
    if layout(&input.value)?.1!=count {return Err(invalid("inline tensor value/shape count"));}
    let mut bytes=Vec::with_capacity(size);
    fn append(value:&Value,dtype:Dtype,overflow:E4m3fnOverflow,bytes:&mut Vec<u8>)->Result<()> {
        if let Value::Array(items)=value {for item in items {append(item,dtype,overflow,bytes)?;}return Ok(());}
        let number=match value {Value::Bool(b)=>if *b {1.}else{0.},Value::Number(n)=>n.as_f64().ok_or_else(||invalid("inline numeric value"))?,_=>return Err(invalid("inline tensors require numeric values"))};
        let integer=||->Result<i128> {
            if let Some(n)=value.as_i64(){return Ok(n as i128)}
            if let Some(n)=value.as_u64(){return Ok(n as i128)}
            if !number.is_finite() || number < i64::MIN as f64 || number>=u64::MAX as f64 {return Err(invalid("inline integer overflow"));}
            Ok(number.trunc() as i128)
        };
        macro_rules! signed {($t:ty)=>{{let n=integer()?;if value.is_f64() && (number< <$t>::MIN as f64 || number> <$t>::MAX as f64) {return Err(invalid("inline integer overflow"));}let n=<$t>::try_from(n).map_err(|_|invalid("inline integer overflow"))?;bytes.extend_from_slice(&n.to_le_bytes());}}}
        macro_rules! unsigned {($t:ty)=>{{let n=integer()?;let min=-(<$t>::MAX as i128);if n<min || n><$t>::MAX as i128 || (value.is_f64() && (number<min as f64 || number> <$t>::MAX as f64)) {return Err(invalid("inline integer overflow"));}bytes.extend_from_slice(&(n as $t).to_le_bytes());}}}
        match dtype {
            Dtype::Bool=>bytes.push(u8::from(number!=0.)),Dtype::I8=>signed!(i8),Dtype::I16=>signed!(i16),Dtype::I32=>signed!(i32),Dtype::I64=>signed!(i64),
            Dtype::U8=>unsigned!(u8),Dtype::U16=>unsigned!(u16),Dtype::U32=>unsigned!(u32),Dtype::U64=>{let n=value.as_u64().or_else(||value.as_bool().map(u64::from)).ok_or_else(||invalid("u64 inline value requires a nonnegative integer"))?;bytes.extend_from_slice(&n.to_le_bytes());},
            Dtype::F32=>bytes.extend_from_slice(&(number as f32).to_le_bytes()),Dtype::F64=>bytes.extend_from_slice(&number.to_le_bytes()),
            Dtype::F16=>bytes.extend_from_slice(&small_float(number as f32 as f64,10,15,0x7bff,15).to_le_bytes()),
            Dtype::Bf16=>bytes.extend_from_slice(&small_float(number as f32 as f64,7,127,0x7f7f,15).to_le_bytes()),
            Dtype::Float8E4m3fn=>{
                let encoded=small_float(number as f32 as f64,3,7,126,7) as u8;
                bytes.push(if overflow==E4m3fnOverflow::SaturateFinite {
                    (encoded&0x80)|((encoded&0x7f).min(126))
                } else {encoded});
            },
            Dtype::Float8E5m2=>bytes.push(small_float(number as f32 as f64,2,15,123,7) as u8),
        };Ok(())
    }
    append(&input.value,dtype,overflow,&mut bytes)?;
    if bytes.len()/spec.element_bytes()!=count {return Err(invalid("inline tensor value/shape count"));}
    Ok((spec,bytes))
}
