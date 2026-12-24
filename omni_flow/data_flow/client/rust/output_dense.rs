//! Versioned dense CPU output submission over the retained native service ABI.
//! Only metadata is JSON. Tensor payloads are exact bytes; the original MM tmp
//! producer remains the sole allocation, cancellation and physical-fence owner.
use super::*;
use std::collections::BTreeMap;
pub const DENSE_OUTPUT:&[u8]=b"OMDO\x01";
// Same field count as the original atomic Tmp tensor producer/export batch.
const MAX_DENSE_FIELDS:usize=256;
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {request:String,session:Option<String>,fields:Vec<Field>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Field {name:String,spec:TensorSpec,bytes:usize}
pub struct DenseSubmission {pub request:String,pub session:Option<String>,pub tensors:BTreeMap<String,(TensorSpec,Vec<u8>)>}
fn validate(name:&str,spec:&TensorSpec,bytes:usize)->Result<()> {
    if name.is_empty() || name.len()>4096 || !spec.is_contiguous()? || spec.offset!=0 || spec.byte_len()?!=bytes {
        return Err(invalid("dense output field requires exact contiguous tensor bytes"));
    }
    Ok(())
}
pub fn encode_dense(request:String,session:Option<String>,tensors:BTreeMap<String,DenseTensor>)->Result<Vec<u8>> {
    if request.is_empty() || request.len()>4096 || tensors.is_empty() || tensors.len()>MAX_DENSE_FIELDS {return Err(invalid("dense output submission bound"));}
    let mut fields=Vec::with_capacity(tensors.len());let mut blocks=Vec::with_capacity(tensors.len());
    for (name,tensor) in tensors {
        validate(&name,&tensor.spec,tensor.bytes.len())?;
        fields.push(Field {name,spec:tensor.spec,bytes:tensor.bytes.len()});blocks.push(tensor.bytes);
    }
    let header=serde_json::to_vec(&Header {request,session,fields})?;
    let size=blocks.iter().try_fold(DENSE_OUTPUT.len()+8+header.len(),|n,b|n.checked_add(b.len()))
        .filter(|n|*n<=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES).ok_or_else(||invalid("dense output exceeds native service frame"))?;
    let mut frame=Vec::with_capacity(size);frame.extend_from_slice(DENSE_OUTPUT);
    frame.extend_from_slice(&(header.len() as u64).to_le_bytes());frame.extend_from_slice(&header);
    for block in blocks {frame.extend_from_slice(&block);}
    Ok(frame)
}
pub fn decode_dense(frame:&[u8])->Result<DenseSubmission> {
    if frame.len()>omni_native_runtime::DEFAULT_MAX_FRAME_BYTES {return Err(invalid("dense output exceeds native service frame"));}
    let rest=frame.strip_prefix(DENSE_OUTPUT).ok_or_else(||invalid("unsupported dense output version"))?;
    let length=rest.get(..8).ok_or_else(||invalid("truncated dense output header"))?;
    let length=usize::try_from(u64::from_le_bytes(length.try_into().unwrap())).map_err(|_|invalid("dense output header length"))?;
    let body=rest.get(8..).unwrap();let header=body.get(..length).ok_or_else(||invalid("truncated dense output metadata"))?;
    let header:Header=serde_json::from_slice(header)?;let mut data=&body[length..];
    if header.request.is_empty() || header.request.len()>4096 || header.fields.is_empty() || header.fields.len()>MAX_DENSE_FIELDS {return Err(invalid("dense output submission bound"));}
    let mut tensors=BTreeMap::new();
    for field in header.fields {
        validate(&field.name,&field.spec,field.bytes)?;
        let block=data.get(..field.bytes).ok_or_else(||invalid("truncated dense output tensor"))?;
        if tensors.insert(field.name,(field.spec,block.to_vec())).is_some() {return Err(invalid("duplicate dense output field"));}
        data=&data[field.bytes..];
    }
    if !data.is_empty() {return Err(invalid("trailing dense output bytes"));}
    Ok(DenseSubmission {request:header.request,session:header.session,tensors})
}
impl OutputBridge {
    pub async fn publish_dense(&self,request:String,session:Option<String>,tensors:BTreeMap<String,DenseTensor>)->Result<Map<String,Value>> {
        if tensors.is_empty(){return Ok(Default::default());}
        let bytes=omni_native_runtime::task::submit_cpu(move||encode_dense(request,session,tensors))
            .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
        let reply=self.service.call(&bytes).await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
        serde_json::from_slice::<std::result::Result<Map<String,Value>,String>>(&reply)?.map_err(DataFlowError::Transfer)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_graph_vector_is_an_empty_integer_sequence() {
        // The graph adapter has no element to infer an integer dtype from.
        // Decode-only continuations use this same empty vector.
        let wrapped=crate::sdk::graph_output::value(serde_json::json!([])).unwrap();
        let allocation=serde_json::from_value(wrapped["value"].clone()).unwrap();
        let (spec,bytes)=crate::sdk::input::encode_inline(&allocation).unwrap();
        assert_eq!(spec.dtype,Dtype::Bool);
        assert_eq!(spec.shape,[0]);
        assert!(tensor_integers(&spec,&bytes).unwrap().is_empty());
        assert!(tensor_integers(&spec,&[0]).is_err());
        assert!(tensor_integers(&TensorSpec::contiguous(Dtype::Bool,vec![1]),&[0]).is_err());
    }
    #[test]
    fn integer_bytes_keep_unsigned_precision_and_reject_non_integer_storage() {
        let unsigned=[0,u64::MAX];
        assert_eq!(tensor_integers(&TensorSpec::contiguous(Dtype::U64,vec![2]),
            &unsigned.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>()).unwrap(),vec![0,i128::from(u64::MAX)]);
        assert_eq!(tensor_integers(&TensorSpec::contiguous(Dtype::I64,vec![2]),
            &[i64::MIN,i64::MAX].into_iter().flat_map(i64::to_le_bytes).collect::<Vec<_>>()).unwrap(),vec![i128::from(i64::MIN),i128::from(i64::MAX)]);
        for dtype in [Dtype::Bool,Dtype::F32,Dtype::F64] {
            assert!(tensor_integers(&TensorSpec::contiguous(dtype,vec![1]),&vec![0;dtype.bytes()]).is_err());
        }
        assert!(tensor_integers(&TensorSpec::contiguous(Dtype::I64,vec![2]),&[0;8]).is_err());
    }
    #[test]
    fn integer_dense_decoding_preserves_every_width_scalar_shape_and_byte_coverage() {
        macro_rules! check {($dtype:expr,$ty:ty,$values:expr)=>{{
            let values:[$ty;4]=$values;
            let bytes=values.into_iter().flat_map(<$ty>::to_le_bytes).collect::<Vec<_>>();
            let spec=TensorSpec::contiguous($dtype,vec![2,2]);
            assert_eq!(tensor_integers(&spec,&bytes).unwrap(),values.map(i128::from));
            let scalar=TensorSpec::contiguous($dtype,vec![]);
            assert_eq!(tensor_integers(&scalar,&bytes[..std::mem::size_of::<$ty>()]).unwrap(),vec![i128::from(values[0])]);
            assert!(tensor_integers(&spec,&bytes[..bytes.len()-1]).is_err());
            let mut excess=bytes;excess.push(0);assert!(tensor_integers(&spec,&excess).is_err());
            assert!(tensor_integers(&TensorSpec::contiguous($dtype,vec![2,0]),&[]).unwrap().is_empty());
        }}}
        check!(Dtype::I8,i8,[i8::MIN,-1,0,i8::MAX]);
        check!(Dtype::U8,u8,[0,1,0x12,u8::MAX]);
        check!(Dtype::I16,i16,[i16::MIN,-1,0x0102,i16::MAX]);
        check!(Dtype::U16,u16,[0,1,0x0102,u16::MAX]);
        check!(Dtype::I32,i32,[i32::MIN,-1,0x01020304,i32::MAX]);
        check!(Dtype::U32,u32,[0,1,0x01020304,u32::MAX]);
        check!(Dtype::I64,i64,[i64::MIN,-1,0x0102030405060708,i64::MAX]);
        check!(Dtype::U64,u64,[0,1,0x0102030405060708,u64::MAX]);
        assert!(tensor_integers(&TensorSpec::contiguous(Dtype::U64,vec![usize::MAX,2]),&[]).is_err());
        assert!(tensor_integers(&TensorSpec::contiguous(Dtype::Bool,vec![0,2]),&[]).is_err());
    }
    // Exact prior production body, retained only for an explicit local A/B.
    fn original_tensor_integers(spec:&TensorSpec,bytes:&[u8])->Result<Vec<i128>> {
        if spec.byte_len()?!=bytes.len() {return Err(invalid("integer tensor byte count"));}
        if spec.dtype==Dtype::Bool && spec.shape==[0] && bytes.is_empty() {return Ok(Vec::new());}
        if !matches!(spec.dtype,Dtype::I8|Dtype::I16|Dtype::I32|Dtype::I64|Dtype::U8|Dtype::U16|Dtype::U32|Dtype::U64) {
            return Err(invalid("token IDs require an integer tensor dtype"));
        }
        bytes.chunks_exact(spec.element_bytes()).map(|b| {
            macro_rules! n {($t:ty)=>{i128::from(<$t>::from_le_bytes(b.try_into().unwrap()))}}
            Ok(match spec.dtype {
                Dtype::I8=>i128::from(b[0] as i8),Dtype::U8=>i128::from(b[0]),
                Dtype::I16=>n!(i16),Dtype::I32=>n!(i32),Dtype::I64=>n!(i64),
                Dtype::U16=>n!(u16),Dtype::U32=>n!(u32),Dtype::U64=>n!(u64),_=>unreachable!(),
            })
        }).collect()
    }
    #[test]
    #[ignore="explicit production dense integer decoding local A/B"]
    fn integer_decoding_local_cost() {
        use std::{hint::black_box,sync::Barrier,time::Instant};
        let concurrency=std::env::var("INTEGER_BENCH_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=128).contains(&concurrency));
        for dtype in [Dtype::I8,Dtype::U8,Dtype::I16,Dtype::U16,Dtype::I32,Dtype::U32,Dtype::I64,Dtype::U64] {
            let rows=65536;let spec=TensorSpec::contiguous(dtype,vec![rows]);
            let bytes=(0..spec.byte_len().unwrap()).map(|i|i as u8).collect::<Vec<_>>();
            assert_eq!(original_tensor_integers(&spec,&bytes).unwrap(),tensor_integers(&spec,&bytes).unwrap());
            for round in 0..7 {
                let measure=|candidate:bool| {
                    let barrier=Barrier::new(concurrency);
                    let (cpu,wall)=std::thread::scope(|threads| {
                        let tasks=(0..concurrency).map(|_| {
                            let barrier=&barrier;let spec=&spec;let bytes=&bytes;
                            threads.spawn(move || {
                                barrier.wait();let start=Instant::now();let cpu=crate::service::observability::thread_cpu_ns();
                                for _ in 0..8 {black_box(if candidate {tensor_integers(black_box(spec),black_box(bytes))}
                                    else {original_tensor_integers(black_box(spec),black_box(bytes))}).unwrap();}
                                ((crate::service::observability::thread_cpu_ns()-cpu) as f64/1e3,start.elapsed().as_secs_f64()*1e6)
                            })
                        }).collect::<Vec<_>>();
                        tasks.into_iter().map(|task|task.join().unwrap()).fold((0.,0.),|(cpu,wall),(c,w)|(cpu+c,wall+w))
                    });
                    (cpu/(concurrency*8) as f64,wall/(concurrency*8) as f64)
                };
                let (old,new)=if round%2==0 {(measure(false),measure(true))} else {let new=measure(true);(measure(false),new)};
                eprintln!("integer_decode dtype={dtype:?} rows={rows} concurrency={concurrency} round={round} old_cpu_us={:.3} new_cpu_us={:.3} old_task_wall_us={:.3} new_task_wall_us={:.3}",old.0,new.0,old.1,new.1);
            }
        }
    }
    #[test]
    fn dense_submission_keeps_the_native_tmp_tensor_batch_capacity() {
        for count in [1,16,17,64,256,257] {
            let fields=(0..count).map(|i|(format!("field-{i}"),DenseTensor {
                spec:TensorSpec::contiguous(Dtype::I64,vec![1]),bytes:(i as i64).to_le_bytes().to_vec()})).collect();
            let frame=encode_dense("request".into(),None,fields);
            if count>256 {assert!(frame.is_err());}
            else {assert_eq!(decode_dense(&frame.unwrap()).unwrap().tensors.len(),count);}
        }
    }
    #[test]
    fn dense_submission_preserves_exact_bytes_and_rejects_truncation_and_shape_mismatch() {
        let bytes=[i64::MIN,0,i64::MAX].into_iter().flat_map(i64::to_le_bytes).collect::<Vec<_>>();
        let frame=encode_dense("request".into(),Some("session".into()),BTreeMap::from([("ids".into(),DenseTensor {
            spec:TensorSpec::contiguous(Dtype::I64,vec![3]),bytes:bytes.clone()})])).unwrap();
        let decoded=decode_dense(&frame).unwrap();assert_eq!(decoded.tensors["ids"].1,bytes);
        assert_eq!(decoded.tensors["ids"].0.shape,vec![3]);
        for length in [0,4,5,8,frame.len()-1] {assert!(decode_dense(&frame[..length]).is_err());}
        let mut trailing=frame;trailing.push(0);assert!(decode_dense(&trailing).is_err());
        assert!(encode_dense("request".into(),None,BTreeMap::from([("ids".into(),DenseTensor {
            spec:TensorSpec::contiguous(Dtype::I64,vec![3]),bytes:vec![0;16]})])).is_err());
    }
}
