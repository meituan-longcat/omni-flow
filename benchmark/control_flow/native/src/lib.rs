//! Explicit synthetic business interfaces. Only linked by the `benchmark` feature.
//! Execution, ACK, cancellation and drain still belong to the production runtime.
use omni_flow_control::{
    execution::{
        invocation::{CancellationToken,ForwardInvocation},
        registry::{AsyncEmit, AsyncEmitBatch, ForwardFuture},
        Forward,
    },
    extensions::{Implementation, Registry},
    runtime::models::{ActivationPayload, Fields},
    Error, Result,
};
use omni_native_runtime::service_abi::{Service, ServiceFuture};
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::Duration;
fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Protocol(message.to_string())
}

struct Fixed {
    fields: Fields,
}
impl Forward for Fixed {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}

    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn emits_single_frame(&self) -> bool {
        true
    }
    fn start(
        &self,
        _: ActivationPayload,
        invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let fields = self.fields.clone();
        let cancelled = invocation.cancellation.clone();
        Ok(Box::pin(async move {
            if cancelled.is_cancelled() {
                return Err(Error::Settled);
            }
            emit(fields).await
        }))
    }
}
struct FixedTensors {
    fields:omni_flow_data_flow_v2::sdk::graph_output::DenseFields,
    output:omni_flow_data_flow_v2::sdk::output::OutputBridge,
}
impl Forward for FixedTensors {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {self.output.execution_contract()}

    fn nonblocking_start(&self)->bool {true}
    fn emits_single_frame(&self) -> bool {
        true
    }
    fn start(&self,_:ActivationPayload,invocation:&ForwardInvocation,
        _:&mut (dyn FnMut(Fields)->Result<()>+Send),emit:AsyncEmit)->Result<ForwardFuture> {
        let fields=self.fields.clone();let output=self.output.clone();let invocation=invocation.clone();
        Ok(Box::pin(async move {
            if invocation.cancellation.is_cancelled(){return Err(Error::Settled);}
            let fields=fields.publish(Some(&output),invocation.request.gc_id().into(),Some(invocation.request.session_id().into())).await.map_err(invalid)?;
            if invocation.cancellation.is_cancelled(){return Err(Error::Settled);}
            emit(fields).await
        }))
    }
}

#[derive(Clone,Copy)]
struct Stream {
    count: usize,
    start: u64,
    decode_delay:Duration,
    emit_audio_codes: bool,
}
impl Stream {
    async fn emit(self,cancelled:CancellationToken,emit:AsyncEmit)->Result<()> {
        // The first output is immediate; only inter-token gaps are paced.
        // Keep one real in-flight emission and await the original ACK.
        for value in self.start..self.start+self.count as u64 {
            if cancelled.is_cancelled() {return Err(Error::Settled);}
            if value != self.start && !self.decode_delay.is_zero() {
                omni_native_runtime::io::sleep(self.decode_delay).await.map_err(invalid)?;
            }
            if cancelled.is_cancelled() {return Err(Error::Settled);}
            let mut fields = Fields::new();
            fields.insert("value".into(), Value::Number(value.into()));
            if self.emit_audio_codes {
                fields.insert("audio_codes".into(), Value::Number(value.into()));
            }
            emit(fields).await?;
        }
        Ok(())
    }
}

struct OmniDecode;
impl Forward for OmniDecode {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn emits_single_frame(&self) -> bool {
        true
    }
    fn start(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let cancelled = invocation.cancellation.clone();
        let code = match &input {
            ActivationPayload::Mapping(fields) => fields.get("audio_codes").cloned(),
            ActivationPayload::SharedMapping(fields) => fields.get("audio_codes").cloned(),
            ActivationPayload::Grouped(groups) => groups.flat().get("audio_codes").cloned(),
        }
        .unwrap_or(Value::Null);
        Ok(Box::pin(async move {
            if cancelled.is_cancelled() {
                return Err(Error::Settled);
            }
            let mut fields = Fields::new();
            fields.insert("decoded_audio".into(), code);
            emit(fields).await
        }))
    }
}
impl Forward for Stream {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}

    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn start(
        &self,
        _: ActivationPayload,
        invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let stream=*self;let cancelled=invocation.cancellation.clone();
        Ok(Box::pin(async move {stream.emit(cancelled,emit).await}))
    }
}
fn shape(config: &Value) -> Result<(usize, u64)> {
    let count = config["count"]
        .as_u64()
        .filter(|n| (1..=4096).contains(n))
        .ok_or_else(|| invalid("benchmark count must be in 1..=4096"))?;
    let start = config["start"].as_u64().unwrap_or(0);
    start
        .checked_add(count)
        .ok_or_else(|| invalid("benchmark range overflows"))?;
    Ok((count as usize, start))
}
fn stream_config(config:&Value)->Result<Stream> {
    let (count,start)=shape(config)?;
    let delay=match config.get("decode_delay_ms") {
        None=>0,
        Some(value)=>value.as_u64().filter(|value|*value<=60_000)
            .ok_or_else(||invalid("benchmark decode_delay_ms must be an integer in 0..=60000"))?,
    };
    let emit_audio_codes = config
        .get("emit_audio_codes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(Stream {count,start,decode_delay:Duration::from_millis(delay),emit_audio_codes})
}
struct KvStream {stream:Stream,service:Arc<omni_native_runtime::service_abi::NativeService>,memory:omni_flow_data_flow_v2::sdk::bridge::ClientBridge}
impl Forward for KvStream {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {self.service.execution_contract().union(self.memory.execution_contract())}

    fn nonblocking_start(&self)->bool {true}
    fn start(&self,input:ActivationPayload,invocation:&ForwardInvocation,
        _: &mut (dyn FnMut(Fields)->Result<()>+Send),emit:AsyncEmit)->Result<ForwardFuture> {
        let service=self.service.clone();let memory=self.memory.clone();let invocation=invocation.clone();let stream=self.stream;
        let fields=input.flat();
        Ok(Box::pin(async move {
            async fn call(service:&Arc<omni_native_runtime::service_abi::NativeService>,value:Value)->Result<Value> {
                let bytes=serde_json::to_vec(&value).map_err(invalid)?;
                let raw=service.call(&bytes).await.ok_or_else(||invalid("KV workload service stopped"))?.map_err(invalid)?;
                let reply:Value=serde_json::from_slice(&raw).map_err(invalid)?;
                if let Some(error)=reply.get("error") {return Err(invalid(error));}Ok(reply["data"].clone())
            }
            let mut preparation=Box::pin(call(&service,json!({"action":"prepare","name":invocation.request.gc_id(),
                "session":invocation.request.session_id(),"input_ids":fields.get("input_ids").ok_or_else(||invalid("KV input_ids absent"))?})));
            let allocated=tokio::select! {biased;
                value=&mut preparation=>value?,
                _=invocation.cancellation.when_cancelled()=> {
                    let cancelled=memory.cancel(invocation.request.gc_id(),Some(invocation.request.session_id())).await;
                    // A cancellation signal never abandons accepted prepare IO.
                    let drained=preparation.await;
                    if let Ok(value)=drained {
                        call(&service,json!({"action":"release","request":value["request"],"operation":value["operation"]})).await?;
                    }
                    cancelled.map_err(invalid)?;
                    return Err(Error::Settled);
                }
            };
            let emit=if allocated["history"]==true || allocated["kv_publish"]==true {
                let service=service.clone();let request=allocated["request"].clone();let operation=allocated["operation"].clone();
                Arc::new(move |fields:Fields| {let service=service.clone();let request=request.clone();let operation=operation.clone();let emit=emit.clone();
                    Box::pin(async move {call(&service,json!({"action":"decode","request":request,"operation":operation,"value":fields["value"]})).await?;emit(fields).await}) as ForwardFuture
                }) as AsyncEmit
            }else{emit};
            let result=stream.emit(invocation.cancellation.clone(),emit).await;
            // Always join real release, including cancelled/failed emission.
            let released=call(&service,json!({"action":"release","request":allocated["request"],"operation":allocated["operation"]})).await;
            result?;released?;Ok(())
        }))
    }
}
struct OmniParse {
    images: usize,
    text_len: usize,
}
impl Forward for OmniParse {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn start(
        &self,
        _: ActivationPayload,
        invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let emit_batch: AsyncEmitBatch = Arc::new(move |frames| {
            let emit = emit.clone();
            Box::pin(async move {
                let mut inflight = Vec::with_capacity(frames.len());
                for frame in frames {
                    inflight.push(emit(frame));
                }
                let results = omni_native_runtime::task::collect_bounded(
                    inflight.into_iter(),
                    std::num::NonZeroUsize::new(32).unwrap(),
                )
                .await;
                for result in results {
                    result?;
                }
                Ok(())
            })
        });
        self.start_batched(invocation, emit_batch)
    }
    fn start_with_batch(
        &self,
        _: ActivationPayload,
        invocation: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        _: AsyncEmit,
        emit_batch: AsyncEmitBatch,
    ) -> Result<ForwardFuture> {
        self.start_batched(invocation, emit_batch)
    }
}
impl OmniParse {
    fn start_batched(
        &self,
        invocation: &ForwardInvocation,
        emit_batch: AsyncEmitBatch,
    ) -> Result<ForwardFuture> {
        let images = self.images;
        let text_len = self.text_len;
        let cancelled = invocation.cancellation.clone();
        let gc_id = invocation.request.gc_id().to_owned();
        Ok(Box::pin(async move {
            if cancelled.is_cancelled() {
                return Err(Error::Settled);
            }
            let mut frames = Vec::with_capacity(images + 1);
            for idx in 0..images {
                let hash_id = format!("{gc_id}:img:{idx}");
                let frame = json!({
                    "image": idx,
                    "hash_id": hash_id,
                    "modality_offset": idx * 16,
                    "modality_source_length": 16,
                    "pad_token_id": 151655,
                })
                .as_object()
                .unwrap()
                .clone();
                frames.push(frame);
            }
            let text_frame = json!({
                "full_text_ids": vec![1u32; text_len],
                "image_count": images,
                "request_step": 0,
                "max_new_tokens": 128,
                "sampling_params": {"temperature": 0.0},
                "input_extra_infos": {"source": "omni_join_bench"},
            })
            .as_object()
            .unwrap()
            .clone();
            frames.push(text_frame);
            emit_batch(frames).await
        }))
    }
}

pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context("benchmark.fixed_tensors",Arc::new(|config,context| {
        let fields=config.as_object().ok_or_else(||invalid("benchmark fixed fields must be an object"))?.clone();
        Ok(Implementation::Forward(Arc::new(FixedTensors {
            fields:omni_flow_data_flow_v2::sdk::graph_output::dense_fields(fields,&[]).map_err(invalid)?,
            output:context.output.ok_or_else(||invalid("fixed tensors require original MM output service"))?,
        })))
    }))?;
    registry.register_with_context("benchmark.kv_stream",Arc::new(|config,context| {
        Ok(Implementation::Forward(Arc::new(KvStream {stream:stream_config(&config)?,memory:context.memory
            .ok_or_else(||invalid("KV stream requires original request cancellation service"))?,service:context.forward
            .ok_or_else(||invalid("KV stream requires retained original MM workload service"))?})))
    }))?;
    registry.register(
        "benchmark.fixed_fields",
        Arc::new(|config| {
            Ok(Implementation::Forward(Arc::new(Fixed {
                fields: config
                    .as_object()
                    .ok_or_else(|| invalid("benchmark fixed fields must be an object"))?
                    .clone(),
            })))
        }),
    )?;
    registry.register(
        "benchmark.omni_parse",
        Arc::new(|config| {
            let images = config["images"]
                .as_u64()
                .filter(|n| (1..=64).contains(n))
                .ok_or_else(|| invalid("benchmark omni_parse images must be in 1..=64"))?
                as usize;
            let text_len = config["text_len"].as_u64().unwrap_or(128) as usize;
            Ok(Implementation::Forward(Arc::new(OmniParse { images, text_len })))
        }),
    )?;
    registry.register(
        "benchmark.omni_encode",
        Arc::new(|_| {
            let backend = move |batch: omni_flow_control::support::batching::BatchMap,
                                emit: &mut dyn FnMut(serde_json::Value) -> omni_flow_control::support::batching::BatchResult<()>| {
                let mut out = serde_json::Map::with_capacity(batch.len());
                for (idx, (dispatch_id, _)) in batch.into_iter().enumerate() {
                    out.insert(
                        dispatch_id,
                        json!({
                            "visual_emb": idx,
                            "input_deepstack_embeds": idx,
                            "image_grid_thw": [1, 4, 4],
                        }),
                    );
                }
                emit(serde_json::Value::Object(out))
            };
            Ok(Implementation::BatchForward(Arc::new(backend)))
        }),
    )?;
    registry.register(
        "benchmark.omni_decode",
        Arc::new(|_| Ok(Implementation::Forward(Arc::new(OmniDecode)))),
    )?;
    registry.register(
        "benchmark.stream",
        Arc::new(|config| {
            Ok(Implementation::Forward(Arc::new(stream_config(&config)?)))
        }),
    )?;
    registry.register(
        "benchmark.http_stream",
        Arc::new(|config| {
            let stream=stream_config(&config)?;
            let handler: omni_flow_control::transport::http::Handler =
                Arc::new(move |_, exchange| {
                    Box::pin(async move {
                        exchange.start(
                            200,
                            vec![("content-type".into(), "application/x-ndjson".into())],
                        )?;
                        for value in stream.start..stream.start + stream.count as u64 {
                            if value != stream.start && !stream.decode_delay.is_zero() {omni_native_runtime::io::sleep(stream.decode_delay).await?;}
                            let mut bytes =
                                serde_json::to_vec(&json!({"kind":"wait","data":{"value":value}}))
                                    .map_err(std::io::Error::other)?;
                            bytes.push(b'\n');
                            exchange.write(bytes.into()).await?;
                        }
                        exchange
                            .write(
                                b"{\"kind\":\"finish\",\"data\":{\"__system_finish__\":[]}}\n"
                                    .as_slice()
                                    .to_vec()
                                    .into(),
                            )
                            .await?;
                        exchange.finish().await
                    })
                });
            Ok(Implementation::Http(omni_flow_control::extensions::HttpImplementation::new(handler,omni_flow_control::extensions::ExecutionContract::NATIVE)))
        }),
    )
}

/// No MM process, tensor storage or resource ownership. This inline-scalar
/// measurement boundary uses the existing versioned service ABI, never a
/// replacement runtime or a fake completion for real IO.
#[derive(Default)]
pub struct EmptyService(AtomicU64);
impl Service for EmptyService {
    // This fixed provider only parses/serializes JSON and increments its own
    // scalar receipt counter. It invokes no Python or delegated service; the
    // declaration covers every supported and rejected request/cleanup action.
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn call(&self, request: Vec<u8>) -> ServiceFuture {
        let request = serde_json::from_slice::<Value>(&request);
        let reply = match request.as_ref().ok().and_then(|v| v["action"].as_str()) {
            Some("capabilities") => serde_json::to_value(omni_flow_data_flow_v2::protocol::Response::ok(
                serde_json::to_value(omni_flow_data_flow_v2::sdk::bridge::ClientCapabilities::no_physical_resources()).unwrap(),
            )).unwrap(),
            Some("begin") => serde_json::to_value(omni_flow_data_flow_v2::protocol::Response::ok(
                json!(self.0.fetch_add(1, Ordering::Relaxed) + 1),
            ))
            .unwrap(),
            Some("cancel" | "end" | "prepare" | "release" | "finish" | "interrupt_capacity_waits") => {
                serde_json::to_value(omni_flow_data_flow_v2::protocol::Response::ok(json!(true)))
                    .unwrap()
            }
            _ => {
                json!({"status":"error","kind":"invalid","message":"unsupported inline-scalar benchmark action"})
            }
        };
        Box::pin(async move { serde_json::to_vec(&reply).unwrap() })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scalar_provider_explicitly_has_no_physical_mm_generation() {
        use omni_flow_data_flow_v2::sdk::bridge::{ClientBridge,ClientCommand};
        use omni_native_runtime::service_abi::{ExportedService,NativeService};
        let exported=ExportedService::new(Arc::new(EmptyService::default()));
        let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        // Exercise the same native gate used before startup capabilities and
        // resource cleanup, through the real exported/imported ABI table.
        service.require_native_framework("request resource capabilities",false).unwrap();
        service.require_native_framework("request resource cleanup",false).unwrap();
        let cleanup=omni_flow_data_flow_v2::sdk::bridge::CleanupBridge::new(service.clone());
        let client=ClientBridge::new(service);
        omni_native_runtime::task::block_on(async {
            let binding=client.request_binding().await.unwrap();
            let first=binding.begin("first",Some("session")).await.unwrap();
            let second=binding.begin("second",Some("session")).await.unwrap();
            assert_eq!(first.generation(),None);assert_eq!(second.generation(),None);
            assert_eq!(first.interrupt_capacity_waits().await.unwrap(),json!(true));
            assert_eq!(client.call(ClientCommand::Begin{name:"third".into(),session:None}).await.unwrap(),json!(3));
            assert_eq!(binding.scope_kind(),omni_flow_data_flow_v2::sdk::bridge::RequestScopeKind::NoPhysicalResourcesV1);
            assert_eq!(client.cancel("first",Some("session")).await.unwrap(),json!(true));
            assert_eq!(client.call(ClientCommand::End{name:"first".into(),session:Some("session".into()),cancel:true}).await.unwrap(),json!(true));
            use omni_flow_data_flow_v2::sdk::bridge::CleanupCommand;
            for command in [
                CleanupCommand::Prepare{name:"first".into(),session:Some("session".into()),cancel:true},
                CleanupCommand::Release{name:"first".into(),session:Some("session".into()),streams:Default::default()},
                CleanupCommand::Finish{name:"first".into(),session:Some("session".into()),cancel:true,streams:Default::default()},
            ] {assert_eq!(cleanup.call(command).await.unwrap(),json!(true));}
            // A native contract does not waive this provider's action schema.
            assert!(client.call(ClientCommand::Load{dp_size:1}).await.unwrap_err().to_string().contains("unsupported inline-scalar benchmark action"));
        });
    }
    #[test]
    fn count_and_range_are_bounded() {
        for count in [0, 4097] {
            assert!(shape(&json!({"count":count})).is_err());
        }
        assert!(shape(&json!({"count":1,"start":u64::MAX})).is_err());
        assert_eq!(shape(&json!({"count":256,"start":0})).unwrap(), (256, 0));
    }
    #[test]
    fn decode_wait_is_explicit_and_bounded() {
        assert!(stream_config(&json!({"count":6,"start":1})).unwrap().decode_delay.is_zero());
        assert_eq!(stream_config(&json!({"count":6,"start":1,"decode_delay_ms":10})).unwrap().decode_delay,Duration::from_millis(10));
        for delay in [json!(-1),json!(60001),json!(1.5),json!("10"),Value::Null] {
            assert!(stream_config(&json!({"count":6,"decode_delay_ms":delay})).is_err());
        }
    }
    #[test]
    fn first_token_is_immediate_and_later_decode_gaps_are_preserved() {
        use std::{future::Future,sync::Mutex,task::{Context,Waker},time::Instant};
        let stream=stream_config(&json!({"count":6,"start":1,"decode_delay_ms":10})).unwrap();
        let rows=Arc::new(Mutex::new(Vec::new()));let output=rows.clone();
        let emit:AsyncEmit=Arc::new(move |fields| {let rows=output.clone();Box::pin(async move {
            rows.lock().unwrap().push((fields["value"].as_u64().unwrap(),Instant::now()));Ok(())
        })});
        omni_native_runtime::task::block_on(omni_native_runtime::io::sleep(Duration::from_millis(1))).unwrap();
        let mut stream=Box::pin(stream.emit(CancellationToken::default(),emit));
        assert!(stream.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        assert_eq!(rows.lock().unwrap().iter().map(|(value,_)|*value).collect::<Vec<_>>(),vec![1]);
        omni_native_runtime::task::block_on(stream).unwrap();
        let rows=rows.lock().unwrap();assert_eq!(rows.iter().map(|(value,_)|*value).collect::<Vec<_>>(),vec![1,2,3,4,5,6]);
        let mut previous=rows[0].1;
        for (_,at) in rows.iter().skip(1) {assert!(*at-previous>=Duration::from_millis(10));previous=*at;}
    }
    #[test]
    fn failed_emission_does_not_start_another_decode() {
        use std::sync::Mutex;
        let stream=stream_config(&json!({"count":6,"start":1,"decode_delay_ms":10})).unwrap();
        let rows=Arc::new(Mutex::new(Vec::new()));let output=rows.clone();
        let emit:AsyncEmit=Arc::new(move |fields| {let rows=output.clone();Box::pin(async move {
            let value=fields["value"].as_u64().unwrap();rows.lock().unwrap().push(value);
            if value==3 {return Err(Error::Settled);}Ok(())
        })});
        assert!(matches!(omni_native_runtime::task::block_on(stream.emit(CancellationToken::default(),emit)),Err(Error::Settled)));
        assert_eq!(*rows.lock().unwrap(),vec![1,2,3]);
    }
}
