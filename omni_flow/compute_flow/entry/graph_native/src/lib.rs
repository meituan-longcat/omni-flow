//! Entry graph adapters, statically linked with the existing graph execution owner.
use omni_flow_compute_entry::text_request::{Config, Parser};
use omni_flow_control::{
    execution::{
        invocation::ForwardInvocation,
        registry::{AsyncEmit, ForwardFuture},
        Forward,
    },
    extensions::{Implementation, Registry},
    runtime::models::{ActivationPayload, Fields},
    Error, Result,
};
use omni_flow_data_flow_v2::sdk::{
    graph_output,
    output::{self, OutputBridge},
};
use std::sync::Arc;
mod dense_input;
#[cfg(feature="benchmark")]
mod benchmark_tokens;
mod http_speech;

#[derive(Clone, Default)]
pub struct RequestContext {
    pub session_id: String,
    pub request_id: String,
}

pub use omni_flow_data_flow_v2::weight_share::Dtype;
/// A text parser can hand its token column to the shared tensor projection
/// without creating a JSON number for every token. Other adapters retain their
/// actual parse_with_context override through the default implementation.
pub struct ParsedColumns {
    pub fields: Fields,
    pub token_ids: Option<Vec<u32>>,
}
pub trait RequestParser: Send + Sync {
    /// prepare() may be user code; default to isolated execution.
    fn nonblocking_prepare(&self)->bool {false}
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::UNVERIFIED
    }
    fn prepare<'a>(
        &'a self,
        fields: Fields,
        _context: &'a RequestContext,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = omni_flow_compute_entry::Result<Fields>> + Send + 'a>,
    > {
        Box::pin(async move { Ok(fields) })
    }
    /// Explicit paired read-only preparation contract. Custom implementations
    /// default to owned input and cannot be silently bypassed.
    fn borrowed_text_parser(&self) -> Option<&Parser> { None }
    fn tensor_dtypes(&self) -> &'static [(&'static str, Dtype)] {
        &[]
    }
    /// File metadata validation must use the native IO lane, not a CPU worker.
    fn blocking_io(&self) -> bool {
        false
    }
    fn parse_columns_with_context(&self,fields:Fields,context:&RequestContext)
        ->omni_flow_compute_entry::Result<Vec<ParsedColumns>> {
        self.parse_with_context(fields,context).map(|frames|frames.into_iter()
            .map(|fields|ParsedColumns {fields,token_ids:None}).collect())
    }
    fn parse(&self, fields: Fields) -> omni_flow_compute_entry::Result<Vec<Fields>>;
    fn parse_with_context(
        &self,
        fields: Fields,
        _context: &RequestContext,
    ) -> omni_flow_compute_entry::Result<Vec<Fields>> {
        self.parse(fields)
    }
}
impl RequestParser for Parser {
    fn nonblocking_prepare(&self)->bool {true}
    fn borrowed_text_parser(&self) -> Option<&Parser> { Some(self) }
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(&self,fields:Fields,_context:&RequestContext)
        ->omni_flow_compute_entry::Result<Vec<ParsedColumns>> {
        self.prepare_tokens(fields).map(|(prepared,ids)|vec![ParsedColumns {fields:prepared.fields,token_ids:Some(ids)}])
    }
    fn parse(&self, fields: Fields) -> omni_flow_compute_entry::Result<Vec<Fields>> {
        Parser::parse(self, fields).map(|v| vec![v])
    }
}
impl<P: omni_flow_compute_entry::tts_request::Policy> RequestParser
    for omni_flow_compute_entry::tts_request::Parser<P>
{
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        self.policy.execution_contract()
    }
    fn parse(&self, fields: Fields) -> omni_flow_compute_entry::Result<Vec<Fields>> {
        Self::parse(self, fields).map(|v| vec![v])
    }
}
pub fn implementation(
    parser: Arc<dyn RequestParser>,
    output: Option<OutputBridge>,
) -> Result<Implementation> {
    parser.execution_contract().require_native_framework("Entry request parser",false).map_err(invalid)?;
    if let Some(output)=&output {output.require_native_framework("Entry request parser output",false).map_err(invalid)?;}
    Ok(Implementation::Forward(Arc::new(ParseRequest {
        parser,
        output,
        dense: None,
        media: None,
    })))
}
/// All native Entry parsers use the same role-owned media ledger. Factory
/// adapters only declare their parser; no per-model staging algorithm exists.
pub fn implementation_with_context(parser:Arc<dyn RequestParser>,context:omni_flow_control::extensions::Context)->Result<Implementation> {
    parser.execution_contract().require_native_framework("Entry request parser",false).map_err(invalid)?;
    if let Some(output)=&context.output {output.require_native_framework("Entry request parser output",false).map_err(invalid)?;}
    if let Some(media)=&context.media {media.execution_contract().require_native_framework("Entry media staging",false).map_err(invalid)?;}
    Ok(Implementation::Forward(Arc::new(ParseRequest {parser,output:context.output,dense:None,media:context.media})))
}
struct ParseRequest {
    parser: Arc<dyn RequestParser>,
    output: Option<OutputBridge>,
    dense: Option<Arc<dense_input::Config>>,
    media: Option<Arc<omni_flow_control::roles::media_scopes::MediaScopes>>,
}
#[derive(Clone, Copy)]
enum TensorOutputStorage {
    RequestTmp,
    Inline,
}

enum ParserFrame {
    RequestTmp(graph_output::DenseFields, Option<dense_input::Plan>),
    Inline(Fields, Option<dense_input::Plan>),
}

fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
/// Preserve native IO uncertainty for the original graph owner's failure fence.
fn native_io_error(error: omni_flow_data_flow_v2::types::DataFlowError) -> Error {
    use omni_flow_data_flow_v2::types::DataFlowError;
    let uncertain = matches!(
        &error,
        DataFlowError::Quarantined(_)
            | DataFlowError::Transfer(_)
            | DataFlowError::Io(_)
            | DataFlowError::Protocol(_)
            | DataFlowError::Stopping
    );
    Error::Sdk {
        key: "native-data-flow".into(),
        message: error.to_string(),
        rpc: false,
        detail: omni_flow_control::SdkErrorPayload::new(error),
        uncertain,
        pending_delivery: false,
    }
}
impl Forward for ParseRequest {
    fn nonblocking_future(&self)->bool {self.parser.nonblocking_prepare()}
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract;
        self.parser.execution_contract().union(self.output.as_ref().map(OutputBridge::execution_contract)
            .unwrap_or(ExecutionContract::NATIVE)).union(self.media.as_ref().map(|m|m.execution_contract()).unwrap_or(ExecutionContract::NATIVE))
    }
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn start(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
    ) -> Result<ForwardFuture> {
        let emit_batch: omni_flow_control::execution::registry::AsyncEmitBatch = {
            let emit = emit.clone();
            Arc::new(move |frames| {
                let emit = emit.clone();
                Box::pin(async move {
                    let mut inflight = Vec::with_capacity(frames.len());
                    for fields in frames {
                        inflight.push(emit(fields));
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
            })
        };
        self.start_with_batch(input, invocation, _emit, emit, emit_batch)
    }
    fn start_with_batch(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit: AsyncEmit,
        emit_batch: omni_flow_control::execution::registry::AsyncEmitBatch,
    ) -> Result<ForwardFuture> {
        self.execution_contract().require_native_framework("Entry request parser execution",false).map_err(invalid)?;
        if invocation
            .config
            .get("join_mode")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        {
            return Err(invalid("native request parser requires join_mode=true"));
        }
        let storage = match invocation.config.get("tensor_output_storage") {
            None => TensorOutputStorage::RequestTmp,
            Some(value) => match value.as_str() {
                Some("request_tmp") => TensorOutputStorage::RequestTmp,
                Some("inline") => TensorOutputStorage::Inline,
                _ => {
                    return Err(invalid(
                        "tensor_output_storage must be request_tmp or inline",
                    ))
                }
            },
        };
        #[cfg(not(feature="benchmark"))]
        if invocation.config.contains_key("benchmark_fixed_token_tensor") {
            return Err(invalid("fixed token tensor requires a benchmark build"));
        }
        #[cfg(feature="benchmark")]
        let fixed_tokens = invocation.config.get("benchmark_fixed_token_tensor")
            .map(|v|serde_json::from_value::<benchmark_tokens::FixedTokens>(v.clone()).map_err(invalid)).transpose()?;
        #[cfg(feature="benchmark")]
        if let Some(fixed) = &fixed_tokens {
            fixed.validate()?;
            if self.parser.borrowed_text_parser().is_none() || self.dense.is_some()
                || !matches!(storage,TensorOutputStorage::RequestTmp) {
                return Err(invalid("fixed token benchmark requires shared text parser, request tmp output and no dense hook"));
            }
        }
        let invocation_fixed_mask = invocation.config.contains_key("benchmark_fixed_token_tensor");
        let context = RequestContext {
            session_id: invocation.request.session_id().into(),
            request_id: invocation.request.gc_id().into(),
        };
        let parser = self.parser.clone();
        let output = self.output.clone();
        let dense = self.dense.clone();
        let media=self.media.clone();
        let media_request=invocation.request.clone();
        let diagnostic=omni_flow_control::observability::first_output::FirstOutput::once("parser_prepare",&invocation.request);
        let dense_cancellation = dense
            .as_ref()
            .map(|_| invocation.cancellation.native_cancellation());
        let cancel = invocation.cancellation.clone();
        Ok(Box::pin(async move {
            let (dense_cancel, _dense_subscription) = match dense_cancellation {
                Some((token, subscription)) => (Some(token), Some(subscription)),
                None => (None, None),
            };
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }

            // This local immutable path retains both the executing input and
            // running-query snapshot. No MM IO or business prepare is skipped.
            if !invocation_fixed_mask && dense.is_none() && !parser.blocking_io() && matches!(storage,TensorOutputStorage::RequestTmp) {
                if let (Some(_),ActivationPayload::SharedMapping(shared))=(parser.borrowed_text_parser(),&input) {
                    if shared.iter().all(|(_,value)|graph_output::is_plain_value(value)) {
                        if let Some(controls)=Parser::pretokenized_controls(shared.iter()) {
                            let controls=if let Some(output)=&output {
                                output.materialize(controls).await.map_err(invalid)?
                            } else {
                                let plan=output::plan(controls,"cpu").map_err(invalid)?;
                                if !plan.reads.is_empty() {return Err(invalid("native parser requires MM output service for physical inputs"));}
                                output::finish(plan.fields)
                            };
                            if cancel.is_cancelled() {return Err(Error::Settled);}
                            let serde_json::Value::Object(controls)=controls else {return Err(invalid("request fields must be an object"));};
                            let controls=if let Some(media)=&media {
                                media.prepare_request(media_request.clone(),controls).await?
                            } else {omni_flow_control::roles::media_scopes::prepare_without_store(controls).await?};
                            // Same actual parser hook and same order as owned path.
                            let controls=parser.prepare(controls,&context).await.map_err(invalid)?;
                            if cancel.is_cancelled() {return Err(Error::Settled);}
                            diagnostic.mark("cpu_queued");
                            let cpu_diagnostic=diagnostic.clone();
                            let shared=shared.clone();let parser=parser.clone();
                            let pending=omni_native_runtime::task::submit_business_cpu(move || {
                                cpu_diagnostic.mark("cpu_running");
                                let result=(|| {
                                let ids=Parser::borrowed_token_ids(shared.get("input_request").expect("selected request"))
                                    .expect("immutable token selection");
                                let fields=parser.borrowed_text_parser().expect("paired parser capability")
                                    .parse_borrowed_tokens(controls,ids).map_err(invalid)?;
                                graph_output::DenseFields::with_borrowed_tensor(fields,"full_text_ids",ids,parser.tensor_dtypes()).map_err(invalid)
                                })();
                                cpu_diagnostic.mark("cpu_finished");
                                result
                            }).map_err(invalid)?;
                            let frame=pending.await.ok_or_else(||invalid("native parser computation stopped"))??;
                            diagnostic.mark("cpu_resumed");
                            if cancel.is_cancelled() {return Err(Error::Settled);}
                            diagnostic.mark("publish_begin");
                            let fields=frame.publish(output.as_ref(),context.request_id.clone(),Some(context.session_id.clone()))
                                .await.map_err(invalid)?;
                            diagnostic.mark("publish_returned");
                            if cancel.is_cancelled() {return Err(Error::Settled);}
                            emit(fields).await?;return Ok(());
                        }
                    }
                }
            }
            let fields = input.into_flat();
            let fields = if let Some(output) = &output {
                output.materialize(fields).await.map_err(invalid)?
            } else {
                let plan = output::plan(fields, "cpu").map_err(invalid)?;
                if !plan.reads.is_empty() {
                    return Err(invalid(
                        "native parser requires MM output service for physical inputs",
                    ));
                }
                output::finish(plan.fields)
            };
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }
            let fields = match fields {
                serde_json::Value::Object(fields)=>fields,
                _=>return Err(invalid("request fields must be an object")),
            };
            // Identity hashing/tree normalization is CPU work; scope publication
            // awaits the original BlobStore service outside the CPU executor.
            let (fields, publication)=if let Some(media)=&media {
                media.prepare_publication(media_request.clone(),fields).await?
            } else {
                (omni_flow_control::roles::media_scopes::prepare_without_store(fields).await?, None)
            };
            let fields = parser.prepare(fields, &context).await.map_err(invalid)?;
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }
            let types = parser.tensor_dtypes();
            let io = parser.blocking_io();
            let dense_context = dense.as_ref().map(|_| context.clone());
            let output_request = context.request_id.clone();
            let output_session = Some(context.session_id.clone());
            let dense_plan = dense.clone();
            diagnostic.mark("cpu_queued");
            let cpu_diagnostic=diagnostic.clone();
            let work = move || {
                cpu_diagnostic.mark("cpu_running");
                #[cfg(feature="benchmark")]
                if let Some(fixed) = fixed_tokens {
                    let result=fixed.prepare(parser.borrowed_text_parser().expect("validated token mask"),fields)
                        .map(|frame|vec![ParserFrame::RequestTmp(frame,None)])
                        .map_err(|e|omni_flow_compute_entry::Error::Protocol(e.to_string()));
                    cpu_diagnostic.mark("cpu_finished");
                    return result;
                }
                let result=parser
                    .parse_columns_with_context(fields, &context)
                    .and_then(|frames| {
                        frames
                            .into_iter()
                            .map(|ParsedColumns {fields:mut frame,token_ids}| {
                                let dense = dense_plan
                                    .as_ref()
                                    .map(|dense|match token_ids.as_deref() {
                                        Some(ids)=>dense_input::plan_typed(dense,&frame,&context,storage,ids),
                                        None=>dense_input::plan(dense,&frame,&context,storage),
                                    })
                                    .transpose()
                                    .map_err(|error| {
                                        omni_flow_compute_entry::Error::Protocol(error.to_string())
                                    })?;
                                let projected = match storage {
                                    TensorOutputStorage::RequestTmp => {
                                        let projected=match token_ids {
                                            Some(ids)=>graph_output::DenseFields::with_u32_tensor(frame,"full_text_ids",ids,types),
                                            None=>graph_output::dense_fields(frame,types),
                                        };
                                        projected.map(|frame| ParserFrame::RequestTmp(frame, dense))
                                    }
                                    // Long-lived graph sources can declare inline output
                                    // when downstream accepts source-free typed values.
                                    TensorOutputStorage::Inline => {
                                        if let Some(ids)=token_ids {
                                            if frame.contains_key("full_text_ids") {
                                                return Err(omni_flow_compute_entry::Error::Protocol("typed token column conflicts with output field".into()));
                                            }
                                            // Preserve the original first-column validation order.
                                            let mut whole=Fields::new();whole.insert("full_text_ids".into(),serde_json::json!(ids));
                                            whole.extend(frame);frame=whole;
                                        }
                                        graph_output::typed_fields(frame, types)
                                            .map(|frame| ParserFrame::Inline(frame, dense))
                                    }
                                };
                                projected.map_err(|error| {
                                    omni_flow_compute_entry::Error::Protocol(error.to_string())
                                })
                            })
                            .collect::<omni_flow_compute_entry::Result<Vec<_>>>()
                    });
                cpu_diagnostic.mark("cpu_finished");
                result
            };
            let pending = if io {
                omni_native_runtime::io::submit_blocking(work).map_err(invalid)?
            } else {
                omni_native_runtime::task::submit_business_cpu(work).map_err(invalid)?
            };
            let prepared = pending
                .await
                .ok_or_else(|| invalid("native parser computation stopped"))?
                .map_err(invalid)?;
            diagnostic.mark("cpu_resumed");
            // The accepted CPU job and native MM reads physically finish before cancellation returns.
            if cancel.is_cancelled() {
                return Err(Error::Settled);
            }
            if prepared.len() <= 1 {
                for frame in prepared {
                    if cancel.is_cancelled() {
                        return Err(Error::Settled);
                    }
                    diagnostic.mark("publish_begin");
                    let (fields, dense_input) = match frame {
                        ParserFrame::RequestTmp(frame, dense) => (
                            frame
                                .publish(
                                    output.as_ref(),
                                    output_request.clone(),
                                    output_session.clone(),
                                )
                                .await
                                .map_err(invalid)?,
                            dense,
                        ),
                        ParserFrame::Inline(fields, dense) => (fields, dense),
                    };
                    diagnostic.mark("publish_returned");
                    if cancel.is_cancelled() {
                        return Err(Error::Settled);
                    }
                    let fields = if let Some(input) = dense_input {
                        dense_input::prepare(
                            dense
                                .as_ref()
                                .expect("dense plan has its startup configuration"),
                            output
                                .as_ref()
                                .ok_or_else(|| invalid("dense input requires MM output service"))?,
                            dense_context
                                .as_ref()
                                .expect("dense plan has its request context"),
                            fields,
                            input,
                            dense_cancel
                                .as_ref()
                                .expect("dense plan has its cancellation subscription"),
                        )
                        .await?
                    } else {
                        fields
                    };
                    emit(fields).await?;
                }
            } else {
                let mut batch_frames = Vec::with_capacity(prepared.len());
                for frame in prepared {
                    if cancel.is_cancelled() {
                        return Err(Error::Settled);
                    }
                    diagnostic.mark("publish_begin");
                    let (fields, dense_input) = match frame {
                        ParserFrame::RequestTmp(frame, dense) => (
                            frame
                                .publish(
                                    output.as_ref(),
                                    output_request.clone(),
                                    output_session.clone(),
                                )
                                .await
                                .map_err(invalid)?,
                            dense,
                        ),
                        ParserFrame::Inline(fields, dense) => (fields, dense),
                    };
                    diagnostic.mark("publish_returned");
                    if cancel.is_cancelled() {
                        return Err(Error::Settled);
                    }
                    let fields = if let Some(input) = dense_input {
                        dense_input::prepare(
                            dense
                                .as_ref()
                                .expect("dense plan has its startup configuration"),
                            output
                                .as_ref()
                                .ok_or_else(|| invalid("dense input requires MM output service"))?,
                            dense_context
                                .as_ref()
                                .expect("dense plan has its request context"),
                            fields,
                            input,
                            dense_cancel
                                .as_ref()
                                .expect("dense plan has its cancellation subscription"),
                        )
                        .await?
                    } else {
                        fields
                    };
                    batch_frames.push(fields);
                }
                if !batch_frames.is_empty() {
                    emit_batch(batch_frames).await?;
                }
            }
            // Successful DATA receipts prove every receiver has acquired its
            // own media capability. Errors keep the publication in the same
            // request ledger until physical terminal cleanup confirms drain.
            if let (Some(media), Some(publication)) = (&media, publication) {
                media.release_publication(media_request, publication).await?;
            }
            Ok(())
        }))
    }
}
struct ChatEnvelope(omni_flow_compute_entry::http_request::ChatEnvelope);
impl omni_flow_control::extensions::Transform for ChatEnvelope {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: serde_json::Value) -> Result<serde_json::Value> {
        self.0.convert(value).map_err(invalid)
    }
}
pub fn register(registry: &Registry) -> Result<()> {
    http_speech::register(registry)?;
    model_catalog::register(registry)?;
    registry.register(
        "entry.chat_envelope",
        Arc::new(|config| {
            let policy: omni_flow_compute_entry::http_request::ChatEnvelope =
                serde_json::from_value(config).map_err(invalid)?;
            policy.validate().map_err(invalid)?;
            Ok(Implementation::Transform(Arc::new(ChatEnvelope(policy))))
        }),
    )?;
    registry.register_with_context(
        "entry.parse_multimodal_request",
        Arc::new(|config, context| {
            let config: multimodal::Config = serde_json::from_value(config).map_err(invalid)?;
            implementation_with_context(
                Arc::new(multimodal::Parser::new(config).map_err(invalid)?),
                context,
            )
        }),
    )?;
    registry.register_with_context(
        "entry.parse_text_request",
        Arc::new(|mut config, context| {
            // This optional preprocessing capability is bound at startup; all
            // other tokenizer settings retain their original strict codec.
            let dense = config
                .as_object_mut()
                .ok_or_else(|| invalid("text parser config must be an object"))?
                .remove("random_dense_input")
                .map(serde_json::from_value::<dense_input::Config>)
                .transpose()
                .map_err(invalid)?;
            if let Some(dense) = &dense {
                dense.validate()?;
                if context.output.is_none() {
                    return Err(invalid("dense input requires MM output service"));
                }
            }
            let config: Config = serde_json::from_value(config).map_err(invalid)?;
            if let Some(output)=&context.output {output.require_native_framework("Entry text parser output",false).map_err(invalid)?;}
            Ok(Implementation::Forward(Arc::new(ParseRequest {
                parser: Arc::new(Parser::new(config).map_err(invalid)?),
                output: context.output,
                dense: dense.map(Arc::new),
                media: context.media,
            })))
        }),
    )?;
    fn register_cache_route_policy(
        registry: &Registry,
        name: &str,
        policy_builder: fn(&cache_route::CacheRouteConfig) -> Arc<dyn cache_route::RouteDispatchPolicy>,
    ) -> Result<()> {
        registry.register_with_context(
            name,
            Arc::new(move |config, context| {
                let mut cfg: cache_route::CacheRouteConfig =
                    serde_json::from_value(config).map_err(invalid)?;
                cfg.resolve_load_balance_specs(&context.compiled_graphs);
                let reader = context
                    .forward
                    .as_ref()
                    .map(|service| {
                        service
                            .native_only("Entry cache_route media reader", false)
                            .map(omni_flow_data_flow_v2::sdk::blob::read_service::BlobReader::new)
                            .map_err(omni_flow_control::Error::Protocol)
                    })
                    .transpose()?;
                let policy = policy_builder(&cfg);
                Ok(Implementation::Forward(Arc::new(
                    cache_route::CacheRouteForward::with_policy(
                        cfg,
                        context.discovery,
                        context.output,
                        policy,
                    )?
                    .with_media(reader),
                )))
            }),
        )
    }
    register_cache_route_policy(
        registry,
        "entry.cache_route",
        cache_route::resolve_default_route_policy,
    )?;
    register_cache_route_policy(registry, "entry.primary_route", |_| {
        Arc::new(cache_route::PrimaryOnlyPolicy)
    })?;
    register_cache_route_policy(registry, "entry.secondary_dispatch_route", |_| {
        Arc::new(cache_route::SecondaryDispatchPolicy::default())
    })
}

pub mod multimodal;

pub mod cache_route;

mod model_catalog;

pub mod http_sequence;

pub mod request;

pub mod vla;

pub mod media;

#[cfg(test)]
mod execution_contract_tests {
    use super::*;
    use omni_native_runtime::service_abi::{ExecutionContract, ExportedService, NativeService, Service, ServiceFuture};
    struct RejectingParser;
    impl RequestParser for RejectingParser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

        fn parse(&self, _: Fields) -> omni_flow_compute_entry::Result<Vec<Fields>> {
            panic!("a rejected provider must never reach parser side effects")
        }
    }
    struct UnverifiedParser;
    impl RequestParser for UnverifiedParser {
        fn parse(&self, _: Fields) -> omni_flow_compute_entry::Result<Vec<Fields>> {
            panic!("unverified parser must never execute")
        }
    }
    #[test]
    fn parser_trait_defaults_to_unverified_instead_of_inferring_native_from_rust_dispatch() {
        assert!(implementation(Arc::new(UnverifiedParser),None).is_err());
    }
    struct Provider(ExecutionContract);
    impl Service for Provider {
        fn execution_contract(&self) -> ExecutionContract { self.0 }
        fn call(&self, _: Vec<u8>) -> ServiceFuture { panic!("binding must not invoke provider") }
    }
    fn output(contract: ExecutionContract) -> OutputBridge {
        let export = Arc::new(ExportedService::new(Arc::new(Provider(contract))));
        let native = unsafe { NativeService::import(export.table(), export.clone()) }.unwrap();
        OutputBridge::new(native, "cpu".into())
    }
    #[test]
    fn parser_rejects_unverified_python_and_model_services_before_work() {
        for contract in [ExecutionContract::UNVERIFIED, ExecutionContract::PYTHON_RUNTIME,
                         ExecutionContract::MODEL_COMPUTE, ExecutionContract::NATIVE.union(ExecutionContract::PYTHON_RUNTIME)] {
            assert!(implementation(Arc::new(RejectingParser), Some(output(contract))).is_err());
        }
    }
    #[test]
    fn parser_native_contract_includes_the_actual_output_service() {
        let forward = implementation(Arc::new(RejectingParser), Some(output(ExecutionContract::NATIVE))).unwrap();
        let Implementation::Forward(forward) = forward else { panic!("expected native parser forward"); };
        // The actual dependency contract is queried through the registered Forward.
        assert_eq!(forward.execution_contract(), ExecutionContract::NATIVE);
        let bare = implementation(Arc::new(RejectingParser), None).unwrap();
        let Implementation::Forward(bare) = bare else { panic!("expected native parser forward"); };
        assert_eq!(bare.execution_contract(), ExecutionContract::NATIVE);
        assert!(!bare.nonblocking_future(),"native language alone cannot authorize a custom prepare() on system workers");
    }
}

#[cfg(test)]
mod shared_parser_boundary_tests;
