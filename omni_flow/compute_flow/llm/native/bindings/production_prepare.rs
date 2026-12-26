//! Compose a scheduled KV request from the original native prefix result.
//! Model input assembly precedes this stage; neither this projection nor the
//! scheduler wire owns a second resource/allocation registry.
use super::*;
use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment;
use serde_json::{json,Value};

fn peer_bookkeeping_from_view(
    page_size: usize,
    view: &omni_flow_data_flow_v2::global_param::peer_session::PeerSessionSlotView,
) -> Result<engine::bookkeeping::Bookkeeping> {
    let mut book = engine::bookkeeping::Bookkeeping::default();
    book.sync_from_peer_meta(page_size, &view.meta, &view.page_ids)
        .map_err(invalid)?;
    Ok(book)
}

fn committed_from_peer_meta(
    meta: &omni_flow_data_flow_v2::global_param::peer_session::PeerSessionMeta,
) -> super::CommittedCursor {
    super::CommittedCursor {
        kv: meta.kv_len,
        pending_token: meta.pending_token_id.zip(meta.pending_token_hash),
    }
}

fn select_prompt_tail(
    current: Option<(usize, serde_json::Map<String, Value>)>,
    tail_history: &BTreeMap<String, serde_json::Map<String, Value>>,
    input_start: usize,
) -> Option<(usize, serde_json::Map<String, Value>)> {
    current.filter(|(end, _)| *end <= input_start).or_else(|| {
        tail_history
            .iter()
            .filter_map(|(pos, tail)| pos.parse::<usize>().ok().filter(|p| *p <= input_start).map(|p| (p, tail.clone())))
            .max_by_key(|(p, _)| *p)
    })
}

fn peer_target_tokens(
    total: usize,
    budget: i64,
    page_size: usize,
    allocated_pages: usize,
    allocation_chunk: usize,
    context_len: usize,
) -> Result<usize> {
    let additional_tokens = engine::planning::HeldCapacity {
        total,
        budget,
        page_size,
        allocated_pages,
        allocation_chunk,
    }
    .additional_tokens()
    .map_err(invalid)?;
    Ok(allocated_pages
        .saturating_mul(page_size)
        .saturating_add(additional_tokens)
        .min(context_len))
}

pub(crate) struct Outputs {
    pub primary:Option<PreparedOutputGroup>,
    pub server_fields:Vec<String>,
    pub auxiliary:Option<PreparedOutputGroup>,
    pub auxiliary_fields:Vec<engine::output::AuxiliaryField>,
    pub auxiliary_server_fields:Vec<String>,
}
/// Startup-declared output layout. Row capacity is resolved from the same
/// leased sampling decision used by the scheduler, never from a second budget.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OutputField {
    name:String,
    dtype:omni_flow_data_flow_v2::weight_share::Dtype,
    post_shape:Vec<usize>,
    producer_ranks:Vec<usize>,
    #[serde(default)] server:bool,
}
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InputField {name:String,dtype:omni_flow_data_flow_v2::weight_share::Dtype,post_shape:Vec<usize>}
/// Layout only: a direct prompt declares columns without a history resource.
struct PromptLayout {input_field:String,hash_field:String,fields:Vec<InputField>}
impl PromptLayout {
    fn new(config:&GenerateServiceConfig)->Result<Self> {
        let (input_field,hash_field)=config.identity_fields.clone().unwrap_or_else(||("input_ids".into(),"hash_ids".into()));
        Ok(Self {input_field,hash_field,fields:config.direct_inputs.clone()})
    }
}
// Scalar history columns admit both flat rows and an explicit singleton
// column. Share this layout contract without coupling each caller's row bound.
fn input_row_layout_matches(spec:&omni_flow_data_flow_v2::tmp_param::TensorSpec,
    dtype:omni_flow_data_flow_v2::weight_share::Dtype,post_shape:&[usize])->bool {
    spec.dtype==dtype && (spec.shape.get(1..)==Some(post_shape)
        || (spec.shape.len()==1 && post_shape==[1]))
}
impl InputField {
    fn validate(&self,rows:usize,spec:&omni_flow_data_flow_v2::tmp_param::TensorSpec)->Result<()> {
        if spec.shape.first()!=Some(&rows) || !input_row_layout_matches(spec,self.dtype,&self.post_shape) {
            return Err(invalid(format!("prompt input differs from declared layout: {}",self.name)));
        }
        spec.span_end()?;Ok(())
    }
}
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct KvBinding {config:omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,page_size:usize}
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CheckpointConfig {
    pub storage:omni_flow_data_flow_v2::sdk::checkpoint::CheckpointRestorePlan,
    fields:Vec<OutputField>,
    names:Vec<BTreeMap<String,String>>,
    stride:usize,
    terminal_slots:usize,
    #[serde(default)] bounded:bool,
}
/// Activation-owned checkpoint outputs. Global storage and publication remain
/// in the original SDK; no session resource cache is introduced here.
pub(crate) struct CheckpointCapture {
    config:CheckpointConfig,
    group:PreparedOutputGroup,
    client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    request:u64,
    session:String,
    first:usize,
    limit:usize,
    rows:usize,
    prompt:usize,
    prompt_hashes:Vec<String>,
    kv_page_size:usize,
    prompt_page_ids:Vec<u64>,
    staging:Option<Value>,
    consumer:std::sync::OnceLock<omni_native_runtime::io::receipt::Receipt<std::result::Result<usize,Arc<DataFlowError>>>>,
    outcome:StateMutex<Option<std::result::Result<(),String>>>,
}
impl CheckpointConfig {
    /// Freeze capture/restore agreement before any request allocates buffers.
    /// Runtime endpoint and producer-fence validation remains authoritative.
    fn validate(&self,workers:usize)->Result<()> {
        use omni_flow_data_flow_v2::weight_share::Dtype;
        if self.terminal_slots==0 || self.terminal_slots>256 || self.names.len()!=workers
            || self.storage.parameter.is_empty() || self.storage.chain.is_empty()
            || self.storage.fields.is_empty() || self.storage.fields.len()>4095 {
            return Err(invalid("invalid checkpoint storage or output declaration"));
        }
        let mut outputs=BTreeMap::new();
        for field in &self.fields {
            if field.name.is_empty() || field.post_shape.contains(&0)
                || outputs.insert(field.name.as_str(),field).is_some() || field.server {
                return Err(invalid("invalid checkpoint capture field"));
            }
        }
        let mut selected=BTreeMap::new();
        for (rank,names) in self.names.iter().enumerate() {
            if names.is_empty(){continue;}
            let mut header=false;
            for (output,name) in names {
                let field=outputs.remove(output.as_str()).ok_or_else(||invalid("checkpoint output missing or mapped twice"))?;
                if field.producer_ranks!=[rank] {return Err(invalid("checkpoint output producer differs from capture rank"));}
                if name=="__endpoint__" {
                    if header || field.dtype!=Dtype::I64 || field.post_shape!=[2] {
                        return Err(invalid("checkpoint completion header schema"));
                    }
                    header=true;
                }else if name.is_empty() || selected.insert((rank as u64,name.as_str()),field).is_some() {
                    return Err(invalid("duplicate or empty checkpoint state field"));
                }
            }
            if !header {return Err(invalid("checkpoint capture rank lacks completion header"));}
        }
        if !outputs.is_empty(){return Err(invalid("unmapped checkpoint capture output"));}
        for stored in &self.storage.fields {
            let field=selected.remove(&(u64::from(stored.key.rank),stored.key.field.as_str()))
                .ok_or_else(||invalid("checkpoint restore field missing or duplicated in capture"))?;
            if field.dtype!=stored.spec.dtype || field.post_shape!=stored.spec.shape
                || stored.bytes!=stored.spec.byte_len()? || stored.lookahead>1_048_576 {
                return Err(invalid("checkpoint capture differs from registered storage"));
            }
        }
        if !selected.is_empty(){return Err(invalid("checkpoint capture contains unregistered state"));}
        Ok(())
    }
    async fn prepare(&self,resources:&crate::resources::NativeResources,
        client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,request:u64,session:String,
        prefix:usize,total:usize,outputs:usize,workers:usize,hashes:Vec<String>,
        kv_page_size:usize,prompt_page_ids:Vec<u64>)->Result<Arc<CheckpointCapture>> {
        use crate::resources::prepared_output::{PreparedGroupSpec,PreparedFieldSpec};
        let limit=total.checked_add(outputs).ok_or_else(||invalid("checkpoint endpoint overflow"))?;
        let spec=omni_flow_data_flow_v2::global_param::checkpoint::retention::CheckpointStagingSpec {
            prefix_end:prefix as u64,max_end:limit as u64,stride:std::num::NonZeroU64::new(self.stride as u64),
            terminal_slots:self.terminal_slots as u64};
        let plan=if self.bounded {spec.plan_bounded()?}else{spec.plan()?};
        let first=plan.first_anchor.unwrap_or(0) as usize;
        let rows=plan.rows as usize;
        let fields=self.fields.iter().map(|field| {
            let mut shape=vec![rows];shape.extend(&field.post_shape);
            PreparedFieldSpec {name:field.name.clone(),allocation_name:format!("generate-checkpoint:{}",field.name),
                spec:omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(field.dtype,shape),producer_ranks:field.producer_ranks.clone()}
        }).collect();
        let mut groups=resources.prepare_output_groups_owned(request,vec![PreparedGroupSpec {name:"checkpoint".into(),fields}],workers).await?;
        let staging=if self.bounded && plan.anchor_slots!=0 {
            if hashes.len()!=total {return Err(invalid("bounded checkpoint requires complete prompt identity"));}
            Some(client.call_async(json!({"method":"transfer","request":{
                "operation":"register_checkpoint_staging","owner":client.owner()?,"request":request,
                "stream":client.next_id()?,
                "declaration":{"rows":plan.anchor_slots,"participants":self.names.iter().enumerate().filter_map(|(rank,names)|(!names.is_empty()).then_some(rank)).collect::<Vec<_>>(),
                    "first_end":first.checked_mul(self.stride).ok_or_else(||invalid("checkpoint first endpoint overflow"))?,
                    "stride":self.stride,"lookahead":self.storage.fields.iter().map(|field|field.lookahead).max().unwrap_or(0),
                    "identity_prefix":hashes.clone()}}})).await?)
        }else{None};
        Ok(Arc::new(CheckpointCapture {config:self.clone(),group:groups.remove("checkpoint").ok_or_else(||invalid("checkpoint output absent"))?,
            client,request,session,first,limit,rows,prompt:total,prompt_hashes:hashes,kv_page_size,prompt_page_ids,staging,consumer:Default::default(),outcome:StateMutex::new(None)}))
    }
}
impl CheckpointCapture {
    fn descriptor(&self,info:&mut serde_json::Map<String,Value>) {
        info.insert("native_state_output_stream".into(),self.group.descriptor().to_string().into());
        info.insert("native_state_output_names".into(),json!(self.config.names));
        info.insert("native_state_checkpoint_rows".into(),self.rows.into());
        info.insert("native_state_checkpoint_stride".into(),self.config.stride.into());
        info.insert("native_state_checkpoint_first_anchor".into(),self.first.into());
        info.insert("native_state_checkpoint_limit".into(),self.limit.into());
        info.insert("native_state_checkpoint_terminal_slots".into(),self.config.terminal_slots.into());
        if let Some(staging)=&self.staging {info.insert("native_checkpoint_staging".into(),staging.clone());}
    }
    async fn staging_command(&self,operation:&str,arguments:Value)->Result<Value> {
        let mut command=arguments.as_object().cloned().ok_or_else(||invalid("checkpoint command fields"))?;
        command.extend(json!({"operation":operation,"owner":self.client.owner()?,"request":self.request,
            "stream":self.staging.as_ref().ok_or_else(||invalid("checkpoint stream absent"))?["stream"]}).as_object().unwrap().clone());
        self.client.call_async(json!({"method":"transfer","request":command})).await
    }
    /// The request's original row-credit ledger authorizes each source view.
    /// This task only copies/publishes and joins on the shared runtime receipt.
    pub(crate) fn start(self:&Arc<Self>)->Result<()> {
        if self.staging.is_none() || self.consumer.get().is_some() {return Ok(());}
        let (resolve,pending)=omni_native_runtime::promise::promise();
        self.consumer.set(omni_native_runtime::io::receipt::Receipt::new(pending))
            .map_err(|_|invalid("checkpoint consumer already started"))?;
        let capture=self.clone();
        omni_native_runtime::task::Task::try_spawn_background(async move {
            let result=async {
                let mut through=0;
                loop {
                    let event=capture.staging_command("next_checkpoint_staging",json!({})).await?;
                    if event.is_null(){break;}
                    let end=event["end"].as_u64().and_then(|end|usize::try_from(end).ok())
                        .filter(|end|*end>through && *end<=capture.limit).ok_or_else(||invalid("checkpoint notification endpoint"))?;
                    let row=event["row"].as_u64().and_then(|row|usize::try_from(row).ok())
                        .filter(|row|*row<capture.rows-capture.config.terminal_slots).ok_or_else(||invalid("checkpoint notification row"))?;
                    let hashes:Vec<String>=serde_json::from_value(event["hash_ids"].clone())?;
                    capture.publish(end,row,hashes,true,None).await?;
                    capture.staging_command("release_checkpoint_staging",json!({"end":end})).await?;
                    through=end;
                }
                Ok(through)
            }.await;
            if result.is_err() {
                // Stop blocked producers, retaining all original grants/fences.
                let _=capture.staging_command("close_checkpoint_staging",json!({"accepted_end":null,"abort":true})).await;
            }
            resolve.resolve(result.map_err(Arc::new));
        }).map_err(uncertain)?;
        Ok(())
    }
    pub(crate) async fn authorize_staging(&self,end:usize,decode_hashes:&[i128])->Result<()> {
        if self.staging.is_none(){return Ok(());}
        if end==0 {return Ok(());}
        let lookahead=usize::try_from(self.config.storage.fields.iter().map(|field|field.lookahead).max().unwrap_or(0))
            .map_err(invalid)?;
        let total=self.prompt.checked_add(decode_hashes.len()).ok_or_else(||invalid("checkpoint identity length overflow"))?;
        let authorized=end.min(total.saturating_sub(lookahead));
        if authorized==0 {return Ok(());}
        let need=authorized.checked_add(lookahead).ok_or_else(||invalid("checkpoint lookahead overflow"))?
            .saturating_sub(self.prompt);
        let suffix:Vec<String>=decode_hashes.iter().take(need).map(ToString::to_string).collect();
        self.staging_command("authorize_checkpoint_staging",json!({"accepted_end":authorized,"hashes_start":self.prompt,"hashes":suffix})).await?;
        Ok(())
    }
    pub(crate) async fn close_staging(&self,end:usize,abort:bool)->Result<usize> {
        if self.staging.is_none(){return Ok(0);}
        let closed=self.staging_command("close_checkpoint_staging",json!({"accepted_end":end,"abort":abort})).await;
        if closed.is_err() {
            // A close rejection cannot leave a consumer waiting indefinitely.
            let _=self.staging_command("close_checkpoint_staging",json!({"accepted_end":null,"abort":true})).await;
        }
        let result=match self.consumer.get() {
            Some(consumer)=>consumer.observe(true).await.map_err(uncertain)?
                .ok_or_else(||uncertain("checkpoint consumer lost completion"))?
                .or_else(|error|if abort && matches!(&*error,DataFlowError::Cancelled) {Ok(0)}else{Err(uncertain(error))}),
            None=>Ok(0),
        };
        closed?;
        result
    }
    async fn publish(&self,point:usize,row:usize,hashes:Vec<String>,staged:bool,known_page_ids:Option<&[u64]>)->Result<()> {
        let lookahead=self.config.storage.fields.iter().map(|field|field.lookahead).max().unwrap_or(0);
        if (point as u64).checked_add(lookahead)!=Some(hashes.len() as u64) {
            return Err(invalid("checkpoint publication identity coverage"));
        }
        let written=if staged {
            self.group.write_staged_checkpoint(self.request,point as u64,row,&self.config.names,self.config.storage.fields.clone()).await?
        }else{
            self.group.write_checkpoint(self.request,point as u64,row,&self.config.names,self.config.storage.fields.clone()).await?
        };
        let mut boundary_macro_page_ids = std::collections::BTreeMap::new();
        if self.kv_page_size > 0 && point > 0 && point % self.kv_page_size == 0 {
            let boundary_idx = (point / self.kv_page_size) - 1;
            let page_ids = known_page_ids.unwrap_or(self.prompt_page_ids.as_slice());
            if let Some(&macro_page_id) = page_ids.get(boundary_idx) {
                boundary_macro_page_ids.insert(point as u64, macro_page_id);
            }
        }
        let publication=serde_json::from_value(json!({"parameter":self.config.storage.parameter,"name":self.session,
            "chain":self.config.storage.chain,"writes":[written],"accepted_end":point,
            "policy":{"kind":"interval_checkpoints","stride":if self.config.stride==0 {u64::MAX}else{self.config.stride as u64},"save_terminal":true},
            "hash_ids":hashes,"boundary_macro_page_ids":boundary_macro_page_ids,"expected":null,"predecessor":null}))?;
        let submitted=omni_flow_data_flow_v2::sdk::checkpoint::submit_publication(&self.client,self.request,publication).await?;
        let operation=submitted["operation"].as_u64().ok_or_else(||invalid("checkpoint publication receipt absent"))?;
        omni_flow_data_flow_v2::sdk::checkpoint::wait_publication(&self.client,self.request,operation).await?;
        Ok(())
    }
    /// Complete terminal publication using the already joined staging receipt.
    /// The caller closes staging before draining activation writers, including
    /// cancellation. Do not issue a second close RPC during successful finish.
    pub(crate) async fn finish(&self,execution:&Execution,decode_hashes:&[i128],through:usize)->Result<()> {
        let mut outcome=self.outcome.lock_async().await;
        if let Some(result)=&*outcome {return result.clone().map_err(uncertain);}
        // A failed accepted write must be cleaned up, never replayed as a new
        // capture. All accepted copies/publications are joined by the SDK.
        let result=async {
            let end=execution.bookkeeping.inner.lock().unwrap().expected_kv;
            if end==0 || end>self.limit {return Err(invalid("checkpoint terminal endpoint outside admission"));}
            let lookahead=self.config.storage.fields.iter().map(|field|field.lookahead).max().unwrap_or(0);
            let lookahead=usize::try_from(lookahead).map_err(invalid)?;
            let mut snapshots=Vec::new();
            if self.staging.is_none() && self.config.stride!=0 {
                for anchor in self.first..=end/self.config.stride {
                    let point=anchor.checked_mul(self.config.stride).ok_or_else(||invalid("checkpoint anchor overflow"))?;
                    if point<end {snapshots.push((point,anchor-self.first));}
                }
            }
            let terminal_row=if self.config.stride!=0 && end%self.config.stride==0 && end/self.config.stride>=self.first {
                let anchor=end/self.config.stride-self.first;
                if self.staging.is_some() {
                    // Bounded capture reuses the original staging ring. Match
                    // the worker's physical row, not the absolute anchor index.
                    let slots=self.rows.checked_sub(self.config.terminal_slots)
                        .filter(|slots|*slots!=0).ok_or_else(||invalid("checkpoint staging has no anchor slots"))?;
                    anchor%slots
                }else{anchor}
            }else{self.rows-self.config.terminal_slots+end%self.config.terminal_slots};
            if end>through {snapshots.push((end,terminal_row));}
            let hashes=if snapshots.is_empty() {
                Vec::new()
            }else if self.prompt_hashes.len()==self.prompt {
                let mut all=self.prompt_hashes.clone();
                all.extend(decode_hashes.iter().map(ToString::to_string));
                all
            }else{
                execution.bookkeeping.inner.lock().unwrap().checkpoint_hash_rows(end,lookahead).map_err(invalid)?
            };
            if snapshots.is_empty() {
                self.group.join_producers(self.request).await?;
            } else if snapshots.len() > 1 {
                self.group.validate_checkpoint_endpoints(self.request,&snapshots,&self.config.names,&self.config.storage.fields).await?;
            }
            if !snapshots.is_empty() {
                let full_page_ids: Vec<u64> = execution
                    .bookkeeping
                    .inner
                    .lock()
                    .unwrap()
                    .pages
                    .iter()
                    .filter_map(|&val| u64::try_from(val).ok())
                    .collect();
                let max_point=snapshots.iter().map(|(point,_)|*point).max().unwrap_or(0);
                let max_dependency=max_point.checked_add(lookahead).ok_or_else(||invalid("checkpoint dependency overflow"))?;
                let cover=hashes.get(..max_dependency).ok_or_else(||invalid("checkpoint successor content unavailable"))?;
                // Publish each un-staged snapshot sequentially (write -> commit ->
                // release private slot) so each request holds at most 1 private
                // checkpoint storage page at a time, eliminating circular
                // multi-slot hold-and-wait deadlock under concurrent stress.
                for &(point,row) in &snapshots {
                    let dep=point.checked_add(lookahead).ok_or_else(||invalid("checkpoint dependency overflow"))?;
                    self.publish(point,row,cover[..dep].to_vec(),false,Some(&full_page_ids)).await?;
                }
            }
            self.client.call_async(json!({"method":"transfer","request":{"operation":"finish_checkpoint_writer",
                "owner":self.client.owner()?,"request":self.request,"parameter":self.config.storage.parameter,
                "name":self.session,"chain":self.config.storage.chain}})).await?;
            self.group.release_outputs(self.request).await?;
            Ok(())
        }.await;
        *outcome=Some(result.as_ref().map(|_|()).map_err(ToString::to_string));
        result
    }
}

pub(crate) struct OutputPlan {
    resources:crate::resources::NativeResources,
    fields:Vec<OutputField>,
    auxiliary:Vec<OutputField>,
}
impl OutputPlan {
    async fn prepare(self,request:u64,rows:usize,auxiliary_rows:usize,workers:usize)->Result<Outputs> {
        use crate::resources::prepared_output::{PreparedFieldSpec,PreparedGroupSpec};
        use omni_flow_data_flow_v2::tmp_param::TensorSpec;
        let server_fields=self.fields.iter().filter(|field|field.server).map(|field|field.name.clone()).collect();
        let auxiliary_server_fields=self.auxiliary.iter().filter(|field|field.server).map(|field|field.name.clone()).collect();
        let auxiliary_fields=self.auxiliary.iter().map(|field|auxiliary_field(&field.name)).collect::<Result<Vec<_>>>()?;
        let mut specifications=Vec::new();
        for (name,fields,capacity) in [("primary",self.fields,rows),("auxiliary",self.auxiliary,auxiliary_rows)] {
            if capacity==0 || fields.is_empty(){continue;}
            let fields=fields.into_iter().map(|field| {
                let mut shape=vec![capacity];shape.extend(field.post_shape);
                PreparedFieldSpec {allocation_name:format!("generate-output:{name}:{}",field.name),name:field.name,
                    spec:TensorSpec::contiguous(field.dtype,shape),producer_ranks:field.producer_ranks}
            }).collect();
            specifications.push(PreparedGroupSpec {name:name.into(),fields});
        }
        let mut groups=if specifications.is_empty(){Default::default()}else{
            self.resources.prepare_output_groups_owned(request,specifications,workers).await?
        };
        Ok(Outputs {primary:groups.remove("primary"),server_fields,
            auxiliary:groups.remove("auxiliary"),auxiliary_fields,auxiliary_server_fields})
    }
}
fn auxiliary_field(name:&str)->Result<engine::output::AuxiliaryField> {
    use engine::output::AuxiliaryField;
    match name {
        "hidden_states"=>Ok(AuxiliaryField::HiddenStates),
        "routed_experts"=>Ok(AuxiliaryField::RoutedExperts),
        "indexer_topk"=>Ok(AuxiliaryField::IndexerTopk),
        _=>Err(invalid("unknown scheduler auxiliary output field")),
    }
}
/// First-output projection of the immutable prepared input. Model adapters
/// declare field names; original MM snapshots, tmp ownership and ACKs stay here.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrefillInputExport {
    context_field:String,
    #[serde(default)] enabled_control:Option<String>,
    #[serde(default)] start_metadata:Option<String>,
    #[serde(default)] input_ids_field:Option<String>,
    #[serde(default)] history_fields:BTreeMap<String,String>,
    #[serde(default)] content:Option<engine::emission::ContentExport>,
}
impl PrefillInputExport {
    fn targets(&self)->Vec<&str> {
        std::iter::once(self.context_field.as_str()).chain(self.input_ids_field.as_deref())
            .chain(self.history_fields.values().map(String::as_str))
            .chain(self.content.iter().map(|value|value.target.as_str())).collect()
    }
    async fn prepare_direct(&self,resources:&crate::resources::NativeResources,request:u64,
        ids:&[i128],hashes:&[i128],current:&CurrentInputs,direct_inputs:&[InputField],
        prefix:usize,page_size:usize,content_binding:&str,extra:Option<&serde_json::Map<String,Value>>)
        ->Result<serde_json::Map<String,Value>> {
        use crate::resources::graph_inputs::InputValue;
        use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype,sdk::graph_output,
            global_param::sequence::content::ContentPageChain};
        if let Some(control)=&self.enabled_control {
            if !auxiliary_control_enabled(extra.and_then(|extra|extra.get(control))) {
                return Ok(Default::default());
            }
        }
        let model=extra.and_then(|extra|extra.get("omni_flow")).and_then(Value::as_object);
        let start=match &self.start_metadata {
            Some(name)=>model.and_then(|model|model.get(name)).and_then(Value::as_u64)
                .and_then(|value|usize::try_from(value).ok()).ok_or_else(||invalid("prefill export start metadata absent"))?,
            None=>0,
        };
        let end=ids.len();
        if start<prefix || start>end {return Err(invalid("prefill export lies outside recomputed input"));}
        let mut dense=BTreeMap::new();
        if let Some(name)=&self.input_ids_field {
            let slice=ids[start..end].to_vec();
            let bytes=omni_native_runtime::task::submit_cpu(move|| {
                let mut bytes=Vec::with_capacity(slice.len()*8);
                for id in slice {bytes.extend_from_slice(&i64::try_from(id).map_err(invalid)?.to_le_bytes());}
                Ok::<_,DataFlowError>(bytes)
            }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
            dense.insert(name.clone(),(TensorSpec::contiguous(Dtype::I64,vec![end-start]),bytes));
        }
        for (source,target) in &self.history_fields {
            let schema=direct_inputs.iter().find(|field|&field.name==source)
                .ok_or_else(||invalid("direct prefill export field absent from direct_inputs"))?;
            let items=current.values.get(source)
                .ok_or_else(||invalid("direct prefill export field absent from assembled inputs"))?;
            if items.len()!=1 {return Err(invalid("direct prefill export requires a single dense tensor"));}
            let (spec,raw_bytes)=match &items[0] {
                InputValue::Inline {spec,bytes}=>(spec.clone(),bytes.to_vec()),
                InputValue::Json(value)=>{
                    let mut shape=vec![end];shape.extend_from_slice(&schema.post_shape);
                    let allocation=serde_json::from_value(json!({"shape":shape,"dtype":schema.dtype,
                        "device":"cpu","is_tensor":true,"value":value.as_ref()}))?;
                    omni_flow_data_flow_v2::sdk::input::encode_inline(&allocation)?
                },
                InputValue::Ints(vals)=>{
                    let mut shape=vec![end];shape.extend_from_slice(&schema.post_shape);
                    let allocation=serde_json::from_value(json!({"shape":shape,"dtype":schema.dtype,
                        "device":"cpu","is_tensor":true,"value":InputValue::ints_to_value(vals)}))?;
                    omni_flow_data_flow_v2::sdk::input::encode_inline(&allocation)?
                },
                InputValue::Tensor(_)=>return Err(invalid("direct prefill export does not support external device tensor")),
            };
            let row_bytes=spec.shape.iter().skip(1).try_fold(spec.element_bytes(),|n,v|n.checked_mul(*v))
                .ok_or_else(||invalid("direct prefill export row bytes overflow"))?;
            let byte_start=spec.offset.checked_add(start.checked_mul(row_bytes).ok_or_else(||invalid("direct prefill export offset overflow"))?)
                .ok_or_else(||invalid("direct prefill export offset overflow"))?;
            let byte_end=spec.offset.checked_add(end.checked_mul(row_bytes).ok_or_else(||invalid("direct prefill export end overflow"))?)
                .ok_or_else(||invalid("direct prefill export end overflow"))?;
            let slice_bytes=raw_bytes.get(byte_start..byte_end)
                .ok_or_else(||invalid("direct prefill export bytes out of range"))?.to_vec();
            let mut out_shape=vec![end-start];out_shape.extend_from_slice(&spec.shape[1..]);
            dense.insert(target.clone(),(TensorSpec::contiguous(spec.dtype,out_shape),slice_bytes));
        }
        let mut values=serde_json::Map::new();
        values.insert(self.context_field.clone(),Value::Array(vec![graph_output::value(json!({
            "start":start,"prefill_len":end,"engine_prefix_len":prefix,"input_extra_infos":extra}))?]));
        if let Some(content)=&self.content {
            let hashes_owned=hashes.to_vec();
            let content_ids=omni_native_runtime::task::submit_cpu(move|| {
                let mut chain=ContentPageChain::new(page_size,None).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
                if start>0 {chain.append(&hashes_owned[..start]).map_err(|e|DataFlowError::Invalid(e.to_string()))?;}
                let mut out=Vec::with_capacity(end-start);
                for &h in &hashes_owned[start..end] {
                    chain.append(&[h]).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
                    out.push(*chain.page_ids().last().ok_or_else(||DataFlowError::Invalid("empty content chain".into()))?);
                }
                Ok::<_,DataFlowError>(out)
            }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
            values.insert(content.target.clone(),Value::Array(vec![graph_output::value(json!({
                "binding":content_binding,"output":content.output,"ids":content_ids}))?]));
        }
        let inline_export_limit: usize = std::env::var("OMNI_FLOW_INLINE_PREFILL_EXPORT_MAX_BYTES")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if inline_export_limit > 0 {
            let mut mm_dense = BTreeMap::new();
            for (name, (spec, bytes)) in dense {
                if bytes.len() <= inline_export_limit {
                    let mut wrapped = graph_output::tensor(spec.shape.clone(), spec.dtype, Value::Null);
                    wrapped["value"]["value"] = omni_flow_data_flow_v2::sdk::output::tensor_json(&spec, &bytes)?;
                    values.insert(name, Value::Array(vec![wrapped]));
                } else {
                    mm_dense.insert(name, (spec, bytes));
                }
            }
            if !mm_dense.is_empty() {
                values.extend(resources.publish_dense_outputs_owned(request, mm_dense).await?);
            }
        } else {
            values.extend(resources.publish_dense_outputs_owned(request,dense).await?);
        }
        Ok(values)
    }
}

pub(crate) struct CurrentInputs {
    pub values:crate::resources::graph_inputs::Fields,
    pub rows:usize,
    pub spans:BTreeMap<String,Vec<omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan>>,
}
impl CurrentInputs {
    fn forward_fields<'a>(&self,fields:impl IntoIterator<Item=Result<(&'a str,omni_flow_data_flow_v2::weight_share::Dtype,&'a [usize])>>,
        names:&[String],rows:usize)->Result<(BTreeMap<String,crate::resources::graph_inputs::InputValue>,Value)> {
        use crate::resources::graph_inputs::InputValue;
        use omni_flow_data_flow_v2::{sdk::input::encode_inline,tmp_param::TensorSpec};
        if rows>self.rows {return Err(invalid("current input exceeds assembled rows"));}
        let mut payload=BTreeMap::new();let mut layout=serde_json::Map::new();
        for field in fields {
            let (name,dtype,post_shape)=field?;
            if !names.iter().any(|candidate|candidate==name) {continue;}
            let dense=vec![omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan {offset:0,rows:self.rows}];
            let ranges=self.spans.get(name).unwrap_or(&dense);
            let items=self.values.get(name).map(Vec::as_slice).unwrap_or(&[]);
            let mut segments=Vec::new();
            for (index,range) in ranges.iter().enumerate() {
                let count=range.rows.min(rows.saturating_sub(range.offset));
                if count==0 {continue;}
                let item=if items.len()==1 {items[0].clone()} else if self.spans.contains_key(name) {
                    items.get(index).ok_or_else(||invalid("current input span source absent"))?.clone()
                }else{InputValue::json(Value::Array(items.iter().map(|item|match item {
                    InputValue::Json(value)=>Ok((**value).clone()),
                    InputValue::Ints(vals)=>Ok(InputValue::ints_to_value(vals)),
                    _=>Err(invalid("unassembled current tensor input")),
                }).collect::<Result<_>>()?))};
                let item=match item {
                    InputValue::Json(value)=>{
                        let allocation=serde_json::from_value(json!({"shape":[range.rows,1],"dtype":dtype,
                            "device":"cpu","is_tensor":true,"value":value.as_ref()}))?;
                        let (spec,bytes)=encode_inline(&allocation)?;
                        InputValue::Inline {spec,bytes:Arc::new(bytes)}
                    },InputValue::Ints(vals)=>{
                        let allocation=serde_json::from_value(json!({"shape":[range.rows,1],"dtype":dtype,
                            "device":"cpu","is_tensor":true,"value":InputValue::ints_to_value(&vals)}))?;
                        let (spec,bytes)=encode_inline(&allocation)?;
                        InputValue::Inline {spec,bytes:Arc::new(bytes)}
                    },value=>value,
                };
                let spec=match &item {InputValue::Tensor(value)=>value.spec(),InputValue::Inline {spec,..}=>spec,_=>unreachable!()};
                if !input_row_layout_matches(spec,dtype,post_shape) || spec.shape.first().is_none_or(|rows|*rows<count) {
                    return Err(invalid(format!("current input differs from its declared dtype/row layout: field={name:?}, actual dtype={:?} shape={:?}, expected dtype={dtype:?} post_shape={post_shape:?}, required_rows={count}",spec.dtype,spec.shape)));
                }
                let item=match item {
                    InputValue::Tensor(value)=>InputValue::Tensor(value.slice_rows(0,count)?),
                    InputValue::Inline {spec,bytes}=>{
                        if !spec.is_contiguous()? || spec.shape.first()!=Some(&range.rows) {
                            return Err(invalid("current inline input is not dense"));
                        }
                        if count==range.rows {InputValue::Inline {spec,bytes}}else{
                            let mut shape=spec.shape.clone();shape[0]=count;
                            let clipped=TensorSpec::contiguous(spec.dtype,shape);
                            let end=spec.offset.checked_add(clipped.byte_len()?).ok_or_else(||invalid("current input extent overflow"))?;
                            InputValue::Inline {spec:clipped,bytes:Arc::new(bytes.get(spec.offset..end)
                                .ok_or_else(||invalid("current input bytes are short"))?.to_vec())}
                        }
                    },InputValue::Json(_)|InputValue::Ints(_)=>unreachable!(),
                };
                let key=serde_json::to_string(&(name,index))?;
                payload.insert(key.clone(),item);
                segments.push(json!({"offset":range.offset,"tensor":key}));
            }
            layout.insert(name.into(),json!({"rows":rows,"dtype":dtype,
                "post_shape":post_shape,"segments":segments}));
        }
        Ok((payload,Value::Object(layout)))
    }
}

fn attach_passthrough_inputs(
    passthrough:&BTreeMap<String,crate::resources::graph_inputs::InputValue>,
    payload:&mut BTreeMap<String,crate::resources::graph_inputs::InputValue>,
    layout:&mut Value,
)->Result<Vec<String>> {
    use crate::resources::graph_inputs::InputValue;
    let mut names=Vec::new();
    let Some(obj)=layout.as_object_mut() else {return Ok(names);};
    for (name,item) in passthrough {
        let key=serde_json::to_string(&("__passthrough__",name))?;
        let item=match item {
            InputValue::Tensor(_)|InputValue::Inline {..}=>item.clone(),
            InputValue::Json(_)|InputValue::Ints(_)=>return Err(invalid(format!("passthrough input {name:?} requires a typed tensor"))),
        };
        payload.insert(key.clone(),item);
        obj.insert(name.clone(),Value::String(key));
        names.push(name.clone());
    }
    Ok(names)
}

fn resolve_layout_packet(layout:&mut Value,packet:&Value,passthrough_names:&[String])->Result<()> {
    let Some(obj)=layout.as_object_mut() else {return Ok(());};
    for (name,field) in obj.iter_mut() {
        if passthrough_names.iter().any(|p|p==name) {
            let key=field.as_str().ok_or_else(||invalid("passthrough input layout key absent"))?;
            *field=packet.get(key).ok_or_else(||invalid("passthrough input packet field absent"))?.clone();
            continue;
        }
        for segment in field["segments"].as_array_mut().ok_or_else(||invalid("current input segments absent"))? {
            segment["tensor"]=packet.get(segment["tensor"].as_str().unwrap())
                .ok_or_else(||invalid("current input packet field absent"))?.clone();
        }
    }
    Ok(())
}

/// Prune rows `[0, local_prefix)` from declared `sparse_inputs` segments after
/// MM establishes `verified_kv`, avoiding unnecessary H2D copies and GPU tmp
/// allocations for sparse embedding/feature spans already covered by KV cache.
/// Preserves `layout[name]["rows"]` so downstream engines retain the exact
/// logical sparse extent.
fn prune_kv_covered_sparse_inputs(
    payload: &mut BTreeMap<String, crate::resources::graph_inputs::InputValue>,
    layout: &mut Value,
    sparse_inputs: &[String],
    passthrough_names: &[String],
    local_prefix: usize,
) -> Result<()> {
    use crate::resources::graph_inputs::InputValue;
    use omni_flow_data_flow_v2::tmp_param::TensorSpec;
    if local_prefix == 0 || sparse_inputs.is_empty() {
        return Ok(());
    }
    let Some(obj) = layout.as_object_mut() else {
        return Ok(());
    };
    for name in sparse_inputs {
        if passthrough_names.iter().any(|p| p == name) {
            continue;
        }
        let Some(field) = obj.get_mut(name) else {
            continue;
        };
        let Some(segments) = field.get_mut("segments").and_then(Value::as_array_mut) else {
            continue;
        };
        let mut kept = Vec::with_capacity(segments.len());
        for mut seg in std::mem::take(segments) {
            let offset = seg
                .get("offset")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("sparse input segment offset invalid"))?;
            let key = seg
                .get("tensor")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("sparse input segment tensor key missing"))?
                .to_owned();
            let seg_rows = match payload.get(&key) {
                Some(InputValue::Tensor(tensor)) => tensor.spec().shape.first().copied().unwrap_or(0),
                Some(InputValue::Inline { spec, .. }) => spec.shape.first().copied().unwrap_or(0),
                _ => return Err(invalid("sparse input segment payload absent")),
            };
            let Some((new_offset, trim, keep)) =
                engine::input_assembly::clip_sparse_segment_after_prefix(offset, seg_rows, local_prefix)
                    .map_err(invalid)?
            else {
                payload.remove(&key);
                continue;
            };
            if trim > 0 {
                let item = payload
                    .remove(&key)
                    .ok_or_else(|| invalid("sparse input segment payload absent"))?;
                let sliced = match item {
                    InputValue::Tensor(tensor) => InputValue::Tensor(tensor.slice_rows(trim, keep)?),
                    InputValue::Inline { spec, bytes } => {
                        if !spec.is_contiguous()? {
                            return Err(invalid("sparse inline input is not dense"));
                        }
                        let row_bytes = spec.strides()?[0]
                            .checked_mul(spec.element_bytes())
                            .ok_or_else(|| invalid("sparse inline row stride overflow"))?;
                        let start = spec
                            .offset
                            .checked_add(
                                trim.checked_mul(row_bytes)
                                    .ok_or_else(|| invalid("sparse inline trim overflow"))?,
                            )
                            .ok_or_else(|| invalid("sparse inline start overflow"))?;
                        let len = keep
                            .checked_mul(row_bytes)
                            .ok_or_else(|| invalid("sparse inline length overflow"))?;
                        let end = start
                            .checked_add(len)
                            .ok_or_else(|| invalid("sparse inline end overflow"))?;
                        let mut shape = spec.shape.clone();
                        shape[0] = keep;
                        InputValue::Inline {
                            spec: TensorSpec::contiguous(spec.dtype, shape),
                            bytes: Arc::new(
                                bytes
                                    .get(start..end)
                                    .ok_or_else(|| invalid("sparse inline bytes truncated"))?
                                    .to_vec(),
                            ),
                        }
                    }
                    _ => unreachable!(),
                };
                payload.insert(key, sliced);
                seg["offset"] = json!(new_offset);
            }
            kept.push(seg);
        }
        *segments = kept;
    }
    Ok(())
}

/// Small model control transform, bound once through the native service ABI.
/// Tensor payloads/ownership remain in the original history writer.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PromptCompanion {
    pub source:String,
    pub token_ids:Vec<u32>,
    pub outputs:Vec<InputField>,
}
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PromptHookConfig {
    #[serde(default)] pub companions:Vec<PromptCompanion>,
    pub controls:Vec<String>,
    #[serde(default, alias="history_tail_fields")] pub prompt_tail_fields:Vec<String>,
    pub output_fields:Vec<String>,
    pub metadata_fields:Vec<String>,
    /// Business-owned history metadata, published by the original history writer.
    #[serde(default)] pub history_metadata_fields:Vec<String>,
    /// Read-only business controls; unlike assembly controls, these remain inputs.
    #[serde(default)] pub input_context:Vec<String>,
    #[serde(default)] pub request_context:bool,
    /// Read model IDs from the same immutable parent used by preparation.
    /// This exposes no hash identities or physical resource authority.
    #[serde(default)] pub sequence_input_ids:bool,
    /// May lower reuse before held-writer reset and allocation selection.
    #[serde(default)] pub prefix_limit:bool,
    /// Raw prompt content identities may be replaced before matching/allocation.
    #[serde(default)] pub hash_updates:bool,
    /// Invoke metadata-only business logic when preparing existing history.
    #[serde(default)] pub history_only:bool,
}
#[derive(Default,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptHookResponse {
    version:u32,
    #[serde(default)] fields:BTreeMap<String,Value>,
    #[serde(default)] metadata:serde_json::Map<String,Value>,
    #[serde(default)] history_metadata:serde_json::Map<String,Value>,
    #[serde(default)] prefix_limit:Option<usize>,
    #[serde(default)] hash_patches:BTreeMap<usize,Value>,
    #[serde(default)] error:Option<String>,
}
/// Ordered input alternatives preserve a caller's explicit identity field.
/// Retained inputs continue into generate; consumed fields are side outputs only.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompletionInputExport {
    sources:Vec<String>,
    #[serde(default)] retain_input:bool,
}
async fn completion_inputs(resources:&crate::resources::NativeResources,
    input:&mut crate::resources::graph_inputs::Payload, exports:&BTreeMap<String,CompletionInputExport>,
    request:&str,session:&str)->Result<serde_json::Map<String,Value>> {
    use crate::resources::graph_inputs::{Payload,PayloadMap,InputValue};
    let mut selected=PayloadMap::new();
    for (target,export) in exports {
        let groups=match &mut *input {
            Payload::Mapping(fields)=>vec![fields],
            Payload::Grouped(value)=>value.groups.iter_mut().chain(std::iter::once(&mut value.extras)).collect(),
        };
        let source=export.sources.iter().find(|source|groups.iter().any(|group|group.contains_key(*source)))
            .ok_or_else(||invalid(format!("completion input absent: {target}")))?;
        let mut values=groups.into_iter().filter_map(|group|if export.retain_input {group.get(source).cloned()}else{group.remove(source)});
        let value=values.next().ok_or_else(||invalid("completion input disappeared"))?;
        if values.next().is_some(){return Err(invalid("completion input has multiple graph occurrences"));}
        selected.insert(target.clone(),value);
    }
    if selected.is_empty(){return Ok(Default::default());}
    let resolved=resources.resolve_graph_inputs_owned(Payload::Mapping(selected),"cpu").await?;
    let values=&resolved.groups[0];
    let projected=crate::resources::graph_inputs::graph_exports(values,values.keys().cloned())?;
    let mut output=serde_json::Map::new();let mut tensors=BTreeMap::new();
    for (name,value) in projected {
        let items=&values[&name];
        if items.iter().all(|item|matches!(item,InputValue::Json(_)|InputValue::Ints(_))) {output.insert(name,value);}
        else if items.iter().all(|item|!matches!(item,InputValue::Json(_)|InputValue::Ints(_))) {
            let parts=value.as_array().ok_or_else(||invalid("completion tensor occurrences absent"))?.iter()
                .map(|part|serde_json::from_value(part["value"].clone()).map_err(invalid)).collect::<Result<Vec<_>>>()?;
            tensors.insert(name,parts);
        }else{return Err(invalid("completion field mixes scalar and tensor occurrences"));}
    }
    if !tensors.is_empty() {
        output.extend(resources.concatenate_output_rows(omni_flow_data_flow_v2::sdk::output::ConcatenateRows {shapes:Default::default(),
            version:1,operation:"concatenate_rows".into(),request:request.into(),session:Some(session.into()),
            fields:tensors,dtypes:Default::default(),row_selection:Default::default(),
        }).await?);
    }
    Ok(output)
}

/// Explicit processor-output bindings. These tensors are scheduler inputs, not
/// token-aligned history columns. Their source owners remain held through native
/// readback; the resulting owned bytes travel in the existing scheduler request.
#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MultimodalBinding {
    source:String,
    modality:engine::wire::Modality,
    #[serde(default)] precomputed_embeddings:bool,
    #[serde(default)] model_specific_data:serde_json::Map<String,Value>,
}
async fn prepare_multimodal(bindings:&[MultimodalBinding],
    values:&mut crate::resources::graph_inputs::Fields,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Option<engine::wire::MultimodalInput>> {
    use crate::resources::graph_inputs::InputValue;
    use omni_flow_data_flow_v2::weight_share::Dtype;
    // A text-only activation or retained decode has no new modality payload.
    if !bindings.iter().any(|binding|values.contains_key(&binding.source)){return Ok(None);}
    let mut items=Vec::new();
    for binding in bindings {
        let sources=values.remove(&binding.source)
            .ok_or_else(||invalid(format!("missing multimodal processor field: {}",binding.source)))?;
        if sources.is_empty(){return Err(invalid("multimodal processor field has no occurrences"));}
        for source in sources {
            // DMA and source retirement remain native IO. Dense gather and
            // wire packing run on the shared CPU worker, outside the owner loop.
            let source=match source {
                InputValue::Tensor(tensor)=>{
                    let (spec,bytes)=tensor.read_tensor_owned(streams).await?;
                    InputValue::Inline {spec,bytes:Arc::new(bytes)}
                },
                source=>source,
            };
            let binding=binding.clone();
            let packed=omni_native_runtime::task::submit_cpu(move||->Result<engine::wire::MultimodalItem> {
                let InputValue::Inline {spec,bytes}=source else {
                    return Err(invalid("multimodal processor fields require tensor inputs"));
                };
                spec.validate(bytes.len())?;
                let bytes=if spec.offset==0 && spec.strides.is_empty() && spec.byte_len()?==bytes.len() {
                    Arc::unwrap_or_clone(bytes)
                }else{
                    let plan=unsafe {omni_flow_data_flow_v2::memory::TensorReadPlan::new(bytes.as_ptr() as u64,spec.clone())}?;
                    unsafe {plan.read_cpu()}
                };
                let dtype=match spec.dtype {
                    Dtype::Bool=>"bool",Dtype::U8=>"uint8",Dtype::I8=>"int8",
                    Dtype::U16=>"uint16",Dtype::I16=>"int16",Dtype::U32=>"uint32",Dtype::I32=>"int32",
                    Dtype::U64=>"uint64",Dtype::I64=>"int64",Dtype::F16=>"float16",Dtype::Bf16=>"bfloat16",
                    Dtype::F32=>"float32",Dtype::F64=>"float64",Dtype::Float8E4m3fn=>"float8_e4m3fn",Dtype::Float8E5m2=>"float8_e5m2",
                };
                let tensor=engine::wire::cpu_tensor(&spec.shape,dtype,bytes)?;
                let (feature,precomputed_embeddings)=if binding.precomputed_embeddings {(None,Some(tensor))}else{(Some(tensor),None)};
                Ok(engine::wire::MultimodalItem {modality:binding.modality,feature,precomputed_embeddings,
                    model_specific_data:binding.model_specific_data})
            }).map_err(invalid)?;
            items.push(packed.await.ok_or_else(||uncertain("multimodal packing worker completion lost"))??);
        }
    }
    Ok(Some(engine::wire::MultimodalInput {items,input_ids:None,padded_input_ids:None}))
}

/// Direct graph service for assembled history or unmodified text templates. This
/// service never invokes framework Python preparation or silently substitutes
/// it for model hooks. Unsupported business contracts fail at startup.
/// Held executions retain original receipts across activations. Capacity and
/// physical ownership remain in Data Flow; this only selects completion cadence.
#[derive(Clone,Debug,serde::Deserialize)]
#[serde(default,deny_unknown_fields)]
pub(crate) struct HeldPublication {
    pub async_completion:bool,
    pub page_stride:Option<usize>,
}
impl Default for HeldPublication {
    fn default()->Self {Self {async_completion:true,page_stride:None}}
}
impl HeldPublication {
    fn stride(&self,page_size:usize,window:usize)->usize {
        if self.async_completion {
            self.page_stride.unwrap_or_else(||8.min((window/page_size).max(1)))
        }else{1}
    }
    fn lane(&self,held:bool)->Result<Option<Arc<omni_native_runtime::io::ordered::OrderedLane>>> {
        if held && self.async_completion {Ok(Some(omni_native_runtime::io::ordered::OrderedLane::new(256)?))}else{Ok(None)}
    }
}

#[derive(Clone,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GenerateServiceConfig {
    #[serde(skip)] private_companion:bool,
    #[serde(default)] pub prompt_hook:Option<PromptHookConfig>,
    #[serde(default)] pub output_content_references:Vec<engine::emission::ContentExport>,
    #[serde(default)] pub prefill_input_export:Option<PrefillInputExport>,
    #[serde(default)] pub kv_page_size:usize,
    #[serde(default)] pub sparse_inputs:Vec<String>,
    #[serde(default)] pub token_page_capacity:usize,
    pub vocab_size:u32,
    #[serde(default)] pub input_token_domain:engine::request::InputTokenDomain,
    pub context_len:usize,
    pub service:String,
    pub device:String,
    #[serde(default)] pub input_devices:Vec<String>,
    pub pp:usize,
    pub tp:usize,
    pub io_workers:usize,
    #[serde(default)] pub serving:Option<(u64,u64)>,
    /// Role default. Explicit request metadata overrides graph-node config,
    /// which overrides this startup binding for every generate invocation.
    #[serde(default)] pub session_hold:bool,
    #[serde(default="default_idle")] pub session_hold_idle_timeout_s:f64,
    #[serde(default="default_initial_wait")] pub session_hold_initial_allocation_timeout_ms:f64,
    #[serde(default)] pub session_hold_growth_allocation_timeout_ms:f64,
    #[serde(default="single_dp")] pub dp_size:u32,
    #[serde(default="single_route")] pub local_dp_ranks:Vec<u32>,
    #[serde(default)] pub allocation_chunk:usize,
    /// Tokenizer metadata captured once at startup; no runtime tokenizer callback.
    #[serde(default)] pub bos_token_id:Option<u32>,
    #[serde(default)] pub text_stop_tokenizer:Option<Arc<engine::text_stop::Asset>>,
    /// Schema columns for raw modality prompt assembly. Absent means the caller
    /// supplies already assembled payload columns. All layouts share MM owners.
    #[serde(default)] pub prompt_embedding_field:Option<String>,
    #[serde(default)] pub prompt_mask_field:Option<String>,
    #[serde(default)] pub output_fields:Vec<OutputField>,
    #[serde(default)] pub history_defaults:BTreeMap<String,Value>,
    #[serde(default)] pub auxiliary_fields:Vec<OutputField>,
    /// Optional request metadata gates for declared auxiliary outputs. Missing
    /// control means enabled; false/zero/empty disables both capture and storage.
    #[serde(default)] pub auxiliary_output_controls:BTreeMap<String,String>,
    /// Frozen engine capability/layout; absent means full-prompt forward is unsupported.
    #[serde(default)] pub forward_only_output:Option<OutputField>,
    #[serde(default)] pub scheduler_options:engine::request::SchedulerOptions,
    #[serde(default)] pub scheduler_multimodal_inputs:Vec<MultimodalBinding>,
    #[serde(default)] pub identity_fields:Option<(String,String)>,
    #[serde(default)] pub append_inputs:bool,
    #[serde(default)] pub held_publication:HeldPublication,
    #[serde(default)] pub direct_inputs:Vec<InputField>,
    #[serde(default)] pub kv_bindings:BTreeMap<u32,KvBinding>,
    #[serde(default)] pub resource_policies:BTreeMap<u32,engine::planning::ResourcePolicy>,
    #[serde(default)] pub checkpoints:BTreeMap<u32,CheckpointConfig>,
    /// Startup-normalized token IDs; runtime dispatch shares the emission owner.
    #[serde(default)] pub trigger_token_map:BTreeMap<i64,String>,
    /// Auto-derived sparse-state plan from model config.json + history schema.
    #[serde(default)] pub sparse_state_plan:Option<engine::sparse_state::SparseStatePlanSpec>,
    /// Explicit graph exports of cumulative scheduler request metadata.
    /// Payload stays JSON; tensor outputs must use prepared output grants.
    #[serde(default)] pub request_metadata_output_fields:BTreeMap<String,String>,
    /// Export allocated token capacity once per activation; not cache-hit length.
    #[serde(default)] pub kv_capacity_output_field:Option<String>,
    /// Input metadata copied to a distinct successful, physically drained completion.
    #[serde(default)] pub completion_metadata_output_fields:BTreeMap<String,String>,
    /// Deliver results only after the activation's original physical fences.
    #[serde(default)] pub output_after_completion:bool,
    /// JSON-encoded canonical input page identities, including a partial tail.
    #[serde(default)] pub completion_page_ids_output_field:Option<String>,
    #[serde(default)] pub completion_input_exports:BTreeMap<String,CompletionInputExport>,
    /// Single-turn stateless bypass: skip history_info write/read/publish when
    /// session_hold=false, no external KV binding, and no prior history rows exist.
    /// Optional non-schema variable-row input tensors forwarded directly to
    /// RequestCache via native_input_views (borrowed zero-copy when same pool).
    #[serde(default)] pub passthrough_inputs:Vec<String>,
}
impl GenerateServiceConfig {
    fn validate_resources(&self,kv:&omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,route:u32)->Result<()> {
        if kv.is_opaque() {return Err(invalid("opaque KV requires its explicit workspace contract"));}
        let Some(policy)=self.resource_policies.get(&route) else {
            return omni_flow_data_flow_v2::service::models::validate_uniform_token_groups(
                &kv.resource_groups,kv.components.len().max(1));
        };
        if policy.groups.len()!=kv.resource_groups.len() || policy.groups.iter().any(|layout|
            !kv.resource_groups.iter().any(|group|group.group_id==layout.group_id
                && serde_json::to_value(&group.kind).ok().as_ref().and_then(Value::as_str)==Some(layout.kind.as_str()))) {
            return Err(invalid("engine resource policy differs from registered groups"));
        }
        policy.demands(0,0,0,false).map_err(invalid)?;
        if policy.groups.iter().any(|group|group.kind=="state_slots" || group.kind=="window_pages")
            && !self.checkpoints.contains_key(&route) {
            return Err(invalid("state/window generation requires checkpoint capture and restore"));
        }
        Ok(())
    }
    fn validate(&self)->Result<std::collections::BTreeSet<u32>> {
        let config=self;
        config.input_token_domain.validate(config.vocab_size).map_err(invalid)?;
        if config.vocab_size==0 || config.bos_token_id.is_some_and(|id|i32::try_from(id).ok().is_none_or(|id|!config.input_token_domain.contains(id,config.vocab_size)))
            || config.context_len==0 || config.service.is_empty()
            || config.pp==0 || config.tp==0 || config.io_workers==0 || config.io_workers>=256 {
            return Err(invalid("invalid native history generate configuration"));
        }
        if config.identity_fields.as_ref().is_some_and(|(ids,hashes)|ids.is_empty() || hashes.is_empty()) {
            return Err(invalid("identity field names must be nonempty"));
        }
        let routes=config.local_dp_ranks.iter().copied().collect::<std::collections::BTreeSet<_>>();
        if config.dp_size==0 || routes.is_empty() || routes.len()!=config.local_dp_ranks.len()
            || routes.iter().any(|rank|*rank>=config.dp_size) {
            return Err(invalid("invalid native generate local DP routes"));
        }
        let valid_accelerator = config
            .device
            .split_once(':')
            .is_some_and(|(kind, ordinal)| {
                !kind.is_empty() && kind != "cpu" && ordinal.parse::<u32>().is_ok()
            });
        if config.device != "cpu" && !valid_accelerator {
            return Err(invalid("generate device must be cpu or <device>:N"));
        }
        if config.trigger_token_map.iter().any(|(token,field)|*token<0
            || *token as u64>=u64::from(config.vocab_size) || field.is_empty()) {
            return Err(invalid("invalid native generate trigger token or output field"));
        }
        for (route,checkpoint) in &config.checkpoints {
            if !routes.contains(route) {return Err(invalid("checkpoint route is not a local DP route"));}
            checkpoint.validate(config.io_workers)?;
        }
        let mut destinations=std::collections::BTreeSet::new();
        for (source,target) in config.request_metadata_output_fields.iter()
            .chain(config.kv_capacity_output_field.iter().map(|target|(target,target)))
            .chain(config.completion_metadata_output_fields.iter()) {
            if source.is_empty() || target.is_empty() || !destinations.insert(target)
                || ["finish","output_ids","output_tokens","output_text","prefill_len","decode_start_step",
                    "step","max_new_tokens","kv_prefix_len","full_output_tokens","full_output_text",
                    "_trigger_fired_field"].contains(&target.as_str())
                || config.trigger_token_map.values().any(|field|field==target)
                || config.output_fields.iter().chain(&config.auxiliary_fields).any(|field|&field.name==target) {
                return Err(invalid("request metadata exports require unique non-reserved graph fields"));
            }
        }
        for target in &config.completion_page_ids_output_field {
            if target.is_empty() || !destinations.insert(target)
                || ["finish","output_ids","output_tokens","output_text","full_output_tokens","full_output_text",
                    "kv_prefix_len","_trigger_fired_field"].contains(&target.as_str())
                || config.trigger_token_map.values().any(|field|field==target)
                || config.output_fields.iter().chain(&config.auxiliary_fields).any(|field|&field.name==target) {
                return Err(invalid("completion page identities require a distinct graph output"));
            }
        }
        for (target,export) in &config.completion_input_exports {
            if target.is_empty() || !destinations.insert(target) || export.sources.is_empty()
                || export.sources.iter().any(String::is_empty)
                || ["finish","output_tokens","full_output_tokens","output_text","full_output_text","kv_prefix_len","_trigger_fired_field"].contains(&target.as_str())
                || config.output_fields.iter().chain(&config.auxiliary_fields).any(|field|&field.name==target)
                || config.trigger_token_map.values().any(|field|field==target) {
                return Err(invalid("invalid completion input export"));
            }
        }
        let mut names=std::collections::BTreeSet::new();
        for field in config.output_fields.iter().chain(&config.auxiliary_fields) {
            let ranks=field.producer_ranks.iter().copied().collect::<std::collections::BTreeSet<_>>();
            if field.name.is_empty() || !names.insert(&field.name) || ranks.is_empty()
                || ranks.len()!=field.producer_ranks.len() || ranks.iter().any(|rank|*rank>=config.io_workers)
                || field.post_shape.contains(&0) {
                return Err(invalid("invalid native generate output layout or producer coverage"));
            }
            let mut shape=vec![config.context_len];shape.extend(&field.post_shape);
            let spec=omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(field.dtype,shape);
            spec.byte_len()?;

        }
        if let Some(field)=&config.forward_only_output {
            let ranks=field.producer_ranks.iter().copied().collect::<std::collections::BTreeSet<_>>();
            if field.name!="hidden_states" || field.post_shape.len()!=1 || field.post_shape[0]==0
                || ranks.is_empty() || ranks.len()!=field.producer_ranks.len() || ranks.iter().any(|rank|*rank>=config.io_workers) {
                return Err(invalid("invalid full-prompt hidden-state output layout"));
            }
            omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(field.dtype,
                vec![config.context_len,field.post_shape[0]]).byte_len()?;
        }
        for (field,control) in &config.auxiliary_output_controls {
            if control.is_empty() || !config.auxiliary_fields.iter().any(|output|&output.name==field) {
                return Err(invalid("auxiliary output controls require a declared field and metadata key"));
            }
        }
        let options=&config.scheduler_options;
        let requested=[(!matches!(options.return_hidden_states,engine::request::HiddenStates::None),"hidden_states"),
            (options.return_routed_experts,"routed_experts"),(options.return_indexer_topk,"indexer_topk")];
        for field in &config.auxiliary_fields {
            auxiliary_field(&field.name)?;
        }
        for (enabled,name) in requested {
            if enabled!=config.auxiliary_fields.iter().any(|field|field.name==name) {
                return Err(invalid("scheduler auxiliary options and prepared layouts differ"));
            }
        }
        Ok(routes)
    }
}
fn auxiliary_control_enabled(value:Option<&Value>)->bool {
    match value {
        None=>true,Some(Value::Null)=>false,Some(Value::Bool(value))=>*value,
        Some(Value::Number(value))=>value.as_f64()!=Some(0.),Some(Value::String(value))=>!value.is_empty(),
        Some(Value::Array(value))=>!value.is_empty(),Some(Value::Object(value))=>!value.is_empty(),
    }
}
/// One selection drives scheduler capture and original output allocation. It
/// only disables declared capabilities and never manufactures a new layout.
/// Full-prompt forward shares output declarations across direct and history inputs.
/// The original history owner still prepares, publishes and drains its resources;
/// forcing a zero prefix only changes which rows the engine computes.
fn configure_forward_only(config:&GenerateServiceConfig,enabled:bool,kv:bool,
    options:&mut engine::request::SchedulerOptions,auxiliary:&mut Vec<OutputField>)->Result<()> {
    if !enabled {return Ok(());}
    if !kv {return Err(invalid("forward-only requires native KV"));}
    let output=config.forward_only_output.clone()
        .ok_or_else(||invalid("engine has not declared full-prompt hidden-state capture"))?;
    auxiliary.retain(|field|field.name!=output.name);
    auxiliary.push(output);
    options.return_hidden_states=engine::request::HiddenStates::All;
    Ok(())
}

fn select_auxiliary_outputs(fields:&mut Vec<OutputField>,options:&mut engine::request::SchedulerOptions,
    controls:&BTreeMap<String,String>,forward_only:bool) {
    fields.retain(|field| {
        let disabled=!auxiliary_control_enabled(controls.get(&field.name)
            .and_then(|key|options.input_extra_infos.as_ref()?.get(key)));
        if !disabled || (forward_only && field.name=="hidden_states") {return true;}
        match field.name.as_str() {
            "hidden_states"=>options.return_hidden_states=engine::request::HiddenStates::None,
            "routed_experts"=>options.return_routed_experts=false,
            "indexer_topk"=>options.return_indexer_topk=false,
            _=>unreachable!("auxiliary field validated at startup"),
        }
        false
    });
}
fn discard_activation_controls(values:&mut crate::resources::graph_inputs::Fields,
    context:&serde_json::Map<String,Value>,is_model_input:impl Fn(&str)->bool)->Result<()> {
    let mut names=Vec::new();
    // Framework-owned passthrough is emitted by the original graph activation,
    // never submitted as a numerical model input or copied into another owner.
    for key in ["_omni_activation_count_fields","_omni_activation_passthrough_fields"] {
        if let Some(fields)=context.get(key) {
            names.extend(serde_json::from_value::<Vec<String>>(fields.clone())?);
        }
    }
    for routing_control in [
        "cache_affinity_hints",
        "upstream_prefill_host",
        "parameter_subscriptions",
        "route_branch",
    ] {
        names.push(routing_control.to_owned());
    }
    let gate_controls: Vec<String> = values
        .iter()
        .filter(|(name, items)| {
            name.starts_with("to_")
                && !is_model_input(name)
                && !items.is_empty()
                && items.iter().all(|item| {
                    matches!(
                        item,
                        crate::resources::graph_inputs::InputValue::Json(value)
                            if matches!(value.as_ref(), Value::Bool(_))
                    )
                })
        })
        .map(|(name, _)| name.clone())
        .collect();
    names.extend(gate_controls);
    for name in names {if !is_model_input(&name) {values.remove(&name);}}
    Ok(())
}
fn default_idle()->f64 {10.0}
fn default_initial_wait()->f64 {1000.0}
fn single_dp()->u32 {1}
fn single_route()->Vec<u32> {vec![0]}
#[derive(serde::Serialize,serde::Deserialize)]
pub(crate) struct GraphInvocation {
    request:GraphRequest,
    #[serde(default)] activation_id:String,
    #[serde(default)] config:serde_json::Map<String,Value>,
    #[serde(default)] user_meta:serde_json::Map<String,Value>,
}
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphRequest {session_id:String,gc_id:String}
#[derive(Clone)]
pub(crate) struct BackendFactory {
    client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    registry:crate::sequence_provider_state::ProviderState,
    publications:crate::publication::PublicationRegistry,
    resources:crate::resources::NativeResources,
    config:GenerateServiceConfig,
    prompt_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
    business_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
    companion_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
    generate_owner:engine::generate::GenerateOwner,
    admission:engine::admission::Admission,
    shared_cancel:Option<engine::generate::Cancellation>,
    current_coupling:Option<Arc<Coupling>>,
    streams:Option<omni_native_runtime::cuda_stream::CudaStreams>,
    sessions:crate::compute_sessions::Sessions,
    rpc:engine::control::ControlTransport,
    rpc_participants:Option<Vec<u64>>,
    rpc_tp_size:usize,
}
impl BackendFactory {
    #[cfg(feature="benchmark")]
    pub(crate) fn benchmark_inputs_only(&self)->Result<Self> {
        if self.business_hook.is_some() || self.prompt_hook.is_some()
            || self.companion_hook.is_some() || self.config.append_inputs || self.config.session_hold
            || !self.config.checkpoints.is_empty() || self.config.completion_page_ids_output_field.is_some()
            || self.config.kv_capacity_output_field.is_some() {
            return Err(invalid("generate stage diagnostics require stateless direct KV without history/hooks/exports"));
        }
        let mut factory=self.clone();factory.config.kv_bindings.clear();Ok(factory)
    }
    pub(crate) fn new(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
        registry:crate::sequence_provider_state::ProviderState,
        publications:crate::publication::PublicationRegistry,resources:crate::resources::NativeResources,
        config:GenerateServiceConfig,rpc:engine::control::ControlTransport,
        streams:Option<omni_native_runtime::cuda_stream::CudaStreams>,
        rpc_participants:Option<Vec<u64>>,rpc_tp_size:usize,
        prompt_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
        business_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
        companion_hook:Option<Arc<omni_native_runtime::service_abi::NativeService>>,
        generate_owner:engine::generate::GenerateOwner,admission:engine::admission::Admission)->Result<Self> {
        if !resources.uses_client(&client) {
            return Err(invalid("generate services must share the original MM client"));
        }
        for hook in [&prompt_hook,&business_hook,&companion_hook].into_iter().flatten() {
            hook.require_execution_domain().map_err(invalid)?;
        }
        let routes=config.validate()?;
        engine::control::ControlClient::new(rpc.clone(),rpc_participants.clone(),rpc_tp_size)?;
        let has_kv_storage=!config.kv_bindings.is_empty() && config.kv_bindings.values().all(|binding|binding.page_size>0);
        if companion_hook.is_some() && (!has_kv_storage || config.token_page_capacity==0
            || !config.checkpoints.is_empty() || config.resource_policies.values().any(|policy|
                policy.groups.len()!=1 || policy.groups[0].kind!="token_pages")) {
            return Err(invalid("coupled generation requires a bounded token-page KV pool without checkpoint resources"));
        }
        let mut multimodal_sources=std::collections::BTreeSet::new();
        for binding in &config.scheduler_multimodal_inputs {
            if binding.source.is_empty() || !multimodal_sources.insert(&binding.source)
                || config.direct_inputs.iter().any(|field|field.name==binding.source)
                || config.identity_fields.as_ref().is_some_and(|(ids,hashes)|ids==&binding.source || hashes==&binding.source) {
                return Err(invalid("scheduler multimodal fields must be distinct from identity/history/direct columns"));
            }
        }
        let mut content_targets=std::collections::BTreeSet::new();
        for export in &config.output_content_references {
            if config.kv_bindings.is_empty() || export.output.is_empty() || export.target.is_empty()
                || !content_targets.insert(&export.target)
                || config.output_fields.iter().chain(&config.auxiliary_fields).any(|field|field.name==export.target)
                || config.request_metadata_output_fields.values().chain(config.completion_metadata_output_fields.values())
                    .chain(config.trigger_token_map.values()).any(|name|name==&export.target)
                || config.kv_capacity_output_field.as_ref()==Some(&export.target)
                || config.completion_page_ids_output_field.as_ref()==Some(&export.target)
                || !config.output_fields.iter().any(|field|field.name==export.source && field.server)
                || ["output_tokens","output_text","full_output_tokens","full_output_text","step","finish",
                    "max_new_tokens","prefill_len","kv_prefix_len"].contains(&export.target.as_str()) {
                return Err(invalid("content exports require history or KV, a server tensor and a distinct reference field"));
            }
        }
        if let Some(export)=&config.prefill_input_export {
            let names=export.targets();
            let unique=names.iter().collect::<std::collections::BTreeSet<_>>();
            let has_page_size=!config.kv_bindings.is_empty() || config.kv_page_size>0 || export.content.is_none();
            let fields_valid=has_page_size && export.history_fields.keys().all(|name|config.direct_inputs.iter().any(|field|&field.name==name));
            if config.completion_page_ids_output_field.iter().any(|name|names.contains(&name.as_str()))
                || unique.len()!=names.len() || names.iter().any(|name|name.is_empty()
                || ["finish","step","output_tokens","output_text","full_output_tokens","full_output_text","kv_prefix_len"].contains(name))
                || !fields_valid
                || export.content.as_ref().is_some_and(|content|content.output.is_empty()
                    || !config.auxiliary_fields.iter().any(|field|field.name==content.source && field.server)) {
                return Err(invalid("invalid prefill input export schema or output collision"));
            }
        }
        if config.held_publication.page_stride.is_some_and(|stride|stride==0 || stride>config.context_len
            || (stride>1 && !config.held_publication.async_completion)) {
            return Err(invalid("held publication page stride must be positive and bounded by context capacity"));
        }
        if config.prompt_hook.is_some()!=prompt_hook.is_some() {
            return Err(invalid("prompt hook requires both native service and schema declaration"));
        }
        if config.append_inputs && config.kv_bindings.is_empty() {
            return Err(invalid("append inputs require history-free resident KV"));
        }
        if let Some(hook)=&config.prompt_hook {
            let schema=PromptLayout::new(&config)?;
            if hook.history_only || hook.sequence_input_ids || (!config.append_inputs && !config.session_hold && !hook.prompt_tail_fields.is_empty()) {
                return Err(invalid("history prompt reads require an actual history provider"));
            }
            let mut companion_outputs=std::collections::BTreeSet::new();
            let mut companion_sources=std::collections::BTreeSet::new();
            for companion in &hook.companions {
                // A single-column companion may retain its source name. Raw
                // assembly consumes that facet before installing aligned rows;
                // identity/embedding columns remain forbidden below.
                if companion.source.is_empty() || !companion_sources.insert(&companion.source)
                    || hook.controls.contains(&companion.source) || companion.outputs.is_empty()
                    || (schema.fields.iter().any(|field|field.name==companion.source)
                        && !(companion.outputs.len()==1 && companion.outputs[0].name==companion.source))
                    || companion.token_ids.is_empty() || companion.token_ids.iter().any(|id|i32::try_from(*id).ok().is_none_or(|id|!config.input_token_domain.contains(id,config.vocab_size)))
                    || companion.token_ids.iter().collect::<std::collections::BTreeSet<_>>().len()!=companion.token_ids.len() {
                    return Err(invalid("invalid prompt companion source or token selection"));
                }
                let dtype=companion.outputs[0].dtype;
                for output in &companion.outputs {
                    if output.post_shape.len()!=1 || output.post_shape[0]==0 || output.dtype!=dtype
                        || !companion_outputs.insert(&output.name) || hook.output_fields.contains(&output.name)
                        || output.name==schema.input_field || output.name==schema.hash_field
                        || config.prompt_embedding_field.as_ref()==Some(&output.name)
                        || config.prompt_mask_field.as_ref()==Some(&output.name) {
                        return Err(invalid("prompt companion columns require unique non-identity vector fields of one dtype"));
                    }
                    let field=schema.fields.iter().find(|field|field.name==output.name)
                        .ok_or_else(||invalid("prompt companion output absent from history schema"))?;
                    field.validate(1,
                        &omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(output.dtype,vec![1,output.post_shape[0]]))?;
                }
            }

            for names in [&hook.controls,&hook.prompt_tail_fields,&hook.output_fields,&hook.metadata_fields,&hook.history_metadata_fields,&hook.input_context] {
                let unique=names.iter().collect::<std::collections::BTreeSet<_>>();
                if unique.len()!=names.len() || names.iter().any(String::is_empty) {
                    return Err(invalid("prompt hook fields must be nonempty and unique"));
                }
            }
            if (hook.output_fields.is_empty() && hook.metadata_fields.is_empty() && hook.history_metadata_fields.is_empty()
                && !hook.hash_updates && !hook.prefix_limit)
                || hook.metadata_fields.iter().any(|name|name=="omni_flow")
                || hook.history_metadata_fields.iter().any(|name|["omni_flow","only_prefill","generation_mode","kv_content_lookahead","input_start_len","history_page_layout","history_output_ranges"].contains(&name.as_str()))
                || hook.input_context.iter().any(|name|hook.controls.contains(name)
                    || name==&schema.input_field || name==&schema.hash_field)
                || hook.prompt_tail_fields.iter().chain(&hook.output_fields)
                .any(|name|!schema.fields.iter().any(|field|&field.name==name))
                || hook.output_fields.iter().any(|name|name==&schema.input_field || name==&schema.hash_field)
                || hook.controls.iter().any(|name|name==&schema.input_field || name==&schema.hash_field
                    || schema.fields.iter().any(|field|&field.name==name)
                    || ["full_text_ids","request_step","input_extra_infos","extend_len","input_start_len"].contains(&name.as_str())) {
                return Err(invalid("prompt hook schema conflicts with history identities or input controls"));
            }
        }

        let mut names=std::collections::BTreeSet::new();
        for field in &config.direct_inputs {
            if field.name.is_empty() || !names.insert(&field.name) || field.post_shape.contains(&0) {
                return Err(invalid("invalid direct input schema"));
            }
        }
        if !config.kv_bindings.is_empty() && config.kv_bindings.keys().copied().collect::<std::collections::BTreeSet<_>>()!=routes {
            return Err(invalid("KV bindings must cover local DP routes"));
        }
        for (route,binding) in &config.kv_bindings {
            if binding.page_size==0 {return Err(invalid("KV page size must be positive"));}
            config.validate_resources(&binding.config,*route)?;
        }
        if config.checkpoints.keys().any(|route|!config.kv_bindings.contains_key(route)) {
            return Err(invalid("checkpoint capture requires a registered execution resource"));
        }
        let sessions=match registry.compute_sessions_native() {
            Some(sessions)=>sessions,
            None=>crate::compute_sessions::Sessions::from_native(client.clone(),config.session_hold_idle_timeout_s,config.session_hold_initial_allocation_timeout_ms,config.session_hold_growth_allocation_timeout_ms)?,
        };
        registry.bind_compute_sessions_native(sessions.clone())?;
        if !config.kv_bindings.is_empty() {
            let mut early_bindings = std::collections::HashMap::with_capacity(config.local_dp_ranks.len());
            for (local_idx, &route) in config.local_dp_ranks.iter().enumerate() {
                if let Some(binding) = config.kv_bindings.get(&route) {
                    if let Ok(dp_key) = u32::try_from(local_idx) {
                        early_bindings.insert(dp_key, (binding.config.clone(), binding.page_size));
                    }
                }
            }
            if !early_bindings.is_empty() {
                client.register_early_kv_prefetch_bindings(early_bindings);
            }
        }
        Ok(Self {client,registry,publications,resources,config,sessions,rpc,streams,prompt_hook,business_hook,companion_hook,generate_owner,admission,shared_cancel:None,current_coupling:None,rpc_participants,rpc_tp_size})
    }
}
// Decode local bytes directly; external views retain their original source
// owner until native readback physically completes. No Python projection.
async fn control_value(value:crate::resources::graph_inputs::InputValue,name:&str,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Value> {
    use crate::resources::graph_inputs::InputValue;
    let (spec,bytes)=match value {
        InputValue::Json(value)=>return Ok(Arc::unwrap_or_clone(value)),
        InputValue::Ints(vals)=>return Ok(InputValue::ints_to_value(&vals)),
        InputValue::Inline {spec,bytes}=>(spec,bytes),
        InputValue::Tensor(tensor)=>{
            let (spec,bytes)=tensor.read_tensor_owned(streams).await?;
            (spec,Arc::new(bytes))
        },
    };
    if spec.shape.iter().try_fold(1usize,|n,d|n.checked_mul(*d))!=Some(1) {
        return Err(invalid(format!("{name} requires a one-element control tensor")));
    }
    let mut value=omni_flow_data_flow_v2::sdk::output::tensor_json(&spec,&bytes)?;
    while let Value::Array(mut items)=value {
        if items.len()!=1 {return Err(invalid(format!("{name} control tensor shape differs from value")));}
        value=items.pop().unwrap();
    }
    Ok(value)
}
async fn one_control(fields:&mut crate::resources::graph_inputs::Fields,name:&str,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Option<Value>> {
    match fields.remove(name) {
        None=>Ok(None),
        Some(mut items) if items.len()==1=>control_value(items.pop().unwrap(),name,streams).await.map(Some),
        Some(_)=>Err(invalid(format!("{name} requires one graph occurrence"))),
    }
}
fn optional_count(value:Option<Value>,name:&str)->Result<Option<usize>> {
    value.filter(|v|!v.is_null()).map(|v|v.as_u64().and_then(|v|usize::try_from(v).ok())
        .ok_or_else(||invalid(format!("{name} must be a non-negative integer")))).transpose()
}
fn boolean(value:Option<Value>,name:&str)->Result<bool> {
    value.map(|v|v.as_bool().ok_or_else(||invalid(format!("{name} must be boolean")))).transpose().map(|v|v.unwrap_or(false))
}
fn atomic_ranges(options:&engine::request::SchedulerOptions)->Result<Vec<[usize;2]>> {
    options.input_extra_infos.as_ref().and_then(|extra|extra.get("prefill_atomic_ranges"))
        .map(|value|serde_json::from_value(value.clone()).map_err(invalid)).transpose().map(Option::unwrap_or_default)
}
fn merge_prompt_metadata(extra:&mut serde_json::Map<String,Value>,mut hook:serde_json::Map<String,Value>)->Result<()> {
    // Scheduler constraints use the existing top-level wire field; model
    // metadata stays namespaced. Never silently replace caller constraints.
    let atomic=hook.remove("prefill_atomic_ranges");
    if atomic.is_some() && extra.contains_key("prefill_atomic_ranges") {
        return Err(invalid("prompt atomic ranges conflict with request constraints"));
    }
    if let Some(value)=&atomic {
        serde_json::from_value::<Vec<[usize;2]>>(value.clone()).map_err(invalid)?;
    }
    // Model hooks share the existing request-cache model namespace. The final
    // scheduler projection still rejects attempts to replace resource authority.
    let model=extra.entry("omni_flow").or_insert_with(||json!({})).as_object_mut()
        .ok_or_else(||invalid("model request metadata must be an object"))?;
    if hook.keys().any(|name|model.contains_key(name)) {
        return Err(invalid("prompt hook metadata conflicts with request metadata"));
    }
    model.extend(hook);
    if let Some(value)=atomic {extra.insert("prefill_atomic_ranges".into(),value);}
    Ok(())
}
// Python join_input selects the first step occurrence and applies int(step).
// Negative/missing steps mean append; zero is an explicit rollback to empty.
async fn request_step(values:&mut crate::resources::graph_inputs::Fields,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Option<usize>> {
    let Some(items)=values.remove("request_step") else {return Ok(None)};
    let Some(first)=items.into_iter().next() else {return Ok(None)};
    let mut value=control_value(first,"request_step",streams).await?;
    if let Value::Array(items)=value {value=items.into_iter().next().unwrap_or(Value::Null);}
    if value.is_null(){return Ok(None);}
    if value.is_array() || value.is_object() || value.as_str()==Some("") {
        return Err(invalid("request_step requires an integer-convertible value"));
    }
    let step=engine::sampling::request_budget(&value).map_err(invalid)?;
    if step<0 {Ok(None)}else{usize::try_from(step).map(Some).map_err(invalid)}
}
async fn input_json(value:&crate::resources::graph_inputs::InputValue,name:&str,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Value> {
    use crate::resources::graph_inputs::InputValue;
    match value {
        InputValue::Json(value)=>Ok((**value).clone()),
        InputValue::Ints(vals)=>Ok(InputValue::ints_to_value(&vals)),
        InputValue::Inline {spec,bytes}=>{
            spec.validate(bytes.len())?;
            if spec.offset==0 && spec.strides.is_empty() {
                return omni_flow_data_flow_v2::sdk::output::tensor_json(spec,bytes);
            }
            // The JSON boundary consumes dense values, not the owner's entire
            // backing allocation. Retain the immutable inline owner while the
            // shared read plan gathers only this logical view.
            let plan=unsafe {omni_flow_data_flow_v2::memory::TensorReadPlan::new(bytes.as_ptr() as u64,spec.clone())}?;
            let dense=unsafe {plan.read_cpu()};
            omni_flow_data_flow_v2::sdk::output::tensor_json(spec,&dense)
        },
        InputValue::Tensor(tensor)=>{
            let (spec,bytes)=tensor.read_tensor_owned(streams).await?;
            omni_flow_data_flow_v2::sdk::output::tensor_json(&spec,&bytes)
        },
    }
}
fn integers(value:&Value,ids:&mut Vec<i128>)->Result<()> {
    match value {
        Value::Array(values)=>for value in values {integers(value,ids)?;},
        value=>ids.push(value.as_i64().map(i128::from).or_else(||value.as_u64().map(i128::from))
            .ok_or_else(||invalid("prompt template requires integer token IDs"))?),
    }
    Ok(())
}
async fn input_integers(items:&[crate::resources::graph_inputs::InputValue],name:&str,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)->Result<Vec<Vec<i128>>> {
    let mut result=Vec::new();
    for item in items {
        use crate::resources::graph_inputs::InputValue;
        let ids=match item {
            InputValue::Json(value)=>{let mut ids=Vec::new();integers(value,&mut ids)?;ids},
            InputValue::Ints(vals)=>vals.iter().map(|&v|i128::from(v)).collect(),
            InputValue::Inline {spec,bytes}=>{
                let spec=spec.clone();let bytes=bytes.clone();
                omni_native_runtime::task::submit_cpu(move|| {
                    spec.validate(bytes.len())?;
                    let dense=if spec.offset==0 && spec.strides.is_empty() {bytes.to_vec()}else{
                        let plan=unsafe {omni_flow_data_flow_v2::memory::TensorReadPlan::new(bytes.as_ptr() as u64,spec.clone())}?;
                        unsafe {plan.read_cpu()}
                    };
                    omni_flow_data_flow_v2::sdk::output::tensor_integers(&spec,&dense)
                }).map_err(invalid)?.await.ok_or_else(||invalid("integer input worker stopped"))??
            },
            InputValue::Tensor(tensor)=>{
                let (spec,bytes)=tensor.read_tensor_owned(streams).await?;
                omni_native_runtime::task::submit_cpu(move||omni_flow_data_flow_v2::sdk::output::tensor_integers(&spec,&bytes))
                    .map_err(invalid)?.await.ok_or_else(||invalid("integer input worker stopped"))??
            },
        };
        result.push(ids);
    }
    Ok(result)
}
async fn apply_prompt_hook(config:&PromptHookConfig,service:&Arc<omni_native_runtime::service_abi::NativeService>,
    values:&mut crate::resources::graph_inputs::Fields,groups:&[crate::resources::graph_inputs::Fields],
    schema:&PromptLayout,assembled_rows:Option<usize>,
    streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>,request_name:&str,session:&str,
    retained:Option<(usize,usize,serde_json::Map<String,Value>)>)->Result<PromptHookResponse> {
    use crate::resources::graph_inputs::InputValue;
    let mut controls=serde_json::Map::new();
    for name in &config.controls {
        let mut occurrences=Vec::new();
        for group in groups {
            for item in group.get(name).into_iter().flatten() {
                occurrences.push(input_json(item,name,streams).await?);
            }
        }
        controls.insert(name.clone(),Value::Array(occurrences));
    }
    let mut history=serde_json::Map::new();let mut history_rows=0;
    let sequence_input_ids=Vec::<u32>::new();
    let history_metadata=serde_json::Map::new();
    let tail_rows=retained.as_ref().map(|(_,end,_)|*end);
    if let Some((start,_,tails))=retained {history_rows=start;history=tails;}
    let ids=input_integers(values.get(&schema.input_field).map(Vec::as_slice).unwrap_or(&[]),&schema.input_field,streams)
        .await?.into_iter().flatten().map(|id|u32::try_from(id).map_err(invalid)).collect::<Result<Vec<_>>>()?;
    let rows=ids.len();
    if rows==0 || assembled_rows.is_some_and(|expected|expected!=rows) {
        return Err(invalid("prompt hook input ID row count"));
    }
    let mut field_tails=serde_json::Map::new();
    let pre_assembled_with_fields = assembled_rows.is_none()
        && rows > 0
        && !config.output_fields.is_empty()
        && config.output_fields.iter().all(|name| values.contains_key(name));
    if pre_assembled_with_fields {
        for name in &config.output_fields {
            let field=schema.fields.iter().find(|field|field.name==*name).ok_or_else(||invalid("prompt hook field absent"))?;
            let items=values.get(name).ok_or_else(||invalid(format!("assembled prompt missing hook field: {name}")))?;
            if items.len()!=1 {return Err(invalid("assembled hook field must have one tensor occurrence"));}
            let spec=match &items[0] {InputValue::Tensor(tensor)=>tensor.spec(),InputValue::Inline {spec,..}=>spec,
                _=>return Err(invalid("assembled hook field requires a tensor"))};
            field.validate(rows,spec)?;
            let tail=prompt_field_tail(&items[0],rows)?;
            field_tails.insert(name.clone(),input_json(&tail,name,streams).await?);
        }
    }
    let mut request=serde_json::json!({"version":1,"input_ids":ids,"controls":controls,
        "history_rows":history_rows,"history":history,"assembled":pre_assembled_with_fields,"field_tails":field_tails});
    if let Some(end)=tail_rows {request["history_tail_rows"]=json!(end);}
    if !config.history_metadata_fields.is_empty() {request["history_metadata"]=Value::Object(history_metadata);}
    if config.sequence_input_ids {request["sequence_input_ids"]=json!(sequence_input_ids);}
    if config.request_context {request["request"]=json!({"request":request_name,"session":session});}
    if !config.input_context.is_empty() {
        let mut context=serde_json::Map::new();
        for name in &config.input_context {
            let mut occurrences=Vec::new();
            for item in values.get(name).into_iter().flatten() {occurrences.push(input_json(item,name,streams).await?);}
            context.insert(name.clone(),Value::Array(occurrences));
        }
        request["input_context"]=Value::Object(context);
    }
    let request=serde_json::to_vec(&request)?;
    let mut response:PromptHookResponse=serde_json::from_slice(&service.call_in_domain(&request).await.ok_or_else(||uncertain("prompt hook completion channel closed"))?.map_err(invalid)?)?;
    if response.version!=1 {return Err(invalid("unsupported prompt hook protocol"));}
    if let Some(error)=response.error {return Err(invalid(format!("prompt hook: {error}")));}
    let keys=|names:&Vec<String>|names.iter().cloned().collect::<std::collections::BTreeSet<_>>();
    let expected_fields=if !pre_assembled_with_fields {keys(&config.output_fields)}else{Default::default()};
    if response.fields.keys().cloned().collect::<std::collections::BTreeSet<_>>()!=expected_fields
        || response.metadata.keys().cloned().collect::<std::collections::BTreeSet<_>>()!=keys(&config.metadata_fields)
        || response.history_metadata.keys().cloned().collect::<std::collections::BTreeSet<_>>()!=keys(&config.history_metadata_fields) {
        return Err(invalid("prompt hook response differs from declared output contract"));
    }
    if let Some(limit)=response.prefix_limit {
        if !config.prefix_limit || history_rows.checked_add(rows).is_none_or(|total|limit>total) {
            return Err(invalid("prompt hook prefix limit exceeds its declared input range"));
        }
    }
    // Content identities are finalized here, before the original sequence
    // planner performs matching, page hashing or history publication. Never
    // rewrite caller-provided preassembled identities or model input IDs.
    let patched_hashes=if response.hash_patches.is_empty() {None}else {
        if !config.hash_updates || assembled_rows.is_none() {
            return Err(invalid("prompt hash updates require declared raw prompt assembly"));
        }
        let mut hashes=input_integers(values.get(&schema.hash_field).map(Vec::as_slice).unwrap_or(&[]),
            &schema.hash_field,streams).await?.into_iter().flatten().collect::<Vec<_>>();
        if hashes.len()!=rows {return Err(invalid("prompt hash row count differs from model IDs"));}
        for (row,value) in &response.hash_patches {
            let hash=value.as_i64().map(i128::from).or_else(||value.as_u64().map(i128::from))
                .ok_or_else(||invalid("prompt hash update must be a signed or unsigned 64-bit integer"))?;
            *hashes.get_mut(*row).ok_or_else(||invalid("prompt hash update exceeds assembled rows"))?=hash;
        }
        Some(hashes.into_iter().map(|hash|if hash<0 {Value::from(hash as i64)}else{Value::from(hash as u64)}).collect())
    };
    let mut generated=Vec::new();
    for (name,value) in std::mem::take(&mut response.fields) {
        if values.contains_key(&name) {return Err(invalid("prompt hook cannot overwrite supplied history data"));}
        let field=schema.fields.iter().find(|field|field.name==name).ok_or_else(||invalid("prompt hook field absent"))?;
        let shape=std::iter::once(rows).chain(field.post_shape.iter().copied()).collect::<Vec<_>>();
        let input=serde_json::from_value(serde_json::json!({"shape":shape,"dtype":field.dtype,"device":"cpu","value":value}))?;
        let (spec,bytes)=omni_flow_data_flow_v2::sdk::input::encode_inline(&input)?;
        generated.push((name,vec![InputValue::Inline {spec,bytes:Arc::new(bytes)}]));
    }
    if let Some(hashes)=patched_hashes {
        values.insert(schema.hash_field.clone(),vec![InputValue::json(Value::Array(hashes))]);
    }
    for name in &config.controls {values.remove(name);}
    if config.input_context.iter().any(|name|name=="joined_ranges") {values.remove("joined_ranges");}
    values.extend(generated);
    Ok(response)
}
// Validate the full supplied column, then retain only its last-row view for
// metadata. The original tensor remains the history writer's source.
fn prompt_field_tail(value:&crate::resources::graph_inputs::InputValue,rows:usize)->Result<crate::resources::graph_inputs::InputValue> {
    use crate::resources::graph_inputs::InputValue;
    let spec=match value {InputValue::Tensor(tensor)=>tensor.spec(),InputValue::Inline {spec,..}=>spec,
        _=>return Err(invalid("assembled hook field requires a tensor"))};
    if rows==0 || spec.shape.first()!=Some(&rows) {
        return Err(invalid("assembled hook field differs from history schema or input rows"));
    }
    match value {
        InputValue::Tensor(tensor)=>Ok(InputValue::Tensor(tensor.slice_rows(rows-1,1)?)),
        InputValue::Inline {spec,bytes}=>{
            spec.validate(bytes.len())?;
            let mut spec=spec.clone();
            spec.strides=spec.strides()?;
            spec.offset=(rows-1).checked_mul(spec.strides[0]).and_then(|n|n.checked_mul(spec.element_bytes()))
                .and_then(|n|n.checked_add(spec.offset)).ok_or_else(||invalid("hook tail offset overflow"))?;
            spec.shape[0]=1;spec.validate(bytes.len())?;
            Ok(InputValue::Inline {spec,bytes:bytes.clone()})
        },
        _=>unreachable!(),
    }
}
// Project a matrix under its original owner. External CPU/GPU tensors stay
// borrowed/strided until the existing Compute writer captures their IO fence.
fn matrix_slice(value:&crate::resources::graph_inputs::InputValue,start:usize,rows:usize,column:usize,width:usize)
    ->Result<crate::resources::graph_inputs::InputValue> {
    use crate::resources::graph_inputs::InputValue;
    let spec=match value {InputValue::Tensor(tensor)=>tensor.spec(),InputValue::Inline {spec,..}=>spec,
        _=>return Err(invalid("prompt companion requires a tensor"))};
    if spec.shape.len()!=2 || start.checked_add(rows).is_none_or(|end|end>spec.shape[0])
        || column.checked_add(width).is_none_or(|end|end>spec.shape[1]) {
        return Err(invalid("prompt companion matrix slice exceeds input"));
    }
    if start==0 && rows==spec.shape[0] && column==0 && width==spec.shape[1] {
        if let InputValue::Inline {bytes,..}=value {spec.validate(bytes.len())?;}
        return Ok(value.clone());
    }
    match value {
        InputValue::Tensor(tensor)=>Ok(InputValue::Tensor(tensor.slice_rows(start,rows)?.slice_axis(1,column,width)?)),
        InputValue::Inline {spec,bytes}=>{
            spec.validate(bytes.len())?;let strides=spec.strides()?;let element=spec.element_bytes();
            let out=omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(spec.dtype,vec![rows,width]);
            let mut result=Vec::new();result.try_reserve_exact(out.byte_len()?).map_err(invalid)?;
            for row in start..start+rows {for col in column..column+width {
                let offset=row.checked_mul(strides[0]).and_then(|n|col.checked_mul(strides[1]).and_then(|m|n.checked_add(m)))
                    .and_then(|n|n.checked_mul(element)).and_then(|n|n.checked_add(spec.offset))
                    .ok_or_else(||invalid("prompt companion offset overflow"))?;
                result.extend_from_slice(bytes.get(offset..offset.checked_add(element).ok_or_else(||invalid("companion element overflow"))?)
                    .ok_or_else(||invalid("prompt companion bytes truncated"))?);
            }}
            Ok(InputValue::Inline {spec:out,bytes:Arc::new(result)})
        },
        _=>unreachable!(),
    }
}
/// Direct inputs use the same assembled sparse row plan as history writes,
/// materialized through the original native tmp output/copy implementation.
/// Preserve facet association through the existing integer planner. Embedding
/// bytes go straight from their original source into the history writer; only
/// token metadata is read back. Schema names are declared once at startup.
const PROMPT_EMBEDDINGS:[&str;6]=["modality_emb","ext_emb","visual_emb","image_emb","audio_emb","video_emb"];
const PROMPT_METADATA:[&str;4]=["modality_offset","modality_source_length","pad_token_id","hash_id"];
const PROMPT_TOKEN_LAYOUT:[&str;2]=["modality_token_ids","modality_source_context"];
async fn assemble_prompt(values:&mut crate::resources::graph_inputs::Fields,
    groups:&[crate::resources::graph_inputs::Fields],config:&GenerateServiceConfig,
    input_field:&str,hash_field:&str,streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>,
    append_history:impl Future<Output=Result<usize>>+Send)
    ->Result<(Option<usize>,BTreeMap<String,Vec<omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan>>)> {
    use crate::resources::graph_inputs::InputValue;
    use engine::input_assembly::{Segment,Tokens};
    use omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan;
    use omni_flow_data_flow_v2::tmp_param::TensorSpec;
    let Some(template)=values.remove("full_text_ids") else {return Ok((None,Default::default()))};
    if values.contains_key(input_field) || values.contains_key(hash_field) {
        return Err(invalid("prompt template cannot replace assembled history identities"));
    }
    const EMBEDDINGS:[&str;6]=PROMPT_EMBEDDINGS;
    const METADATA:[&str;4]=PROMPT_METADATA;
    const TOKEN_LAYOUT:[&str;2]=PROMPT_TOKEN_LAYOUT;
    let ids=input_integers(&template,"full_text_ids",streams).await?.into_iter().flatten().collect::<Vec<_>>();
    if ids.is_empty(){return Err(invalid("join_input requires non-empty full_text_ids"));}
    let companions=config.prompt_hook.as_ref().map(|hook|hook.companions.as_slice()).unwrap_or(&[]);
    let mut segment_companions:Vec<BTreeMap<String,InputValue>>=Vec::new();
    let mut segments=Vec::new();let mut embeddings=Vec::new();
    for group in groups {
        let Some(name)=EMBEDDINGS.iter().find(|name|group.contains_key(**name)) else {
            if companions.iter().any(|companion|group.contains_key(&companion.source)) {
                return Err(invalid("prompt companion must share its primary embedding facet"));
            }
            continue;
        };
        if config.prompt_embedding_field.is_none() {return Err(invalid("modality prompt requires native facet assembly layout"));}
        let mut sources=group[*name].clone();
        let mut controls=BTreeMap::new();
        for field in METADATA {
            controls.insert(field,input_integers(group.get(field).map(Vec::as_slice).unwrap_or(&[]),field,streams).await?);
        }
        let offsets=controls["modality_offset"].iter().flatten().count();
        if sources.len()==1 && offsets!=1 {
            let source=&sources[0];
            let spec=match source {InputValue::Inline {spec,..}=>spec,InputValue::Tensor(tensor)=>tensor.spec(),
                _=>return Err(invalid("modality embedding must be a tensor"))};
            let total=*spec.shape.first().ok_or_else(||invalid("modality embedding requires a row axis"))?;
            let lengths=controls["modality_source_length"].iter().flatten()
                .map(|n|usize::try_from(*n).map_err(invalid)).collect::<Result<Vec<_>>>()?;
            if offsets==0 && total==0 {sources.clear();}
            else if lengths.len()==offsets && lengths.iter().try_fold(0usize,|n,v|n.checked_add(*v))==Some(total) {
                let mut split=Vec::new();let mut start=0;
                for rows in lengths {
                    let value=match source {
                        InputValue::Tensor(tensor)=>InputValue::Tensor(tensor.slice_rows(start,rows)?),
                        InputValue::Inline {spec,bytes}=>{
                            if !spec.is_contiguous()? || spec.offset!=0 {return Err(invalid("packed inline embedding must be contiguous"));}
                            let width=spec.strides()?[0].checked_mul(spec.element_bytes()).ok_or_else(||invalid("embedding row overflow"))?;
                            let begin=start.checked_mul(width).ok_or_else(||invalid("embedding offset overflow"))?;
                            let end=rows.checked_mul(width).and_then(|n|begin.checked_add(n)).ok_or_else(||invalid("embedding offset overflow"))?;
                            let bytes=bytes.get(begin..end).ok_or_else(||invalid("embedding inline bytes truncated"))?.to_vec();
                            let mut shape=spec.shape.clone();shape[0]=rows;
                            InputValue::Inline {spec:TensorSpec::contiguous(spec.dtype,shape),bytes:Arc::new(bytes)}
                        },
                        _=>unreachable!(),
                    };
                    split.push(value);start+=rows;
                }
                sources=split;
            }
        }
        let rows=sources.iter().map(|source| {
            let spec=match source {InputValue::Inline {spec,..}=>spec,InputValue::Tensor(tensor)=>tensor.spec(),
                _=>return Err(invalid("modality embedding must be a tensor"))};
            if spec.shape.len()!=2 {return Err(invalid("modality embedding requires row and hidden axes"));}
            Ok(spec.shape[0])
        }).collect::<Result<Vec<_>>>()?;
        let aligned=|name:&str|->Option<Vec<Vec<i128>>> {
            let items=&controls[name];
            let raw=group.get(name)?;
            let vector=|value:&InputValue|match value {
                InputValue::Inline {spec,..}=>!spec.shape.is_empty(),
                InputValue::Tensor(tensor)=>!tensor.spec().shape.is_empty(),
                InputValue::Json(value) if value.is_array()=>value.as_array().unwrap().len()>1,
                InputValue::Ints(vals)=>vals.len()>1,
                _=>false,
            };
            if rows.len()==1 && raw.len()>1 && raw.iter().all(|v|matches!(v,InputValue::Json(v) if v.is_number())) {
                let flat=items.iter().flatten().copied().collect::<Vec<_>>();
                return (flat.len()==rows[0]).then_some(vec![flat]);
            }
            if items.len()==rows.len() && raw.iter().all(vector)
                && items.iter().zip(&rows).all(|(v,n)|v.len()==*n) {Some(items.clone())}else{None}
        };
        let aligned=aligned("pad_token_id").zip(aligned("hash_id"));
        let token_layout=match (group.get(TOKEN_LAYOUT[0]),group.get(TOKEN_LAYOUT[1])) {
            (None,None)=>None,
            (Some(tokens),Some(context))=>{
                if aligned.is_some() {return Err(invalid("interleaved token layout requires scalar pad/content identities"));}
                let tokens=input_integers(tokens,TOKEN_LAYOUT[0],streams).await?;
                let context=input_integers(context,TOKEN_LAYOUT[1],streams).await?;
                if tokens.len()!=rows.len() || context.len()!=rows.len() || context.iter().any(|row|row.len()!=2) {
                    return Err(invalid("interleaved token layout occurrence/context count mismatch"));
                }
                Some((tokens,context))
            },
            _=>return Err(invalid("interleaved token layout requires tokens and source context")),
        };
        let mut scalar=BTreeMap::new();
        for field in METADATA {
            if aligned.is_some() && matches!(field,"pad_token_id"|"hash_id"){continue;}
            let mut items=controls[field].iter().flatten().copied().collect::<Vec<_>>();
            if items.len()==1 && rows.len()>1 {items.resize(rows.len(),items[0]);}
            if items.len()!=rows.len(){return Err(invalid(format!("join_input grouped modality field count mismatch: {field}")));}
            scalar.insert(field,items);
        }
        let mut grouped_companions=vec![BTreeMap::new();sources.len()];
        for companion in companions {
            let selected=rows.iter().enumerate().filter_map(|(index,rows)| {
                // A dense aligned facet can start with text or wrapper tokens.
                // Companion rows share the whole facet's layout; its declared
                // visual domain may occur anywhere in the model-token column.
                let matches=if let Some((models,_))=&aligned {
                    models[index].iter().any(|id|companion.token_ids.iter().any(|token|i128::from(*token)==*id))
                } else {
                    scalar.get("pad_token_id").is_some_and(|tokens|companion.token_ids.iter().any(|token|i128::from(*token)==tokens[index]))
                };
                (*rows>0 && matches).then_some(index)
            }).collect::<Vec<_>>();
            let items=group.get(&companion.source).map(Vec::as_slice).unwrap_or(&[]);
            let width=companion.outputs.iter().try_fold(0usize,|n,output|n.checked_add(output.post_shape[0]))
                .ok_or_else(||invalid("prompt companion width overflow"))?;
            let total=selected.iter().try_fold(0usize,|n,index|n.checked_add(rows[*index]))
                .ok_or_else(||invalid("prompt companion rows overflow"))?;
            let packed=items.len()==1 && selected.len()!=1;
            if !packed && items.len()!=selected.len() {return Err(invalid("prompt companion occurrence count differs from selected facets"));}
            if packed {
                let spec=match &items[0] {InputValue::Inline {spec,..}=>spec,InputValue::Tensor(tensor)=>tensor.spec(),
                    _=>return Err(invalid("prompt companion requires a tensor"))};
                if spec.shape!=[total,width] || spec.dtype!=companion.outputs[0].dtype {return Err(invalid("packed companion shape/dtype differs from selected facets"));}
            }
            let mut cursor=0;
            for (ordinal,index) in selected.into_iter().enumerate() {
                let value=&items[if packed {0}else{ordinal}];
                let spec=match value {InputValue::Inline {spec,..}=>spec,InputValue::Tensor(tensor)=>tensor.spec(),
                    _=>return Err(invalid("prompt companion requires a tensor"))};
                if spec.dtype!=companion.outputs[0].dtype || spec.shape!=[if packed {total}else{rows[index]},width] {
                    return Err(invalid("prompt companion row/column layout differs from primary facet"));
                }
                let mut column=0;
                for output in &companion.outputs {
                    grouped_companions[index].insert(output.name.clone(),matrix_slice(value,if packed {cursor}else{0},rows[index],column,output.post_shape[0])?);
                    column+=output.post_shape[0];
                }
                cursor+=rows[index];
            }
        }
        segment_companions.extend(grouped_companions);
        for (index,(source,rows)) in sources.iter().zip(rows).enumerate() {
            let mut offset=usize::try_from(scalar["modality_offset"][index]).map_err(invalid)?;
            let mut length=usize::try_from(scalar["modality_source_length"][index]).map_err(invalid)?;
            let tokens=match (&token_layout,&aligned) {
                (Some((tokens,context)),_)=>{
                    let model=scalar["pad_token_id"][index];
                    let end=offset.checked_add(length).ok_or_else(||invalid("modality source span overflow"))?;
                    if length==0 || ids.get(offset..end).is_none_or(|source|source.iter().any(|id|*id!=model)) {
                        return Err(invalid("interleaved source span must contain only its pad token"));
                    }
                    let prefix=usize::try_from(context[index][0]).map_err(invalid)?;
                    let suffix=usize::try_from(context[index][1]).map_err(invalid)?;
                    offset=offset.checked_sub(prefix).ok_or_else(||invalid("modality source context exceeds template"))?;
                    length=length.checked_add(prefix).and_then(|n|n.checked_add(suffix))
                        .ok_or_else(||invalid("modality source context overflow"))?;
                    Tokens::Interleaved {models:tokens[index].clone(),model,hash:scalar["hash_id"][index]}
                },
                (None,Some((models,hashes)))=>Tokens::Aligned {models:models[index].clone(),hashes:hashes[index].clone()},
                (None,None)=>Tokens::Scalar {model:scalar["pad_token_id"][index],hash:scalar["hash_id"][index]},
            };
            segments.push(Segment {offset,length,rows,tokens});
            embeddings.push(source.clone());
        }
    }
    if !groups.iter().any(|group|EMBEDDINGS.iter().any(|name|group.contains_key(*name)))
        && METADATA.iter().chain(TOKEN_LAYOUT.iter()).any(|name|values.contains_key(*name)) {
        return Err(invalid("modality metadata requires native facet assembly with an embedding"));
    }
    let count=match values.remove("modality_count") {
        None=>segments.len(),
        Some(items)=>input_integers(&items,"modality_count",streams).await?.into_iter().flatten()
            .try_fold(0usize,|n,value|n.checked_add(usize::try_from(value).map_err(invalid)?)
                .ok_or_else(||invalid("modality count overflow")))?,
    };
    let mut assembly=engine::input_assembly::assemble(&ids,&segments,count).map_err(invalid)?;
    assembly.strip_bos_on_append(append_history.await?,config.bos_token_id.map(i128::from)).map_err(invalid)?;
    let rows=assembly.models.len();let mut spans=BTreeMap::new();
    for name in EMBEDDINGS.into_iter().chain(METADATA).chain(TOKEN_LAYOUT) {values.remove(name);}
    if let Some(name)=&config.prompt_embedding_field {
        if values.contains_key(name){return Err(invalid("prompt embedding cannot replace assembled history payload"));}
        let mut sources=Vec::new();let mut ranges=Vec::new();
        for placement in &assembly.placements {
            let source=&embeddings[placement.segment];
            let width=match source {InputValue::Inline {spec,..}=>spec.shape[1],InputValue::Tensor(tensor)=>tensor.spec().shape[1],_=>unreachable!()};
            sources.push(matrix_slice(source,placement.source_offset,placement.rows,0,width)?);
            ranges.push(SequenceSpan {offset:placement.offset,rows:placement.rows});
        }
        values.insert(name.clone(),sources);spans.insert(name.clone(),ranges);
    }
    for companion in companions {
        values.remove(&companion.source);
        for output in &companion.outputs {
            if values.contains_key(&output.name) {return Err(invalid("prompt companion cannot overwrite history input"));}
            let mut sources=Vec::new();let mut ranges=Vec::new();
            for placement in &assembly.placements {
                if let Some(source)=segment_companions[placement.segment].get(&output.name) {
                    sources.push(matrix_slice(source,placement.source_offset,placement.rows,0,output.post_shape[0])?);
                    ranges.push(SequenceSpan {offset:placement.offset,rows:placement.rows});
                }
            }
            // Explicit empty spans use the existing sparse-history zero fill.
            values.insert(output.name.clone(),sources);spans.insert(output.name.clone(),ranges);
        }
    }
    if let Some(name)=&config.prompt_mask_field {
        if values.contains_key(name){return Err(invalid("prompt mask cannot replace assembled history payload"));}
        let mut mask=vec![0u8;rows];
        for placement in &assembly.placements {mask[placement.offset..placement.offset+placement.rows].fill(1);}
        values.insert(name.clone(),vec![InputValue::Inline {spec:TensorSpec::contiguous(
            omni_flow_data_flow_v2::weight_share::Dtype::Bool,vec![rows]),bytes:Arc::new(mask)}]);
    }
    // Only explicitly requesting hooks receive derived layout context. It is
    // computed from the validated join, never trusted from request metadata.
    if config.prompt_hook.as_ref().is_some_and(|hook|hook.input_context.iter().any(|name|name=="joined_ranges")) {
        if values.contains_key("joined_ranges") || groups.iter().any(|group|group.contains_key("joined_ranges")) {
            return Err(invalid("joined_ranges is derived prompt context, not an input override"));
        }
        values.insert("joined_ranges".into(),vec![InputValue::json(serde_json::to_value(&assembly.ranges)?)]);
    }
    for (name,ids) in [(input_field,assembly.models),(hash_field,assembly.hashes)] {
        let ids=ids.into_iter().map(|id|if id<0 {Value::from(id as i64)}else{Value::from(id as u64)}).collect();
        values.insert(name.into(),vec![InputValue::json(Value::Array(ids))]);
    }
    Ok((Some(rows),spans))
}
/// Resolve generated side-output dependencies in actual ordered alias order.
/// An absent source is a no-op; a present independent source shadows an alias.
fn assembled_export_depends_on(mappings:&engine::assembly_fields::Mappings,
    source:&str,names:impl IntoIterator<Item=String>)->bool {
    let mut dependencies=names.into_iter().map(|name|(name,false)).collect::<BTreeMap<_,_>>();
    dependencies.insert(source.into(),true);
    for (source,target) in &mappings.aliases {
        if let Some(dependent)=dependencies.get(source).copied() {
            dependencies.insert(target.clone(),dependent);
        }
    }
    mappings.sequence.iter().chain(&mappings.terminal)
        .any(|(source,_)|dependencies.get(source)==Some(&true))
}
/// Assembly determines these field names without looking up or mutating a
/// parent. Mirror the actual mapping passes so aliases of the generated start
/// cursor request its existing parent only when that final output uses it.
fn raw_prompt_exports_parent(values:&crate::resources::graph_inputs::Fields,
    layout:&PromptLayout,config:&GenerateServiceConfig,mappings:&engine::assembly_fields::Mappings)->bool {
    let mut names=values.keys().cloned().map(|name|(name,false)).collect::<BTreeMap<_,_>>();
    for name in PROMPT_EMBEDDINGS.into_iter().chain(PROMPT_METADATA).chain(PROMPT_TOKEN_LAYOUT)
        .chain(["full_text_ids","modality_count"]) {
        names.remove(name);
    }
    if let Some(hook)=&config.prompt_hook {
        for companion in &hook.companions {
            names.remove(&companion.source);
            for output in &companion.outputs {names.insert(output.name.clone(),false);}
        }
        if hook.input_context.iter().any(|name|name=="joined_ranges") {
            names.insert("joined_ranges".into(),false);
        }
    }
    for name in [&layout.input_field,&layout.hash_field].into_iter()
        .chain(config.prompt_embedding_field.iter()).chain(config.prompt_mask_field.iter()) {
        names.insert(name.clone(),false);
    }
    let mut names=mappings.assemble(&BTreeMap::new(),names);
    for (source,target) in [(Some(layout.input_field.as_str()),"joined_input_ids"),
        (Some(layout.hash_field.as_str()),"joined_hash_ids"),
        (config.prompt_embedding_field.as_deref(),"joined_emb"),
        (config.prompt_mask_field.as_deref(),"joined_modality_mask")] {
        if source.is_some_and(|source|names.contains_key(source)) {names.insert(target.into(),false);}
    }
    names.insert("input_start_len".into(),false);
    if !names.contains_key("joined_modality_mask") &&
        assembled_export_depends_on(mappings,"joined_modality_mask",names.keys().cloned()) {
        names.insert("joined_modality_mask".into(),false);
    }
    assembled_export_depends_on(mappings,"input_start_len",names.into_keys())
}
#[derive(Clone)]
struct PublicTensorProjection {dtype:omni_flow_data_flow_v2::weight_share::Dtype,post_shape:Vec<usize>}
/// An explicit public tensor contract can differ from internal storage without
/// changing that storage's schema or ownership. Integer conversion is checked;
/// view projection must preserve the exact element extent.
fn project_public_tensor(spec:omni_flow_data_flow_v2::tmp_param::TensorSpec,bytes:Vec<u8>,
    projection:&PublicTensorProjection)->Result<(omni_flow_data_flow_v2::tmp_param::TensorSpec,Vec<u8>)> {
    use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype};
    let rows=*spec.shape.first().ok_or_else(||invalid("public tensor projection requires a row axis"))?;
    let bytes=if spec.dtype==projection.dtype {bytes}else {
        let values=crate::resources::prepared_output::decode_integer_rows(spec.dtype,&bytes)?;
        macro_rules! convert {($ty:ty)=>{{
            let size=values.len().checked_mul(std::mem::size_of::<$ty>()).ok_or_else(||invalid("public tensor projection byte overflow"))?;
            let mut result=Vec::new();result.try_reserve_exact(size).map_err(invalid)?;
            for value in values {
                let value=<$ty>::try_from(value).map_err(|_|invalid("public integer tensor projection out of range"))?;
                result.extend_from_slice(&value.to_ne_bytes());
            }
            result
        }}}
        match projection.dtype {
            Dtype::I8=>convert!(i8),Dtype::U8=>convert!(u8),Dtype::I16=>convert!(i16),Dtype::U16=>convert!(u16),
            Dtype::I32=>convert!(i32),Dtype::U32=>convert!(u32),Dtype::I64=>convert!(i64),Dtype::U64=>convert!(u64),
            _=>return Err(invalid("public tensor projection requires compatible integer dtypes")),
        }
    };
    let mut shape=vec![rows];shape.extend(&projection.post_shape);
    let view=TensorSpec::contiguous(projection.dtype,shape);
    if view.byte_len()?!=bytes.len() {return Err(invalid("public tensor view changes its source extent"));}
    Ok((view,bytes))
}
/// Preserve the public raw-prompt side-output ABI independently of history
/// storage. Only explicitly exported columns get dense owned transport buffers;
/// history keeps its original sparse sources and native lifecycle authority.
async fn assembled_graph_exports(values:&crate::resources::graph_inputs::Fields,
    spans:&BTreeMap<String,Vec<omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan>>,
    rows:Option<usize>,start:usize,layout:PromptLayout,config:&GenerateServiceConfig,
    mappings:&engine::assembly_fields::Mappings,resources:&crate::resources::NativeResources,
    request:u64,streams:Option<&omni_native_runtime::cuda_stream::CudaStreams>)
    ->Result<BTreeMap<String,Value>> {
    use crate::resources::graph_inputs::InputValue;
    let names=mappings.sequence.iter().chain(&mappings.terminal).map(|(source,_)|source.clone())
        .collect::<std::collections::BTreeSet<_>>();
    if names.is_empty(){return Ok(Default::default());}
    let Some(rows)=rows else {return crate::resources::graph_inputs::graph_exports(values,names.into_iter());};
    let mut fields=layout.fields.into_iter().map(|field|(field.name.clone(),field)).collect::<BTreeMap<_,_>>();
    // History-free assembly has no persisted identity columns. Its public
    // prompt IDs retain the original signed int32 transport convention.
    for name in [&layout.input_field,&layout.hash_field] {
        fields.entry(name.clone()).or_insert_with(||InputField {name:name.clone(),
            dtype:omni_flow_data_flow_v2::weight_share::Dtype::I32,post_shape:vec![1]});
    }
    let mut graph=CurrentInputs {values:values.clone(),rows,spans:spans.clone()};
    // These existing public assembly aliases have vector row axes independently
    // of their internal history singleton-column layout. Ordinary schema fields
    // keep their own post-shape. Aliases carry the source's public view with it.
    let mut public_shapes=BTreeMap::<String,PublicTensorProjection>::new();
    for (source,target,public_shape) in [(Some(layout.input_field.as_str()),"joined_input_ids",Some(PublicTensorProjection {dtype:omni_flow_data_flow_v2::weight_share::Dtype::I32,post_shape:vec![]})),
        (Some(layout.hash_field.as_str()),"joined_hash_ids",Some(PublicTensorProjection {dtype:omni_flow_data_flow_v2::weight_share::Dtype::I32,post_shape:vec![]})),
        (config.prompt_embedding_field.as_deref(),"joined_emb",None),
        (config.prompt_mask_field.as_deref(),"joined_modality_mask",Some(PublicTensorProjection {dtype:omni_flow_data_flow_v2::weight_share::Dtype::Bool,post_shape:vec![]}))] {
        let Some(source)=source else {continue;};
        if let Some(items)=values.get(source) {
            if source!=target && values.contains_key(target) {return Err(invalid("raw prompt output collides with an assembled side field"));}
            graph.values.insert(target.into(),items.clone());
            if let Some(ranges)=spans.get(source) {graph.spans.insert(target.into(),ranges.clone());}
            if let Some(field)=fields.get(source).cloned() {fields.insert(target.into(),InputField {name:target.into(),..field});}
            if let Some(shape)=public_shape {public_shapes.insert(target.into(),shape);}
        }
    }
    graph.values.insert("input_start_len".into(),vec![InputValue::json(json!(start))]);
    if !graph.values.contains_key("joined_modality_mask") &&
        assembled_export_depends_on(mappings,"joined_modality_mask",graph.values.keys().cloned()) {
        let mut mask=vec![0u8;rows];
        if let Some(ranges)=config.prompt_embedding_field.as_ref().and_then(|name|spans.get(name)) {
            for range in ranges {mask[range.offset..range.offset+range.rows].fill(1);}
        }
        let dtype=omni_flow_data_flow_v2::weight_share::Dtype::Bool;
        graph.values.insert("joined_modality_mask".into(),vec![InputValue::Inline {
            spec:omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(dtype,vec![rows,1]),bytes:Arc::new(mask)}]);
        fields.insert("joined_modality_mask".into(),InputField {name:"joined_modality_mask".into(),dtype,post_shape:vec![1]});
        public_shapes.insert("joined_modality_mask".into(),PublicTensorProjection {dtype,post_shape:vec![]});
    }
    // Ordered graph aliases preserve layout and ownership just as history aliases
    // do. This also covers exports of renamed, empty sparse columns.
    for (source,target) in &mappings.aliases {
        if !graph.values.contains_key(source){continue;}
        match fields.get(source).cloned() {
            Some(field)=>{fields.insert(target.clone(),InputField {name:target.clone(),..field});},
            None=>{fields.remove(target);},
        }
        match public_shapes.get(source).cloned() {
            Some(shape)=>{public_shapes.insert(target.clone(),shape);},
            None=>{public_shapes.remove(target);},
        }
        if let Some(items)=graph.values.get(source).cloned() {graph.values.insert(target.clone(),items);}
        match graph.spans.get(source).cloned() {
            Some(ranges)=>{graph.spans.insert(target.clone(),ranges);},
            None=>{graph.spans.remove(target);},
        }
    }
    let tensor_names=names.iter().filter(|name|fields.contains_key(*name) && graph.values.contains_key(*name)).cloned().collect::<Vec<_>>();
    // Typed columns travel only as owned MM descriptors. Never first expand a
    // large inline embedding into JSON just to replace it with that descriptor.
    let mut projected=crate::resources::graph_inputs::graph_exports(&graph.values,
        names.into_iter().filter(|name|!tensor_names.contains(name)))?;
    if tensor_names.is_empty(){return Ok(projected);}
    let (payload,wire)=graph.forward_fields(fields.values().map(|field|Ok((field.name.as_str(),field.dtype,field.post_shape.as_slice()))),&tensor_names,rows)?;
    let mut dense=BTreeMap::new();
    for name in tensor_names {
        let field=&fields[&name];
        let mut shape=vec![rows];shape.extend(&field.post_shape);
        let spec=omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(field.dtype,shape);
        let mut parts=Vec::new();
        for segment in wire[&name]["segments"].as_array().ok_or_else(||invalid("assembled graph export layout absent"))? {
            let offset=segment["offset"].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or_else(||invalid("assembled graph export offset"))?;
            let key=segment["tensor"].as_str().ok_or_else(||invalid("assembled graph export source absent"))?;
            let (part,bytes)=match &payload[key] {
                InputValue::Inline {spec,bytes}=>{
                    let (spec,bytes)=(spec.clone(),bytes.clone());
                    omni_native_runtime::task::submit_cpu(move||->Result<_> {
                        spec.validate(bytes.len())?;
                        let plan=unsafe {omni_flow_data_flow_v2::memory::TensorReadPlan::new(bytes.as_ptr() as u64,spec.clone())}?;
                        let data=unsafe {plan.read_cpu()};
                        Ok((spec,data))
                    }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??
                },
                InputValue::Tensor(tensor)=>{
                    tensor.read_tensor_owned(streams).await?
                },
                InputValue::Json(_)|InputValue::Ints(_)=>return Err(invalid("assembled graph export requires a typed tensor")),
            };
            parts.push((offset,part,bytes));
        }
        let projection=public_shapes.get(&name).cloned();
        let value=omni_native_runtime::task::submit_cpu(move||->Result<_> {
            let mut bytes=vec![0u8;spec.byte_len()?];
            let row_bytes=spec.strides()?[0].checked_mul(spec.element_bytes()).ok_or_else(||invalid("graph export row bytes overflow"))?;
            let mut end=0;
            for (offset,part,data) in parts {
                let count=part.shape[0];
                if offset<end || offset.checked_add(count).is_none_or(|end|end>rows)
                    || part.dtype!=spec.dtype || part.shape[1..]!=spec.shape[1..] || part.byte_len()?!=data.len() {
                    return Err(invalid("assembled graph export sparse coverage mismatch"));
                }
                let begin=offset.checked_mul(row_bytes).ok_or_else(||invalid("graph export offset overflow"))?;
                bytes[begin..begin+data.len()].copy_from_slice(&data);end=offset+count;
            }
            match projection {Some(projection)=>project_public_tensor(spec,bytes,&projection),None=>Ok((spec,bytes))}
        }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)??;
        dense.insert(name,value);
    }
    projected.extend(resources.publish_dense_outputs_owned(request,dense).await?);
    Ok(projected)
}
impl engine::graph_service::Factory for BackendFactory {
    const NONBLOCKING_FUTURE:bool=true;
    const GROUPED_INPUTS:bool=true;
    const REQUEST_CANCEL:bool=true;
    async fn cancel_request(&self,context:Value)->Result<()> {
        let request:GraphRequest=serde_json::from_value(context.get("request").cloned()
            .ok_or_else(||invalid("cancel request absent"))?)?;
        // The original generate owner has joined active scheduler/IO work.
        // Retry cleanup on the original provider for failed or idle activations,
        // then retire the original resident execution even with no active graph row.
        let mut errors=Vec::new();
        let trace=engine::generate::GenerateTrace::new(&request.gc_id,&request.session_id,"cancel_resources");
        if let Some(trace)=&trace {trace.mark("provider_finish_begin");}
        if let Err(error)=self.registry.finish_owned((request.gc_id.clone(),request.session_id.clone()),
            &self.publications,true,None,true).await {let error=error.into_native();super::trace_failure("backend.cancel_provider",&error);errors.push(error);}
        if let Some(trace)=&trace {trace.mark("provider_finish_returned");trace.mark("sessions_release_begin");}
        let release_session=context.get("release_session").and_then(Value::as_bool).unwrap_or(true);
        let preserve_session=!release_session
            && self.sessions.can_preserve_on_cancel(&request.session_id,&request.gc_id).await;
        let sessions_result=if preserve_session {
            self.sessions.graph_terminal(&request.session_id,&request.gc_id).await
        } else {
            self.sessions.release(&request.session_id,Some(&request.gc_id),true).await.map(|_|())
        };
        if let Err(error)=sessions_result {super::trace_failure("backend.cancel_sessions",&error);errors.push(error);}
        if let Some(trace)=&trace {trace.mark("sessions_release_returned");}
        // Retained business state can outlive individual activations. Do not
        // release it while the original resource owner is still quarantined.
        if errors.is_empty() && !preserve_session {
            if let Some(service)=&self.business_hook {
                if let Err(error)=engine::assembly_fields::BusinessAdapter::release(service,context).await {errors.push(uncertain(error));}
            }
        }
        if errors.is_empty(){Ok(())}else{Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
    }
    type Input=crate::resources::graph_inputs::Payload;
    type Invocation=GraphInvocation;
    type Lifecycle=super::Invocation;
    fn capture(&self,input:Self::Input,invocation:GraphInvocation,output:Arc<GraphOutput>)
        ->Result<engine::graph_service::Start<Self::Lifecycle>> {
        let session=invocation.request.session_id.clone();let request=invocation.request.gc_id.clone();
        let coupling=(self.companion_hook.is_some() || self.shared_cancel.is_some()).then(||Arc::new(Coupling {factory:self.clone(),cancel:self.shared_cancel.clone().unwrap_or_default(),
            planned:StateMutex::new(None),request:request.clone(),session:session.clone(),child:StateMutex::new(None),local_dp:invocation.user_meta.get("dp_room").cloned()}));
        let mappings=serde_json::from_value(Value::Object(invocation.config.clone()))?;
        let held=match invocation.user_meta.get("session_hold").filter(|v|!v.is_null())
            .or_else(||invocation.config.get("session_hold").filter(|v|!v.is_null())) {
            Some(value)=>boolean(Some(value.clone()),"session_hold")?,
            None=>self.config.session_hold,
        };
        let output_after_completion=match invocation.config.get("output_after_completion").filter(|v|!v.is_null()) {
            Some(value)=>boolean(Some(value.clone()),"output_after_completion")?,
            None=>self.config.output_after_completion,
        };
        let local=optional_count(invocation.user_meta.get("dp_room").cloned(),"dp_room")?
            .or_else(||(self.config.local_dp_ranks.len()==1).then_some(0))
            .ok_or_else(||invalid("request DP index is not served by this node"))?;
        let route=*self.config.local_dp_ranks.get(local).ok_or_else(||invalid("request DP index is not served by this node"))?;
        let scope=Scope::capture(self.registry.clone(),self.publications.clone(),self.client.clone(),(request.clone(),session.clone()),engine::control::ControlClient::new(self.rpc.clone(),self.rpc_participants.clone(),self.rpc_tp_size)?)?;
        let business=self.business_hook.clone().map(|service|engine::assembly_fields::BusinessAdapter::new(service,invocation.activation_id.clone()))
            .transpose().map_err(invalid)?.map(Arc::new);
        // Share the existing invocation cancellation flag with its preparation
        // future. The business adapter has no independent lifecycle state.
        let cancelled=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let preparation_cancelled=cancelled.clone();
        let prepared_business=business.clone();
        let mut factory=self.clone();factory.current_coupling=coupling.clone();let captured=scope.clone();
        let mut pending=Some(Box::pin(async move {
            let input=if let Some(business)=prepared_business {
                // Admission is already acquired. Preserve the original route,
                // session and hold policy; only business data may be adapted.
                use crate::resources::graph_inputs::{Payload,payload_map_to_json};
                let input=match input {
                    Payload::Mapping(value)=>serde_json::json!({"kind":"mapping","value":payload_map_to_json(value)}),
                    Payload::Grouped(value)=>serde_json::json!({"kind":"grouped","value":{"groups":value.groups.into_iter().map(payload_map_to_json).collect::<Vec<_>>(),"extras":payload_map_to_json(value.extras)}}),
                };
                let Some(input)=business.prepare(serde_json::to_value(&invocation)?,input).await.map_err(invalid)? else {
                    // Reuse the existing exhausted preparation stream. GenerateOwner
                    // still completes Finish/Release and the original admission.
                    return Ok(None);
                };
                serde_json::from_value(input)?
            }else{input};
            if preparation_cancelled.load(std::sync::atomic::Ordering::SeqCst) {return Err(omni_flow_data_flow_v2::DataFlowError::Cancelled);}
            let mut input=input;
            let completion=completion_inputs(&factory.resources,&mut input,&factory.config.completion_input_exports,
                &invocation.request.gc_id,&invocation.request.session_id).await?;
            *captured.completion_inputs.lock().unwrap()=completion;
            let hold=if held {
                let session=invocation.request.session_id.clone();let gc=invocation.request.gc_id.clone();
                let serving=factory.config.serving.ok_or_else(||invalid("retained generation requires the original serving binding"))?;
                let request=factory.sessions.begin(&session,&gc).await?;
                let hold=Hold {sessions:factory.sessions.clone(),session:session.clone(),gc:gc.clone(),request,
                    rpc:factory.rpc.clone(),rpc_participants:factory.rpc_participants.clone(),rpc_tp_size:factory.rpc_tp_size,serving,activations:Default::default(),checkpoint:Default::default()};
                *captured.hold.lock_async().await=Some(hold.clone());
                factory.sessions.core().set_finalizer(&session,&gc,SessionFinalizer).await?;
                factory.sessions.core().set_preserve_on_cancel(
                    &session,
                    &gc,
                    factory.config.append_inputs && factory.config.prompt_hook.is_none(),
                ).await?;
                Some(hold)
            }else{None};
            let assembly=factory.assemble_inputs(input,invocation,&captured,route,hold,mappings);
            assembly.await
        }) as Assembly);
        let preparations:Preparations=Box::new(move ||pending.take().unwrap_or_else(||Box::pin(async {Ok(None)})));
        Ok(engine::graph_service::Start {session,request,lifecycle:Arc::new(super::Invocation::new(preparations,output,scope,business,cancelled,self.config.output_content_references.clone(),output_after_completion,coupling,true))})
    }
}
impl BackendFactory {
    fn assemble_inputs(&self,input:crate::resources::graph_inputs::Payload,invocation:GraphInvocation,
        scope:&Scope,route:u32,hold:Option<Hold>,mappings:engine::assembly_fields::Mappings)->Assembly {
        let GraphRequest {session_id:row_session,gc_id:row_request}=invocation.request;
        let publication_scope=scope.clone();
        let numeric=scope.request_id;
        let kv_leases=scope.kv_leases.clone();let input_packets=scope.input_packets.clone();let writers=scope.writers.clone();
        let client=self.client.clone();let streams=self.streams.clone();
        let config=self.config.clone();let resources=self.resources.clone();let prompt_hook=self.prompt_hook.clone();
        let coupling=self.current_coupling.clone();
        Box::pin(async move {
            let held=hold.is_some();
            if held && !config.kv_bindings.contains_key(&route) {return Err(invalid("session hold requires a history or KV resource"));}
            let resolved=resources.resolve_graph_inputs_owned(input,&config.device).await?;
            let mut groups=resolved.groups.into_iter().chain(std::iter::once(resolved.extras)).collect::<Vec<_>>();
            mappings.concatenate(&mut groups).map_err(invalid)?;
            let mut values=crate::resources::graph_inputs::Fields::new();
            for group in &groups {
                for (name,items) in group {values.entry(name.clone()).or_default().extend(items.clone());}
            }
            let mut values=mappings.assemble(&BTreeMap::new(),values);
            let prefill_stage_early=boolean(invocation.config.get("as_llm_prefill").cloned(),"as_llm_prefill")?;
            let incoming_peer_epoch=one_control(&mut values,"peer_sync_epoch",streams.as_ref()).await?
                .and_then(|value|value.as_u64());
            let early_deferred_peer=if held && !prefill_stage_early && incoming_peer_epoch.is_some() {
                let early_budget=if let Some(items)=values.get("max_new_tokens").filter(|items|items.len()==1) {
                    control_value(items[0].clone(),"max_new_tokens",streams.as_ref()).await
                        .ok()
                        .and_then(|value|engine::sampling::request_budget(&value).ok())
                } else {
                    None
                };
                early_budget.is_some_and(|logical|logical<=0)
            } else {
                false
            };
            if early_deferred_peer {
                let deferred_prefill_len=optional_count(one_control(&mut values,"prefill_len",streams.as_ref()).await?,"prefill_len")?.unwrap_or(0);
                let _=one_control(&mut values,"kv_prefix_len",streams.as_ref()).await?;
                let _=one_control(&mut values,"max_new_tokens",streams.as_ref()).await?;
                let _=one_control(&mut values,"sampling_params",streams.as_ref()).await?;
                let extra_info=match one_control(&mut values,"input_extra_infos",streams.as_ref()).await? {
                    None=>None,
                    Some(Value::Object(value))=>Some(value),
                    Some(Value::String(value))=>Some(serde_json::from_str(&value)?),
                    _=>return Err(invalid("input_extra_infos must be a JSON object")),
                };
                let completion_metadata=engine::request::completion_metadata(&config.completion_metadata_output_fields,extra_info.as_ref()).map_err(invalid)?;
                let policy=engine::emission::Policy {prefill:deferred_prefill_len,max_new_tokens:0,prefill_role:false,intermediate:true,suppress_sample:true};
                let preparation=Box::pin(async move {
                    Ok(Ready {execution:Prepared::Deferred(generate::Deferred {request:row_request,prefill_len:deferred_prefill_len,reason:generate::DeferredReason::AlreadyCached}),
                        prefill_handoff:None,text_stop:None,checkpoint:None,content_cursor:None,owner:None,peer_sync_start:0,
                        identity_fields:config.identity_fields.unwrap_or_else(||("input_ids".into(),"hash_ids".into())),
                        only_prefill:true,prefill_input:Default::default(),outputs:None,server_fields:Vec::new(),auxiliary:None,
                        auxiliary_fields:Vec::new(),auxiliary_server_fields:Vec::new(),forward_only:false,policy,triggers:config.trigger_token_map,
                        history_defaults:config.history_defaults,request_metadata_output_fields:config.request_metadata_output_fields,
                        kv_capacity_output_field:config.kv_capacity_output_field,completion_metadata,metadata:Default::default(),pp:config.pp,tp:config.tp})
                });
                return Ok(Some(Assembled {outputs:Default::default(),inputs:Default::default(),preparation}));
            }
            let mut peer_presence:Option<omni_flow_data_flow_v2::sdk::peer_session::PeerSessionPresence>=None;
            let mut pre_acquired_peer_view:Option<omni_flow_data_flow_v2::global_param::peer_session::PeerSessionSlotView>=None;
            if held {
                if let (Some(hold_ref),Some(binding))=(hold.as_ref(),config.kv_bindings.get(&route)) {
                    let existing_owner=hold_ref.sessions.core().execution_state(&hold_ref.session,&hold_ref.gc).await?;
                    let presence=if let Some(peer_binding)=existing_owner.as_ref().and_then(|owner|owner.peer_session.as_ref()) {
                        omni_flow_data_flow_v2::sdk::peer_session::PeerSessionPresence {
                            has_peers:true,
                            active_session:true,
                            parameter:peer_binding.parameter.clone(),
                            revision:peer_binding.revision.clone(),
                            domain_key:peer_binding.domain_key.clone(),
                            peers:peer_binding.peers.clone(),
                        }
                    } else if existing_owner.is_some() && incoming_peer_epoch.is_none() {
                        omni_flow_data_flow_v2::sdk::peer_session::PeerSessionPresence {
                            has_peers:false,
                            active_session:false,
                            parameter:String::new(),
                            revision:String::new(),
                            domain_key:String::new(),
                            peers:Vec::new(),
                        }
                    } else {
                        client.has_peer_session_peers_async(
                            hold_ref.request,
                            row_session.clone(),
                            String::new(),
                            String::new(),
                            binding.config.clone(),
                        ).await?
                    };
                    if presence.has_peers {
                        let ttl_ms=(config.session_hold_idle_timeout_s.max(0.1)*1000.0).ceil() as u64;
                        if presence.active_session || incoming_peer_epoch.is_some() {
                            let known_epoch=existing_owner.as_ref()
                                .and_then(|owner|owner.peer_session.as_ref())
                                .map(|peer_binding|*peer_binding.last_epoch.lock().unwrap())
                                .filter(|epoch|*epoch>0);
                            let known_incarnation=existing_owner.as_ref()
                                .and_then(|owner|owner.peer_session.as_ref())
                                .map(|peer_binding|peer_binding.incarnation)
                                .filter(|inc|*inc>0);
                            let pre_bind_alloc=existing_owner.is_none() && incoming_peer_epoch.is_some();
                            let acquire_result=hold_ref.sessions.core().retry_with_capacity_eviction_and_wait(
                                &row_session,
                                |allocation_wait_ms| {
                                    let client_ref = &client;
                                    let hold_inner = hold_ref;
                                    let row_session_ref = &row_session;
                                    let presence_ref = &presence;
                                    let binding_ref = binding;
                                    async move {
                                        let alloc_op = if pre_bind_alloc {
                                            Some(client_ref.next_operation_id(hold_inner.request)?)
                                        } else {
                                            None
                                        };
                                        client_ref.acquire_peer_session_compact_with_known_state_and_wait_async(
                                            hold_inner.request,
                                            row_session_ref.clone(),
                                            presence_ref.parameter.clone(),
                                            presence_ref.revision.clone(),
                                            binding_ref.page_size,
                                            incoming_peer_epoch.unwrap_or(0),
                                            known_epoch,
                                            known_incarnation,
                                            0,
                                            Some(ttl_ms.min(60_000)),
                                            Some(ttl_ms),
                                            binding_ref.config.clone(),
                                            Vec::new(),
                                            alloc_op,
                                            alloc_op.map(|_| 0),
                                            allocation_wait_ms,
                                        ).await
                                    }
                                },
                            ).await;
                            let maybe_view=match acquire_result {
                                Ok(view)=>Some(view),
                                Err(error)=>{
                                    let stale_local_owner=existing_owner.is_some()
                                        && incoming_peer_epoch.is_none()
                                        && matches!(error,DataFlowError::Stale(_)|DataFlowError::NotFound(_));
                                    if existing_owner.is_some() {
                                        let _=hold_ref.reset(None).await;
                                    }
                                    if stale_local_owner {
                                        None
                                    } else {
                                        return Err(error);
                                    }
                                }
                            };
                            if let Some(view)=maybe_view {
                                let incarnation_mismatch=existing_owner.as_ref()
                                    .and_then(|owner|owner.peer_session.as_ref())
                                    .is_some_and(|peer_binding|peer_binding.incarnation>0 && view.incarnation!=peer_binding.incarnation);
                                if incarnation_mismatch {
                                    // The MM daemon recreated this session with new physical slots
                                    // after a peer eviction/reset. Evict the stale resident owner
                                    // (guarded by expected_incarnation so the live incarnation is
                                    // untouched) and adopt the new slots cleanly below.
                                    let _=hold_ref.reset(None).await;
                                } else if let Some(existing_owner)=existing_owner.as_ref() {
                                    if let Some(peer_binding)=&existing_owner.peer_session {
                                        let prev_epoch=*peer_binding.last_epoch.lock().unwrap();
                                        if view.epoch>prev_epoch {
                                            existing_owner.bookkeeping.inner.lock().unwrap()
                                                .sync_from_peer_meta(binding.page_size,&view.meta,&view.page_ids)
                                                .map_err(invalid)?;
                                            if let Some(tails)=view.meta.prompt_tail.clone() {
                                                *existing_owner.prompt_tail.lock().unwrap()=Some((view.meta.prompt_tail_len,tails));
                                            }
                                            if !view.meta.tail_history.is_empty() {
                                                let mut history=peer_binding.tail_history.lock().unwrap();
                                                for (pos,tail) in &view.meta.tail_history {
                                                    history.insert(pos.clone(),tail.clone());
                                                }
                                                omni_flow_data_flow_v2::global_param::peer_session::bound_tail_history(
                                                    &mut history,
                                                    view.meta.kv_len,
                                                );
                                            }
                                            *existing_owner.committed.lock().unwrap()=committed_from_peer_meta(&view.meta);
                                            *peer_binding.last_epoch.lock().unwrap()=view.epoch;
                                            *peer_binding.synced_kv_end.lock().unwrap()=view.meta.kv_len;
                                        }
                                    }
                                }
                                pre_acquired_peer_view=Some(view);
                            }
                        }
                        peer_presence=Some(presence);
                    }
                }
            }
            let peer_mode=peer_presence.is_some();
            if peer_mode {
                if let Some(hold_ref)=hold.as_ref() {
                    hold_ref.sessions.core().set_preserve_on_cancel(&hold_ref.session,&hold_ref.gc,false).await?;
                }
            }
            let mut append_owner=None;
            let mut input_start=0;
            let mut pending_ids=Vec::new();
            let mut continuation_only=false;
            let mut rolled_back_prefix:Option<(Vec<i128>,Vec<i128>)>=None;
            let mut rolled_back_pending_hash:Option<i128>=None;
            if config.append_inputs {
                let hold=hold.as_ref().ok_or_else(||invalid("append inputs require session hold"))?;
                append_owner=hold.sessions.core().execution_state(&hold.session,&hold.gc).await?;
                let step=request_step(&mut values,streams.as_ref()).await?;
                if let Some(owner)=&append_owner {
                    owner.check_publications()?;
                    let effective_step=step.or_else(|| {
                        let committed=*owner.committed.lock().unwrap();
                        let expected=owner.bookkeeping.inner.lock().unwrap().expected_kv;
                        (committed.kv<expected).then_some(committed.kv)
                    });
                    if effective_step==Some(0) {
                        hold.reset(Some(0)).await?;
                        append_owner=None;
                        pre_acquired_peer_view=None;
                    } else if peer_mode && effective_step.is_some_and(|s| s < owner.bookkeeping.inner.lock().unwrap().expected_kv) {
                        input_start=effective_step.unwrap();
                    } else if !peer_mode && effective_step.is_some_and(|s| s < owner.bookkeeping.inner.lock().unwrap().expected_kv) {
                        let target=effective_step.unwrap();
                        let snapshot={
                            let mut book=owner.bookkeeping.inner.lock().unwrap();
                            if target>=book.submitted_kv {
                                book.rewind_private_suffix(target,owner.page_size,None).map_err(invalid)?;
                                None
                            } else {
                                let deps=book.dependencies.as_ref()
                                    .filter(|rows|rows.len()>=target)
                                    .ok_or_else(||invalid("resident rollback lacks dependency prefix"))?;
                                if book.model_ids.len()<target {
                                    return Err(invalid("resident rollback lacks token prefix"));
                                }
                                Some((book.model_ids[..target].to_vec(),deps[..target].to_vec()))
                            }
                        };
                        if let Some(prefix_rows)=snapshot {
                            if step.is_none() {
                                if let Some((token_id,token_hash))=owner.committed.lock().unwrap().pending_token {
                                    pending_ids=vec![token_id];
                                    rolled_back_pending_hash=Some(token_hash);
                                }
                            }
                            rolled_back_prefix=Some(prefix_rows);
                            hold.reset(Some(target)).await?;
                            append_owner=None;
                            pre_acquired_peer_view=None;
                        } else {
                            owner.prefill.rewind_verified(target).await?;
                            {
                                let mut committed=owner.committed.lock().unwrap();
                                if target<=committed.kv {
                                    committed.kv=target;
                                    committed.pending_token=None;
                                }
                                let mut policy=owner.policy.lock().unwrap();
                                policy.0.prefill=policy.0.prefill.min(target);
                            }
                            owner.cursor_rewound.store(true,std::sync::atomic::Ordering::Release);
                        }
                        input_start=target;
                    } else {
                        let book=owner.bookkeeping.inner.lock().unwrap();
                        (input_start,pending_ids)=book.resident_append(effective_step).map_err(invalid)?;
                    }
                } else if let Some(view)=&pre_acquired_peer_view {
                    if step==Some(0) {
                        if let (Some(op), Some(receipt), Some(binding)) = (
                            view.allocation_operation,
                            view.allocation_receipt.clone(),
                            config.kv_bindings.get(&route),
                        ) {
                            if let Ok(lease) = omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
                                client.clone(),
                                hold.request,
                                op,
                                binding.config.clone(),
                                receipt,
                                view.capacity_tokens,
                            ) {
                                let _ = lease.close_async().await;
                            }
                        }
                        if incoming_peer_epoch.is_none() {
                            let _=client.release_peer_session_incarnation_async(
                                hold.request,
                                row_session.clone(),
                                view.parameter.clone(),
                                view.revision.clone(),
                                view.domain_key.clone(),
                                false,
                                "session_reset_step0".to_owned(),
                                (view.incarnation>0).then_some(view.incarnation),
                            ).await;
                        }
                        pre_acquired_peer_view=None;
                    } else if step.is_some_and(|s| s < view.meta.kv_len) {
                        input_start=step.unwrap();
                    } else if view.meta.kv_len>0 {
                        let temp_book=peer_bookkeeping_from_view(
                            config.kv_bindings.get(&route).map_or(1,|b|b.page_size),
                            view,
                        )?;
                        (input_start,pending_ids)=temp_book.resident_append(step).map_err(invalid)?;
                    } else if step.is_some_and(|step|step!=0) {
                        return Err(invalid("history-free append has no resident prefix; resend the full prompt"));
                    }
                } else if step.is_some_and(|step|step!=0) {
                    return Err(invalid("history-free append has no resident prefix; resend the full prompt"));
                }
                if !pending_ids.is_empty() {
                    if let Some(items)=groups.iter_mut().find_map(|group|group.get_mut("full_text_ids")) {
                        // Re-forward the preceding activation's exact unforwarded sample.
                        // It is a text token, so it has no missing modality embedding.
                        let mut current=input_integers(items,"full_text_ids",streams.as_ref()).await?.into_iter().flatten().collect::<Vec<_>>();
                        let strip=input_start>0 && config.bos_token_id.map(i128::from).is_some_and(|bos|current.first()==Some(&bos));
                        if strip {current.remove(0);}
                        let shift=pending_ids.len()-usize::from(strip);
                        let mut ids=pending_ids.clone();ids.extend(current);
                        *items=vec![crate::resources::graph_inputs::InputValue::json(json!(ids))];
                        for group in &mut groups {
                            if let Some(items)=group.get_mut("modality_offset") {
                                let mut shifted=Vec::new();
                                for item in items.iter() {
                                    let mut offsets=Vec::new();integers(&input_json(item,"modality_offset",streams.as_ref()).await?,&mut offsets)?;
                                    shifted.push(crate::resources::graph_inputs::InputValue::json(json!(offsets.into_iter().map(|v|v.checked_add(shift as i128).ok_or_else(||invalid("prompt offset overflow"))).collect::<Result<Vec<_>>>()?)));
                                }
                                *items=shifted;
                            }
                        }
                    } else {
                        continuation_only=true;
                    }
                }
            }
            // Mappings intentionally removes the full-text template from node
            // controls; restore this actual input for the shared join planner.
            let templates=groups.iter().filter_map(|group|group.get("full_text_ids")).flatten().cloned().collect::<Vec<_>>();
            let mut joined_rows=None;
            let mut input_spans=BTreeMap::new();
            let full_text_ids=if (config.append_inputs || config.prompt_embedding_field.is_some() || config.prompt_hook.is_some()) && !templates.is_empty() {
                values.insert("full_text_ids".into(),templates);
                let identities=config.identity_fields.clone().unwrap_or_else(||("input_ids".into(),"hash_ids".into()));
                let (rows,spans)=assemble_prompt(&mut values,&groups,&config,&identities.0,&identities.1,
                    streams.as_ref(),async {Ok(if pending_ids.is_empty(){input_start}else{0})}).await?;
                joined_rows=rows;
                input_spans=spans;
                None
            }else{(!templates.is_empty()).then_some(templates)};
            let hook_result=if let (Some(hook),Some(service))=(&config.prompt_hook,&prompt_hook) {
                let layout=PromptLayout::new(&config)?;
                if !values.contains_key(&layout.input_field) {
                    if let Some(ids)=values.get("input_ids").cloned(){values.insert(layout.input_field.clone(),ids);}
                }
                let has_prompt_ids=values.contains_key(&layout.input_field);
                if !has_prompt_ids && peer_mode && (pre_acquired_peer_view.is_some() || append_owner.is_some()) {
                    let mut response=PromptHookResponse::default();
                    let mut computed_from_hook=false;
                    let mut seed_token:Option<i128>=pending_ids.first().copied();
                    if let Some(view)=pre_acquired_peer_view.as_ref() {
                        if seed_token.is_none() {
                            seed_token=view.meta.pending_token_id;
                        }
                    }
                    if let Some(token_id)=seed_token {
                        let tail_info=if input_start==0 {
                            None
                        } else if let Some(view)=pre_acquired_peer_view.as_ref() {
                            select_prompt_tail(
                                view.meta.prompt_tail.clone().map(|tails|(view.meta.prompt_tail_len,tails)),
                                &view.meta.tail_history,
                                input_start,
                            ).map(|(end,tails)|(input_start,end,tails))
                        } else if let Some(owner)=append_owner.as_ref() {
                            let current=owner.prompt_tail.lock().unwrap().clone();
                            let chosen=if let Some(peer)=owner.peer_session.as_ref() {
                                select_prompt_tail(current,&peer.tail_history.lock().unwrap(),input_start)
                            } else {
                                current.filter(|(end,_)|*end<=input_start)
                            };
                            chosen.map(|(end,tails)|(input_start,end,tails))
                        } else {
                            None
                        };
                        if tail_info.is_some() || input_start==0 {
                            let mut synthetic_values=crate::resources::graph_inputs::Fields::new();
                            synthetic_values.insert(
                                layout.input_field.clone(),
                                vec![crate::resources::graph_inputs::InputValue::json(json!([token_id]))],
                            );
                            let hook_resp=apply_prompt_hook(
                                hook,
                                service,
                                &mut synthetic_values,
                                &[],
                                &layout,
                                Some(1),
                                streams.as_ref(),
                                &row_request,
                                &row_session,
                                tail_info,
                            ).await?;
                            for field_name in &hook.output_fields {
                                if let Some(items)=synthetic_values.remove(field_name) {
                                    values.insert(field_name.clone(),items);
                                }
                            }
                            response=hook_resp;
                            computed_from_hook=true;
                        }
                    }
                    if !computed_from_hook {
                        if let Some(view)=pre_acquired_peer_view.as_ref() {
                            if let Some(extra_meta)=view.meta.extra.get("prompt_hook_metadata").and_then(Value::as_object) {
                                response.metadata=extra_meta.clone();
                            }
                        }
                    }
                    response
                } else {
                    apply_prompt_hook(hook,service,&mut values,&groups,&layout,joined_rows,
                        streams.as_ref(),&row_request,&row_session,
                        if input_start==0 {None}else {
                            if let Some(owner)=append_owner.as_ref() {
                                let current=owner.prompt_tail.lock().unwrap().clone();
                                let chosen=if let Some(peer)=owner.peer_session.as_ref() {
                                    select_prompt_tail(current,&peer.tail_history.lock().unwrap(),input_start)
                                } else {
                                    current.filter(|(end,_)|*end<=input_start)
                                };
                                let (end,tails)=chosen.ok_or_else(||invalid("resident prompt tail absent"))?;
                                Some((input_start,end,tails))
                            } else if let Some(view)=pre_acquired_peer_view.as_ref() {
                                let chosen=select_prompt_tail(
                                    view.meta.prompt_tail.clone().map(|tails|(view.meta.prompt_tail_len,tails)),
                                    &view.meta.tail_history,
                                    input_start,
                                );
                                let (end,tails)=chosen.ok_or_else(||invalid("peer resident prompt tail absent"))?;
                                Some((input_start,end,tails))
                            } else {
                                return Err(invalid("append prefix lost its original execution"));
                            }
                        }).await?
                }
            }else{PromptHookResponse::default()};
            let mut prompt_tail=serde_json::Map::new();
            if (config.append_inputs || peer_mode) && joined_rows.is_some() {
                for name in config.prompt_hook.iter().flat_map(|hook|&hook.prompt_tail_fields) {
                    let items=values.get(name).filter(|items|items.len()==1).ok_or_else(||invalid("resident prompt tail requires one tensor"))?;
                    let rows=joined_rows.ok_or_else(||invalid("append inputs require raw prompt assembly"))?;
                    prompt_tail.insert(name.clone(),input_json(&prompt_field_tail(&items[0],rows)?,name,streams.as_ref()).await?);
                }
            }
            let prompt_extra_metadata=hook_result.history_metadata;
            if !prompt_extra_metadata.is_empty() {
                values.insert("history_extra_metadata".into(),vec![
                    crate::resources::graph_inputs::InputValue::json(Value::Object(prompt_extra_metadata.clone()))
                ]);
            }
            let projected=assembled_graph_exports(&values,&input_spans,joined_rows,input_start,
                PromptLayout::new(&config)?,&config,&mappings,&resources,numeric,streams.as_ref()).await?;
            values.remove("history_extra_metadata");
            let exports=mappings.exports(&projected);
            let inputs=values.clone();
            let preparation=Box::pin(async move {
            let trace=engine::generate::GenerateTrace::new(&row_request,&row_session,"direct_preparation");
            if let Some(trace)=&trace {trace.mark("begin");}
            let identity_fields=config.identity_fields.clone().unwrap_or_else(||("input_ids".into(),"hash_ids".into()));
            let names=std::collections::BTreeSet::from(["full_text_ids","input_ids",identity_fields.0.as_str()]);
            let mut ids=if let Some(items)=full_text_ids {
                Some(input_integers(&items,"full_text_ids",streams.as_ref()).await?.into_iter().flatten().collect::<Vec<_>>())
            }else{None};
            for name in names {
                if let Some(items)=values.remove(name) {
                    let candidate=input_integers(&items,name,streams.as_ref()).await?.into_iter().flatten().collect::<Vec<_>>();
                    if ids.as_ref().is_some_and(|ids|ids!=&candidate) {
                        return Err(invalid("direct prompt token identity fields disagree"));
                    }
                    ids=Some(candidate);
                }
            }
            let mut ids=match ids {
                Some(ids)=>ids,
                None if continuation_only=>pending_ids.clone(),
                None if peer_mode && pre_acquired_peer_view.is_some() => {
                    let view=pre_acquired_peer_view.as_ref().unwrap();
                    if let Some(pending_id)=view.meta.pending_token_id {
                        vec![pending_id]
                    } else if view.meta.kv_len>0 {
                        let temp_book=peer_bookkeeping_from_view(
                            config.kv_bindings.get(&route).map_or(1,|b|b.page_size),
                            view,
                        )?;
                        let last_id=*temp_book.model_ids.last().ok_or_else(||invalid("peer session lacks token IDs"))?;
                        input_start=view.meta.kv_len-1;
                        vec![last_id]
                    } else {
                        return Err(invalid("direct generation requires prompt token IDs"));
                    }
                }
                None=>return Err(invalid("direct generation requires prompt token IDs")),
            };
            let peer_synthesized_continuation=peer_mode && pre_acquired_peer_view.is_some() && joined_rows.is_none();
            let input_rows=ids.len();
            let total=input_start.checked_add(input_rows).ok_or_else(||invalid("append input length overflow"))?;
            if total==0 {return Err(invalid("direct generation requires a nonempty prompt"));}
            let declared_prefill_len=optional_count(one_control(&mut values,"prefill_len",streams.as_ref()).await?,"prefill_len")?;
            let declared_extend_len=optional_count(one_control(&mut values,"extend_len",streams.as_ref()).await?,"extend_len")?;
            if declared_prefill_len.is_some_and(|count|count!=total) || declared_extend_len.is_some_and(|count|count!=input_rows) {
                return Err(invalid("direct prompt declared length differs from assembled rows"));
            }
            let prefill_handoff_text=one_control(&mut values,"prefill_output_text",streams.as_ref()).await?
                .and_then(|v|v.as_str().map(str::to_owned));
            let prefill_handoff_step=one_control(&mut values,"prefill_step",streams.as_ref()).await?;
            let match_end=optional_count(one_control(&mut values,"kv_prefix_len",streams.as_ref()).await?,"kv_prefix_len")?;
            let hash_names=std::collections::BTreeSet::from(["hash_ids","joined_hash_ids",identity_fields.1.as_str()]);
            let mut parsed_hashes:Option<Vec<i128>>=None;
            for name in hash_names {
                if let Some(items)=values.remove(name) {
                    let candidate=input_integers(&items,name,streams.as_ref()).await?.into_iter().flatten().collect::<Vec<_>>();
                    if parsed_hashes.as_ref().is_some_and(|existing|existing!=&candidate) {
                        return Err(invalid("direct prompt hash identity fields disagree"));
                    }
                    parsed_hashes=Some(candidate);
                }
            }
            let explicit_hashes=identity_fields.0==identity_fields.1 || parsed_hashes.is_some() || continuation_only || peer_synthesized_continuation;
            let mut hashes=if let Some(mut hashes)=parsed_hashes {
                if hashes.len()!=input_rows {
                    if prefill_handoff_step.is_some()
                        && match_end==Some(hashes.len())
                        && hashes.len()<input_rows
                    {
                        hashes.extend_from_slice(&ids[hashes.len()..]);
                    } else {
                        return Err(invalid("direct input ID/hash row counts differ"));
                    }
                }
                hashes
            }else{ids.clone()};
            if let Some(owner)=&append_owner {
                let book=owner.bookkeeping.inner.lock().unwrap();
                let mut full_ids=book.model_ids[..input_start].to_vec();full_ids.extend(ids);ids=full_ids;
                if !pending_ids.is_empty() {hashes[0]=book.pending_hash.ok_or_else(||invalid("resident pending hash absent"))?;}
                let mut full_hashes=book.dependencies.as_ref().ok_or_else(||invalid("resident dependency identities absent"))?[..input_start].to_vec();
                full_hashes.extend(hashes);hashes=full_hashes;
            } else if let Some((mut full_ids,mut full_hashes))=rolled_back_prefix {
                if !pending_ids.is_empty() {
                    if let Some(pending_hash)=rolled_back_pending_hash {
                        hashes[0]=pending_hash;
                    }
                }
                full_ids.extend(ids);
                ids=full_ids;
                full_hashes.extend(hashes);
                hashes=full_hashes;
            } else if let Some(view)=&pre_acquired_peer_view {
                if input_start>0 {
                    let temp_book=peer_bookkeeping_from_view(
                        config.kv_bindings.get(&route).map_or(1,|b|b.page_size),
                        view,
                    )?;
                    let mut full_ids=temp_book.model_ids[..input_start].to_vec();full_ids.extend(ids);ids=full_ids;
                    if !pending_ids.is_empty() || view.meta.pending_token_id.is_some() {
                        if let Some(pending_hash)=temp_book.pending_hash {
                            hashes[0]=pending_hash;
                        }
                    } else if peer_synthesized_continuation {
                        if let Some(last_hash)=temp_book.dependencies.as_ref().and_then(|deps|deps.get(input_start)).copied() {
                            hashes[0]=last_hash;
                        }
                    }
                    let mut full_hashes=temp_book.dependencies.as_ref().ok_or_else(||invalid("peer dependency identities absent"))?[..input_start].to_vec();
                    full_hashes.extend(hashes);hashes=full_hashes;
                }
            }
            let only_prefill=boolean(one_control(&mut values,"only_prefill",streams.as_ref()).await?,"only_prefill")?;
            let forward_only=boolean(one_control(&mut values,"forward_only",streams.as_ref()).await?,"forward_only")?;
            let mut auxiliary=config.auxiliary_fields.clone();
            let only_prefill=only_prefill || forward_only;
            let sampling=match one_control(&mut values,"sampling_params",streams.as_ref()).await? {
                None=>Default::default(),Some(Value::String(value))=>serde_json::from_str(&value)?,
                Some(Value::Object(value))=>value,_=>return Err(invalid("sampling_params must be a JSON object")),
            };
            let budget=one_control(&mut values,"max_new_tokens",streams.as_ref()).await?.or_else(||sampling.get("max_new_tokens").cloned());
            let budget=if forward_only {Some(0)}else{budget.as_ref().map(engine::sampling::request_budget).transpose().map_err(invalid)?};
            let match_end=if forward_only {Some(0)}else{match_end};
            // A model replay limit does not change content identity. Match the
            // available KV first, then select/re-copy its exact partial prefix.
            let kv_end=if forward_only {Some(0)}else{match (match_end,hook_result.prefix_limit) {(Some(a),Some(b))=>Some(a.min(b)),(a,b)=>a.or(b)}};
            for name in ["input_start_len"] {
                if optional_count(one_control(&mut values,name,streams.as_ref()).await?,name)?.is_some_and(|length|length!=input_start) {
                    return Err(invalid("direct generation cannot resume an external prefix"));
                }
            }
            let truncate=request_step(&mut values,streams.as_ref()).await?;
            if truncate.is_some_and(|step|step>total) {return Err(invalid("truncate exceeds supplied input"));}
            let mut options=config.scheduler_options.clone();
            options.mm_inputs=prepare_multimodal(&config.scheduler_multimodal_inputs,&mut values,streams.as_ref()).await?;
            configure_forward_only(&config,forward_only,config.kv_bindings.contains_key(&route),&mut options,&mut auxiliary)?;
            if let Some(value)=one_control(&mut values,"input_extra_infos",streams.as_ref()).await? {
                let metadata=match value {
                    Value::Object(value)=>value,Value::String(value)=>serde_json::from_str(&value)?,
                    _=>return Err(invalid("input_extra_infos must be a JSON object")),
                };
                options.input_extra_infos.get_or_insert_with(Default::default).extend(metadata);
            }
            let peer_hook_metadata=if !hook_result.metadata.is_empty() {
                Some(hook_result.metadata.clone())
            } else {
                None
            };
            if !hook_result.metadata.is_empty() {
                merge_prompt_metadata(options.input_extra_infos.get_or_insert_with(Default::default),hook_result.metadata)?;
            }
            if !prompt_extra_metadata.is_empty() {
                let mut wrapped=serde_json::Map::new();
                wrapped.insert("history_extra_metadata".into(),Value::Object(prompt_extra_metadata));
                merge_prompt_metadata(options.input_extra_infos.get_or_insert_with(Default::default),wrapped)?;
            }
            let mut hash_overrides_applied=false;
            if let Some(overrides)=options.input_extra_infos.as_mut().and_then(|extra|extra.remove("omni_input_hash_overrides")) {
                let items=overrides.as_array().ok_or_else(||invalid("omni_input_hash_overrides must be an array"))?;
                for item in items {
                    let object=item.as_object().ok_or_else(||invalid("omni_input_hash_overrides entry must be an object"))?;
                    let offset=object.get("offset").and_then(Value::as_u64).and_then(|v|usize::try_from(v).ok())
                        .ok_or_else(||invalid("omni_input_hash_overrides entry requires nonnegative offset"))?;
                    let values=object.get("hash_ids").and_then(Value::as_array)
                        .ok_or_else(||invalid("omni_input_hash_overrides entry requires hash_ids array"))?;
                    let end=offset.checked_add(values.len()).filter(|end|*end<=hashes.len())
                        .ok_or_else(||invalid("omni_input_hash_overrides range exceeds prompt length"))?;
                    for (slot,value) in hashes[offset..end].iter_mut().zip(values) {
                        let hash=value.as_i64().ok_or_else(||invalid("omni_input_hash_overrides hash_ids must be integers"))?;
                        *slot=i128::from(hash);
                    }
                    if !values.is_empty() {
                        hash_overrides_applied=true;
                    }
                }
            }
            let atomic=atomic_ranges(&options)?;
            let chunk=config.resource_policies.get(&route).map_or(0,|policy|policy.chunk_tokens);
            engine::planning::atomic_prefix(&atomic,total,total,chunk).map_err(invalid)?;
            let prefill_stage=boolean(invocation.config.get("as_llm_prefill").cloned(),"as_llm_prefill")?;
            let mut previous=match &hold {Some(hold)=>hold.sessions.core().execution_state(&hold.session,&hold.gc).await?,None=>None};
            if let Some(owner)=&previous {owner.check_publications()?;}
            if kv_end.is_some_and(|end|end>total) {return Err(invalid("KV input boundary exceeds input length"));}
            // Explicit prefix limits apply to retained and newly matched KV alike.
            // Reducing a retained prefix must reset its original writer before COW.
            let prefix_limit=kv_end.unwrap_or(total);
            let reset=previous.as_ref().is_some_and(|owner| {
                let book=owner.bookkeeping.inner.lock().unwrap();let prefix=book.expected_kv;
                (!peer_mode && truncate.is_some()) || forward_only || (!peer_mode && prefill_stage)
                    || (!peer_mode && (prefix>prefix_limit || prefix>total || (prefix==total && !only_prefill)))
                    || atomic.iter().any(|[start,end]|*start<prefix && prefix<*end)
                    || (!peer_mode && (book.model_ids.get(..prefix)!=ids.get(..prefix)
                        || book.dependencies.as_ref().and_then(|rows|rows.get(..prefix))!=hashes.get(..prefix)))
            });
            if reset && config.append_inputs {return Err(invalid("resident append prefix changed; full input is required to restart"));}
            if reset {
                let hold=hold.as_ref().unwrap();
                hold.reset(truncate).await?;
                previous=None;
            }
            let mut peer_sync_start=0usize;
            let metadata=previous.as_ref().map(|owner|owner.metadata.lock().unwrap().clone()).unwrap_or_default();
            let mut resolved=engine::sampling::resolve(&metadata,sampling,engine::planning::BudgetInput {
                explicit:budget,declared:budget.unwrap_or(0),remaining:None,session_hold:held,
                held_activation:previous.is_some() && !(peer_mode && prefill_stage),
                prefill_stage,only_prefill,forward_only,allocation_chunk:config.allocation_chunk}).map_err(invalid)?;
            select_auxiliary_outputs(&mut auxiliary,&mut options,&config.auxiliary_output_controls,forward_only);
            let mut completion_metadata=engine::request::completion_metadata(&config.completion_metadata_output_fields,
                options.input_extra_infos.as_ref()).map_err(invalid)?;
            let mut current=CurrentInputs {values:Default::default(),rows:input_rows,spans:input_spans};
            for field in &config.direct_inputs {
                if let Some(items)=values.remove(&field.name) {current.values.insert(field.name.clone(),items);}
            }
            let mut passthrough_values=BTreeMap::new();
            for name in &config.passthrough_inputs {
                if let Some(mut items)=values.remove(name) {
                    if items.len()!=1 {
                        return Err(invalid(format!("passthrough input {name:?} requires one tensor occurrence")));
                    }
                    passthrough_values.insert(name.clone(),items.pop().unwrap());
                }
            }
            if continuation_only || (peer_mode && pre_acquired_peer_view.is_some() && !prefill_stage) {
                let mut feedback=BTreeMap::new();
                if let Some(owner)=&append_owner {
                    feedback=owner.pending_feedback.lock().unwrap().clone();
                }
                if feedback.is_empty() {
                    if let Some(view)=&pre_acquired_peer_view {
                        if let Some(encoded)=view.meta.extra.get("pending_feedback").and_then(Value::as_object) {
                            for (name,entry) in encoded {
                                if let (Some(spec_val),Some(b64))=(entry.get("spec"),entry.get("b64").and_then(Value::as_str)) {
                                    if let (Ok(spec),Ok(raw))=(serde_json::from_value::<omni_flow_data_flow_v2::tmp_param::TensorSpec>(spec_val.clone()),base64::decode(b64)) {
                                        feedback.insert(name.clone(),(spec,Arc::<[u8]>::from(raw)));
                                    }
                                }
                            }
                        }
                    }
                }
                if !feedback.is_empty() || continuation_only {
                    for field in &config.direct_inputs {
                        if current.values.contains_key(&field.name) {continue;}
                        if let Some((spec,bytes))=feedback.get(&field.name) {
                            current.values.insert(field.name.clone(),vec![
                                crate::resources::graph_inputs::InputValue::Inline {spec:spec.clone(),bytes:Arc::new(bytes.to_vec())}
                            ]);
                        } else if continuation_only {
                            if let Some(default_val)=config.history_defaults.get(&field.name) {
                            let mut shape=vec![input_rows];shape.extend_from_slice(&field.post_shape);
                            let is_zero=default_val.as_i64()==Some(0) || default_val.as_f64()==Some(0.0);
                            let (spec,bytes)=if is_zero {
                                let spec=omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(field.dtype,shape);
                                let bytes=vec![0u8;spec.byte_len()?];
                                (spec,bytes)
                            } else {
                                let row_val=if field.post_shape.len()==1 && field.post_shape[0]==1 {
                                    json!([[default_val]])
                                } else {
                                    let elems=field.post_shape.iter().copied().product::<usize>();
                                    json!([vec![default_val.clone();elems]])
                                };
                                let allocation=serde_json::from_value(json!({"shape":shape,"dtype":field.dtype,
                                    "device":"cpu","is_tensor":true,"value":row_val}))?;
                                omni_flow_data_flow_v2::sdk::input::encode_inline(&allocation)?
                            };
                            current.values.insert(field.name.clone(),vec![
                                crate::resources::graph_inputs::InputValue::Inline {spec,bytes:Arc::new(bytes)}
                            ]);
                            }
                        }
                    }
                }
            }
            if config.private_companion || !config.sparse_inputs.is_empty() {
                for field in &config.direct_inputs {
                    if !current.values.contains_key(&field.name)
                        && !current.spans.contains_key(&field.name)
                        && (config.private_companion || config.sparse_inputs.iter().any(|name| name == &field.name))
                    {
                        current.spans.insert(field.name.clone(),vec![]);
                    }
                }
            }
            let mut names=Vec::new();
            for name in current.values.keys().chain(current.spans.keys()) {
                if !names.iter().any(|existing|existing==name) {names.push(name.clone());}
            }
            let (mut payload,mut layout)=current.forward_fields(config.direct_inputs.iter()
                .map(|field|Ok((field.name.as_str(),field.dtype,field.post_shape.as_slice()))),&names,input_rows)?;
            let passthrough_names=attach_passthrough_inputs(&passthrough_values,&mut payload,&mut layout)?;
            // Alias sources share the mapped tensor owner; they are not extra model inputs.
            for (source,_) in &mappings.aliases {values.remove(source);}
            values.retain(|name,_|!projected.contains_key(name));
            discard_activation_controls(&mut values,&invocation.config,
                |name|config.direct_inputs.iter().any(|field|field.name==name))?;
            if !values.is_empty(){
                let unsupported=values.keys().collect::<Vec<_>>();
                return Err(invalid(format!("direct generation received unsupported input fields: {unsupported:?}")));
            }
            let declared_boundary=options.input_extra_infos.as_ref()
                .and_then(|extra|extra.get(engine::sampling_state::CONTROL))
                .map(|value|serde_json::from_value::<engine::sampling_state::Boundary>(value.clone()))
                .transpose()?;
            let resolved_boundary=engine::sampling_state::resolve_boundary(
                declared_boundary,&resolved.generation,ids.len(),None
            ).map_err(invalid)?;
            if let Some(resolved_val)=&resolved_boundary {
                if let Some(extra)=options.input_extra_infos.as_mut() {
                    extra.insert(engine::sampling_state::CONTROL.into(),serde_json::to_value(resolved_val)?);
                }
            }
            let text_stop=engine::text_stop::prepare_with_boundary(config.text_stop_tokenizer.clone(),&mut resolved.sampling,&mut resolved.generation,
                &ids,prefill_stage,declared_prefill_len.zip(match_end),resolved_boundary.as_ref()).await.map_err(invalid)?;
            let budget=resolved.budget;
            if total.checked_add(budget.engine_samples).is_none_or(|end|end>config.context_len) {
                return Err(invalid("scheduler context capacity exceeded"));
            }
            let policy=engine::emission::Policy {prefill:total,max_new_tokens:budget.logical,prefill_role:budget.prefill_stage,
                intermediate:budget.intermediate,suppress_sample:budget.suppress_sample};
            if let Some(target)=&config.completion_page_ids_output_field {
                let binding=config.kv_bindings.get(&route).ok_or_else(||invalid("page identity export requires KV"))?;
                if binding.config.is_opaque() {return Err(invalid("opaque storage has no token page identities"));}
                let identities:omni_flow_data_flow_v2::global_param::sequence::identity::IdentityRows=hashes.clone().into();
                let pages=identities.full_page_ids(binding.page_size,binding.config.content_lookahead).map_err(invalid)?;
                completion_metadata.insert(target.clone(),serde_json::to_string(&pages)?.into());
            }
            let mut prefix=0;let mut resource=None;let mut owner=None;let mut restored=None;
            let mut worker_publication_context=None;
            let mut content_cursor=None;
            let mut final_tail_page_id:Option<u64>=None;
            if let Some(trace)=&trace {trace.mark("controls_returned");}
            if let Some(binding)=config.kv_bindings.get(&route) {
                if !payload.is_empty() && !explicit_hashes && !hash_overrides_applied {return Err(invalid("cached embedding inputs require explicit content hash IDs"));}
                if !config.output_content_references.is_empty() && !hashes.is_empty() {
                    let mut chain=omni_flow_data_flow_v2::global_param::sequence::content::ContentPageChain::new(binding.page_size,None)
                        .map_err(invalid)?;
                    chain.append(&hashes).map_err(invalid)?;
                    if let Some(&current)=chain.page_ids().last() {
                        content_cursor=Some(engine::emission::ContentCursor::new(chain,current,binding.config.resource.clone()).map_err(invalid)?);
                    }
                }
                let allocation_request=hold.as_ref().map_or(numeric,|hold|hold.request);
                let execution=if peer_mode {
                    client.discard_early_kv_prefetch_async(&row_request,&row_session).await;
                    let hold=hold.as_ref().ok_or_else(||invalid("peer session requires session hold"))?;
                    let presence=peer_presence.as_ref().expect("checked peer_mode");
                    let ttl_ms=(config.session_hold_idle_timeout_s.max(0.1)*1000.0).ceil() as u64;
                    if let Some(owner)=previous {
                        let peer_binding=owner.peer_session.as_ref()
                            .ok_or_else(||invalid("peer session lost peer binding"))?;
                        let current_pages=*peer_binding.synced_pages.lock().unwrap();
                        let target_tokens=peer_target_tokens(
                            total,
                            budget.logical,
                            binding.page_size,
                            current_pages,
                            config.allocation_chunk,
                            config.context_len,
                        )?;
                        let needed_pages=target_tokens.div_ceil(binding.page_size).max(1);
                        let needs_alloc=needed_pages>current_pages;
                        let start_page=needs_alloc.then_some(current_pages);
                        let known_epoch=Some(*peer_binding.last_epoch.lock().unwrap()).filter(|epoch|*epoch>0);
                        let known_incarnation=(peer_binding.incarnation>0).then_some(peer_binding.incarnation);
                        let view=if !needs_alloc && pre_acquired_peer_view.as_ref().is_some_and(|v|v.capacity_pages>=needed_pages) {
                            pre_acquired_peer_view.clone().unwrap()
                        } else {
                            let grown=hold.sessions.core().retry_with_capacity_eviction_and_wait(&row_session, |allocation_wait_ms| {
                                let client_ref = &client;
                                let hold_ref = &hold;
                                let row_session_ref = &row_session;
                                let peer_binding_ref = peer_binding;
                                let binding_ref = binding;
                                async move {
                                let retry_alloc_op=if needs_alloc {
                                    Some(client_ref.next_operation_id(hold_ref.request)?)
                                } else {
                                    None
                                };
                                client_ref.acquire_peer_session_compact_with_known_state_and_wait_async(
                                    hold_ref.request,
                                    row_session_ref.clone(),
                                    peer_binding_ref.parameter.clone(),
                                    peer_binding_ref.revision.clone(),
                                    binding_ref.page_size,
                                    incoming_peer_epoch.unwrap_or(0),
                                    known_epoch,
                                    known_incarnation,
                                    target_tokens,
                                    Some(ttl_ms.min(60_000)),
                                    Some(ttl_ms),
                                    binding_ref.config.clone(),
                                    Vec::new(),
                                    retry_alloc_op,
                                    start_page,
                                    allocation_wait_ms,
                                ).await
                            }}).await;
                            match grown {
                                Ok(view)=>{
                                    if peer_binding.incarnation>0 && view.incarnation!=peer_binding.incarnation {
                                        let _=hold.reset(None).await;
                                        return Err(DataFlowError::Stale("peer session incarnation changed during growth".into()));
                                    }
                                    view
                                }
                                Err(error)=>{
                                    if matches!(error,DataFlowError::Stale(_)|DataFlowError::Transfer(_)|DataFlowError::NotFound(_)|DataFlowError::Cancelled) {
                                        let _=hold.reset(None).await;
                                    }
                                    return Err(error);
                                }
                            }
                        };
                        if let (Some(op),Some(receipt))=(view.allocation_operation,view.allocation_receipt.clone()) {
                            let delta_pages=view.capacity_pages.saturating_sub(current_pages);
                            if delta_pages>0 {
                                let delta_lease=omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
                                    client.clone(),
                                    hold.request,
                                    op,
                                    binding.config.clone(),
                                    receipt,
                                    delta_pages*binding.page_size,
                                )?;
                                let mut delta_retained=false;
                                let adopt_res:Result<()>=async {
                                    let views=delta_lease.allocation_slot_views()?;
                                    let delta_assignment=delta_lease.allocation_assignment()?;
                                    let ranks=views.ranks.into_iter().map(|(rank,slots)|(rank.to_string(),slots)).collect();
                                    let first=owner.bookkeeping.inner.lock().unwrap()
                                        .extend_private_allocation(&delta_assignment,ranks,views.pools)
                                        .map_err(invalid)?;
                                    hold.sessions.core().retain_span(
                                        &hold.session,
                                        hold.request,
                                        crate::compute_sessions::ResidentLease::Kv {
                                            lease:delta_lease.clone(),
                                            config:binding.config.clone(),
                                            page_size:binding.page_size,
                                            serving:hold.serving,
                                        },
                                    ).await?;
                                    delta_retained=true;
                                    owner.add_spans(client.clone(),Lease::Kv(delta_lease.clone()),first,hold).await?;
                                    Ok(())
                                }.await;
                                if let Err(error)=adopt_res {
                                    if !delta_retained {
                                        let _=delta_lease.close_async().await;
                                    }
                                    let _=hold.reset(None).await;
                                    return Err(error);
                                }
                                *peer_binding.synced_pages.lock().unwrap()=view.capacity_pages;
                            }
                        }
                        let hit={
                            let mut book=owner.bookkeeping.inner.lock().unwrap();
                            let prev_epoch=*peer_binding.last_epoch.lock().unwrap();
                            if view.epoch>prev_epoch {
                                book.sync_from_peer_meta(binding.page_size,&view.meta,&view.page_ids).map_err(invalid)?;
                                *owner.committed.lock().unwrap()=committed_from_peer_meta(&view.meta);
                                *peer_binding.last_epoch.lock().unwrap()=view.epoch;
                                *peer_binding.synced_kv_end.lock().unwrap()=view.meta.kv_len;
                            }
                            let mut matched=book.expected_kv.min(total);
                            while matched>0 && (book.model_ids.get(..matched)!=ids.get(..matched)
                                || book.dependencies.as_ref().and_then(|deps|deps.get(..matched))!=hashes.get(..matched)) {
                                matched-=1;
                            }
                            let start=matched.min(prefix_limit);
                            book.apply_peer_overwrite(start,&ids[start..],&hashes[start..],binding.page_size,&view.page_ids)
                                .map_err(invalid)?;
                            start
                        };
                        prefix=engine::planning::InputSplit::suggested_prefix(total,hit,&budget).map_err(invalid)?.min(prefix_limit);
                        prefix=engine::planning::atomic_prefix(&atomic,total,prefix,chunk).map_err(invalid)?;
                        peer_sync_start=prefix;
                        *owner.policy.lock().unwrap()=(policy,only_prefill);
                        owner
                    } else {
                        let target_tokens=if let Some(existing_view)=pre_acquired_peer_view.as_ref().filter(|view|view.capacity_pages>0) {
                            peer_target_tokens(
                                total,
                                budget.logical,
                                binding.page_size,
                                existing_view.capacity_pages,
                                config.allocation_chunk,
                                config.context_len,
                            )?
                        } else {
                            let chunk_tokens=if config.allocation_chunk==0 {binding.page_size}else{config.allocation_chunk};
                            total
                                .checked_add(budget.allocation_samples.max(chunk_tokens))
                                .ok_or_else(||invalid("peer session capacity overflow"))?
                                .min(config.context_len)
                        };
                        let needed_pages=target_tokens.div_ceil(binding.page_size.max(1)).max(1);
                        let reusable_pre_acquired=pre_acquired_peer_view.as_ref().and_then(|existing_view| {
                            let op=existing_view.allocation_operation?;
                            if existing_view.allocation_receipt.is_some()
                                && existing_view.capacity_pages>=needed_pages
                                && existing_view.epoch>=incoming_peer_epoch.unwrap_or(0)
                            {
                                Some((op,existing_view.clone()))
                            } else {
                                None
                            }
                        });
                        let (alloc_op,view)=if let Some(pair)=reusable_pre_acquired {
                            pair
                        } else {
                            if let Some(existing_view)=pre_acquired_peer_view.as_ref() {
                                if let (Some(old_op),Some(old_receipt))=(existing_view.allocation_operation,existing_view.allocation_receipt.clone()) {
                                    if let Ok(old_lease)=omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
                                        client.clone(),
                                        hold.request,
                                        old_op,
                                        binding.config.clone(),
                                        old_receipt,
                                        existing_view.capacity_tokens,
                                    ) {
                                        let _=old_lease.close_async().await;
                                    }
                                }
                            }
                            let prev_known_epoch=pre_acquired_peer_view.as_ref().map(|v|v.epoch).filter(|e|*e>0);
                            let prev_known_incarnation=pre_acquired_peer_view.as_ref().map(|v|v.incarnation).filter(|inc|*inc>0);
                            hold.sessions.core().retry_with_capacity_eviction_and_wait(&row_session, |allocation_wait_ms| {
                            let client_ref = &client;
                            let hold_ref = &hold;
                            let row_session_ref = &row_session;
                            let presence_ref = presence;
                            let binding_ref = binding;
                            let use_acquire = incoming_peer_epoch.is_some() || pre_acquired_peer_view.is_some();
                            async move {
                            let op=client_ref.next_operation_id(hold_ref.request)?;
                            let view=if use_acquire {
                                client_ref.acquire_peer_session_compact_with_known_state_and_wait_async(
                                    hold_ref.request,
                                    row_session_ref.clone(),
                                    presence_ref.parameter.clone(),
                                    presence_ref.revision.clone(),
                                    binding_ref.page_size,
                                    incoming_peer_epoch.unwrap_or(0),
                                    prev_known_epoch,
                                    prev_known_incarnation,
                                    target_tokens,
                                    Some(ttl_ms.min(60_000)),
                                    Some(ttl_ms),
                                    binding_ref.config.clone(),
                                    Vec::new(),
                                    Some(op),
                                    Some(0),
                                    allocation_wait_ms,
                                ).await?
                            } else {
                                client_ref.ensure_peer_session_compact_with_allocation_and_wait_async(
                                    hold_ref.request,
                                    row_session_ref.clone(),
                                    presence_ref.parameter.clone(),
                                    presence_ref.revision.clone(),
                                    binding_ref.page_size,
                                    target_tokens,
                                    Some(ttl_ms),
                                    binding_ref.config.clone(),
                                    presence_ref.peers.clone(),
                                    Some(op),
                                    Some(0),
                                    allocation_wait_ms,
                                ).await?
                            };
                            Ok((op,view))
                        }}).await?
                        };
                        let mut adopted_lease:Option<Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>>=None;
                        let mut execution_retained=false;
                        let setup_result:Result<(Arc<Execution>,usize,usize)>=async {
                            let receipt=view.allocation_receipt.clone()
                                .ok_or_else(||invalid("peer session ensure/acquire omitted borrowed allocation receipt"))?;
                            let lease=omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
                                client.clone(),
                                hold.request,
                                alloc_op,
                                binding.config.clone(),
                                receipt,
                                view.capacity_tokens,
                            )?;
                            adopted_lease=Some(lease.clone());
                            let (assignment,ranks,pools)=crate::allocation_result::project_kv_allocation(&binding.config,&lease.receipt)?;
                            let assignment=assignment.map(|(read_slots,cow_slot,private_slots)|PageSlotAssignment {read_slots,cow_slot,private_slots});
                            let mut book=engine::bookkeeping::Bookkeeping::from_allocation(
                                total,
                                binding.page_size,
                                assignment.as_ref(),
                                &view.page_ids,
                                if assignment.is_some(){hashes[total-total%binding.page_size..].to_vec()}else{vec![]},
                                Some(hashes.clone()),
                            ).map_err(invalid)?;
                            let peer_hit=if view.meta.kv_len>0 {
                                let peer_book=peer_bookkeeping_from_view(binding.page_size,&view)?;
                                let mut matched=peer_book.expected_kv.min(total);
                                while matched>0 && (peer_book.model_ids.get(..matched)!=ids.get(..matched)
                                    || peer_book.dependencies.as_ref().and_then(|deps|deps.get(..matched))!=hashes.get(..matched)) {
                                    matched-=1;
                                }
                                matched
                            } else {
                                0
                            };
                            let mut computed_prefix=engine::planning::InputSplit::suggested_prefix(total,peer_hit,&budget).map_err(invalid)?.min(prefix_limit);
                            computed_prefix=engine::planning::atomic_prefix(&atomic,total,computed_prefix,chunk).map_err(invalid)?;
                            let computed_sync_start=computed_prefix;
                            book.accept_matched_prefix(peer_hit,computed_prefix);
                            book.model_ids=ids.clone();
                            book.rank_slots=Some(ranks);
                            book.pool_slots=Some(pools);
                            book.reserve_workspace_tail(binding.config.token_workspace_slots(&lease.receipt)).map_err(invalid)?;
                            let feedback_fields:Vec<String>=config.direct_inputs.iter()
                                .filter(|d|config.output_fields.iter().any(|o|o.name==d.name))
                                .map(|d|d.name.clone())
                                .collect();
                            let peer_binding=Arc::new(super::PeerSessionBinding {
                                client:client.clone(),
                                request:hold.request,
                                session_id:row_session.clone(),
                                parameter:view.parameter.clone(),
                                revision:view.revision.clone(),
                                domain_key:view.domain_key.clone(),
                                incarnation:view.incarnation,
                                peers:if view.peers.is_empty() {presence.peers.clone()} else {view.peers.clone()},
                                last_epoch:Mutex::new(view.epoch),
                                synced_pages:Mutex::new(view.capacity_pages),
                                synced_kv_end:Mutex::new(view.meta.kv_len),
                                tail_history:Mutex::new(view.meta.tail_history.clone()),
                                release_gate:omni_native_runtime::io::AsyncMutex::new(false),
                            });
                            let initial_prompt_tail=view.meta.prompt_tail.clone().map(|tails|(view.meta.prompt_tail_len,tails));
                            let execution=Arc::new(Execution {
                                prompt_tail:Mutex::new(initial_prompt_tail),
                                feedback_fields,
                                pending_feedback:Mutex::new(BTreeMap::new()),
                                peer_session:Some(peer_binding),
                                publication_lane:None,
                                publication_stride:1,
                                failed_inputs:Default::default(),
                                lease:Lease::Kv(lease.clone()),
                                page_size:binding.page_size,
                                lookahead:binding.config.content_lookahead,
                                kv_enabled:assignment.is_some(),
                                prefill:Arc::new(engine::prefill::PrefillLedger::new(Lease::Kv(lease.clone()),book.verified_kv)),
                                bookkeeping:crate::compute_bookkeeping::State {inner:Arc::new(Mutex::new(book))},
                                policy:Mutex::new((policy,only_prefill)),
                                metadata:Mutex::new(Default::default()),
                                proofs:Arc::new(StateMutex::new(Default::default())),
                                publications:Default::default(),
                                confirmed:Mutex::new(None),
                                submission:StateMutex::new(()),
                                publication_failure:Mutex::new(None),
                                writers:Default::default(),
                                context_published_slots:Mutex::new(Default::default()),
                                retained:true,
                                sampling:Default::default(),
                                spans:Default::default(),
                                temporary_spans:Default::default(),
                                retirement:Default::default(),
                                routed_dp_rank:(config.dp_size>1).then_some(route),
                                committed:Mutex::new(committed_from_peer_meta(&view.meta)),
                                cursor_rewound:AtomicBool::new(false),
                            });
                            hold.sessions.core().retain_execution(&hold.session,&hold.gc,execution.clone()).await?;
                            execution_retained=true;
                            hold.sessions.core().retain(
                                &hold.session,
                                hold.request,
                                crate::compute_sessions::ResidentLease::Kv {
                                    lease:lease.clone(),
                                    config:binding.config.clone(),
                                    page_size:binding.page_size,
                                    serving:hold.serving,
                                },
                            ).await?;
                            adopted_lease=None;
                            execution.add_spans(client.clone(),Lease::Kv(lease),0,hold).await?;
                            Ok((execution,computed_prefix,computed_sync_start))
                        }.await;
                        match setup_result {
                            Ok((execution,computed_prefix,computed_sync_start))=>{
                                prefix=computed_prefix;
                                peer_sync_start=computed_sync_start;
                                execution
                            }
                            Err(error)=>{
                                if let Some(lease)=adopted_lease {
                                    let _=lease.close_async().await;
                                }
                                if execution_retained {
                                    let _=hold.reset(None).await;
                                }
                                let _=client.release_peer_session_async(
                                    hold.request,
                                    row_session.clone(),
                                    view.parameter.clone(),
                                    view.revision.clone(),
                                    view.domain_key.clone(),
                                    true,
                                    "peer_prepare_failed".to_owned(),
                                ).await;
                                return Err(error);
                            }
                        }
                    }
                } else if let Some(owner)=previous {
                    client.discard_early_kv_prefetch_async(&row_request,&row_session).await;
                    let hold=hold.as_ref().ok_or_else(||invalid("retained execution requires its session"))?;
                    let retained=hold.sessions.core().predecessor(&hold.session,hold.request).await?
                        .ok_or_else(||invalid("retained KV lease absent"))?;
                    let crate::compute_sessions::ResidentLease::Kv {config:resident,page_size,..}=&retained
                        else {return Err(invalid("retained input storage contract changed"));};
                    if *page_size!=binding.page_size || resident!=&binding.config {
                        return Err(invalid("held generation cannot change its resident KV replica"));
                    }
                    let boundary=options.input_extra_infos.as_ref().and_then(|extra|extra.get(engine::sampling_state::CONTROL))
                        .map(|value|serde_json::from_value::<engine::sampling_state::Boundary>(value.clone())).transpose()?;
                    let (change,hit)={let book=owner.bookkeeping.inner.lock().unwrap();let start=book.expected_kv;
                        if matches!(boundary,Some(engine::sampling_state::Boundary::Continue {..})) {
                            owner.sampling.get().ok_or_else(||invalid("sampling continuation has no held generation"))?
                                .lock().unwrap().validate_input(boundary.as_ref(),&ids,&book.model_ids).map_err(invalid)?;
                        }
                        (book.prepare_model_input(start,ids[start..].to_vec(),hashes[start..].to_vec()).map_err(invalid)?,start)};
                    let checkpoint=hold.sessions.core().reserve_checkpoint_activation(hold.session.clone(),hold.gc.clone(),hold.serving.0,hold.serving.1).await?;
                    *hold.checkpoint.lock_async().await=Some(checkpoint);
                    owner.continue_input(client.clone(),hold,change,total,budget.logical,config.allocation_chunk).await?;
                    prefix=engine::planning::InputSplit::suggested_prefix(total,hit,&budget).map_err(invalid)?.min(prefix_limit);
                    prefix=engine::planning::atomic_prefix(&atomic,total,prefix,chunk).map_err(invalid)?;
// Re-borrow existing allocations through MM. A retained
// private cursor is deliberately not treated as a cache hit:
// Exact requires the original source to prove this prefix.
use omni_flow_data_flow_v2::{sdk::resource_prepare::{self,PrepareRequest},
    service::resource_prepare::{ResourcePrefixPolicy,ResourcePublicationContext}};
let mut existing_allocations=Vec::new();
if let Lease::Kv(lease)=&owner.lease {existing_allocations.push(lease.preparation_allocation()?);}
for span in owner.spans.lock_async().await.iter() {
    if let Lease::Kv(lease)=&span.lease {
        let reference=lease.preparation_allocation()?;
        if !existing_allocations.contains(&reference){existing_allocations.push(reference);}
    }
}
let previous_context=publication_scope.publication_context.lock_async().await.clone();
let context=match previous_context {
    Some(context)=> {
        let reference=context.reference();
        if reference.owner!=client.owner()? || reference.request!=allocation_request {
            return Err(invalid("retained context changed original allocation request"));
        }
        ResourcePublicationContext::Join{lane:context.lane(0)?}
    },
    None=>ResourcePublicationContext::Create{operation:client.next_operation_id(allocation_request)?},
};
// The original resident owner above has already validated the private KV
// cursor. This preparation only binds its existing allocations to the new
// publication context; it does not acquire any globally cached prefix. Keep
// the full logical input length, but declare an empty cache-read range so MM
// cannot re-match and pin the growing private history on every activation.
// Allocation authority, geometry and publication receipts remain MM-owned.
let mut prepared=resource_prepare::prepare_async(client.clone(),allocation_request,PrepareRequest{
    kv_options:None,existing_allocations,publication_context:Some(context),session:None,demand_policy:None,serving:None,
    source:omni_flow_data_flow_v2::service::resource_prepare::ResourcePrepareSource::NewInput {
        page_ids:Vec::new(),total_len:total,kv_end:0,
    },kv:Some(binding.config.clone()),allocate_kv:false,
    page_size:binding.page_size,allocation_budget:budget.allocation_samples,
    // This call borrows the original retained allocations for the new context.
    // It does not select the model prefix: private checkpoint rows are not
    // globally published cache hits. The existing execution/checkpoint owner
    // above validates that prefix; only observed publication receipts establish
    // the starting visibility boundary below.
    prefix:ResourcePrefixPolicy::Exact{rows:0},demands:vec![],
}).await?;
let context=prepared.publication_context.take().ok_or_else(||invalid("retained preparation omitted context"))?;
let publication_start=owner.confirmed.lock().unwrap().map(|(_,kv)|kv)
    .unwrap_or_else(||owner.bookkeeping.inner.lock().unwrap().verified_kv);
publication_scope.set_publication_context_with_stripes(context.clone(),publication_start,0,Some((binding.page_size,&binding.config))).await?;
worker_publication_context=Some(context);
prepared.close_readonly_async().await?;
                    *owner.policy.lock().unwrap()=(policy,only_prefill);
                    owner
                }else{
                    if let Some(trace)=&trace {trace.mark("kv_match_begin");}
                    let hash_rows:omni_flow_data_flow_v2::global_param::sequence::identity::IdentityRows=if config.checkpoints.contains_key(&route) || config.prefill_input_export.is_some() {hashes.clone().into()} else {std::mem::take(&mut hashes).into()};
                    let page_plan=omni_flow_data_flow_v2::sdk::kv_sequence::KvPagePlan::from_hashes(&hash_rows,binding.page_size,binding.config.content_lookahead,match_end)?;
                    // Both content-bound paths use the same MM declaration. A
                    // checkpoint adds original read/materialization stages inside
                    // that call; prefix, demands and allocation remain MM-owned.
                    use omni_flow_data_flow_v2::{sdk::resource_prepare::{self,PrepareRequest,PreparationSession},
                        global_param::resource_prepare::{PrefixConstraints,CheckpointEndpointConstraints},
                        service::resource_prepare::{ResourcePrefixPolicy,ResourceDemandPolicy,ResourcePublicationContext}};
                    let pages=page_plan.content_pages().to_vec();
                    if total % binding.page_size != 0 && binding.config.content_lookahead == 0 {
                        final_tail_page_id = pages.get(total / binding.page_size).copied();
                    }
                    let service=match &hold {Some(hold)=>hold.sessions.service_id(&row_session,allocation_request,&config.service).await?,
                        None=>serde_json::to_string(&(&row_request,&config.service))?};
                    let serving_owner=client.owner()?;
                    let existing_context=publication_scope.publication_context.lock_async().await.clone();
                    let is_decode_handoff=match_end.is_some() && !budget.prefill_stage;
                    let is_strict_pd_handoff=!budget.prefill_stage
                        && !forward_only
                        && (prefill_handoff_text.is_some() || prefill_handoff_step.is_some())
                        && declared_prefill_len
                            .zip(match_end)
                            .and_then(|(p, k)| engine::text_stop::sampled_handoff(total, p, k))
                            .is_some_and(|k| k > 0);
                    let required_available_rows = if is_strict_pd_handoff {
                        page_plan.kv_end()
                    } else {
                        0
                    };
                    let require_checkpoint_restore=config.checkpoints.contains_key(&route) && config.sparse_state_plan.as_ref().map_or(true,|plan| {
                        is_decode_handoff || budget.prefill_stage
                            || plan.attachments.is_empty()
                            || plan.attachments.iter().any(|att|att.publish_scope!=engine::sparse_state::PublishScope::PdHandoffOnly)
                    });
                    let effective_prefix_limit=if config.checkpoints.contains_key(&route)
                        && !require_checkpoint_restore && hold.is_none()
                    {
                        0
                    } else {prefix_limit};
                    let can_use_early_prefetch = !is_strict_pd_handoff
                        && binding.config.content_lookahead == 0
                        && effective_prefix_limit > 0;
                    let mut adopted_early_prefetch = if can_use_early_prefetch && hold.is_none() {
                        client
                            .adopt_or_discard_early_kv_prefetch_async(
                                &row_request,
                                &row_session,
                                allocation_request,
                                &binding.config,
                                binding.page_size,
                                page_plan.computed_pages(),
                                total,
                                page_plan.kv_end(),
                            )
                            .await?
                    } else {
                        None
                    };
                    let mut warm_early_prefetch = if can_use_early_prefetch && hold.is_some() {
                        client
                            .wait_or_discard_early_kv_prefetch_for_warm_l1_async(
                                &row_request,
                                &row_session,
                                &binding.config,
                                binding.page_size,
                                page_plan.computed_pages(),
                                total,
                                page_plan.kv_end(),
                            )
                            .await?
                    } else {
                        if !can_use_early_prefetch {
                            client.discard_early_kv_prefetch_async(&row_request,&row_session).await;
                        }
                        None
                    };
                    let mut attempt = 0usize;
                    let mut fallback_wait = false;
                    let prepare_result: Result<_> = async {
                    loop {
                        let allocation_wait_ms = if fallback_wait
                            || attempt >= engine::hyperparams::SESSION_CAPACITY_EVICT_MAX_RETRIES
                        {
                            None
                        } else {
                            match hold.as_ref() {
                                Some(held_owner)
                                    if held_owner
                                        .sessions
                                        .core()
                                        .has_evictable_idle_sessions(&row_session)
                                        .await =>
                                {
                                    Some(0)
                                }
                                _ => None,
                            }
                        };
                        let publication_context=if config.private_companion {
                            None
                        } else {
                            Some(match &existing_context {
                                Some(context)=>{
                                    let reference=context.reference();
                                    if reference.owner!=serving_owner || reference.request!=allocation_request {
                                        return Err(invalid("KV preparation context changed original allocation request"));
                                    }
                                    ResourcePublicationContext::Join {lane:context.lane(0)?}
                                },
                                None=>ResourcePublicationContext::Create {operation:client.next_operation_id(allocation_request)?},
                            })
                        };
                        let checkpoint_restore = if require_checkpoint_restore {
                            let checkpoint=config.checkpoints.get(&route).expect("checked checkpoint presence");
                            Some(checkpoint.storage.preparation_declaration(&client,allocation_request,&row_session,
                                total,hash_rows.iter().map(ToString::to_string).collect(),CheckpointEndpointConstraints {
                                    total_rows:total,atomic_ranges:atomic.clone(),chunk_rows:chunk})?)
                        } else {
                            None
                        };
                        let prepare_source = if let Some(match_operation) = adopted_early_prefetch {
                            omni_flow_data_flow_v2::service::resource_prepare::ResourcePrepareSource::ExistingPrefix {
                                match_operation,
                                page_ids: page_plan.computed_pages().to_vec(),
                                total_len: total,
                                kv_end: page_plan.kv_end(),
                            }
                        } else {
                            page_plan.resource_prepare_source()
                        };
                        let declaration=PrepareRequest {
                            kv_options:None,existing_allocations:vec![],publication_context,
                            serving:hold.as_ref().map(|hold|omni_flow_data_flow_v2::global_param::transfers::ServingBorrow {
                                serving_owner,serving_request:hold.serving.0,epoch:hold.serving.1}),
                            session:Some(PreparationSession {session:row_session.clone(),service_id:service.clone()}),
                            source:prepare_source,kv:Some(binding.config.clone()),allocate_kv:true,
                            page_size:binding.page_size,allocation_budget:budget.allocation_samples,
                            prefix:ResourcePrefixPolicy::Declared {constraints:PrefixConstraints {
                                required_available_rows,
                                limit:Some(effective_prefix_limit),min_forward_rows:usize::from(budget.logical>0),
                                forward_all:forward_only,
                                atomic_ranges:atomic.clone(),chunk_rows:chunk}},
                            demands:vec![],demand_policy:Some(ResourceDemandPolicy {allocation_samples:None,
                                policy:config.resource_policies.get(&route).cloned().unwrap_or_default(),
                                retained_context:(held && !budget.prefill_stage).then_some(config.context_len)}),
                        };
                        let outcome = if let Some(restore) = checkpoint_restore {
                            resource_prepare::prepare_checkpoint_with_allocation_wait_async(client.clone(),allocation_request,declaration,restore,allocation_wait_ms).await
                        }else {
                            resource_prepare::prepare_with_allocation_wait_async(client.clone(),allocation_request,declaration,allocation_wait_ms).await
                        };
                        if let Some(early_op) = adopted_early_prefetch.take() {
                            let _ = client.call_async(json!({
                                "method": "transfer",
                                "request": {
                                    "operation": "retire_native_operations",
                                    "owner": serving_owner,
                                    "request": allocation_request,
                                    "operations": [early_op],
                                }
                            })).await;
                        }
                        match outcome {
                            Ok(value) => break Ok(value),
                            Err(error)
                                if !fallback_wait
                                    && attempt < engine::hyperparams::SESSION_CAPACITY_EVICT_MAX_RETRIES
                                    && engine::sessions::is_capacity_pressure_error(&error) =>
                            {
                                let evicted = match hold.as_ref() {
                                    Some(held_owner) => {
                                        held_owner.sessions.core().evict_idle_for_capacity(&row_session).await?
                                    }
                                    None => false,
                                };
                                if evicted {
                                    attempt += 1;
                                    continue;
                                }
                                if allocation_wait_ms.is_some() {
                                    fallback_wait = true;
                                    continue;
                                }
                                break Err(error);
                            }
                            Err(error) => break Err(error),
                        }
                    }
                    }.await;
                    if let Some(warm_guard) = warm_early_prefetch.take() {
                        client.release_early_kv_prefetch_warm_l1_async(warm_guard).await;
                    }
                    let mut prepared = prepare_result?;
                    prefix=prepared.prefix_len;
                    if let Some(checkpoint)=prepared.checkpoint.take() {
                        restored=Some(checkpoint.receipt().clone());
                    }
                    if let Some(context)=prepared.publication_context.take() {
                        publication_scope.set_publication_context_with_stripes(context.clone(),prefix,0,Some((binding.page_size,&binding.config))).await?;
                        worker_publication_context=Some(context);
                    } else if !config.private_companion {
                        return Err(invalid("unified KV preparation omitted publication context"));
                    }
                    let hit=prepared.raw["kv_hit_len"].as_u64().and_then(|value|usize::try_from(value).ok())
                        .ok_or_else(||invalid("unified preparation omitted original KV match"))?;
                    let capacity=prepared.capacity_rows;
                    let lease=prepared.kv.take().ok_or_else(||invalid("unified preparation omitted original KV allocation"))?;
                    if let Some(trace)=&trace {trace.details("kv_allocate_returned",json!({"request_numeric":allocation_request,"operation":lease.operation,"prefix_rows":prefix,"capacity_rows":capacity}));}
                    kv_leases.lock_async().await.push(lease.clone());
                    let (assignment,ranks,pools)=crate::allocation_result::project_kv_allocation(&binding.config,&lease.receipt)?;
                    let assignment=assignment.map(|(read_slots,cow_slot,private_slots)|PageSlotAssignment {read_slots,cow_slot,private_slots});
                    let mut book=engine::bookkeeping::Bookkeeping::from_allocation(total,binding.page_size,assignment.as_ref(),&pages,
                        if assignment.is_some(){hash_rows[total-total%binding.page_size..].to_vec()}else{vec![]},
                        (held || binding.config.content_lookahead!=0 || config.checkpoints.contains_key(&route)).then(||hash_rows.to_vec())).map_err(invalid)?;
                    // A matched partial page is read evidence from MM even
                    // though its future COW write cursor stays page-aligned.
                    book.accept_matched_prefix(hit,prefix);
                    book.model_ids=ids.clone();
                    book.rank_slots=Some(ranks);
                    book.pool_slots=Some(pools);
                    book.reserve_workspace_tail(binding.config.token_workspace_slots(&lease.receipt)).map_err(invalid)?;
                    let feedback_fields:Vec<String>=if held && !budget.prefill_stage {
                        config.direct_inputs.iter().filter(|d|config.output_fields.iter().any(|o|o.name==d.name)).map(|d|d.name.clone()).collect()
                    } else {Vec::new()};
                    let execution=Arc::new(Execution {prompt_tail:Mutex::new(None),feedback_fields,pending_feedback:Mutex::new(BTreeMap::new()),peer_session:None,publication_lane:config.held_publication.lane(held && !budget.prefill_stage)?,
                        publication_stride:config.held_publication.stride(binding.page_size,if config.allocation_chunk==0 {config.context_len}else{config.allocation_chunk}),failed_inputs:Default::default(),lease:Lease::Kv(lease.clone()),
                        page_size:binding.page_size,lookahead:binding.config.content_lookahead,kv_enabled:assignment.is_some(),
                        prefill:Arc::new(engine::prefill::PrefillLedger::new(Lease::Kv(lease.clone()),book.verified_kv)),
                        bookkeeping:crate::compute_bookkeeping::State {inner:Arc::new(Mutex::new(book))},
                        policy:Mutex::new((policy,only_prefill)),metadata:Mutex::new(Default::default()),
                        proofs:Arc::new(StateMutex::new(Default::default())),publications:Default::default(),
                        confirmed:Mutex::new(None),submission:StateMutex::new(()),publication_failure:Mutex::new(None),writers:if held && !budget.prefill_stage {Default::default()}else{writers.clone()},
                        context_published_slots:Mutex::new(Default::default()),
                        retained:held && !budget.prefill_stage,sampling:Default::default(),spans:Default::default(),temporary_spans:Default::default(),retirement:Default::default(),
                        routed_dp_rank:(config.dp_size>1).then_some(route),
                        committed:Mutex::new(super::CommittedCursor::default()),
                        cursor_rewound:AtomicBool::new(false)});
                    if let Some(hold)=hold.as_ref().filter(|_|execution.retained) {
                        hold.sessions.core().retain_execution(&hold.session,&hold.gc,execution.clone()).await?;
                        hold.sessions.core().retain(&hold.session,hold.request,crate::compute_sessions::ResidentLease::Kv {
                            lease:lease.clone(),config:binding.config.clone(),page_size:binding.page_size,serving:hold.serving}).await?;
                        kv_leases.lock_async().await.retain(|value|!value.same_allocation(&lease));
                        execution.add_spans(client.clone(),Lease::Kv(lease),assignment.as_ref().map_or(0,|assignment|assignment.read_slots.len()),hold).await?;
                    }
                    execution
                };
                if let Some(trace)=&trace {trace.mark("kv_owner_constructed");}
                execution.metadata.lock().unwrap().insert("generation".into(),Value::Object(resolved.generation.clone()));
                let layout=execution.bookkeeping.inner.lock().unwrap().kv_layout_snapshot();
                let matched_pages=layout.matched_pages;
                let mut descriptor=layout.into_descriptor(binding.config.is_opaque(),binding.config.content_lookahead);
                if !execution.retained && !(budget.intermediate && prefix==total) {
                    if let Some(trace)=&trace {trace.mark("kv_handoffs_begin");}
                    let (name,handoffs)=prepare_handoffs(client.clone(),execution.lease.clone(),matched_pages,&writers,&execution.temporary_spans).await?;
                    if let Some(trace)=&trace {trace.mark("kv_handoffs_returned");}
                    descriptor.insert(name,handoffs);
                }
                resource=Some((binding.config.resource.clone(),Value::Object(descriptor)));
                owner=Some(execution);
            }else if match_end.is_some_and(|end|end!=0) {return Err(invalid("KV prefix requires an external KV binding"));}
            if let Some(coupling)=&coupling {
                let page_size=config.kv_bindings.get(&route).map(|binding|binding.page_size)
                    .ok_or_else(||invalid("coupled generation requires a KV binding"))?;
                let empty_extra=serde_json::Map::new();
                let companion_extra=options.input_extra_infos.as_ref().unwrap_or(&empty_extra);
                coupling.plan_inputs(&ids,page_size,prefix,budget.engine_samples,budget.allocation_samples,
                    &resolved.sampling,companion_extra).await?;
            }
            if let Some(trace)=&trace {trace.mark("kv_returned");}
            if prefix<input_start && !(peer_mode && !prefill_stage && incoming_peer_epoch.is_some() && budget.logical<=0) {
                return Err(invalid("KV prefix does not cover omitted history-free input"));
            }
            let deferred=(budget.intermediate && prefix==total) || (peer_mode && !prefill_stage && incoming_peer_epoch.is_some() && budget.logical<=0);
            if let Some(owner)=&owner {
                if (config.append_inputs || owner.peer_session.is_some()) && !prompt_tail.is_empty() {
                    *owner.prompt_tail.lock().unwrap()=Some((total,prompt_tail));
                }
                if owner.peer_session.is_some() {
                    if let Some(meta)=peer_hook_metadata {
                        owner.metadata.lock().unwrap().insert(
                            "_peer_prompt_hook_metadata".into(),
                            Value::Object(meta),
                        );
                    }
                }
            }
            engine::sampling_state::require_sampling(options.input_extra_infos.as_ref()
                .is_some_and(|extra|extra.contains_key(engine::sampling_state::CONTROL)),!deferred).map_err(invalid)?;
            let ids=ids.into_iter().map(|id|i32::try_from(id).ok().filter(|id|config.input_token_domain.contains(*id,config.vocab_size))
                .ok_or_else(||invalid("direct input token outside declared input domain"))).collect::<Result<Vec<_>>>()?;
            let mut packet=None;
            let mut activation_info=serde_json::Map::new();
            let auxiliary_rows=total.checked_add(usize::try_from(budget.logical.max(1)).map_err(invalid)?)
                .ok_or_else(||invalid("auxiliary output capacity overflow"))?;
            let mut outputs=None;
            let output_resources=resources.clone();
            let skip_non_server_ephemeral = !held
                && std::env::var("OMNI_FLOW_SKIP_EPHEMERAL_NON_SERVER_OUTPUT_D2H")
                    .ok()
                    .map(|raw| !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
                    .unwrap_or(true);
            let mut output_fields=config.output_fields;
            if skip_non_server_ephemeral {
                output_fields.retain(|field| field.server);
            }
            let output_rows=if deferred || budget.suppress_sample {0}else{budget.engine_samples};
            let output_aux_rows=if deferred {0}else{auxiliary_rows};
            let output_workers=config.io_workers;
            let verified_kv_for_sparse = owner
                .as_ref()
                .map_or(0, |owner| owner.bookkeeping.inner.lock().unwrap().verified_kv)
                .min(prefix);
            if !deferred && !forward_only && verified_kv_for_sparse > input_start {
                prune_kv_covered_sparse_inputs(
                    &mut payload,
                    &mut layout,
                    &config.sparse_inputs,
                    &passthrough_names,
                    verified_kv_for_sparse - input_start,
                )?;
            }
            let prepare_inputs=async {
            if !payload.is_empty() && !deferred {
                let targets = if config.device == "cpu" {
                    vec![config.device.clone()]
                } else {
                    let mut acc = resources.accelerator_tmp_devices();
                    if !config.input_devices.is_empty() {
                        acc.retain(|dev| config.input_devices.iter().any(|allowed| allowed == dev));
                    }
                    if acc.len() > 1 { acc } else { vec![config.device.clone()] }
                };
                let inputs=resources.forward_graph_inputs_sharded_owned(numeric,payload,&targets,config.io_workers).await?;
                let views=inputs.packet.clone();input_packets.lock_async().await.push(inputs);
                resolve_layout_packet(&mut layout,&views,&passthrough_names)?;
            }
            // Empty sparse layouts still declare which rows use model lookup.
            // Preserve that metadata without allocating an empty IO packet.
            if !deferred && !layout.as_object().unwrap().is_empty() {packet=Some(layout);}
            if let Some(trace)=&trace {trace.mark("inputs_returned");}
            Ok(())
            };
            let prepare_activation=async {
                if !deferred {
                if let (Some(hold),Some(execution))=(&hold,&owner) {
                    if execution.retained {execution.bind_activation(hold,&mut activation_info).await?;}
                }
                }
                Ok(())
            };
            let prepare_outputs=async {
                let prepared=OutputPlan {resources:output_resources,fields:output_fields,auxiliary}
                    .prepare(numeric,output_rows,output_aux_rows,output_workers).await?;
                outputs=Some(prepared);
                if let Some(trace)=&trace {trace.mark("outputs_returned");}
                Ok(())
            };
            let preparations:[std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>>;3]=
                [Box::pin(prepare_inputs),Box::pin(prepare_activation),Box::pin(prepare_outputs)];
            for result in omni_native_runtime::task::collect_bounded(preparations,
                std::num::NonZeroUsize::new(3).unwrap()).await {result?;}
            let publish_checkpoints=config.sparse_state_plan.as_ref()
                .map_or(true,|plan|plan.should_publish_checkpoints(budget.prefill_stage));
            let checkpoint=if deferred || !publish_checkpoints {None}else if let Some(capture)=config.checkpoints.get(&route) {
                let kv_page_size = config.kv_bindings.get(&route).map_or(0, |b| b.page_size);
                let prompt_page_ids: Vec<u64> = owner
                    .as_ref()
                    .map(|exec| {
                        exec.bookkeeping
                            .inner
                            .lock()
                            .unwrap()
                            .pages
                            .iter()
                            .filter_map(|&val| u64::try_from(val).ok())
                            .collect()
                    })
                    .unwrap_or_default();
                Some(capture.prepare(&resources,client.clone(),numeric,row_session.clone(),
                    prefix,total,budget.engine_samples,config.io_workers,
                    if capture.bounded {hashes.iter().map(ToString::to_string).collect()}else{vec![]},
                    kv_page_size,prompt_page_ids).await?)
            }else{None};
            let outputs=outputs.expect("output preparation completed");
            if outputs.primary.is_some() || outputs.auxiliary.is_some() || resource.is_some() || packet.is_some() || checkpoint.is_some() {
                let compact_hidden=!matches!(options.return_hidden_states,engine::request::HiddenStates::None);
                let extra=options.input_extra_infos.get_or_insert_with(Default::default);
                if compact_hidden {extra.insert("_omni_compact_hidden_state_transport".into(),true.into());}
                let model=extra.remove("omni_flow").map(|value|value.as_object().cloned().ok_or_else(||invalid("model metadata must be an object"))).transpose()?.unwrap_or_default();
                let mut info=json!({"session_id":row_session,"sequence_has_history":false,
                    "native_model_input_ids_field":identity_fields.0,
                    "prefix_len":prefix,"native_prefix_tokens":prefix,"extend_len":total-prefix,"prefill_len":total,
                    "max_new_tokens":budget.logical,"input_start_len":input_start,
                    "req_time":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(invalid)?.as_secs_f64()
                }).as_object().unwrap().clone();
                if let Some(context)=&worker_publication_context {
                    info.insert("native_publication_context".into(),context.worker_handoff()?);
                    if !owner.as_ref().is_some_and(|owner|owner.retained)
                        && owner.as_ref().is_none_or(|owner|owner.lookahead==0) {
                        if config.pp == 1 {
                            info.insert("native_publish_terminal_tail".into(), true.into());
                        }
                        if budget.engine_samples <= 1 {
                            info.insert("native_publish_final_tail".into(),true.into());
                            if let Some(tail_id) = final_tail_page_id {
                                info.insert("native_final_tail_page_id".into(), json!(tail_id));
                            }
                        }
                    }
                }
                for (name,value) in model {if info.contains_key(&name) || name=="resources" || name.starts_with("native_") {return Err(invalid("model metadata replaces native resource authority"));}info.insert(name,value);}
                if !activation_info.is_empty() {
                        info.extend(activation_info);
                        if let Some((_,Value::Object(descriptor)))=&mut resource {
                            for name in ["native_forward_handoff","native_forward_handoffs"] {
                                if let Some(handoffs)=info.remove(name) {descriptor.insert(name.into(),handoffs);}
                            }
                        }
                }
                if let Some(restore)=restored.filter(|value|value["kind"]=="checkpoint_restore" && value["end"].as_u64().is_some_and(|end|end>0)) {
                    info.insert("native_state_restore".into(),restore);
                }
                if let Some(capture)=&checkpoint {capture.descriptor(&mut info);}
                if let Some((name,descriptor))=resource {
                    let mut resources_map=serde_json::Map::with_capacity(1);
                    resources_map.insert(name,descriptor);
                    info.insert("resources".into(),Value::Object(resources_map));
                }
                if let Some(packet)=packet {info.insert("native_input_views".into(),packet);}
                if !passthrough_names.is_empty() {info.insert("native_passthrough_input_names".into(),json!(passthrough_names));}
                for (name,group) in [("native_output_stream",&outputs.primary),("native_auxiliary_output_stream",&outputs.auxiliary)] {
                    if let Some(group)=group {info.insert(name.into(),group.descriptor().to_string().into());}
                }
                extra.insert("omni_flow".into(),Value::Object(info));
            }
            if let Some(trace)=&trace {trace.mark("metadata_returned");}
            let prefill_input=if let Some(export)=&config.prefill_input_export {
                if !deferred {
                    let (export_page_size, export_binding) = match config.kv_bindings.get(&route) {
                        Some(binding) => (binding.page_size, binding.config.resource.as_str()),
                        None => (config.kv_page_size.max(1), config.service.as_str()),
                    };
                    let ids_i128:Vec<i128>=ids.iter().copied().map(i128::from).collect();
                    export.prepare_direct(&resources,numeric,&ids_i128,&hashes,&current,&config.direct_inputs,
                        prefix,export_page_size,export_binding,options.input_extra_infos.as_ref()).await?
                } else {Default::default()}
            } else {Default::default()};
            let boundaries=engine::accounting::Boundaries {prefill:total,page_size:owner.as_ref().map_or(1,|owner|owner.page_size),
                verified_kv:owner.as_ref().map_or(0,|owner|owner.bookkeeping.inner.lock().unwrap().verified_kv),
                lookahead:owner.as_ref().map_or(0,|owner|owner.lookahead),
                intermediate:budget.intermediate,prefill_role:budget.prefill_stage,prefill_only:only_prefill,suppress_sample:budget.suppress_sample};
            let has_prefill_handoff=prefill_handoff_text.is_some() || prefill_handoff_step.is_some();
            let prefill_handoff=if has_prefill_handoff && !prefill_stage && !forward_only {
                let handoff_count=declared_prefill_len.zip(match_end)
                    .and_then(|(p,k)|engine::text_stop::sampled_handoff(total,p,k))
                    .map(|start|total-start).unwrap_or(0);
                let tokens:Vec<i64>=if handoff_count>0 {
                    ids[total-handoff_count..total].iter().filter_map(|v|i64::try_from(*v).ok()).collect()
                } else {Vec::new()};
                let step:Vec<usize>=match prefill_handoff_step {
                    Some(Value::Array(items))=>items.iter().filter_map(|v|v.as_u64().map(|n|n as usize)).collect(),
                    Some(Value::Number(n))=>n.as_u64().map(|v|v as usize).into_iter().collect(),
                    _=>if handoff_count>0 {(total-handoff_count+1..=total).collect()} else {Vec::new()},
                };
                (!tokens.is_empty()).then(||super::PrefillHandoff {
                    text:prefill_handoff_text,tokens,step,
                })
            } else {None};
            let prefill_handoff=if peer_mode && budget.logical<=0 {None} else {prefill_handoff};
            let execution=if deferred {Prepared::Deferred(generate::Deferred {request:row_request,prefill_len:total,reason:generate::DeferredReason::AlreadyCached})}
            else {Prepared::Scheduled(Scheduled {request:engine::TokenRequest { sampling_state:None,input_token_domain: config.input_token_domain.clone(),rid:row_request,input_ids:ids,
                max_new_tokens:u32::try_from(budget.engine_samples).map_err(invalid)?,sampling_params:resolved.sampling,
                vocab_size:config.vocab_size,context_len:config.context_len,routed_dp_rank:(config.dp_size>1).then_some(route),
                routing_key:None,options:Some(options)},boundaries})};
            let ready=Ready {execution,prefill_handoff,text_stop,checkpoint,content_cursor,owner,peer_sync_start,identity_fields,only_prefill,prefill_input,outputs:outputs.primary,server_fields:outputs.server_fields,auxiliary:outputs.auxiliary,
                auxiliary_fields:outputs.auxiliary_fields,auxiliary_server_fields:outputs.auxiliary_server_fields,forward_only,policy,triggers:config.trigger_token_map,
                history_defaults:config.history_defaults,request_metadata_output_fields:config.request_metadata_output_fields,kv_capacity_output_field:config.kv_capacity_output_field,completion_metadata,metadata:Default::default(),pp:config.pp,tp:config.tp};
            Ok(ready)
            });
            Ok(Some(Assembled {outputs:exports,inputs,preparation}))
        })
    }
}

#[cfg(test)]
mod prompt_companion_tests {
    use super::*;
    use crate::resources::graph_inputs::{Fields,InputValue};
    use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype};
    #[test]
    fn public_tensor_projection_checks_integer_bounds_and_view_extent() {
        let projection=PublicTensorProjection {dtype:Dtype::I32,post_shape:vec![]};
        let values=[i32::MIN as i64,-1,0,i32::MAX as i64];
        let bytes=values.into_iter().flat_map(i64::to_ne_bytes).collect();
        let (spec,bytes)=project_public_tensor(TensorSpec::contiguous(Dtype::I64,vec![4,1]),bytes,&projection).unwrap();
        assert_eq!(spec.shape,vec![4]);assert_eq!(spec.dtype,Dtype::I32);
        assert_eq!(crate::resources::prepared_output::decode_integer_rows(spec.dtype,&bytes).unwrap(),values.map(i128::from));
        for value in [i32::MIN as i64-1,i32::MAX as i64+1] {
            assert!(project_public_tensor(TensorSpec::contiguous(Dtype::I64,vec![1,1]),value.to_ne_bytes().to_vec(),&projection).is_err());
        }
        assert!(project_public_tensor(TensorSpec::contiguous(Dtype::U64,vec![1,1]),u64::MAX.to_ne_bytes().to_vec(),&projection).is_err());
        assert!(project_public_tensor(TensorSpec::contiguous(Dtype::I32,vec![1,2]),vec![0;8],&projection).is_err());
    }
    #[test]
    fn generated_export_dependencies_follow_ordered_aliases_and_real_shadows() {
        let mappings=|value:&str|serde_json::from_str::<engine::assembly_fields::Mappings>(value).unwrap();
        for source in ["input_start_len","joined_modality_mask","arbitrary_generated_field"] {
            let mapping=|aliases:String|mappings(&format!(r#"{{"assembled_input_name_map":{{{aliases}}},"terminal_output_fields":{{"out":"public"}}}}"#));
            let chain=mapping(format!(r#""{source}":"a","a":"out""#));
            assert!(assembled_export_depends_on(&chain,source,Vec::new()));
            let shadow=mapping(format!(r#""{source}":"a","other":"a","a":"out""#));
            assert!(!assembled_export_depends_on(&shadow,source,vec!["other".into()]));
            assert!(assembled_export_depends_on(&shadow,source,Vec::new()));
        }
        let chain=mappings(r#"{"assembled_input_name_map":{"input_start_len":"a","a":"out"},"terminal_output_fields":{"out":"public"}}"#);
        assert!(assembled_export_depends_on(&chain,"input_start_len",Vec::new()));
        let shadow=mappings(r#"{"assembled_input_name_map":{"input_start_len":"a","other":"a","a":"out"},"terminal_output_fields":{"out":"public"}}"#);
        assert!(!assembled_export_depends_on(&shadow,"input_start_len",vec!["other".into()]));
        assert!(assembled_export_depends_on(&shadow,"input_start_len",Vec::new()));
        let captured=mappings(r#"{"assembled_input_name_map":{"input_start_len":"a","a":"out","other":"a"},"terminal_output_fields":{"out":"public"}}"#);
        assert!(assembled_export_depends_on(&captured,"input_start_len",vec!["other".into()]));
        let overwrite=mappings(r#"{"assembled_input_name_map":{"other":"input_start_len","input_start_len":"out"},"terminal_output_fields":{"out":"public"}}"#);
        assert!(!assembled_export_depends_on(&overwrite,"input_start_len",vec!["other".into()]));
    }
    #[test]
    fn raw_parent_export_analysis_tracks_assembled_sources_without_parent_io() {
        let mut config=config();
        config.prompt_hook=None;config.prompt_embedding_field=None;config.prompt_mask_field=None;
        let layout=PromptLayout {input_field:"ids".into(),hash_field:"hashes".into(),fields:vec![]};
        let values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,2]))])]);
        let parse=|value:&str|serde_json::from_str::<engine::assembly_fields::Mappings>(value).unwrap();
        let chain=parse(r#"{"assembled_input_name_map":{"input_start_len":"a","a":"out"},"terminal_output_fields":{"out":"public"}}"#);
        assert!(raw_prompt_exports_parent(&values,&layout,&config,&chain));
        let independent=parse(r#"{"assembled_input_name_map":{"input_start_len":"a","joined_input_ids":"a"},"terminal_output_fields":{"a":"public"}}"#);
        assert!(!raw_prompt_exports_parent(&values,&layout,&config,&independent));
        let removed=parse(r#"{"assembled_input_name_map":{"input_start_len":"a","full_text_ids":"a"},"terminal_output_fields":{"a":"public"}}"#);
        assert!(raw_prompt_exports_parent(&values,&layout,&config,&removed));
        let mut counted=values.clone();counted.insert("modality_count".into(),vec![InputValue::json(json!(0))]);
        let removed=parse(r#"{"assembled_input_name_map":{"input_start_len":"a","modality_count":"a"},"terminal_output_fields":{"a":"public"}}"#);
        assert!(raw_prompt_exports_parent(&counted,&layout,&config,&removed));
        assert!(!raw_prompt_exports_parent(&values,&layout,&config,&engine::assembly_fields::Mappings::default()));
    }
    #[test]
    fn companion_service_receives_semantic_token_array_from_packed_identity() {
        use omni_flow_data_flow_v2::global_param::sequence::identity::IdentityRows;
        let rows:IdentityRows=vec![0,48,65536,u32::MAX as i128].into();
        assert!(serde_json::to_value(&rows).unwrap().is_string());
        let empty=serde_json::Map::new();
        let request=CompanionPlanningRequest {version:1,prompt_ids:rows.as_ref(),
            max_new_tokens:32,page_size:128,group:"invocation",sampling:&empty,extra:&empty};
        let wire=serde_json::to_vec(&request).unwrap();
        let value:Value=serde_json::from_slice(&wire).unwrap();
        let tokens:Vec<u32>=serde_json::from_value(value["prompt_ids"].clone()).unwrap();
        assert_eq!(tokens,vec![0,48,65536,u32::MAX]);
        assert_eq!(value["max_new_tokens"],32);
        assert_eq!(value["page_size"],128);
        // The business ABI keeps its u32 domain; identity hash/sentinel values
        // cannot silently wrap into a different semantic token.
        for invalid in [-1,u32::MAX as i128+1] {
            let request=CompanionPlanningRequest {prompt_ids:&[invalid],..request};
            let value=serde_json::to_value(&request).unwrap();
            assert!(serde_json::from_value::<Vec<u32>>(value["prompt_ids"].clone()).is_err());
        }
    }
    #[test]
    fn activation_controls_preserve_model_columns_and_unknown_inputs() {
        let mut values=Fields::from([("count".into(),vec![InputValue::json(json!(1))]),
            ("model_count".into(),vec![InputValue::json(json!(2))]),
            ("cache_affinity_hints".into(),vec![InputValue::json(json!({"by_role":{}}))]),
            ("upstream_prefill_host".into(),vec![InputValue::json(json!("10.0.0.1"))]),
            ("to_short_prefill".into(),vec![InputValue::json(json!(true))]),
            ("to_long_prefill_text".into(),vec![InputValue::json(json!(true))]),
            ("to_custom_stage".into(),vec![InputValue::json(json!(false))]),
            ("to_model_flag".into(),vec![InputValue::json(json!(true))]),
            ("to_payload".into(),vec![InputValue::json(json!("not_a_gate"))]),
            ("unknown".into(),vec![InputValue::json(json!(3))])]);
        let context=json!({"_omni_activation_count_fields":["count","model_count"]});
        discard_activation_controls(&mut values,context.as_object().unwrap(),|name|name=="model_count" || name=="to_model_flag").unwrap();
        assert!(!values.contains_key("count"));
        assert!(!values.contains_key("to_short_prefill"));
        assert!(!values.contains_key("to_long_prefill_text"));
        assert!(!values.contains_key("to_custom_stage"));
        assert!(values.contains_key("model_count"));
        assert!(values.contains_key("to_model_flag"),"declared model input to_* bool must be preserved");
        assert!(values.contains_key("to_payload"),"non-boolean to_* field must reach strict validation");
        assert!(values.contains_key("unknown"),"unknown data must still reach strict validation");
        let before=values.keys().cloned().collect::<Vec<_>>();
        assert!(discard_activation_controls(&mut values,json!({"_omni_activation_count_fields":["model_count",7]}).as_object().unwrap(),|_|false).is_err());
        assert_eq!(before,values.keys().cloned().collect::<Vec<_>>());
    }
    #[test]
    fn graph_owned_passthrough_preserves_model_fields_and_rejects_invalid_contract_atomically() {
        let mut values=Fields::from([("context".into(),vec![InputValue::json(json!({"scale":2}))]),
            ("model".into(),vec![InputValue::json(json!([1,2]))]),
            ("unknown".into(),vec![InputValue::json(json!(3))])]);
        let before=values.keys().cloned().collect::<Vec<_>>();
        assert!(discard_activation_controls(&mut values,json!({"_omni_activation_count_fields":["context"],
            "_omni_activation_passthrough_fields":[7]}).as_object().unwrap(),|_|false).is_err());
        assert_eq!(before,values.keys().cloned().collect::<Vec<_>>());
        discard_activation_controls(&mut values,json!({"_omni_activation_passthrough_fields":["context","model"]})
            .as_object().unwrap(),|name|name=="model").unwrap();
        assert!(!values.contains_key("context"));
        assert!(values.contains_key("model"));
        assert!(values.contains_key("unknown"));
    }
    #[test]
    fn current_scalar_columns_share_prompt_layout_and_keep_bounded_rows() {
        use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype};
        let scalar=InputField {name:"scalar".into(),dtype:Dtype::I32,post_shape:vec![1]};
        let make=|dtype,shape:Vec<usize>| {
            let spec=TensorSpec::contiguous(dtype,shape);
            let bytes=Arc::new(vec![0;spec.byte_len().unwrap()]);
            CurrentInputs {rows:3,values:Fields::from([("scalar".into(),
                vec![InputValue::Inline {spec,bytes}])]),spans:Default::default()}
        };
        for shape in [vec![3],vec![3,1]] {
            let spec=TensorSpec::contiguous(Dtype::I32,shape.clone());
            assert!(scalar.validate(3,&spec).is_ok());
            assert!(scalar.validate(2,&spec).is_err(),"prompt row count stays exact");
            let graph=make(Dtype::I32,shape.clone());
            for rows in [0,2,3] {
                let (payload,layout)=graph.forward_fields(
                    [Ok(("scalar",Dtype::I32,&[1][..]))],&["scalar".into()],rows).unwrap();
                assert_eq!(layout["scalar"]["rows"],rows);
                if rows==0 {assert!(payload.is_empty());continue;}
                let InputValue::Inline {spec,..}=&payload[layout["scalar"]["segments"][0]["tensor"].as_str().unwrap()]
                    else {panic!("scalar inline owner")};
                let mut expected=shape.clone();expected[0]=rows;
                assert_eq!(spec.shape,expected,"forward keeps caller clipping semantics");
            }
        }
        for (dtype,shape) in [(Dtype::F32,vec![3]),(Dtype::I32,vec![3,2]),
            (Dtype::I32,vec![1]),(Dtype::I32,vec![])] {
            let graph=make(dtype,shape.clone());
            assert!(graph.forward_fields([Ok(("scalar",Dtype::I32,&[1][..]))],
                &["scalar".into()],2).is_err(),"reject dtype/column/short rows: {shape:?}");
        }
        assert!(!input_row_layout_matches(&TensorSpec::contiguous(Dtype::I32,vec![3]),Dtype::I32,&[2]));
        assert!(!input_row_layout_matches(&TensorSpec::contiguous(Dtype::I32,vec![3,1,1]),Dtype::I32,&[1]));
    }
    #[test]
    fn current_direct_inputs_preserve_sparse_offsets_and_bounded_end() {
        use omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan;
        let fields=[
            ("ids",Dtype::I32,&[1usize][..]),
            ("hashes",Dtype::U64,&[1usize][..]),
            ("emb",Dtype::F32,&[2usize][..]),
        ];
        let graph=CurrentInputs {rows:5,values:Fields::from([
            ("ids".into(),vec![InputValue::json(json!([1,2,3,4,5]))]),
            ("hashes".into(),vec![InputValue::json(json!(vec![u64::MAX;5]))]),
            ("emb".into(),vec![matrix(2,2,&[10.,11.,20.,21.]),matrix(1,2,&[30.,31.])]),
        ]),spans:BTreeMap::from([("emb".into(),vec![SequenceSpan {offset:1,rows:2},SequenceSpan {offset:4,rows:1}])])};
        for rows in [2,4,5] {
            let (payload,layout)=graph.forward_fields(fields.iter().copied().map(Ok),&["ids".into(),"emb".into()],rows).unwrap();
            assert!(layout.get("hashes").is_none());
            assert_eq!(layout["ids"]["rows"],rows);
            let key=layout["ids"]["segments"][0]["tensor"].as_str().unwrap();
            let InputValue::Inline {spec,bytes}=&payload[key] else {panic!("inline IDs")};
            let expected=(1..=rows).map(|id|json!([id])).collect::<Vec<_>>();
            assert_eq!(omni_flow_data_flow_v2::sdk::output::tensor_json(spec,bytes).unwrap(),json!(expected));
            let parts=layout["emb"]["segments"].as_array().unwrap();
            assert_eq!(parts.len(),if rows==5 {2}else{1});
            assert_eq!(parts[0]["offset"],1);
            let InputValue::Inline {spec,bytes}=&payload[parts[0]["tensor"].as_str().unwrap()] else {panic!("inline embedding")};
            assert_eq!(spec.shape,vec![(rows-1).min(2),2]);
            assert_eq!(omni_flow_data_flow_v2::sdk::output::tensor_json(spec,bytes).unwrap(),
                if rows==2 {json!([[10.,11.]])}else{json!([[10.,11.],[20.,21.]])});
        }
        let zeros=CurrentInputs {rows:5,values:Fields::new(),spans:BTreeMap::from([("emb".into(),vec![])])};
        let (payload,layout)=zeros.forward_fields(fields.iter().copied().map(Ok),&["emb".into()],5).unwrap();
        assert!(payload.is_empty());assert_eq!(layout["emb"]["segments"],json!([]));
    }
    #[test]
    fn prune_kv_covered_sparse_inputs_drops_covered_and_slices_straddling_segments() {
        use omni_flow_data_flow_v2::global_param::sequence::page_layout::SequenceSpan;
        let fields=[
            ("pos",Dtype::I32,&[1usize][..]),
            ("emb",Dtype::F32,&[2usize][..]),
        ];
        let graph=CurrentInputs {
            rows: 10,
            values: Fields::from([
                ("pos".into(), vec![InputValue::json(json!([0,1,2,3,4,5,6,7,8,9]))]),
                (
                    "emb".into(),
                    vec![
                        matrix(2, 2, &[1., 2., 3., 4.]),
                        matrix(3, 2, &[10., 11., 20., 21., 30., 31.]),
                        matrix(2, 2, &[40., 41., 50., 51.]),
                    ],
                ),
            ]),
            spans: BTreeMap::from([(
                "emb".into(),
                vec![
                    SequenceSpan { offset: 1, rows: 2 },
                    SequenceSpan { offset: 4, rows: 3 },
                    SequenceSpan { offset: 8, rows: 2 },
                ],
            )]),
        };
        let (mut payload, mut layout) = graph
            .forward_fields(fields.iter().copied().map(Ok), &["pos".into(), "emb".into()], 10)
            .unwrap();
        // Prefix covers [0, 5):
        // - segment 0 [1, 3): fully covered -> dropped from payload & layout
        // - segment 1 [4, 7): straddles 5 -> trimmed to [5, 7) with rows [20,21],[30,31]
        // - segment 2 [8, 10): uncovered -> preserved intact
        // - dense field "pos" (not in sparse_inputs) -> untouched
        prune_kv_covered_sparse_inputs(&mut payload, &mut layout, &["emb".into()], &[], 5).unwrap();
        assert_eq!(layout["emb"]["rows"], 10);
        let emb_segs = layout["emb"]["segments"].as_array().unwrap();
        assert_eq!(emb_segs.len(), 2);
        assert_eq!(emb_segs[0]["offset"], 5);
        let k0 = emb_segs[0]["tensor"].as_str().unwrap();
        let InputValue::Inline { spec: s0, bytes: b0 } = &payload[k0] else { panic!() };
        assert_eq!(s0.shape, vec![2, 2]);
        assert_eq!(
            omni_flow_data_flow_v2::sdk::output::tensor_json(s0, b0).unwrap(),
            json!([[20., 21.], [30., 31.]])
        );
        assert_eq!(emb_segs[1]["offset"], 8);
        let k1 = emb_segs[1]["tensor"].as_str().unwrap();
        let InputValue::Inline { spec: s1, bytes: b1 } = &payload[k1] else { panic!() };
        assert_eq!(s1.shape, vec![2, 2]);
        assert_eq!(
            omni_flow_data_flow_v2::sdk::output::tensor_json(s1, b1).unwrap(),
            json!([[40., 41.], [50., 51.]])
        );
        // Dense non-sparse field "pos" stays completely untouched.
        assert_eq!(layout["pos"]["segments"].as_array().unwrap().len(), 1);
        assert_eq!(payload.len(), 3);

        // Prefix covering all rows drops every sparse segment while preserving logical extent.
        prune_kv_covered_sparse_inputs(&mut payload, &mut layout, &["emb".into()], &[], 10).unwrap();
        assert_eq!(layout["emb"]["rows"], 10);
        assert!(layout["emb"]["segments"].as_array().unwrap().is_empty());
        assert_eq!(payload.len(), 1);
    }
    #[test] fn hook_metadata_uses_existing_model_namespace() {
        let mut extra=json!({"request_tag":7,"omni_flow":{"model_flag":true}}).as_object().unwrap().clone();
        let hook=json!({"position_base":[3,4,5]}).as_object().unwrap().clone();
        merge_prompt_metadata(&mut extra,hook.clone()).unwrap();
        assert_eq!(extra["omni_flow"]["position_base"],json!([3,4,5]));
        assert_eq!(extra["omni_flow"]["model_flag"],json!(true));
        assert_eq!(extra["request_tag"],json!(7));
        assert!(!extra.contains_key("position_base"));
        let original=extra.clone();
        assert!(merge_prompt_metadata(&mut extra,hook.clone()).is_err());
        assert_eq!(extra,original);
        let mut invalid=json!({"omni_flow":1}).as_object().unwrap().clone();
        assert!(merge_prompt_metadata(&mut invalid,hook).is_err());
    }
    fn matrix(rows:usize,width:usize,values:&[f32])->InputValue {
        InputValue::Inline {spec:TensorSpec::contiguous(Dtype::F32,vec![rows,width]),
            bytes:Arc::new(values.iter().flat_map(|n|n.to_le_bytes()).collect())}
    }
    fn config()->GenerateServiceConfig {
        serde_json::from_value(json!({"vocab_size":128,"context_len":64,"service":"test","device":"cpu",
            "pp":1,"tp":1,"io_workers":1,"prompt_embedding_field":"emb",
            "prompt_hook":{"controls":[],"prompt_tail_fields":[],"output_fields":["position"],"metadata_fields":[],
                "companions":[{"source":"aux","token_ids":[10],"outputs":[
                    {"name":"layer0","dtype":"f32","post_shape":[2]},
                    {"name":"layer1","dtype":"f32","post_shape":[2]}]}]}})).unwrap()
    }
    fn facet(offset:usize,token:u32)->Fields {
        Fields::from([("modality_emb".into(),vec![matrix(2,1,&[1.,2.])]),
            ("modality_offset".into(),vec![InputValue::json(json!(offset))]),
            ("modality_source_length".into(),vec![InputValue::json(json!(1))]),
            ("pad_token_id".into(),vec![InputValue::json(json!(token))]),
            ("hash_id".into(),vec![InputValue::json(json!(7))])])
    }
    #[test] fn supplied_hook_tail_preserves_strides_and_original_storage() {
        let source=matrix(2,4,&[0.,1.,2.,3.,4.,5.,6.,7.]);
        let InputValue::Inline {mut spec,bytes}=source else {panic!("inline source")};
        spec.strides=vec![4,1];spec.shape=vec![2,2];spec.offset=4;
        let column=InputValue::Inline {spec,bytes};
        let tail=prompt_field_tail(&column,2).unwrap();
        let InputValue::Inline {spec,bytes}=&tail else {panic!("inline tail")};
        let InputValue::Inline {bytes:original,..}=&column else {panic!("inline column")};
        assert!(Arc::ptr_eq(bytes,original));
        assert_eq!(spec.shape,vec![1,2]);
        assert_eq!(omni_native_runtime::task::block_on(input_json(&tail,"field",None)).unwrap(),json!([[5.,6.]]));
        assert!(prompt_field_tail(&column,1).is_err());
        assert!(prompt_field_tail(&column,0).is_err());
    }
    #[test] fn companion_columns_follow_prompt_order_and_sparse_spans() {
        omni_native_runtime::task::block_on(async {
            let mut image=facet(1,10);
            image.insert("aux".into(),vec![matrix(2,4,&[10.,11.,12.,13.,20.,21.,22.,23.])]);
            let groups=vec![facet(3,13),image];
            let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2,13,3]))])]);
            let (rows,spans)=assemble_prompt(&mut values,&groups,&config(),"ids","hashes",None,async {Ok(0)}).await.unwrap();
            assert_eq!(rows,Some(7));
            assert_eq!(spans["layer0"].iter().map(|span|(span.offset,span.rows)).collect::<Vec<_>>(),vec![(1,2)]);
            for (name,expected) in [("layer0",json!([[10.,11.],[20.,21.]])),("layer1",json!([[12.,13.],[22.,23.]]))] {
                assert_eq!(input_json(&values[name][0],name,None).await.unwrap(),expected);
            }
            let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,13,2]))])]);
            let (_,spans)=assemble_prompt(&mut values,&[facet(1,13)],&config(),"ids","hashes",None,async {Ok(0)}).await.unwrap();
            assert!(spans["layer0"].is_empty());assert!(values["layer0"].is_empty());
        });
    }
    #[test] fn packed_companion_rows_retain_their_primary_facet_order() {
        omni_native_runtime::task::block_on(async {
            let mut group=facet(3,10);
            group.insert("modality_emb".into(),vec![matrix(1,1,&[1.]),matrix(1,1,&[2.])]);
            group.insert("modality_offset".into(),vec![InputValue::json(json!([3,1]))]);
            group.insert("aux".into(),vec![matrix(2,4,&[10.,11.,12.,13.,20.,21.,22.,23.])]);
            let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2,10,3]))])]);
            let (_,spans)=assemble_prompt(&mut values,&[group],&config(),"ids","hashes",None,async {Ok(0)}).await.unwrap();
            assert_eq!(spans["layer0"].iter().map(|span|(span.offset,span.rows)).collect::<Vec<_>>(),vec![(1,1),(3,1)]);
            assert_eq!(input_json(&values["layer0"][0],"layer0",None).await.unwrap(),json!([[20.,21.]]));
            assert_eq!(input_json(&values["layer0"][1],"layer0",None).await.unwrap(),json!([[10.,11.]]));
        });
    }
    #[test] fn aligned_companion_selects_facets_containing_visual_tokens_after_text() {
        omni_native_runtime::task::block_on(async {
            for tokens in [vec![9,10],vec![10,9]] {
                let mut group=facet(1,10);
                group.insert("pad_token_id".into(),vec![InputValue::json(json!(tokens))]);
                group.insert("hash_id".into(),vec![InputValue::json(json!([0,7]))]);
                group.insert("aux".into(),vec![matrix(2,4,&[0.,0.,0.,0.,10.,11.,12.,13.])]);
                let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2]))])]);
                let (rows,spans)=assemble_prompt(&mut values,&[group],&config(),"ids","hashes",None,async {Ok(0)}).await.unwrap();
                assert_eq!(rows,Some(4));
                assert_eq!(spans["layer0"].iter().map(|span|(span.offset,span.rows)).collect::<Vec<_>>(),vec![(1,2)]);
                assert_eq!(input_json(&values["layer0"][0],"layer0",None).await.unwrap(),json!([[0.,0.],[10.,11.]]));
                assert_eq!(input_json(&values["layer1"][0],"layer1",None).await.unwrap(),json!([[0.,0.],[12.,13.]]));
            }
            // A wholly textual aligned facet still cannot admit an undeclared companion.
            let mut group=facet(1,10);
            group.insert("pad_token_id".into(),vec![InputValue::json(json!([8,9]))]);
            group.insert("hash_id".into(),vec![InputValue::json(json!([0,0]))]);
            group.insert("aux".into(),vec![matrix(2,4,&[1.;8])]);
            let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2]))])]);
            assert!(assemble_prompt(&mut values,&[group],&config(),"ids","hashes",None,async {panic!("invalid companion must not mutate history")}).await.is_err());
        });
    }
    #[test] fn aligned_packed_companion_preserves_multiple_facet_rows_and_order() {
        omni_native_runtime::task::block_on(async {
            let mut group=facet(3,10);
            group.insert("modality_emb".into(),vec![matrix(2,1,&[0.,1.]),matrix(2,1,&[0.,2.])]);
            group.insert("modality_offset".into(),vec![InputValue::json(json!([3,1]))]);
            group.insert("pad_token_id".into(),vec![InputValue::json(json!([9,10])),InputValue::json(json!([8,10]))]);
            group.insert("hash_id".into(),vec![InputValue::json(json!([0,7])),InputValue::json(json!([0,8]))]);
            group.insert("aux".into(),vec![matrix(4,4,&[0.,0.,0.,0.,10.,11.,12.,13.,0.,0.,0.,0.,20.,21.,22.,23.])]);
            let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2,10,3]))])]);
            let (rows,spans)=assemble_prompt(&mut values,&[group],&config(),"ids","hashes",None,async {Ok(0)}).await.unwrap();
            assert_eq!(rows,Some(7));
            assert_eq!(spans["layer0"].iter().map(|span|(span.offset,span.rows)).collect::<Vec<_>>(),vec![(1,2),(4,2)]);
            assert_eq!(input_json(&values["layer0"][0],"layer0",None).await.unwrap(),json!([[0.,0.],[20.,21.]]));
            assert_eq!(input_json(&values["layer0"][1],"layer0",None).await.unwrap(),json!([[0.,0.],[10.,11.]]));
        });
    }
    #[test] fn companion_validation_precedes_history_mutation() {
        omni_native_runtime::task::block_on(async {
            for aux in [None,Some(matrix(1,4,&[1.,2.,3.,4.])),Some(matrix(2,2,&[1.,2.,3.,4.]))] {
                let mut image=facet(1,10);if let Some(aux)=aux {image.insert("aux".into(),vec![aux]);}
                let mut values=Fields::from([("full_text_ids".into(),vec![InputValue::json(json!([1,10,2]))])]);
                let result=assemble_prompt(&mut values,&[image],&config(),"ids","hashes",None,async {
                    panic!("invalid companion must not touch history")
                }).await;
                assert!(result.is_err());
            }
        });
    }
    #[test] fn inline_projection_preserves_strided_columns_and_checks_bounds() {
        let source=matrix(2,4,&[0.,1.,2.,3.,4.,5.,6.,7.]);
        let value=matrix_slice(&source,1,1,1,2).unwrap();
        let InputValue::Inline {spec,bytes}=value else {panic!("inline projection")};
        assert_eq!(omni_flow_data_flow_v2::sdk::output::tensor_json(&spec,&bytes).unwrap(),json!([[5.,6.]]));
        assert!(matrix_slice(&source,0,2,3,2).is_err());
        assert!(matrix_slice(&source,usize::MAX,1,0,1).is_err());
        let mut spec=TensorSpec::contiguous(Dtype::F32,vec![2,3]);spec.strides=vec![6,2];spec.offset=4;
        let source=InputValue::Inline {spec,bytes:Arc::new((0..12).flat_map(|n|(n as f32).to_le_bytes()).collect())};
        let InputValue::Inline {spec,bytes}=matrix_slice(&source,0,2,1,2).unwrap() else {panic!("inline projection")};
        assert_eq!(omni_flow_data_flow_v2::sdk::output::tensor_json(&spec,&bytes).unwrap(),json!([[3.,5.],[9.,11.]]));
    }
    #[test] fn peer_committed_cursor_and_prompt_tail_stay_aligned_across_peer_epochs() {
        use omni_flow_data_flow_v2::global_param::peer_session::PeerSessionMeta;
        let mut tail_612=serde_json::Map::new();
        tail_612.insert("pos".into(),json!([[611,611,611]]));
        let mut tail_512=serde_json::Map::new();
        tail_512.insert("pos".into(),json!([[511,511,511]]));
        let mut history=BTreeMap::new();
        history.insert("512".into(),tail_512.clone());
        history.insert("612".into(),tail_612.clone());
        let meta=PeerSessionMeta {
            kv_len:612,
            pending_token_id:Some(42),
            pending_token_hash:Some(999),
            prompt_tail_len:612,
            prompt_tail:Some(tail_612.clone()),
            tail_history:history.clone(),
            ..Default::default()
        };
        let committed=committed_from_peer_meta(&meta);
        assert_eq!(committed.kv,612);
        assert_eq!(committed.pending_token,Some((42,999)));
        assert_eq!(
            select_prompt_tail(Some((612,tail_612.clone())),&history,612),
            Some((612,tail_612.clone())),
        );
        assert_eq!(
            select_prompt_tail(Some((612,tail_612)),&history,611),
            Some((512,tail_512)),
        );
    }
}

#[cfg(test)]
mod checkpoint_declaration_tests {
    use super::*;
    use omni_flow_data_flow_v2::{tmp_param::TensorSpec,weight_share::Dtype,
        sdk::checkpoint::{CheckpointRestorePlan,CheckpointWriteField},
        global_param::checkpoint::restore::ComponentKey};

    fn declaration()->CheckpointConfig {
        CheckpointConfig {
            storage:CheckpointRestorePlan {parameter:"state".into(),chain:"sequence".into(),fields:vec![
                CheckpointWriteField {key:ComponentKey {rank:0,field:"rolling_state".into()},
                    resource:"state".into(),component:"state".into(),pool:"cpu".into(),bytes:16,
                    spec:TensorSpec::contiguous(Dtype::F32,vec![4]),partition:None,storage:None,lookahead:0}]},
            fields:vec![
                OutputField {name:"state_output".into(),dtype:Dtype::F32,post_shape:vec![4],producer_ranks:vec![0],server:false},
                OutputField {name:"header".into(),dtype:Dtype::I64,post_shape:vec![2],producer_ranks:vec![0],server:false}],
            names:vec![BTreeMap::from([("state_output".into(),"rolling_state".into()),("header".into(),"__endpoint__".into())]),BTreeMap::new()],
            stride:16,terminal_slots:2,bounded:false,
        }
    }
    #[test]
    fn checkpoint_capture_matches_storage_with_empty_pipeline_participant() {
        let mut config=declaration();config.validate(2).unwrap();
        config.bounded=true;config.validate(2).unwrap();
        config.stride=0;config.validate(2).unwrap();
        // A scalar state is one value per capture row, not an empty buffer.
        // Match the registered storage contract, which permits rank-zero state.
        config.fields[0].post_shape.clear();
        config.storage.fields[0].spec=TensorSpec::contiguous(Dtype::F32,vec![]);
        config.storage.fields[0].bytes=4;
        config.validate(2).unwrap();
        config.fields[0].post_shape=vec![0];
        config.storage.fields[0].spec=TensorSpec::contiguous(Dtype::F32,vec![0]);
        config.storage.fields[0].bytes=0;
        assert!(config.validate(2).is_err());
    }
    #[test]
    fn checkpoint_rejects_incomplete_or_ambiguous_capture_before_allocation() {
        let original=declaration();
        let mut bad=original.clone();bad.fields[0].producer_ranks=vec![1];assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.names[0].remove("header");assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.fields[1].post_shape=vec![1];assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.fields[0].dtype=Dtype::I32;assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.storage.fields[0].bytes=8;assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.storage.fields.push(bad.storage.fields[0].clone());assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.fields.push(bad.fields[0].clone());assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.names[1]=bad.names[0].clone();assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.names[0].insert("state_output".into(),"unregistered".into());assert!(bad.validate(2).is_err());
        let mut bad=original.clone();bad.fields[0].server=true;assert!(bad.validate(2).is_err());
        assert!(original.validate(1).is_err());
    }
}

/// Compute-local dependent request. It has its own MM request and admission
/// lease; the parent owns its join. No graph activation or resource ledger is
/// created here. The native model hook provides business parameters only.
pub(crate) struct Coupling {
    factory:BackendFactory,
    pub cancel:engine::generate::Cancellation,
    planned:StateMutex<Option<CompanionPlan>>,
    request:String,
    session:String,
    child:StateMutex<Option<Companion>>,
    local_dp:Option<Value>,
}
struct Companion {
    request:String,session:String,
    operation:Option<Arc<engine::generate::Operation>>,
    backing:Option<Arc<super::Invocation>>,
    closed:bool,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CompanionPlan {
    input_ids:Vec<u32>,hash_ids:Vec<u32>,prefill_len:usize,max_new_tokens:usize,private_pages:usize,
    sampling:serde_json::Map<String,Value>,primary_extra:serde_json::Map<String,Value>,sibling_extra:serde_json::Map<String,Value>,
}
/// The business service ABI carries semantic token arrays. IdentityRows uses a
/// packed storage encoding, which must not escape into this separate protocol.
#[derive(serde::Serialize)]
struct CompanionPlanningRequest<'a> {
    version:u32,prompt_ids:&'a [i128],max_new_tokens:usize,page_size:usize,
    group:&'a str,sampling:&'a serde_json::Map<String,Value>,extra:&'a serde_json::Map<String,Value>,
}
impl Coupling {
    pub fn cancellation(&self)->Option<engine::generate::Cancellation> {
        (self.factory.companion_hook.is_some() || self.factory.shared_cancel.is_some()).then(||self.cancel.clone())
    }
    pub fn private_outputs(&self)->bool {self.factory.config.private_companion}
    async fn plan_inputs(&self,prompt_ids:&[i128],size:usize,prefix:usize,samples:usize,allocation_samples:usize,
        sampling:&serde_json::Map<String,Value>,extra:&serde_json::Map<String,Value>)->Result<()> {
        let Some(hook)=&self.factory.companion_hook else{return Ok(())};
        if size==0 {return Err(invalid("companion page geometry is empty"));}
        let response=hook.call_in_domain(&serde_json::to_vec(&CompanionPlanningRequest {
            version:1,prompt_ids,
            max_new_tokens:samples,page_size:size,group:&self.request,
            sampling,extra,
        })?).await
            .ok_or_else(||uncertain("companion planning completion lost"))?.map_err(invalid)?;
        let response:Value=serde_json::from_slice(&response)?;
        if response["version"]!=1 {return Err(invalid("unsupported companion planning response"));}
        if let Some(error)=response.get("error") {return Err(invalid(error));}
        let plan=response.get("plan").ok_or_else(||invalid("companion response lacks a plan"))?;
        if plan.is_null(){return Ok(());}
        let plan:CompanionPlan=serde_json::from_value(plan.clone())?;
        if plan.input_ids.is_empty() || plan.input_ids.len()!=plan.hash_ids.len()
            || plan.prefill_len!=plan.input_ids.len() || plan.max_new_tokens!=samples
            || plan.primary_extra.contains_key("omni_flow") || plan.sibling_extra.contains_key("omni_flow") {
            return Err(invalid("invalid companion business plan"));
        }
        let pages=plan.prefill_len.checked_add(samples).ok_or_else(||invalid("companion demand overflow"))?.div_ceil(size);
        let primary=prompt_ids.len().checked_add(allocation_samples)
            .ok_or_else(||invalid("primary demand overflow"))?.div_ceil(size)
            .checked_add(usize::from(prefix%size!=0)).ok_or_else(||invalid("primary COW demand overflow"))?;
        if plan.private_pages!=pages || primary.checked_add(pages).is_none_or(|n|n>self.factory.config.token_page_capacity) {
            return Err(invalid("coupled request exceeds registered token-page capacity"));
        }
        *self.planned.lock_async().await=Some(plan);
        Ok(())
    }
    pub async fn prepare(&self,prepared:&mut Prepared)->Result<()> {
        let Prepared::Scheduled(scheduled)=prepared else{return Ok(())};
        let Some(plan)=self.planned.lock_async().await.take() else{return Ok(())};
        let request=&mut scheduled.request;
        if plan.max_new_tokens!=request.max_new_tokens as usize {return Err(invalid("companion budget changed after preparation"));}
        let (input_field,hash_field)=self.factory.config.identity_fields.clone().unwrap_or_else(||("input_ids".into(),"hash_ids".into()));
        let mut child=self.child.lock_async().await;
        if child.is_some(){return Err(invalid("companion already captured"));}
        if self.cancel.is_cancelled(){return Err(DataFlowError::Cancelled);}
        static NEXT:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(1);
        let identity=format!("{}:companion:{}:{}",request.rid,std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed));
        // Retain identity before admission; any accepted MM mutation is joined
        // by finish, including failures before a generate operation exists.
        *child=Some(Companion {request:identity.clone(),session:identity.clone(),operation:None,backing:None,closed:false});
        self.factory.client.begin_named_request_async(&identity,Some(&identity)).await?;
        let mut factory=self.factory.clone();
        factory.companion_hook=None;factory.prompt_hook=None;factory.business_hook=None;factory.current_coupling=None;
        factory.shared_cancel=Some(self.cancel.clone());factory.config.prompt_hook=None;
        factory.config.private_companion=true;
        // A companion is an invocation-owned scratch computation. Its lifetime
        // must not inherit the parent's cross-activation resource retention.
        factory.config.session_hold=false;
        factory.config.output_content_references.clear();factory.config.prefill_input_export=None;
        factory.config.completion_input_exports.clear();
        factory.config.trigger_token_map.clear();factory.config.allocation_chunk=0;
        factory.config.checkpoints.clear();
        let mut fields=serde_json::Map::new();
        for (name,value) in [(input_field,json!(plan.input_ids)),(hash_field,json!(plan.hash_ids)),
            ("extend_len".into(),json!(plan.prefill_len)),("max_new_tokens".into(),json!(plan.max_new_tokens)),
            ("kv_prefix_len".into(),json!(0)),("sampling_params".into(),json!(plan.sampling)),("input_extra_infos".into(),json!(plan.sibling_extra))] {
            fields.insert(name,Value::Array(vec![value]));
        }
        let mut user_meta=serde_json::Map::new();
        if let Some(local)=&self.local_dp {user_meta.insert("dp_room".into(),local.clone());}
        use engine::graph_service::Factory;
        let start=factory.capture(crate::resources::graph_inputs::Payload::Mapping(crate::resources::graph_inputs::payload_map_from_json(fields)),GraphInvocation {
            request:GraphRequest {session_id:identity.clone(),gc_id:identity.clone()},activation_id:identity,
            config:Default::default(),user_meta},Arc::new(GraphOutput::discarded()))?;
        let entry=child.as_mut().unwrap();entry.backing=Some(start.lifecycle.clone());
        entry.operation=Some(Arc::new(factory.generate_owner.start(start.session,start.request,start.lifecycle)?));
        request.options.as_mut().ok_or_else(||invalid("primary scheduler options absent"))?
            .input_extra_infos.get_or_insert_with(Default::default).extend(plan.primary_extra);
        Ok(())
    }
    pub async fn finish(&self,cancelled:bool)->Result<()> {
        let trace=engine::generate::GenerateTrace::new(&self.request,&self.session,"companion_finish");
        if let Some(trace)=&trace {trace.mark("begin");}
        if cancelled {self.cancel.cancel();}
        let mut state=self.child.lock_async().await;
        let Some(child)=state.as_mut() else{return Ok(())};
        if child.closed{return Ok(())}
        let mut failure=None;
        if let Some(operation)=&child.operation {
            if let Some(trace)=&trace {trace.mark("operation_join_begin");}
            // A timeout can request cancellation but can never prove retirement.
            // Keep the same observer/operation until its physical receipt settles.
            let observing=operation.clone();
            let outcome=match omni_native_runtime::io::observe(async move {observing.join().await},
                Some(std::time::Duration::from_secs(60))).await {
                Ok(Some(outcome))=>outcome,
                Ok(None)=>{
                    if let Some(trace)=&trace {trace.mark("operation_join_timeout");}
                    operation.cancel()?;operation.join().await
                },
                Err(error)=>return Err(uncertain(format!("companion join observation failed: {error}"))),
            };
            if let Some(trace)=&trace {trace.details("operation_join_returned",serde_json::json!({"failed":outcome.is_err()}));}
            if let Err(error)=outcome {
                if error.quarantined{return Err(uncertain(format!("companion drain: {error:?}")));}
                if !self.cancel.is_cancelled() || error.errors.iter().any(|error|!matches!(error.as_ref(),DataFlowError::Cancelled)) {
                    failure=Some(invalid(format!("companion failed: {error:?}")));
                }
            }
        }
        if let Some(trace)=&trace {trace.mark("framework_release_begin");}
        let lease=self.factory.admission.begin_framework_release(&child.session,&child.request).await?;
        if let Some(trace)=&trace {trace.mark("framework_release_returned");}
        if lease.as_ref().is_some_and(|lease|lease.status().poisoned) {return Err(uncertain("companion framework fence poisoned"));}
        // The invocation has dropped its output views, but NativeResources
        // still owns the backend's original mapped grants. Settle those same
        // Tmp fences before asking MM to retire the request, as graph cleanup
        // does. Prepared outputs are CPU allocations; no CUDA stream is used.
        if let Some(request)=self.factory.client.cleanup_named_request_id(&child.request,Some(&child.session))? {
            if let Some(trace)=&trace {trace.mark("tmp_release_begin");}
            self.factory.resources.release_tmp_owned(request,Default::default()).await?;
            if let Some(trace)=&trace {trace.mark("tmp_release_returned");}
        }
        if let Some(trace)=&trace {trace.mark("request_release_begin");}
        self.factory.client.finish_named_request_async(&child.request,Some(&child.session),self.cancel.is_cancelled() || failure.is_some()).await?;
        if let Some(trace)=&trace {trace.mark("request_release_returned");}
        if let Some(lease)=lease {if !self.factory.admission.framework_done_owned(&lease)? {return Err(uncertain("companion framework release incomplete"));}}
        child.closed=true;
        if let Some(trace)=&trace {trace.mark("completed");}
        if let Some(error)=failure {return Err(error);}
        Ok(())
    }
}
