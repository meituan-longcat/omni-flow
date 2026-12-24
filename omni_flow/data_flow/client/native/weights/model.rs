//! Native model-pool construction. Physical component pools are mapped during
//! model initialization; their complete same-slot group is admitted only after
//! seal. No component can allocate request pages before that barrier.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::{client::{Client,error},tensor::MappedPool};
use omni_flow_data_flow_v2::{sdk::RpcClient,service::config::{ResourceConfig,PoolStorage},core::layout::{LayoutSpec,LayoutLimits},tmp_param::TensorSpec};
use parking_lot::Mutex;
use pyo3::{prelude::*,exceptions::PyValueError};
use serde::Deserialize;
use serde_json::json;
use omni_flow_data_flow_v2::service::protocol::PoolAttach;
use omni_flow_data_flow_v2::service::models::{ModelRegistrationDeclaration,ModelColdTierDeclaration,ModelComponent,ModelDeclaration,ModelResourceGroup,ModelReplicaMembership,ModelPipelineMembership,ModelParallelStrategy,PageStripe,is_token_page_group,layout_id};
use std::{collections::{BTreeMap,BTreeSet},sync::Arc};
use omni_flow_data_flow_v2::service::models::{WorkspaceRegistration,canonical_workspace_cohort};

#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelConfig {#[serde(default)] data_parallel_rank:Option<u32>,resource:ResourceConfig,#[serde(default)]pipeline:Option<ModelPipelineMembership>,#[serde(default)]replica:Option<ModelReplicaMembership>,#[serde(default="one")]tp_size:u32,#[serde(default)] tiers:Vec<ModelTier>,#[serde(default)] capacity_groups:Vec<String>,
    #[serde(default)]slot_domain:Option<omni_flow_data_flow_v2::service::models::ModelSlotDomain>,
    #[serde(default)]cold_slot_domain:Option<omni_flow_data_flow_v2::service::models::ModelSlotDomain>,
    #[serde(default)]parallel_strategy:Option<ModelParallelStrategy>,
    #[serde(default="enabled")]watermark_enabled:bool,#[serde(default="batch_pages")]watermark_batch_pages:usize}
fn one()->u32 {1}
fn enabled()->bool {true}
fn batch_pages()->usize {32}
use omni_flow_data_flow_v2::service::tiering::CacheTier as ModelTier;
#[derive(Clone,Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentConfig {layout:LayoutSpec,canonical_layout:LayoutSpec,page_count:usize,device:Option<u32>,#[serde(default)] consumer_device:Option<u32>,#[serde(default)] device_kind:omni_flow_data_flow_v2::memory::DeviceKind,#[serde(default)] slot_group:Option<String>,resource_group:ModelResourceGroup,#[serde(default)] page_stripe:Option<PageStripe>}
struct PreparedComponent {input:ComponentConfig,pool:String,component:String,group:String,slots:usize,spec:TensorSpec,bytes:usize,registration:serde_json::Value}
impl PreparedComponent {
    fn into_component(self)->Component {
        let Self {input,pool,component,group,slots,..}=self;
        Component {pool,component,group,device:input.device,
            consumer_device:input.device.map(|device|input.consumer_device.unwrap_or(device)),
            layout:input.layout,canonical_layout:input.canonical_layout,slots,resource_group:input.resource_group,
            page_stripe:input.page_stripe.filter(|s|!s.is_full())}
    }
}
struct Component {pool:String,component:String,group:String,device:Option<u32>,consumer_device:Option<u32>,layout:LayoutSpec,canonical_layout:LayoutSpec,slots:usize,resource_group:ModelResourceGroup,page_stripe:Option<PageStripe>}
struct SharedPadding {receipt:String,grants:Mutex<Vec<(crate::grant::NativeGrant,Option<u32>)>>}
struct State {registration_started:bool,registration_retired:bool,mappings:BTreeMap<String,MappedPool>,padding_fence_failed:bool,padding_counts:Option<BTreeMap<String,usize>>,padding_cohort:Option<Vec<WorkspaceRegistration>>,padding_workspace_id:Option<String>,padding:Option<Arc<SharedPadding>>,admission:Vec<Arc<omni_flow_data_flow_v2::sdk::admission::AdmissionBinding>>,components:BTreeMap<String,Component>,pending:BTreeSet<String>,sealing:bool,sealed:bool,retiring:bool}
#[derive(Clone)]
#[pyclass(name="ModelPools")]
pub struct ModelPools {client:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,config:ModelConfig,request:u64,state:Arc<Mutex<State>>,operations:Arc<omni_native_runtime::io::StateMutex<()>>}
#[pyclass(name="ModelTensor")]
pub struct ModelTensor {mapped:MappedPool,spec:TensorSpec,pool:String,component:String,pages:usize}
impl ModelPools {
    pub(crate) fn owns_client(&self,client:&Arc<RpcClient>)->bool {Arc::ptr_eq(&self.client,client)}
    pub(crate) async fn close_scope_owned(&self,streams:BTreeMap<u32,u64>)->omni_flow_data_flow_v2::types::Result<()> {
        close_model_scope(self.client.clone(),self.request,self.state.clone(),self.operations.clone(),streams).await?;
        self.state.lock().admission.clear();Ok(())
    }
}
impl ModelTensor {
    pub(crate) fn mapping_owned(&self)->MappedPool {self.mapped.clone()}
}
pub(crate) fn model_pools(client:&Client,config:&str)->PyResult<ModelPools> {from_client(client.inner.clone(),client.completions.clone(),config).map_err(error)}
pub(crate) fn from_client(client:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,config:&str)->omni_flow_data_flow_v2::types::Result<ModelPools> {
    let config:ModelConfig=serde_json::from_str(config).map_err(|e|native_invalid(e.to_string()))?;
    if [&config.resource.name,&config.resource.parameter,&config.resource.revision,&config.resource.schema,&config.resource.layout].iter().any(|s|s.is_empty()) {
        return Err(native_invalid("model resource needs explicit checkpoint identity, schema and layout"));
    }
    if config.tp_size==0 || config.tp_size>64 || config.tiers.len()>8 || !(1..=128).contains(&config.watermark_batch_pages)
        || config.tiers.iter().any(|tier|tier.validate().is_err()) {
        return Err(native_invalid("invalid model CPU/SSD tier geometry or watermark"));
    }
    if !config.tiers.is_empty() && !matches!(config.tiers[0].storage,PoolStorage::Host) {
        return Err(native_invalid("canonical offload requires a CPU first tier"));
    }
    if let Some(pipeline)=&config.pipeline {
        pipeline.validate(config.replica.as_ref().ok_or_else(||native_invalid("pipeline requires replica membership"))?,config.tp_size)?;
    } else if let Some(replica)=&config.replica {replica.validate(config.tp_size,0)?;}
    if let Some(strategy)=&config.parallel_strategy {
        strategy.validate_against(config.tp_size,config.data_parallel_rank,config.pipeline.as_ref())?;
    }
    if let Some(domain)=&config.slot_domain {domain.validate(config.tp_size,config.pipeline.as_ref().map_or(1,|pipeline|pipeline.stages.len()))?;}
    if let Some(cold) = &config.cold_slot_domain {
        let hot = config.slot_domain.as_ref()
            .ok_or_else(|| native_invalid("cold placement requires the original physical slot domain"))?;
        let stages = config.pipeline.as_ref().map_or(1, |pipeline| pipeline.stages.len());
        let width = cold.0.len() / stages;
        cold.validate(width as u32, stages)?;
        if width % config.tp_size as usize != 0 ||
            hot.0.chunks_exact(config.tp_size as usize).zip(cold.0.chunks_exact(width))
                .any(|(domain, engine)| domain.iter().any(|member| !engine.iter().any(|peer|
                    (peer.mm_endpoint.as_str(), peer.mm_epoch, peer.device) ==
                    (member.mm_endpoint.as_str(), member.mm_epoch, member.device)))) {
            return Err(native_invalid("cold placement must contain every physical slot member"));
        }
    }
    Ok(ModelPools {client:client.clone(),completions,config,request:client.next_request_id()?,operations:Arc::new(omni_native_runtime::io::StateMutex::new(())),state:Arc::new(Mutex::new(State {registration_started:false,registration_retired:false,mappings:BTreeMap::new(),padding_fence_failed:false,padding_counts:None,padding_cohort:None,padding_workspace_id:None,padding:None,admission:Vec::new(),components:BTreeMap::new(),pending:BTreeSet::new(),sealing:false,sealed:false,retiring:false}))})
}
fn key(value:&impl serde::Serialize)->omni_flow_data_flow_v2::types::Result<String> {
    let bytes=serde_json::to_vec(value).map_err(|e|native_invalid(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().as_str()[..24].to_string())
}
impl ModelPools {
    // Identical immutable declarations can race during cold-start backing setup.
    // Only explicit registration/binding-in-progress replies are replayable; transport
    // failures and geometry mismatches retain their original error semantics.
    fn scoped_key(&self,value:&impl serde::Serialize)->omni_flow_data_flow_v2::types::Result<String> {
        let identity=key(value)?;
        omni_flow_data_flow_v2::service::models::model_pool_scope_key(&identity,self.config.data_parallel_rank,self.config.slot_domain.as_ref())
    }
    fn load_scope(&self)->Option<omni_flow_data_flow_v2::memory::PoolLoadScope> {
        self.config.data_parallel_rank.map(|index|omni_flow_data_flow_v2::memory::PoolLoadScope::DataParallel {index})
    }
    async fn register(&self, registration:serde_json::Value)->omni_flow_data_flow_v2::types::Result<()> {
        {
            let deadline=std::time::Instant::now()+std::time::Duration::from_secs(60);
            // Once an RPC can be submitted, its effect may be unknown after a
            // transport error. Only a never-submitted local factory may skip
            // retirement; attempted registrations keep the original scope.
            self.state.lock().registration_started=true;
            loop {
                match self.client.call_async(registration.clone()).await {
                    Err(omni_flow_data_flow_v2::DataFlowError::Busy(reason))
                        if matches!(reason.strip_prefix("resource busy: ").unwrap_or(&reason),"resource registration in progress"|"pool registration in progress"|"model group binding")
                            && std::time::Instant::now()<deadline=>
                        omni_native_runtime::io::sleep(std::time::Duration::from_millis(10)).await?,
                    result=>{result?;return Ok(());}
                }
            }
        }
    }
    fn registration_declaration(&self,state:&State,rank:u32)->omni_flow_data_flow_v2::types::Result<ModelRegistrationDeclaration> {
        if !state.pending.is_empty() {return Err(native_invalid("model component registration is incomplete"));}
        self.registration_from_components(&state.components,rank)
    }
    fn registration_from_components(&self,source:&BTreeMap<String,Component>,rank:u32)->omni_flow_data_flow_v2::types::Result<ModelRegistrationDeclaration> {
        Ok(ModelRegistrationDeclaration {
            slot_domain:self.config.slot_domain.clone(),
            parallel_strategy:self.config.parallel_strategy.clone(),
            coverage:self.declaration(source,rank)?,
            cold_tiers:self.cold_declarations(source,rank)?,
            mm_socket:self.client.socket().to_str().ok_or_else(||native_invalid("MM socket must be UTF-8"))?.into(),
            mm_endpoint:self.client.endpoint()?.into(),mm_epoch:self.client.owner()?.epoch,data_parallel_rank:self.config.data_parallel_rank,
            replica:self.config.replica.clone(),pipeline:self.config.pipeline.clone(),
            components:source.values().map(|c|ModelComponent {
                component:c.component.clone(),pool:c.pool.clone(),device:c.device,layout:c.layout.clone(),
                slots:c.slots,slot_group:Some(c.group.clone()),resource_group:c.resource_group.clone(),
                page_stripe:c.page_stripe,
            }).collect(),
        })
    }
    fn cold_declarations(&self,source:&BTreeMap<String,Component>,rank:u32)->omni_flow_data_flow_v2::types::Result<Vec<ModelColdTierDeclaration>> {
        if rank!=0 || self.config.tiers.is_empty()
            || !source.values().any(|c|is_token_page_group(&c.resource_group)) {return Ok(Vec::new());}
        let declaration=self.declaration(source,rank)?;
        let canonical=layout_id(&declaration.family,&declaration.canonical_component_layouts)?;
        let resource=&self.config.resource;
        let logical = key(&(&resource.parameter, &resource.revision, &resource.schema, &canonical))?;
        let physical = omni_flow_data_flow_v2::service::models::model_pool_scope_key(
            &logical, None, self.config.cold_slot_domain.as_ref())?;
        let root = format!("mt-{physical}");
        let mut total_canonical_page_bytes:u64=0;
        for c in source.values().filter(|c|is_token_page_group(&c.resource_group)) {
            let bytes=c.canonical_layout.compile(omni_flow_data_flow_v2::service::models::layout_limits())
                .map_err(|e|native_invalid(e.to_string()))?.bytes();
            total_canonical_page_bytes=total_canonical_page_bytes
                .checked_add(u64::try_from(bytes).map_err(|_|native_invalid("canonical page byte overflow"))?)
                .ok_or_else(||native_invalid("canonical tier page byte overflow"))?;
        }
        self.config.tiers.iter().enumerate().map(|(index,tier)| {
            let group=if index==0 {root.clone()} else {format!("mt-{}",key(&(&root,index,&tier.storage))?)};
            let mut count=None;let mut components=Vec::new();
            for c in source.values().filter(|c|is_token_page_group(&c.resource_group)) {
                let page_size=usize::try_from(c.layout.tensor.page_size).map_err(|_|native_invalid("page size"))?;
                let prefix=usize::try_from(c.layout.tensor.dummy_prefix_rows).map_err(|_|native_invalid("dummy prefix"))?/page_size;
                let slots=tier.slots_for_capacity(c.slots-prefix,total_canonical_page_bytes)?;
                if count.is_some_and(|old|old!=slots) {return Err(native_invalid("canonical tier components require equal page capacity"));}
                count=Some(slots);
                components.push(ModelComponent {component:c.component.clone(),
                    pool:format!("mt-{}",key(&(&group,&c.component,slots))?),device:None,
                    layout:c.canonical_layout.clone(),slots,slot_group:Some(group.clone()),resource_group:c.resource_group.clone(),
                    page_stripe:None});
            }
            // Source keys identify DP-specific physical pools. Cold backing is
            // shared: its wire order must follow canonical component labels,
            // not the independently hashed pool order of each DP domain.
            components.sort_by(|a,b|a.component.cmp(&b.component));
            Ok(ModelColdTierDeclaration {storage:tier.storage.clone(),high_percent:tier.high_percent,low_percent:tier.low_percent,
                watermark_enabled:self.config.watermark_enabled,batch_pages:self.config.watermark_batch_pages,components})
        }).collect()
    }
    fn declaration(&self,source:&BTreeMap<String,Component>,rank:u32)->omni_flow_data_flow_v2::types::Result<ModelDeclaration> {
        if rank>=self.config.tp_size || source.is_empty() {return Err(native_invalid("complete model components and valid TP rank required"));}
        let component_layouts: BTreeMap<_,_>=source.values().map(|c|(c.component.clone(),c.layout.clone())).collect();
        if component_layouts.len()!=source.len() {return Err(native_invalid("duplicate logical model component"));}
        Ok(ModelDeclaration {rank,tp_size:self.config.tp_size,parameter:self.config.resource.parameter.clone(),revision:self.config.resource.revision.clone(),schema:self.config.resource.schema.clone(),
            family:self.config.resource.layout.clone(),layout:layout_id(&self.config.resource.layout,&component_layouts)?,component_layouts,
            canonical_component_layouts:source.values().map(|c|(c.component.clone(),c.canonical_layout.clone())).collect()})
    }
}
#[pymethods]
impl ModelPools {
    #[pyo3(signature=(rank=0))]
    fn declaration_json(&self,rank:u32)->PyResult<String> {self.client.owner().map_err(error)?;serde_json::to_string(&self.registration_declaration(&self.state.lock(),rank).map_err(error)?).map_err(|e|PyValueError::new_err(e.to_string()))}
    /// Pure startup declaration. No registration, mapping or slot authority is
    /// created; callers gather these immutable rows before managed registration.
    #[pyo3(signature=(component_configs_json,rank=0))]
    fn plan_declaration_json(&self,py:Python<'_>,component_configs_json:&str,rank:u32)->PyResult<String> {
        py.without_gil(|| {
            self.client.owner()?;
            let inputs:Vec<ComponentConfig>=serde_json::from_str(component_configs_json).map_err(native_invalid)?;
            if inputs.is_empty() || inputs.len()>omni_flow_data_flow_v2::service::models::MAX_MODEL_COMPONENTS {
                return Err(native_invalid("model declaration component bound"));
            }
            let mut components=BTreeMap::new();
            for input in inputs {for prepared in self.prepare_named_components(input)? {
                let component=prepared.into_component();
                if components.insert(component.pool.clone(),component).is_some() {
                    return Err(native_invalid("duplicate planned model component"));
                }
                if components.len()>omni_flow_data_flow_v2::service::models::MAX_MODEL_COMPONENTS {
                    return Err(native_invalid("model declaration component bound"));
                }
            }}
            serde_json::to_string(&self.registration_from_components(&components,rank)?).map_err(native_invalid)
        }).map_err(error)
    }
    /// One-time placement registration uses this model's original MM scope.
    #[pyo3(signature=(deployment_json,rank=0))]
    fn register_management(&self,py:Python<'_>,deployment_json:&str,rank:u32)->PyResult<String> {
        py.without_gil(||omni_native_runtime::task::block_on(self.register_management_owned(deployment_json,rank))).map_err(error)
    }
    #[pyo3(signature=(deployment_json,event_loop,port,rank=0))]
    fn register_management_async(&self,py:Python<'_>,deployment_json:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,rank:u32)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.register_management_owned(&deployment_json,rank).await},
            |value,py|value.into_py_any(py),error,||Ok(()))
    }
    fn freeze_management(&self,py:Python<'_>,deployment_id:String)->PyResult<String> {
        py.without_gil(||omni_native_runtime::task::block_on(self.freeze_management_owned(deployment_id))).map_err(error)
    }
    fn freeze_management_async(&self,py:Python<'_>,deployment_id:String,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.freeze_management_owned(deployment_id).await},
            |value,py|value.into_py_any(py),error,||Ok(()))
    }
    fn add_component(&self,py:Python<'_>,config_json:&str)->PyResult<ModelTensor> {
        let input:ComponentConfig=serde_json::from_str(config_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if input.layout.sub_axes.iter().any(|axis|axis.len()!=1) {return Err(PyValueError::new_err("use add_named_components for multiple sub-names"));}
        Ok(self.add_named_components(py,config_json)?.remove(0))
    }
    /// Each labelled sub-name has its own actual contiguous physical pool.
    /// All declarations share one registration batch and the later aligned seal.
    fn add_named_components(&self,py:Python<'_>,config_json:&str)->PyResult<Vec<ModelTensor>> {py.without_gil(||omni_native_runtime::task::block_on(self.add_named_components_owned(config_json))).map_err(error)}
    /// Called after the model has declared all layer/k/v component tensors.
    /// Mapping earlier is permitted; request allocation was blocked in MM.
    #[pyo3(signature=(rank=0,coverage_json=None))]
    fn seal(&self,py:Python<'_>,rank:u32,coverage_json:Option<&str>)->PyResult<String> {py.without_gil(||omni_native_runtime::task::block_on(self.seal_owned(rank,coverage_json))).map_err(error)}
    /// Startup-only completion: join the actual local initialization streams,
    /// then vote through the original registration scope (never a new owner).
    #[pyo3(signature=(streams_json="{}"))]
    fn activate(&self,py:Python<'_>,streams_json:&str)->PyResult<bool> {
        py.without_gil(||omni_native_runtime::task::block_on(self.activate_owned(streams_json))).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,streams_json="{}"))]
    fn activate_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,streams_json:&str)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();let streams=streams_json.to_owned();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.activate_owned(&streams).await},|value,py|value.into_py_any(py),error,||Ok(()))
    }
    /// Join the domain's startup workspace. All members reserve together;
    /// each imports only its own physical shard and retains its actual fence.
    fn workspace_scope_json(&self)->PyResult<String> {
        let owner=self.client.owner().map_err(error)?;let state=self.state.lock();
        if !state.sealed || state.retiring {return Err(PyValueError::new_err("workspace requires sealed live registration"));}
        serde_json::to_string(&WorkspaceRegistration {owner,request:self.request,pools:state.components.keys().cloned().collect()})
            .map_err(|error|PyValueError::new_err(error.to_string()))
    }
    #[pyo3(signature=(counts_json=None,cohort_json=None))]
    fn reserve_padding(&self,py:Python<'_>,counts_json:Option<&str>,cohort_json:Option<&str>)->PyResult<String> {py.without_gil(||omni_native_runtime::task::block_on(self.reserve_padding_owned(counts_json,cohort_json))).map_err(error)}
        fn add_component_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,config_json:&str)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let input:ComponentConfig=serde_json::from_str(config_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if input.layout.sub_axes.iter().any(|axis|axis.len()!=1) {return Err(PyValueError::new_err("use add_named_components for multiple sub-names"));}
        let owner=self.clone();let config_json=config_json.to_owned();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.add_named_components_owned(&config_json).await.map(|mut values|values.remove(0))},
            |value,py|value.into_py_any(py),error,||Ok(()))
    }
    fn add_named_components_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,config_json:&str)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();let config_json=config_json.to_owned();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.add_named_components_owned(&config_json).await},|values,py|values.into_py_any(py),error,||Ok(()))
    }
    /// Import tensors from the startup owner's existing mapping operations.
    /// Expected pool identities are compiled locally, never taken from the grant.
    /// This does not register backing, bind admission, or allocate request slots.
    fn import_named_components_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        config_json:String,capabilities_json:String)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_component_mappings(&config_json,Some(&capabilities_json)).await},
            |values,py|values.into_py_any(py),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,rank=0,coverage_json=None))]
    fn seal_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,rank:u32,coverage_json:Option<&str>)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();let coverage_json=coverage_json.map(str::to_owned);
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.seal_owned(rank,coverage_json.as_deref()).await},|values,py|values.into_py_any(py),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,counts_json=None,cohort_json=None))]
    fn reserve_padding_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,counts_json:Option<&str>,cohort_json:Option<&str>)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();let counts_json=counts_json.map(str::to_owned);let cohort_json=cohort_json.map(str::to_owned);
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.reserve_padding_owned(counts_json.as_deref(),cohort_json.as_deref()).await},|values,py|values.into_py_any(py),error,||Ok(()))
    }
        fn retire_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.retire_owned().await},|values,py|values.into_py_any(py),error,||Ok(()))
    }
    /// Explicit unregister, unlike close/owner exit. The caller first retires
    /// its ModelTensor handles and drops actual tensor aliases. False means
    /// backing/fences are still owned; keep this handle/client and retry.
    fn retire(&self,py:Python<'_>)->PyResult<bool> {py.without_gil(||omni_native_runtime::task::block_on(self.retire_owned())).map_err(error)}
    #[pyo3(signature=(streams_json="{}"))]
    fn close(&self,py:Python<'_>,streams_json:&str)->PyResult<()> {
        let streams=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||omni_native_runtime::task::block_on(close_model_scope(self.client.clone(),self.request,self.state.clone(),self.operations.clone(),streams))).map_err(error)?;
        self.state.lock().admission.clear();Ok(())
    }
    #[pyo3(signature=(event_loop,port,streams_json="{}"))]
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,streams_json:&str)->PyResult<Py<PyAny>> {
        let streams=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let client=self.client.clone();let request=self.request;let state=self.state.clone();let gate=self.operations.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {close_model_scope(client,request,state.clone(),gate,streams).await?;state.lock().admission.clear();Ok(())},|(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(streams_json="{}"))]
    fn submit_close(&self,py:Python<'_>,streams_json:&str)->PyResult<Py<PyAny>> {
        let streams=serde_json::from_str(streams_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let client=self.client.clone();let request=self.request;let state=self.state.clone();let gate=self.operations.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,
            async move {close_model_scope(client,request,state.clone(),gate,streams).await?;state.lock().admission.clear();Ok(())},|(),py|Ok(py.None()),error)
    }

}
#[pymethods]
impl ModelTensor {
    #[getter] fn pool(&self)->&str {&self.pool}
    #[getter] fn component(&self)->&str {&self.component}
    #[getter] fn page_count(&self)->usize {self.pages}
    #[getter] fn spec_json(&self)->String {serde_json::to_string(&self.spec).unwrap()}
    fn dlpack(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let mut spec=self.spec.clone();
        if matches!(spec.dtype,omni_flow_data_flow_v2::weight_share::Dtype::Float8E4m3fn|omni_flow_data_flow_v2::weight_share::Dtype::Float8E5m2) {spec.dtype=omni_flow_data_flow_v2::weight_share::Dtype::U8;}
        self.mapped.dlpack(py,&serde_json::to_string(&spec).unwrap())
    }
    fn close(&self,py:Python<'_>)->PyResult<()> {self.mapped.close(py)}
    fn retire(&self,py:Python<'_>)->PyResult<()> {self.mapped.retire(py)}
    fn retire_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {self.mapped.retire_async(py,event_loop,port)}
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {self.mapped.close_async(py,event_loop,port)}
}

async fn close_model_scope(client:Arc<RpcClient>,request:u64,state:Arc<Mutex<State>>,gate:Arc<omni_native_runtime::io::StateMutex<()>>,streams:BTreeMap<u32,u64>)->omni_flow_data_flow_v2::types::Result<()> {
    let _guard=gate.lock_async().await;
    // Delegated mappings belong to the startup owner's request, so releasing
    // this rank's own request cannot close them. Join each original operation.
    let imported=!state.lock().registration_started;
    drain_component_mappings(&state,imported).await?;
    finish_model_padding(state.clone(),&streams).await?;
    let owner=client.owner()?;
    let pools={let state=state.lock();state.padding_counts.as_ref().map(|counts|counts.keys().cloned().collect::<Vec<_>>())};
    if let Some(pools)=pools {
        let workspace_id=state.lock().padding_workspace_id.clone();
        loop {
            let receipt=client.call_async(json!({"method":"release_model_workspace","owner":owner,"request":request,
                "pools":pools,"wait_ms":1000,"workspace_id":workspace_id})).await?;
            match receipt["released"].as_bool() {
                Some(true)=>break,
                Some(false)=>continue,
                None=>return Err(native_invalid("workspace release receipt")),
            }
        }
        state.lock().padding_counts=None;
    }
    client.call_async(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":request}})).await?;
    Ok(())
}

fn native_invalid(value:impl ToString)->omni_flow_data_flow_v2::DataFlowError {omni_flow_data_flow_v2::DataFlowError::Invalid(value.to_string())}
impl ModelPools {
    async fn freeze_management_owned(&self,deployment_id:String)->omni_flow_data_flow_v2::types::Result<String> {
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(60);
        loop {
            self.client.owner()?;
            let result=self.client.call_async(json!({"method":"freeze_management_deployment","deployment_id":deployment_id})).await;
            match result {
                Ok(value) if value["phase"]=="active"=>return Ok(value.to_string()),
                Ok(_)=>{},
                Err(omni_flow_data_flow_v2::DataFlowError::Busy(reason))
                    if reason.contains("management awaits local registrations")=>{},
                Err(error)=>return Err(error),
            }
            if std::time::Instant::now()>=deadline {
                return Err(omni_flow_data_flow_v2::DataFlowError::Busy("management startup deadline exceeded".into()));
            }
            omni_native_runtime::io::sleep(std::time::Duration::from_millis(10)).await?;
        }
    }
    async fn register_management_owned(&self,deployment_json:&str,rank:u32)->omni_flow_data_flow_v2::types::Result<String> {
        let _operation=self.operations.lock_async().await;
        let member={
            let state=self.state.lock();
            if state.retiring || !state.sealed || !state.pending.is_empty() || state.sealing {
                return Err(native_invalid("management registration requires sealed live model"));
            }
            self.registration_declaration(&state,rank)?
        };
        let deployment:omni_flow_data_flow_v2::service::models::ModelDeploymentDeclaration=
            serde_json::from_str(deployment_json).map_err(|error|native_invalid(error.to_string()))?;
        self.client.call_async(json!({"method":"register_management_member","owner":self.client.owner()?,
            "request":self.request,"member":member,"deployment":deployment})).await.map(|value|value.to_string())
    }
    /// Pure declaration preparation: reject geometry/tensor errors before any
    /// registry mutation, native mapping or resource ownership is acquired.
    fn prepare_named_components(&self,input:ComponentConfig)->omni_flow_data_flow_v2::types::Result<Vec<PreparedComponent>> {
        input.layout.compile(omni_flow_data_flow_v2::service::models::layout_limits()).map_err(|e|native_invalid(e.to_string()))?;
        if input.canonical_layout.sub_axes!=input.layout.sub_axes {return Err(native_invalid("canonical sub-name declaration differs"));}
        if !matches!(input.layout.codec,omni_flow_data_flow_v2::core::layout::Codec::L1Block {} | omni_flow_data_flow_v2::core::layout::Codec::OpaqueBlock {}) {
            return Err(native_invalid("mapped model tensors require contiguous block layout"));
        }
        if let Some(domain)=&self.config.slot_domain {
            let endpoint=self.client.endpoint()?;let epoch=self.client.owner()?.epoch;
            if !domain.0.iter().any(|member|member.mm_endpoint==endpoint && member.mm_epoch==epoch
                && (input.device.is_none() || member.device==input.device)) {
                return Err(native_invalid("model component is outside its frozen physical slot domain"));
            }
        }
        let mut names=vec![Vec::new()];
        for axis in &input.layout.sub_axes {
            if names.len().checked_mul(axis.len()).is_none_or(|n|n>64) {return Err(native_invalid("named model component batch exceeds 64"));}
            names=names.into_iter().flat_map(|prefix|axis.iter().map(move |name| {let mut row=prefix.clone();row.push(name.clone());row})).collect();
        }
        let mut prepared=Vec::new();
        for name in names {
        let mut input=input.clone();input.layout.sub_axes=name.iter().map(|s|vec![s.clone()]).collect();input.canonical_layout.sub_axes=input.layout.sub_axes.clone();
        let layout=input.layout.compile(LayoutLimits {max_atoms:65536,max_shards:64,max_page_bytes:1<<30,max_copy_steps:1<<30,max_batch_pages:65536,max_batch_bytes:1<<34})
            .map_err(|e|native_invalid(e.to_string()))?;
        input.canonical_layout.compile(omni_flow_data_flow_v2::service::models::layout_limits()).map_err(|e|native_invalid(e.to_string()))?;
        if input.canonical_layout.sub_axes!=input.layout.sub_axes || input.canonical_layout.tensor!=input.layout.tensor {return Err(native_invalid("canonical model tensor schema/component differs"));}
        // One model tensor is one labelled sub-component. Multi-component
        // callers submit each descriptor, then receive one aligned group.
        if input.layout.sub_axes.iter().any(|axis|axis.len()!=1) {return Err(native_invalid("model pool declaration must identify one sub-component per tensor"));}
        if let Some(stripe) = &input.page_stripe {
            stripe.validate().map_err(|e| native_invalid(e.to_string()))?;
        }
        let normalized_stripe = input.page_stripe.filter(|s| !s.is_full());
        let component=serde_json::to_string(&input.layout.sub_axes.iter().map(|axis|&axis[0]).collect::<Vec<_>>()).unwrap();
        let identity = if let Some(stripe) = normalized_stripe {
            self.scoped_key(&(&self.config.resource,&component,input.device,&input.layout,stripe))?
        } else {
            self.scoped_key(&(&self.config.resource,&component,input.device,&input.layout))?
        };
        let identity=if let Some(pipeline)=&self.config.pipeline {key(&(identity,pipeline))?}else{identity};
        let pool=format!("m-{identity}");
        // Components with a common kernel slot table explicitly share a group.
        // Independent state/window pools retain the same model resource owner.
        if input.resource_group.group_id.is_empty() || input.resource_group.group_id.len()>128 {
            return Err(native_invalid("resource group identity must be nonempty and bounded"));
        }
        let group=if input.resource_group.same_slots {
            let resource=&input.resource_group;
            // Logical slot identity belongs to the DP resource domain; distinct
            // page stripes own disjoint page subsets and allocate independently
            // while all layers in the same stripe remain slot-aligned.
            if let Some(stripe) = normalized_stripe {
                format!("md-{}",self.scoped_key(&(&self.config.resource,&self.config.replica,
                    &resource.group_id,&resource.kind,stripe))?)
            } else {
                format!("md-{}",self.scoped_key(&(&self.config.resource,&self.config.replica,
                    &resource.group_id,&resource.kind))?)
            }
        } else {
            if input.slot_group.as_ref().is_some_and(|name|name.is_empty() || name.len()>128) {
                return Err(native_invalid("model slot group must be nonempty and bounded"));
            }
            // Independent physical planes still declare their own coordinate
            // domain; no request is allowed to combine them by inferred names.
            format!("model-plane-{}",self.scoped_key(&(&self.config.resource,input.device,
                &input.layout.slice_axes,&input.layout.codec,&input.slot_group,&self.config.pipeline,normalized_stripe))?)
        };
        let page_size=usize::try_from(input.layout.tensor.page_size).map_err(|_|native_invalid("page size"))?;
        let dummy=usize::try_from(input.layout.tensor.dummy_prefix_rows).map_err(|_|native_invalid("dummy prefix"))?;
        if dummy%page_size!=0 || input.page_count==0 {return Err(native_invalid("model dummy prefix must contain complete pages"));}
        let prefix=dummy/page_size;
        let slots=input.page_count.checked_add(prefix).ok_or_else(||native_invalid("model capacity overflow"))?;
        let bytes=usize::try_from(layout.bytes()).map_err(|_|native_invalid("model page bytes"))?;
            let storage=match input.device {Some(ordinal)=>json!(PoolStorage::device(ordinal, input.device_kind)),None=>json!(PoolStorage::Host)};
            let registration=json!({"config":{"name":pool,"slots":slots,"page_bytes":bytes,"reserved_prefix_slots":prefix,"storage":storage},"domain":"global","aligned_group":group,"load_scope":self.load_scope()});
            let physical_page_size=usize::try_from(layout.physical_token_rows())
                .map_err(|_|native_invalid("physical token page size"))?;
            let rows=slots.checked_mul(physical_page_size).ok_or_else(||native_invalid("model rows overflow"))?;
            let mut shape=vec![rows];
            shape.extend(input.layout.tensor.mid_shape.iter().map(|d|*d as usize));
            shape.extend(input.layout.slice_axes.iter().map(Vec::len));
            shape.extend(input.layout.tensor.post_shape.iter().map(|d|*d as usize));
            let dtype=match input.layout.tensor.dtype {
                omni_flow_data_flow_v2::core::layout::DType::F8E4m3fn=>omni_flow_data_flow_v2::weight_share::Dtype::Float8E4m3fn,
                omni_flow_data_flow_v2::core::layout::DType::F8E5m2=>omni_flow_data_flow_v2::weight_share::Dtype::Float8E5m2,
                other=>serde_json::from_value(serde_json::to_value(other).unwrap()).map_err(|e|native_invalid(format!("unsupported model tensor dtype: {e}")))?,
            };
            let spec=TensorSpec {dtype,shape,strides:vec![],offset:0};
            let bytes=slots.checked_mul(bytes).ok_or_else(||native_invalid("model backing size overflow"))?;
            spec.validate(bytes)?;
            prepared.push(PreparedComponent {input,pool,component,group,slots,spec,bytes,registration});
        }
        if prepared.len()>64 {return Err(native_invalid("named component registration including tiers exceeds 64 pools; use bounded named batches before one seal"));}
        Ok(prepared)
    }
    pub(crate) async fn add_named_components_owned(&self,config_json:&str)->omni_flow_data_flow_v2::types::Result<Vec<ModelTensor>> {
        self.prepare_component_mappings(config_json,None).await
    }
    async fn prepare_component_mappings(&self,config_json:&str,capabilities_json:Option<&str>)->omni_flow_data_flow_v2::types::Result<Vec<ModelTensor>> {
        let _operation=self.operations.lock_async().await;
        let owner=self.client.owner()?;
        let input:ComponentConfig=serde_json::from_str(config_json).map_err(native_invalid)?;
        let prepared=self.prepare_named_components(input)?;
        // Preflight the entire batch before consuming any one-shot export.
        let mut imports=if let Some(raw)=capabilities_json {
            let capabilities:Vec<PoolAttach>=serde_json::from_str(raw).map_err(native_invalid)?;
            if capabilities.len()!=prepared.len() {return Err(native_invalid("planned mapping capability count"));}
            let mut by_pool=BTreeMap::new();let mut operations=BTreeSet::new();
            for capability in capabilities {
                if capability.owner.epoch!=owner.epoch || capability.owner.id==0 || capability.request==0 || capability.operation==0
                    || !prepared.iter().any(|p|p.pool==capability.pool)
                    || !operations.insert((capability.owner.id,capability.request,capability.operation)) {
                    return Err(native_invalid("planned mapping capability identity"));
                }
                if by_pool.insert(capability.pool.clone(),capability).is_some() {return Err(native_invalid("duplicate planned mapping pool"));}
            }
            Some(by_pool)
        } else {None};
        {
            let mut state=self.state.lock();
            if state.sealed || state.sealing || state.retiring {return Err(native_invalid("model component registration is sealed or retiring"));}
            if (imports.is_some() && state.registration_started)
                || (imports.is_none() && !state.registration_started && !state.components.is_empty()) {
                return Err(native_invalid("model backing registration and delegated imports cannot be mixed"));
            }
            if prepared.iter().any(|p|state.components.contains_key(&p.pool) || state.pending.contains(&p.pool) || state.mappings.contains_key(&p.pool)) {return Err(native_invalid("model component already declared by this owner"));}
            for value in &prepared {state.pending.insert(value.pool.clone());}
        }
        let result=(async {
            if imports.is_none() {
                let pools:Vec<_>=prepared.iter().map(|p|p.registration.clone()).collect();
                self.register(json!({"method":"register","request":{"owner":owner,"request":self.request,"resources":[],
                    "pools":pools,"capacity_groups":self.config.capacity_groups}})).await?;
            }
            let mut tensors=Vec::new();
            for value in &prepared {
            let PreparedComponent {input,pool,component,spec,bytes,..}=value;
            let ordinal=input.consumer_device.or(input.device).unwrap_or(0);
            let mapped=if let Some(capabilities)=&mut imports {
                let attach=capabilities.remove(pool).ok_or_else(||native_invalid("missing planned mapping pool"))?;
                crate::tensor::attach_pool_owned(self.client.clone(),attach,ordinal).await?
            } else {
                let operation=self.client.next_operation_id(self.request)?;
                crate::tensor::map_pool_owned(self.client.clone(),self.request,operation,pool.clone(),ordinal).await?
            };
            // Preserve every imported mapping before another fallible await.
            // Until components are installed, it is unpublished and drainable.
            self.state.lock().mappings.insert(pool.clone(),mapped.clone());
            if mapped.bytes_owned().await?!=*bytes {
                return Err(native_invalid("model mapped backing differs from declared geometry"));
            }
            tensors.push(ModelTensor {mapped,spec:spec.clone(),pool:pool.clone(),component:component.clone(),pages:input.page_count});
            }Ok(tensors)
        }).await;
        let result=match result {
            Err(failure)=>match drain_component_mappings(&self.state,false).await {
                Ok(())=>Err(failure),
                Err(cleanup)=>Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(format!(
                    "model component preparation failed: {failure}; imported mapping drain failed: {cleanup}"))),
            },
            success=>success,
        };
        let mut state=self.state.lock();
        if result.is_ok() && imports.is_none() {
            state.admission.push(self.client.bind_admission_pools(prepared.iter().map(|p|(true,p.pool.clone()))));
        }
        for value in prepared {
            state.pending.remove(&value.pool);
            if result.is_ok() {let component=value.into_component();state.components.insert(component.pool.clone(),component);}
        }
        result

    }
    pub(crate) async fn seal_owned(&self,rank:u32,coverage_json:Option<&str>)->omni_flow_data_flow_v2::types::Result<String> {
        let _operation=self.operations.lock_async().await;
        self.client.owner()?;
        let (resource,groups,components,canonical_pools,cold_tiers,domain)={
            let mut state=self.state.lock();
            if state.retiring {return Err(native_invalid("model registration retiring"));}
            if state.sealing || !state.pending.is_empty() {return Err(native_invalid("component registration is still in progress"));}
            if state.components.is_empty() {return Err(native_invalid("empty model component group"));}
            if !state.registration_started {return Err(native_invalid("imported backing is registered by its original startup owner"));}
            if self.config.pipeline.is_none() {if let Some(replica)=&self.config.replica {replica.validate(self.config.tp_size,rank)?;}}
            let registration=self.registration_declaration(&state,rank)?;
            let declaration=registration.coverage.clone();
            let mut resource=self.config.resource.clone();resource.components=state.components.values().map(|c|c.component.clone()).collect::<BTreeSet<_>>().into_iter().collect();
            resource.component_layouts=declaration.component_layouts.clone();resource.layout=declaration.layout.clone();
            resource.name=format!("model-resource-{}",key(&(&resource.parameter,&resource.revision,&resource.schema,&resource.layout))?);
            let registrations=match coverage_json {
                None if self.config.tp_size==1 && self.config.pipeline.is_none()=>vec![registration.clone()],
                None=>return Err(native_invalid("DP model seal requires complete all-rank declarations")),
                Some(value)=>{
                    let rows:Vec<serde_json::Value>=serde_json::from_str(value).map_err(|e|native_invalid(e.to_string()))?;
                    if rows.len()>64 {return Err(native_invalid("TP declaration bound"));}
                    rows.into_iter().map(|row|match row {serde_json::Value::String(s)=>serde_json::from_str(&s),value=>serde_json::from_value(value)}).collect::<std::result::Result<Vec<ModelRegistrationDeclaration>,_>>().map_err(|e|native_invalid(e.to_string()))?
                }
            };
            let coverage=registration.validate_domain(&registrations)?;
            coverage.validate(&resource)?;
            resource.layout_coverage=Some(coverage);
            let mut groups=BTreeMap::<String,Vec<String>>::new();
            for member in &registrations {
                for component in &member.components {
                    groups.entry(component.slot_group.clone().ok_or_else(||native_invalid("registered slot domain"))?)
                        .or_default().push(component.pool.clone());
                }
            }
            let components=state.components.values().map(|c| {
                let mut row = json!({"component":c.component,"pool":c.pool,"device":c.device,"layout":c.layout,"slots":c.slots,"slot_group":c.group,"resource_group":c.resource_group});
                if let Some(stripe) = c.page_stripe {
                    row["page_stripe"] = json!(stripe);
                }
                row
            }).collect::<Vec<_>>();
            let mut canonical_pools=Vec::new();let mut cold_tiers=Vec::new();
            for tier in &registration.cold_tiers {
                for c in &tier.components {
                    let bytes=c.layout.compile(omni_flow_data_flow_v2::service::models::layout_limits())
                        .map_err(|e|native_invalid(e.to_string()))?.bytes();
                    canonical_pools.push(json!({"config":{"name":c.pool,"slots":c.slots,"page_bytes":bytes,"storage":tier.storage},
                        "domain":"global","aligned_group":c.slot_group,"load_scope":{"kind":"shared"}}));
                    groups.entry(c.slot_group.clone().ok_or_else(||native_invalid("cold slot group"))?).or_default().push(c.pool.clone());
                }
                cold_tiers.push(tier.policy());
            }
            state.sealing=true;(resource,groups,components,canonical_pools,cold_tiers,registrations)
        };
        let result=(async {
            let owner=self.client.owner()?;
            for pools in canonical_pools.chunks(64) {
                self.register(json!({"method":"register","request":{"owner":owner,"request":self.request,"resources":[],
                    "pools":pools,"capacity_groups":self.config.capacity_groups}})).await?;
            }
            let registration=json!({"method":"register","request":{"owner":owner,"request":self.request,"resources":[resource],"pools":[],"capacity_groups":self.config.capacity_groups}});
            self.register(registration).await?;
            for (name,pools) in groups {self.register(json!({"method":"register_aligned_group","request":{"owner":owner,"request":self.request,"name":name,"pools":pools}})).await?;}
            let manifest_rank=self.config.pipeline.as_ref().map_or(rank,|pipeline|pipeline.rank(rank));
            let mut manifest=json!({"resource":resource,"components":components,"rank":manifest_rank,"cold_tiers":cold_tiers});
            if let Some(domain)=&self.config.slot_domain {manifest["slot_domain"]=serde_json::to_value(domain).map_err(native_invalid)?;}
            if let Some(strategy)=&self.config.parallel_strategy {manifest["parallel_strategy"]=serde_json::to_value(strategy).map_err(native_invalid)?;}
            if let Some(dp)=self.config.data_parallel_rank {manifest["data_parallel_rank"]=json!(dp);}
            if let Some(pipeline)=&self.config.pipeline {manifest["pipeline"]=serde_json::to_value(pipeline).map_err(native_invalid)?;}
            if let Some(replica)=&self.config.replica {manifest["replica"]=serde_json::to_value(replica).map_err(native_invalid)?;}
            self.client.call_async(json!({"method":"register_model","owner":owner,"request":self.request,"manifest":manifest,"domain":domain})).await?;
            Ok::<_,omni_flow_data_flow_v2::types::DataFlowError>(manifest)
        }).await;
        let mut state=self.state.lock();state.sealing=false;state.sealed=result.is_ok();
        result.map(|v|v.to_string())

    }
    pub(crate) async fn activate_owned(&self,streams_json:&str)->omni_flow_data_flow_v2::types::Result<bool> {
        let streams:BTreeMap<u32,u64>=serde_json::from_str(streams_json).map_err(native_invalid)?;
        let _guard=self.operations.lock_async().await;
        let (pools,mappings)={let state=self.state.lock();
            if state.retiring || !state.sealed {return Err(native_invalid("activation requires sealed live model"));}
            (state.components.keys().cloned().collect::<Vec<_>>(),state.mappings.values().cloned().collect::<Vec<_>>())};
        for mapping in mappings {mapping.wait_model_completion(&streams).await?;}
        let result=self.client.call_async(json!({"method":"activate_model","owner":self.client.owner()?,
            "request":self.request,"pools":pools})).await?;
        result["active"].as_bool().ok_or_else(||native_invalid("model activation receipt"))
    }
    pub(crate) async fn reserve_padding_owned(&self,counts_json:Option<&str>,cohort_json:Option<&str>)->omni_flow_data_flow_v2::types::Result<String> {
        let cohort:Option<Vec<WorkspaceRegistration>>=cohort_json.map(serde_json::from_str).transpose()
            .map_err(native_invalid)?.map(canonical_workspace_cohort).transpose()?;
        let requested:Option<BTreeMap<String,usize>>=counts_json.map(serde_json::from_str).transpose()
            .map_err(|e|native_invalid(e.to_string()))?;
        let _guard=self.operations.lock_async().await;
        let (counts,devices)={let state=self.state.lock();
            if state.retiring || !state.sealed {return Err(native_invalid("padding reservation requires sealed, live model"));}
            let counts=requested.unwrap_or_else(||state.components.keys().map(|pool|(pool.clone(),1)).collect());
            if counts.len()!=state.components.len() || state.components.keys().any(|pool|!counts.contains_key(pool))
                || counts.values().any(|count|*count==0 || *count>256) {
                return Err(native_invalid("padding counts must cover every registered component with bounded positive capacity"));
            }
            let mut group_counts=BTreeMap::new();
            for component in state.components.values() {
                if group_counts.insert(&component.group,counts[&component.pool]).is_some_and(|old|old!=counts[&component.pool]) {
                    return Err(native_invalid("padding counts must agree within each slot_group"));
                }
            }
            if let Some(padding)=&state.padding {
                if state.padding_counts.as_ref()!=Some(&counts) || state.padding_cohort!=cohort {return Err(native_invalid("padding reservation geometry cannot change"));}
                return Ok(padding.receipt.clone());
            }
            (counts,state.components.values().map(|component|(component.pool.clone(),component.consumer_device)).collect::<BTreeMap<_,_>>())
        };
        let owner=self.client.owner()?;
        let receipt=loop {
            let receipt=self.client.call_async(json!({"method":"model_workspace","owner":owner,"request":self.request,
                "counts":counts,"wait_ms":1000,"cohort":cohort})).await?;
            match receipt["ready"].as_bool() {
                Some(true)=>break receipt,
                Some(false)=>continue,
                None=>return Err(native_invalid("workspace readiness receipt")),
            }
        };
        let workspace_id=receipt["workspace_id"].as_str().ok_or_else(||native_invalid("workspace identity receipt"))?.to_owned();
        let capabilities=receipt["capabilities"].as_array().ok_or_else(||native_invalid("workspace capabilities"))?;
        if capabilities.len()!=devices.len() {return Err(native_invalid("workspace capability coverage"));}
        let padding=Arc::new(SharedPadding {receipt:json!({"components":receipt["components"]}).to_string(),grants:Mutex::new(Vec::new())});
        {let mut state=self.state.lock();state.padding_counts=Some(counts);state.padding_cohort=cohort;state.padding_workspace_id=Some(workspace_id);state.padding=Some(padding.clone());}
        let attached=async {
            let mut selected=BTreeSet::new();
            for capability in capabilities {
                let pool=capability["pool"].as_str().ok_or_else(||native_invalid("workspace capability pool"))?;
                let device=*devices.get(pool).ok_or_else(||native_invalid("workspace capability outside local pools"))?;
                if !selected.insert(pool) {return Err(native_invalid("duplicate workspace capability"));}
                let mut value=capability.clone();value.as_object_mut().unwrap().remove("pool");
                let attach=serde_json::from_value(value).map_err(native_invalid)?;
                let backend=crate::grant::attach_backend_async(self.client.socket(),&attach,device.unwrap_or(0),device.is_none(),false).await?;
                let grant=crate::grant::from_backend_owned(self.client.clone(),self.completions.clone(),backend,device.unwrap_or(0),device.is_none(),false);
                // Retain an accepted physical import before authorization can
                // fail. The normal close path joins every retained grant.
                padding.grants.lock().push((grant.clone(),device));
                grant.authorize_native().map_err(native_invalid)?;
            }
            Ok::<_,omni_flow_data_flow_v2::DataFlowError>(())
        }.await;
        if let Err(error)=attached {
            self.state.lock().retiring=true;
            return Err(error);
        }
        Ok(padding.receipt.clone())
    }
    pub(crate) async fn retire_owned(&self)->omni_flow_data_flow_v2::types::Result<bool> {
        let _operation=self.operations.lock_async().await;
        match self.retire_registration_owned().await {
            Ok(())=>Ok(true),
            Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))=>Ok(false),
            Err(failure)=>Err(failure),
        }
    }
    async fn retire_registration_owned(&self)->omni_flow_data_flow_v2::types::Result<()> {
        {let state=self.state.lock();
            if state.registration_retired {return Ok(());}
            if !state.registration_started && !state.components.is_empty() {
                return Err(native_invalid("imported backing is retired by its original startup owner"));
            }
        }

        {let mut state=self.state.lock();if state.sealing || !state.pending.is_empty() {return Err(native_invalid("model registration in progress"));}state.retiring=true;}
        // Explicit unregister cannot bypass an earlier unconfirmed mapping
        // close. Keep the original owner until its completion is observed.
        drain_component_mappings(&self.state,false).await?;
        {let mut state=self.state.lock();
            if !state.registration_started {state.registration_retired=true;return Ok(());}
        }
        let owner=self.client.owner()?;
        match self.client.call_async(json!({"method":"retire_registration","owner":owner,"request":self.request})).await {
            Ok(value) if value.get("retired").and_then(serde_json::Value::as_bool)==Some(true)=>{{let mut state=self.state.lock();state.admission.clear();state.registration_retired=true;}Ok(())},
            Ok(_)=>Err(native_invalid("registration retirement reply unconfirmed")),
            Err(value)=>Err(value),
        }

    }
}

/// Batch failure closes only unpublished imports. Explicit delegated-model
/// close also joins installed mappings, with real tensor aliases still fenced.
async fn drain_component_mappings(state:&Arc<Mutex<State>>,include_installed:bool)->omni_flow_data_flow_v2::types::Result<()> {
    let mappings={let state=state.lock();state.mappings.iter()
        .filter(|(pool,_)|include_installed || !state.components.contains_key(*pool))
        .map(|(pool,mapping)|(pool.clone(),mapping.clone())).collect::<Vec<_>>()};
    let mut failure=None;
    for (pool,mapping) in mappings {
        match mapping.close_native(false).await {
            Ok(())=>{state.lock().mappings.remove(&pool);},
            Err(error)=>{if failure.is_none() {failure=Some(error);}},
        }
    }
    if let Some(error)=failure {state.lock().retiring=true;return Err(error);}
    Ok(())
}

async fn finish_model_padding(state:Arc<Mutex<State>>,streams:&BTreeMap<u32,u64>)->omni_flow_data_flow_v2::types::Result<()> {
    let (padding,mappings)={let mut state=state.lock();state.retiring=true;
        if state.padding_fence_failed {return Err(omni_flow_data_flow_v2::DataFlowError::Quarantined("model padding completion previously failed; native owner retained".into()));}
        (state.padding.clone(),state.mappings.values().cloned().collect::<Vec<_>>())};
    if let Some(padding)=padding {
        for mapping in mappings {
            if let Err(failure)=mapping.wait_model_completion(&streams).await {
                state.lock().padding_fence_failed=true;
                return Err(failure);
            }
        }
        let grants=padding.grants.lock().clone();
        let mut failure=None;
        for (grant,device) in grants {
            if let Err(error)=grant.retire_retained(device.is_none(),device.and_then(|ordinal|streams.get(&ordinal).copied()).unwrap_or(0)).await {
                if failure.is_none() {failure=Some(native_invalid(error));}
            }
        }
        if let Some(error)=failure {state.lock().padding_fence_failed=true;return Err(error);}
        state.lock().padding=None;
    }
    Ok(())
}
