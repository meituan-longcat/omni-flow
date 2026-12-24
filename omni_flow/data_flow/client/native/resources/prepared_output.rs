//! Typed projection of the existing request-owned prepared output allocation.
//! No allocator, completion ledger or request registry is introduced here.
use super::*;
use omni_flow_data_flow_v2::{memory::TensorReadPlan, sdk::output_rows::{self, AuxiliaryNotification, Notification}, weight_share::Dtype};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreparedFieldSpec {
    pub name: String,
    pub allocation_name: String,
    pub spec: TensorSpec,
    pub producer_ranks: Vec<usize>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreparedGroupSpec {
    pub name: String,
    pub fields: Vec<PreparedFieldSpec>,
}
struct Field { name: String, tensor: ResourceTensor }
struct Group {
    request: u64,
    resources: NativeResources,
    fields: Vec<Field>,
    descriptor: Value,
    completed: Mutex<usize>,
    auxiliary: Mutex<BTreeMap<String, usize>>,
    released: std::sync::atomic::AtomicBool,
}
impl Drop for Group {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            for field in &self.fields { field.tensor.view.views.fetch_sub(1, Ordering::AcqRel); }
        }
        if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
            omni_flow_llm_engine::generate::GenerateTrace::output_event("group_released",group_diagnostics(self));
        }
    }
}
fn group_diagnostics(group:&Group)->Value {
    json!({"field_count":group.fields.len(),"truncated":group.fields.len()>16,
        "fields":group.fields.iter().take(16).map(|field|json!({"name":field.name,
            "allocation":field.tensor.output_name,"views":field.tensor.view.views.load(Ordering::Acquire)})).collect::<Vec<_>>()})
}
#[pyclass(name="NativePreparedOutputGroup")]
#[derive(Clone)]
pub(crate) struct PreparedOutputGroup { inner: Arc<Group> }

impl NativeResources {
    /// Allocate using the original batch allocator. All schema validation
    /// precedes IO, and the original request owner retains partial failures.
    pub(crate) async fn prepare_output_groups_owned(&self, request: u64,
        groups: Vec<PreparedGroupSpec>, workers: usize) -> Result<BTreeMap<String, PreparedOutputGroup>> {
        self.check()?;
        if workers == 0 || workers >= 256 { return Err(invalid("prepared output worker count")); }
        let mut group_names = BTreeSet::new();
        let mut allocation_names = BTreeSet::new();
        let mut outputs = Vec::new();
        let batch=self.client.next_id()?;
        for group in &groups {
            if group.name.is_empty() || !group_names.insert(group.name.clone()) || group.fields.is_empty() {
                return Err(invalid("prepared output group names/fields"));
            }
            let mut names = BTreeSet::new();
            let rows = group.fields[0].spec.shape.first().copied().ok_or_else(||invalid("prepared output requires row dimension"))?;
            for field in &group.fields {
                let mut ranks = field.producer_ranks.clone(); ranks.sort_unstable();
                if field.name.is_empty() || field.allocation_name.is_empty() || !names.insert(&field.name)
                    || !allocation_names.insert(&field.allocation_name)
                    || ranks.is_empty() || ranks.iter().any(|rank| *rank >= workers)
                    || ranks.windows(2).any(|r| r[0] == r[1])
                    || field.spec.shape.first() != Some(&rows)
                    || !field.spec.strides.is_empty() || field.spec.offset != 0 {
                    return Err(invalid("prepared output field layout/producers"));
                }
                field.spec.byte_len()?;
                outputs.push(omni_flow_data_flow_v2::sdk::output_batch::Output {
                    request, name: format!("{}:{batch}",field.allocation_name), spec: field.spec.clone(),
                    device: "cpu".into(), participants: ranks.len()+1, producer_ranks: Some(ranks),
                });
            }
        }
        if outputs.is_empty() { return Ok(BTreeMap::new()); }
        let mut tensors = self.create_output_batch_owned(outputs).await?.into_iter();
        let mut result = BTreeMap::new();
        for group in groups {
            let mut allocations = vec![serde_json::Map::new(); workers];
            let mut fields = Vec::new();
            let mut specs = Vec::new();
            for mut field in group.fields {
                let tensor = tensors.next().ok_or_else(||invalid("prepared output allocation coverage"))?;
                field.producer_ranks.sort_unstable();
                if tensor.peer_capabilities.len() != field.producer_ranks.len() {
                    return Err(invalid("prepared output peer capability coverage"));
                }
                for (peer, rank) in field.producer_ranks.into_iter().enumerate() {
                    allocations[rank].insert(field.name.clone(), json!({"capability": tensor.peer_capabilities[peer],
                        "index":tensor.allocation_index, "spec":tensor.view.spec}));
                }
                specs.push(field.spec);
                fields.push(Field { name: field.name, tensor });
            }
            let rows = specs[0].shape[0];
            let descriptor = if rows == 0 { Value::Null } else { json!({"format":"prepared_stream_v1",
                "names": fields.iter().map(|f|&f.name).collect::<Vec<_>>(), "specs":specs,
                "max_rows":rows,"allocations_by_rank":allocations}) };
            for field in &fields { field.tensor.view.views.fetch_add(1, Ordering::AcqRel); }
            let prepared=PreparedOutputGroup {inner: Arc::new(Group {
                request, resources:self.clone(), fields, descriptor, completed:Mutex::new(0), auxiliary:Mutex::new(BTreeMap::new()),
                released: std::sync::atomic::AtomicBool::new(false),
            })};
            if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
                omni_flow_llm_engine::generate::GenerateTrace::output_event("group_created",prepared.diagnostics());
            }
            result.insert(group.name,prepared);
        }
        Ok(result)
    }
}

impl PreparedOutputGroup {
    pub(crate) fn diagnostics(&self)->Value {
        let mut value=group_diagnostics(&self.inner);
        value["group_refs"]=json!(Arc::strong_count(&self.inner));
        value
    }
    pub(crate) fn descriptor(&self) -> &Value { &self.inner.descriptor }
    pub(crate) fn completed(&self) -> Result<usize> {
        self.inner.resources.check()?;
        Ok(*self.inner.completed.lock())
    }
    /// Consume original scheduler notifications after its synchronous CPU/D2H
    /// write boundary. This cursor never substitutes for terminal grant fences.
    pub(crate) fn consume(&self, packets: &[Notification]) -> Result<usize> {
        self.inner.resources.check()?;
        let fields = self.inner.fields.iter().map(|f|(f.name.clone(), f.tensor.view.spec.shape[0])).collect::<Vec<_>>();
        let mut completed = self.inner.completed.lock();
        let range = output_rows::plan(&fields, packets, Some(*completed))?;
        *completed = range.end;
        Ok(range.end)
    }
    /// Auxiliary fields have independent producer frontiers. Cumulative streams
    /// replay the prefix; incremental streams must continue their prior cursor.
    pub(crate) fn consume_auxiliary(&self, name: &str, packets: &[AuxiliaryNotification], cumulative: bool) -> Result<usize> {
        self.inner.resources.check()?;
        let field = self.field(name).ok_or_else(||invalid("unknown prepared auxiliary field"))?;
        let mut cursors = self.inner.auxiliary.lock();
        let previous = cursors.get(name).copied().unwrap_or(0);
        let end = output_rows::plan_auxiliary(name, &field.tensor.view.spec.shape, packets,
            if cumulative {0} else {previous})?;
        cursors.insert(name.to_owned(), previous.max(end));
        Ok(end)
    }
    pub(crate) async fn export_auxiliary_slices(&self, name: &str, packets: &[AuxiliaryNotification]) -> Result<Vec<Value>> {
        self.inner.resources.check()?;
        let field = self.field(name).ok_or_else(||invalid("unknown prepared auxiliary field"))?;
        if packets.is_empty() { return Ok(Vec::new()); }
        let end = output_rows::plan_auxiliary(name, &field.tensor.view.spec.shape, packets, packets[0].start)?;
        if end > self.inner.auxiliary.lock().get(name).copied().unwrap_or(0) {
            return Err(invalid("prepared auxiliary export exceeds consumed rows"));
        }
        let mut result = Vec::with_capacity(packets.len());
        for packet in packets {
            result.push(self.export_field(field, packet.start, packet.shape.clone()).await?);
        }
        Ok(result)
    }
    pub(crate) async fn export_auxiliary_graph(&self,name:&str,packets:&[AuxiliaryNotification],single:bool)->Result<Value> {
        let field=self.field(name).ok_or_else(||invalid("unknown prepared auxiliary field"))?;
        if single && packets.len()!=1 {return Err(invalid("single auxiliary field requires one completed packet"));}
        let sources=self.export_auxiliary_slices(name,packets).await?;
        let values=sources.into_iter().zip(packets).map(|(source,packet)|
            omni_flow_data_flow_v2::sdk::graph_output::tensor(packet.shape.clone(),field.tensor.view.spec.dtype,source)).collect();
        // Both a scalar tensor and a list of tensor chunks are one field's
        // physical graph items; the receiving adapter preserves their shapes.
        Ok(Value::Array(values))
    }
    fn field(&self, name: &str) -> Option<&Field> { self.inner.fields.iter().find(|field|field.name == name) }
    fn check_range(&self, start: usize, count: usize) -> Result<()> {
        if start.checked_add(count).is_none_or(|end|end > *self.inner.completed.lock()) {
            return Err(invalid("prepared output read exceeds consumed completed rows"));
        }
        Ok(())
    }
    pub(crate) async fn read_identity(&self, start: usize, count: usize, name: &str) -> Result<Option<Vec<i128>>> {
        self.inner.resources.check()?;
        let Some(field) = self.field(name) else { return Ok(None) };
        self.check_range(start, count)?;
        let view = &field.tensor.view;
        if view.device.is_some() || view.spec.shape.iter().skip(1).any(|size| *size != 1) {
            return Err(invalid("prepared identity requires one CPU integer per row"));
        }
        let access = view.access.lock_async().await;
        if access.is_none() { return Err(DataFlowError::Stale("prepared output access closed".into())); }
        let address = if let Some(mapping) = &view.mapping {
            unsafe {mapping.pool.lock_async().await.address()}?.checked_add(view.offset as u64).ok_or_else(||invalid("prepared output address overflow"))?
        } else {view.address};
        let plan = unsafe { TensorReadPlan::new(address, view.spec.clone()) }?.window(start, count)?;
        // The owner retains the original mapped grant and published rows are
        // immutable. No GPU address, unjoined DMA or Python tensor is read.
        let bytes = unsafe { plan.read_cpu() };
        decode_integer_rows(view.spec.dtype, &bytes).map(Some)
    }
    /// Capture a terminal/interval checkpoint after all original output
    /// producers have physically closed. Header evidence is checked on every
    /// rank before any global allocation or write is submitted. Live staging
    /// rings use their separate borrowed-row fence and cannot call this method.
    pub(crate) async fn write_checkpoint(&self,request:u64,end:u64,row:usize,
        names:&[BTreeMap<String,String>],
        fields:Vec<omni_flow_data_flow_v2::sdk::checkpoint::CheckpointWriteField>)->Result<Value> {
        self.copy_checkpoint_row(request,end,row,names,fields,true).await
    }
    /// Only the native MM staging consumer may borrow a live row: it retains
    /// the delivered credit until this copy and its publication have completed.
    pub(crate) async fn write_staged_checkpoint(&self,request:u64,end:u64,row:usize,
        names:&[BTreeMap<String,String>],fields:Vec<omni_flow_data_flow_v2::sdk::checkpoint::CheckpointWriteField>)->Result<Value> {
        self.copy_checkpoint_row(request,end,row,names,fields,false).await
    }
    async fn copy_checkpoint_row(&self,request:u64,end:u64,row:usize,names:&[BTreeMap<String,String>],
        fields:Vec<omni_flow_data_flow_v2::sdk::checkpoint::CheckpointWriteField>,join:bool)->Result<Value> {
        let mut readers=self.checkpoint_readers(request,end,row,names,&fields,join).await?;
        let result=omni_flow_data_flow_v2::sdk::checkpoint::write_checkpoint_mapped(
            self.inner.resources.client.clone(),
            Some(self.inner.resources.native_pool_owner()),
            request,
            end,
            fields,
            readers.iter_mut().collect(),
        ).await;
        let mut failure=None;
        for reader in &mut readers {if let Err(error)=reader.join_source().await {failure.get_or_insert(error);}}
        match failure {Some(error)=>Err(error),None=>result}
    }
    pub(crate) async fn validate_checkpoint_endpoints(&self,request:u64,endpoints:&[(usize,usize)],
        names:&[BTreeMap<String,String>],fields:&[omni_flow_data_flow_v2::sdk::checkpoint::CheckpointWriteField])->Result<()> {
        for (end,row) in endpoints {
            // These sources are already physically complete CPU views; dropping
            // validation readers starts no copy and changes no resource owner.
            self.checkpoint_readers(request,*end as u64,*row,names,fields,true).await?;
        }
        Ok(())
    }
    async fn checkpoint_readers(&self,request:u64,end:u64,row:usize,names:&[BTreeMap<String,String>],
        fields:&[omni_flow_data_flow_v2::sdk::checkpoint::CheckpointWriteField],join:bool)
        ->Result<Vec<omni_flow_data_flow_v2::memory::ExternalTensorRead>> {
        self.inner.resources.check()?;
        if end==0 || fields.is_empty() {return Err(invalid("checkpoint requires a positive endpoint and fields"));}
        let mut selected=BTreeMap::new();let mut headers=Vec::new();let mut declared=BTreeSet::new();
        for (rank,names) in names.iter().enumerate() {
            if names.is_empty() {continue;}
            let mut header=None;
            for (output,name) in names {
                if !declared.insert(output) {return Err(invalid("checkpoint output declared more than once"));}
                let field=self.field(output).ok_or_else(||invalid("checkpoint output missing"))?;
                let spec=&field.tensor.view.spec;
                if field.tensor.view.device.is_some() || spec.shape.first().is_none_or(|rows|row>=*rows)
                    || !spec.strides.is_empty() || spec.offset!=0 {
                    return Err(invalid("checkpoint requires a dense admitted CPU row"));
                }
                if name=="__endpoint__" {
                    if header.is_some() || spec.dtype!=Dtype::I64 || spec.shape.len()!=2 || spec.shape[1]!=2 {
                        return Err(invalid("checkpoint endpoint header schema"));
                    }
                    header=Some(field);
                }else if selected.insert((rank as u64,name.clone()),field).is_some() {
                    return Err(invalid("duplicate checkpoint state field"));
                }
            }
            headers.push(header.ok_or_else(||invalid("checkpoint rank lacks completion header"))?);
        }
        if declared.len()!=self.inner.fields.len() || selected.len()!=fields.len() {
            return Err(invalid("checkpoint schema does not cover the original buffers"));
        }
        let mut sources=Vec::new();
        for field in fields {
            let source=selected.remove(&(u64::from(field.key.rank),field.key.field.clone()))
                .ok_or_else(||invalid("checkpoint restore field missing from capture"))?;
            let spec=&source.tensor.view.spec;
            if spec.dtype!=field.spec.dtype || spec.shape[1..]!=field.spec.shape || field.bytes!=field.spec.byte_len()? {
                return Err(invalid("checkpoint capture differs from registered storage"));
            }
            sources.push(source);
        }
        // Join all siblings even when one reports failure. Their original MM
        // owners retain partial allocations; logical errors are never IO fences.
        if join {self.join_producers(request).await?;}
        for header in headers {
            let plan=self.checkpoint_row(header,row).await?;
            let bytes=unsafe {plan.read_cpu()};
            if decode_integer_rows(Dtype::I64,&bytes)?!=[i128::from(end),row as i128] {
                return Err(invalid("checkpoint rank did not complete the exact endpoint"));
            }
        }
        let mut readers=Vec::with_capacity(sources.len());
        for source in sources {
            let plan=self.checkpoint_row(source,row).await?;
            readers.push(unsafe {omni_flow_data_flow_v2::memory::ExternalTensorRead::from_ready(plan,None)}?);
        }
        Ok(readers)
    }
    /// Settle every original output producer, including groups whose accepted
    /// rows were already consumed by a bounded streaming reader.
    pub(crate) async fn join_producers(&self,request:u64)->Result<()> {
        // Resolve only the original batches allocated for this prepared group.
        // Other activations may share the request; they are not terminal here.
        let mut operations=BTreeSet::new();
        {
            let state=self.inner.resources.state.lock();
            for field in &self.inner.fields {
                let name=field.tensor.output_name.as_ref().ok_or_else(||invalid("prepared output has no allocation name"))?;
                let (operation,view)=state.tmp.get(&(request,name.clone()))
                    .and_then(|cell|cell.published.get())
                    .ok_or_else(||DataFlowError::Stale("prepared output lost its original producer".into()))?;
                if !view.upgrade().is_some_and(|view|Arc::ptr_eq(&view,&field.tensor.view)) {
                    return Err(DataFlowError::Stale("prepared output producer identity changed".into()));
                }
                operations.insert(*operation);
            }
        }
        // Completed row snapshots already own their read capabilities. Closing
        // the interface does not need a new local reader for the entire buffer.
        let mut errors=Vec::new();
        for operation in operations {
            if let Err(error)=self.inner.resources.finish_tmp_producers_owned(request,&[operation],&HashMap::new(),false).await {
                errors.push(error.to_string());
            }
        }
        if errors.is_empty(){Ok(())}else{Err(DataFlowError::Quarantined(errors.join("; ")))}
    }
    /// Retire producers and immediately return this group's CPU tmp backing to
    /// the MM pool once all published snapshots have been durably copied out.
    pub(crate) async fn release_outputs(&self, request: u64) -> Result<()> {
        if self.inner.released.load(Ordering::Acquire) {
            return Ok(());
        }
        self.join_producers(request).await?;
        let mut names = Vec::with_capacity(self.inner.fields.len());
        for field in &self.inner.fields {
            let name = field.tensor.output_name.as_ref()
                .ok_or_else(|| invalid("prepared output has no allocation name"))?;
            names.push(name.clone());
        }
        self.inner.resources.release_prepared_group_outputs_owned(request, &names, 1).await?;
        if !self.inner.released.swap(true, Ordering::AcqRel) {
            for field in &self.inner.fields {
                field.tensor.view.views.fetch_sub(1, Ordering::AcqRel);
            }
        }
        Ok(())
    }
    async fn checkpoint_row(&self,field:&Field,row:usize)->Result<TensorReadPlan> {
        let view=&field.tensor.view;
        let access=view.access.lock_async().await;
        if access.is_none() {return Err(DataFlowError::Stale("checkpoint output access closed".into()));}
        let spec=TensorSpec::contiguous(view.spec.dtype,view.spec.shape[1..].to_vec());
        let offset=row.checked_mul(spec.byte_len()?).ok_or_else(||invalid("checkpoint row offset overflow"))?;
        let address=if let Some(mapping)=&view.mapping {
            unsafe {mapping.pool.lock_async().await.address()}?.checked_add(view.offset as u64)
                .ok_or_else(||invalid("checkpoint mapping address overflow"))?
        }else{view.address};
        let address=address.checked_add(offset as u64).ok_or_else(||invalid("checkpoint row address overflow"))?;
        unsafe {TensorReadPlan::new(address,spec)}
    }

    /// Read one completed row from selected CPU output fields for retained
    /// continuation feedback without persisting through history storage.
    pub(crate) async fn read_row_bytes(&self,row:usize,names:&[String])->Result<BTreeMap<String,(TensorSpec,Arc<[u8]>)>> {
        self.inner.resources.check()?;self.check_range(row,1)?;
        let mut out=BTreeMap::new();
        for name in names {
            let Some(field)=self.field(name) else {continue;};
            let plan=self.checkpoint_row(field,row).await?;
            let view_spec=&field.tensor.view.spec;
            let mut shape=vec![1usize];shape.extend_from_slice(&view_spec.shape[1..]);
            let spec=TensorSpec::contiguous(view_spec.dtype,shape);
            let bytes=unsafe {plan.read_cpu()};
            out.insert(name.clone(),(spec,Arc::from(bytes)));
        }
        Ok(out)
    }

    /// Publish a completed subview through the original tmp_param mechanism;
    /// the resulting descriptor contains its canonical immutable binding.
    pub(crate) async fn export_slices(&self,start:usize,count:usize)->Result<BTreeMap<String,Value>> {
        self.inner.resources.check()?;self.check_range(start,count)?;
        let selected=self.inner.fields.iter().collect::<Vec<_>>();
        let sources=self.export_fields(&selected,start,count).await?;
        Ok(selected.into_iter().zip(sources).map(|(field,source)|(field.name.clone(),source)).collect())
    }
    /// One visibility operation per original producer, no per-frame finish.
    pub(crate) async fn export_graph_slices(&self,start:usize,count:usize,names:&[String])->Result<serde_json::Map<String,Value>> {
        self.inner.resources.check()?;self.check_range(start,count)?;
        let mut unique=BTreeSet::new();let mut selected=Vec::new();
        for name in names {
            if !unique.insert(name) {return Err(invalid("duplicate server output field"));}
            selected.push(self.field(name).ok_or_else(||invalid("server output field absent from prepared layout"))?);
        }
        if selected.is_empty(){return Ok(Default::default());}
        let sources=self.export_fields(&selected,start,count).await?;
        Ok(selected.into_iter().zip(sources).map(|(field,source)| {
            let mut shape=field.tensor.view.spec.shape.clone();shape[0]=count;
            (field.name.clone(),json!([omni_flow_data_flow_v2::sdk::graph_output::tensor(shape,field.tensor.view.spec.dtype,source)]))
        }).collect())
    }
    async fn export_field(&self,field:&Field,start:usize,shape:Vec<usize>)->Result<Value> {
        let view=&field.tensor.view;let mut spec=view.spec.clone();
        let row_bytes=spec.shape.iter().skip(1).try_fold(spec.element_bytes(),|n,v|n.checked_mul(*v))
            .ok_or_else(||invalid("prepared output row bytes overflow"))?;
        spec.shape=shape;
        spec.offset=start.checked_mul(row_bytes).and_then(|n|n.checked_add(view.spec.offset))
            .ok_or_else(||invalid("prepared output subview offset overflow"))?;
        let name=field.tensor.output_name.clone().ok_or_else(||invalid("prepared output name missing"))?;
        self.inner.resources.publish_tmp_views_owned(self.inner.request,vec![(name,spec)],None).await?
            .into_iter().next().ok_or_else(||invalid("prepared output publication missing"))
    }
    async fn export_fields(&self,fields:&[&Field],start:usize,count:usize)->Result<Vec<Value>> {
        let views=fields.iter().map(|field| {
            let view=&field.tensor.view;let mut spec=view.spec.clone();
            let row_bytes=spec.shape.iter().skip(1).try_fold(spec.element_bytes(),|n,v|n.checked_mul(*v))
                .ok_or_else(||invalid("prepared output row bytes overflow"))?;
            spec.shape[0]=count;
            spec.offset=start.checked_mul(row_bytes).and_then(|n|n.checked_add(view.spec.offset))
                .ok_or_else(||invalid("prepared output subview offset overflow"))?;
            Ok((field.tensor.output_name.clone().ok_or_else(||invalid("prepared output name missing"))?,spec))
        }).collect::<Result<Vec<_>>>()?;
        self.inner.resources.publish_tmp_views_owned(self.inner.request,views,None).await
    }

}

#[pymethods]
impl PreparedOutputGroup {
    #[getter]
    fn descriptor_json(&self) -> String { self.descriptor().to_string() }
    #[getter]
    fn completed_rows(&self) -> PyResult<usize> { self.completed().map_err(error) }
    fn consume_json(&self, py: Python<'_>, packets_json: &str) -> PyResult<usize> {
        let packets: Vec<Notification> = serde_json::from_str(packets_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||self.consume(&packets)).map_err(error)
    }
    fn read_identity_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        start: usize, count: usize, name: String) -> PyResult<Py<PyAny>> {
        let group = self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {group.read_identity(start,count,&name).await},
            |rows,py|Ok(rows.into_pyobject(py)?.into_any().unbind()), error, ||Ok(()))
    }
    fn export_graph_slices_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        start:usize,count:usize,names:Vec<String>)->PyResult<Py<PyAny>> {
        let group=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {group.export_graph_slices(start,count,&names).await.map(|value|json!(value).to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn consume_auxiliary_json(&self,py:Python<'_>,name:&str,packets_json:&str,cumulative:bool)->PyResult<usize> {
        let packets:Vec<AuxiliaryNotification>=serde_json::from_str(packets_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        py.without_gil(||self.consume_auxiliary(name,&packets,cumulative)).map_err(error)
    }
    fn export_auxiliary_graph_async(&self,py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        name:String,packets_json:String,single:bool)->PyResult<Py<PyAny>> {
        let packets:Vec<AuxiliaryNotification>=serde_json::from_str(&packets_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let group=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {group.export_auxiliary_graph(&name,&packets,single).await.map(|value|value.to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),error,||Ok(()))
    }
    fn export_slices_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        start: usize, count: usize) -> PyResult<Py<PyAny>> {
        let group = self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {group.export_slices(start,count).await.map(|value|json!(value).to_string())},
            |value,py|Ok(value.into_pyobject(py)?.into_any().unbind()), error, ||Ok(()))
    }
}

pub(crate) fn decode_integer_rows(dtype: Dtype, bytes: &[u8]) -> Result<Vec<i128>> {
    macro_rules! decode { ($ty:ty) => {{
        const WIDTH:usize=std::mem::size_of::<$ty>();
        if bytes.len()%WIDTH != 0 { return Err(invalid("prepared identity byte count")); }
        bytes.chunks_exact(WIDTH).map(|row|i128::from(<$ty>::from_ne_bytes(row.try_into().unwrap()))).collect()
    }} }
    Ok(match dtype {
        Dtype::U8=>decode!(u8), Dtype::I8=>decode!(i8), Dtype::U16=>decode!(u16), Dtype::I16=>decode!(i16),
        Dtype::U32=>decode!(u32), Dtype::I32=>decode!(i32), Dtype::U64=>decode!(u64), Dtype::I64=>decode!(i64),
        _=>return Err(invalid("prepared identity field must have integer dtype")),
    })
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_preserves_signed_and_full_unsigned_domains() {
        assert_eq!(decode_integer_rows(Dtype::U64,&u64::MAX.to_ne_bytes()).unwrap(),vec![i128::from(u64::MAX)]);
        assert_eq!(decode_integer_rows(Dtype::I64,&i64::MIN.to_ne_bytes()).unwrap(),vec![i128::from(i64::MIN)]);
        assert_eq!(decode_integer_rows(Dtype::I8,&[255,0,127]).unwrap(),vec![-1,0,127]);
        assert!(decode_integer_rows(Dtype::F32,&[0;4]).is_err());
        assert!(decode_integer_rows(Dtype::U64,&[0;7]).is_err());
    }
}
