//! Startup-bound model tensor planes. These are numerical objects, not MM
//! capabilities. All per-request placement authorization stays on the original
//! typed request under its same numerical scope/borrow.
use super::*;
use omni_flow_data_flow_v2::tmp_param::TensorSpec;
use pyo3::types::PySlice;
use std::collections::BTreeMap;

/// Current engine indices, projected independently for each declared storage
/// group. Target and auxiliary recurrent pools may use different row indices;
/// a single target slot must never be reused as an auxiliary authorization.
pub(crate) type NumericalStateSlots = BTreeMap<String, usize>;

#[derive(Clone,Copy)]
enum Storage {State,Window{tokens:usize,page_size:usize}}
#[derive(Clone,PartialEq,Eq,Hash)]
enum PreflightStorage {State,Window{tokens:usize,page_size:usize}}
#[derive(Clone)]
struct PreflightGroup {
    group:String,
    storage:PreflightStorage,
    min_rows:usize,
}
struct Plane {
    name:String,
    group:String,
    tensor:Py<PyAny>,
    spec:TensorSpec,
    ordinal:Option<u32>,
    storage:Storage,
    base_ptr:u64,
    row_bytes:usize,
    row_stride_bytes:usize,
    packed_offset:usize,
    snapshot_bytes:usize,
}

/// Immutable numerical binding. It contains no request/resource map, producer,
/// access wrapper, copy plan or completion ledger. Startup supplies actual
/// planes and explicit independent storage semantics, never model identities.
#[pyclass(name="NativeNumericalLayout",frozen)]
pub(crate) struct NativeNumericalLayout {
    pid:u32,
    planes:Vec<Plane>,
    preflight_groups:Vec<PreflightGroup>,
    unique_ordinals:Vec<Option<u32>>,
    can_d2d_pack:bool,
    total_packed_bytes:usize,
    ring_pool:Arc<parking_lot::Mutex<Vec<(u32,u64,usize,Py<PyAny>)>>>,
}

#[pymethods]
impl NativeNumericalLayout {
    /// Each declaration is (field, resource_group, optional(window,page_size),
    /// actual_tensor). None denotes one recurrent state per physical row.
    #[new]
    #[pyo3(signature=(planes,stream=None))]
    fn new(py:Python<'_>,planes:Vec<(String,String,Option<(usize,usize)>,Py<PyAny>)>,stream:Option<u64>)->PyResult<Self> {
        if planes.len()>4096 {return Err(PyValueError::new_err("numerical checkpoint plane count exceeds bound"));}
        let mut names=HashSet::new();let mut result=Vec::with_capacity(planes.len());
        let mut can_d2d_pack = !planes.is_empty();
        let mut packed_cursor: usize = 0;
        let mut unique_ordinals: Vec<Option<u32>> = Vec::new();
        let mut preflight_index: std::collections::HashMap<(String, PreflightStorage), usize> = std::collections::HashMap::new();
        let mut preflight_groups: Vec<PreflightGroup> = Vec::new();
        for (name,group,window,tensor) in planes {
            if name.is_empty() || group.is_empty() || !names.insert(name.clone()) {
                return Err(PyValueError::new_err("numerical checkpoint fields/groups must be nonempty and unique"));
            }
            // Reuse the real Tensor parser: no second dtype/stride/neg/conj or
            // pointer-width validator. This captures metadata only; no IO is
            // initialized and no grant or source reservation is created.
            let parsed=crate::grant::TensorCopy::capture(py,tensor.clone_ref(py),stream,false)?;
            let spec=parsed.pending_spec()?.clone();
            if spec.shape.is_empty() || spec.shape[0]==0 {
                return Err(PyValueError::new_err("numerical checkpoint requires a nonempty row plane"));
            }
            let ordinal=if stream.is_some() {Some(tensor.bind(py).getattr("device")?.getattr("index")?.extract::<u32>()?)}else{None};
            let storage=match window {
                Some((tokens,page_size)) if tokens!=0 && page_size!=0=>Storage::Window{tokens,page_size},
                Some(_)=>return Err(PyValueError::new_err("window checkpoint requires positive window/page sizes")),
                None=>Storage::State,
            };
            if !unique_ordinals.contains(&ordinal) {
                unique_ordinals.push(ordinal);
            }
            let pf_storage = match storage {
                Storage::State => PreflightStorage::State,
                Storage::Window { tokens, page_size } => PreflightStorage::Window { tokens, page_size },
            };
            let rows0 = spec.shape[0];
            if let Some(&idx) = preflight_index.get(&(group.clone(), pf_storage.clone())) {
                preflight_groups[idx].min_rows = preflight_groups[idx].min_rows.min(rows0);
            } else {
                let idx = preflight_groups.len();
                preflight_index.insert((group.clone(), pf_storage.clone()), idx);
                preflight_groups.push(PreflightGroup { group: group.clone(), storage: pf_storage, min_rows: rows0 });
            }
            let row_spec = TensorSpec::contiguous(spec.dtype, spec.shape[1..].to_vec());
            let row_bytes = row_spec.byte_len().map_err(crate::client::error)?;
            let elem_bytes = spec.dtype.bytes() as usize;
            let strides: Vec<usize> = tensor.bind(py).call_method0("stride")?.extract()?;
            let base_ptr: u64 = tensor.bind(py).call_method0("data_ptr")?.extract()?;
            let mut tail_contiguous = strides.len() == spec.shape.len();
            if tail_contiguous {
                let mut expected_stride = 1usize;
                for axis in (1..spec.shape.len()).rev() {
                    if spec.shape[axis] > 1 && strides[axis] != expected_stride {
                        tail_contiguous = false;
                        break;
                    }
                    expected_stride = expected_stride.saturating_mul(spec.shape[axis]);
                }
            }
            let row_stride_bytes = strides.first().copied().unwrap_or(0).saturating_mul(elem_bytes);
            let snapshot_bytes = match storage {
                Storage::State => row_bytes,
                Storage::Window { tokens, .. } => row_bytes.checked_mul(tokens).ok_or_else(authority_changed)?,
            };
            let packed_offset = packed_cursor.checked_add(15).map(|v| v & !15).ok_or_else(authority_changed)?;
            if ordinal.is_none() || base_ptr == 0 || !tail_contiguous || row_stride_bytes < row_bytes || snapshot_bytes == 0 {
                can_d2d_pack = false;
            } else {
                packed_cursor = packed_offset.checked_add(snapshot_bytes).ok_or_else(authority_changed)?;
            }
            result.push(Plane{
                name,group,tensor,spec,ordinal,storage,
                base_ptr,row_bytes,row_stride_bytes,packed_offset,snapshot_bytes,
            });
        }
        let total_packed_bytes = packed_cursor.checked_add(15).map(|v| v & !15).unwrap_or(0);
        if total_packed_bytes == 0 {
            can_d2d_pack = false;
        }
        Ok(Self{
            pid:std::process::id(),
            planes:result,
            preflight_groups,
            unique_ordinals,
            can_d2d_pack,
            total_packed_bytes,
            ring_pool:Arc::new(parking_lot::Mutex::new(Vec::new())),
        })
    }
    /// Startup declaration only. Per-request restore/capture consumes the
    /// same Rust schema directly and never serializes it through Python.
    #[pyo3(name="schema")]
    fn schema_python(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("numerical layout inherited across fork"));}
        crate::value::project(py,&serde_json::to_value(self.schema()).map_err(|error|PyValueError::new_err(error.to_string()))?)
            .map(|value|value.unbind())
    }
}

fn slice<'py>(py:Python<'py>,tensor:&Bound<'py,PyAny>,first:usize,count:usize)->PyResult<Bound<'py,PyAny>> {
    let stop=first.checked_add(count).ok_or_else(authority_changed)?;
    let first=isize::try_from(first).map_err(|_|authority_changed())?;
    let stop=isize::try_from(stop).map_err(|_|authority_changed())?;
    tensor.get_item(PySlice::new(py,first,stop,1))
}

impl NativeNumericalLayout {
    pub(crate) fn preflight_row(&self,batch:&NativeForwardBatch,index:usize,end:usize,actual_slots:&NumericalStateSlots)->PyResult<()> {
        let row=self.check_row(batch,index)?;
        for pf in &self.preflight_groups {
            match pf.storage {
                PreflightStorage::State=>{
                    let actual=*actual_slots.get(&pf.group).ok_or_else(||PyValueError::new_err("recurrent numerical projection lacks its actual engine group slot"))?;
                    let (resident,_)=state_slot_geometry_for(&row.state,&pf.group,false)?;
                    if resident!=[actual] || actual==0 || actual>=pf.min_rows {
                        return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));
                    }
                },
                PreflightStorage::Window{tokens,page_size}=>{
                    window_geometry(&row.state,&pf.group,end,tokens,page_size,pf.min_rows)?;
                },
            }
        }
        Ok(())
    }
    pub(crate) fn can_d2d_pack(&self) -> bool { self.can_d2d_pack }
    pub(crate) fn total_packed_bytes(&self) -> usize { self.total_packed_bytes }
    pub(crate) fn window_ring_overshoot_safe(&self, state: &PreparedRequestState, terminals: usize) -> PyResult<bool> {
        if self.planes.is_empty() {
            return Ok(false);
        }
        for pf in &self.preflight_groups {
            match pf.storage {
                PreflightStorage::State => return Ok(false),
                PreflightStorage::Window { tokens, page_size } => {
                    let (slots, _) = resource_slot_geometry(state, &pf.group, "window_pages", false)?;
                    let ring_tokens = slots.len().saturating_mul(page_size);
                    if ring_tokens < tokens.saturating_add(terminals) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
    pub(crate) fn acquire_device_ring(&self, py: Python<'_>, ordinal: u32, stream: u64, terminals: usize) -> PyResult<(Py<PyAny>, u64)> {
        {
            let mut pool = self.ring_pool.lock();
            if let Some(pos) = pool.iter().position(|(ord, st, terms, _)| *ord == ordinal && *st == stream && *terms == terminals) {
                let (_, _, _, tensor) = pool.swap_remove(pos);
                let ptr: u64 = tensor.bind(py).call_method0("data_ptr")?.extract()?;
                return Ok((tensor, ptr));
            }
        }
        let torch = py.import("torch")?;
        let dtype = torch.getattr("uint8")?;
        let device = format!("cuda:{ordinal}");
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("device", device)?;
        let tensor = torch.call_method("empty", ((terminals, self.total_packed_bytes),), Some(&kwargs))?;
        let ptr: u64 = tensor.call_method0("data_ptr")?.extract()?;
        Ok((tensor.unbind(), ptr))
    }
    pub(crate) fn release_device_ring(&self, ordinal: u32, stream: u64, terminals: usize, tensor: Py<PyAny>) {
        if self.pid != std::process::id() {
            std::mem::forget(tensor);
            return;
        }
        let mut pool = self.ring_pool.lock();
        if pool.len() < 32 {
            pool.push((ordinal, stream, terminals, tensor));
        }
    }
    pub(crate) fn d2d_snapshot_copies(
        &self,
        py: Python<'_>,
        state: &PreparedRequestState,
        end: usize,
        actual_slots: &NumericalStateSlots,
        ring_tensor: &Py<PyAny>,
        ring_base_ptr: u64,
        ring_slot: usize,
        terminal: bool,
    ) -> PyResult<Vec<(u64, u64, usize)>> {
        let slot_dst_base = ring_base_ptr
            .checked_add((ring_slot.checked_mul(self.total_packed_bytes).ok_or_else(authority_changed)?) as u64)
            .ok_or_else(authority_changed)?;
        let mut state_cache: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut win_cache: std::collections::HashMap<(&str, usize, usize), Vec<(usize, usize, usize)>> = std::collections::HashMap::new();
        let mut copies = Vec::with_capacity(self.planes.len());
        let mut need_zero_slot = false;
        for pf in &self.preflight_groups {
            if let PreflightStorage::Window { tokens, .. } = pf.storage {
                if end < tokens {
                    need_zero_slot = true;
                    break;
                }
            }
        }
        if need_zero_slot {
            ring_tensor.bind(py).get_item(ring_slot)?.call_method0("zero_")?;
        }
        for plane in &self.planes {
            let plane_dst = slot_dst_base
                .checked_add(plane.packed_offset as u64)
                .ok_or_else(authority_changed)?;
            match plane.storage {
                Storage::State => {
                    let slot = if let Some(&cached) = state_cache.get(plane.group.as_str()) {
                        if cached >= plane.spec.shape[0] {
                            return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));
                        }
                        cached
                    } else {
                        let resolved = Self::resident_for(state, plane, actual_slots, terminal)?;
                        state_cache.insert(plane.group.as_str(), resolved);
                        resolved
                    };
                    let src = plane.base_ptr
                        .checked_add((slot.checked_mul(plane.row_stride_bytes).ok_or_else(authority_changed)?) as u64)
                        .ok_or_else(authority_changed)?;
                    copies.push((plane_dst, src, plane.row_bytes));
                }
                Storage::Window { tokens, page_size } => {
                    let key = (plane.group.as_str(), tokens, page_size);
                    let geom = if let Some(cached) = win_cache.get(&key) {
                        cached.as_slice()
                    } else {
                        let resolved = window_geometry_for(state, &plane.group, end, tokens, page_size, plane.spec.shape[0], terminal)?;
                        win_cache.insert(key, resolved);
                        win_cache.get(&key).unwrap().as_slice()
                    };
                    for &(offset, physical, count) in geom {
                        if physical.checked_add(count).is_none_or(|stop| stop > plane.spec.shape[0]) {
                            return Err(PyValueError::new_err("window checkpoint references a slot outside its plane"));
                        }
                        let dst = plane_dst
                            .checked_add((offset.checked_mul(plane.row_bytes).ok_or_else(authority_changed)?) as u64)
                            .ok_or_else(authority_changed)?;
                        let src = plane.base_ptr
                            .checked_add((physical.checked_mul(plane.row_stride_bytes).ok_or_else(authority_changed)?) as u64)
                            .ok_or_else(authority_changed)?;
                        let bytes = count.checked_mul(plane.row_bytes).ok_or_else(authority_changed)?;
                        copies.push((dst, src, bytes));
                    }
                }
            }
        }
        Ok(copies)
    }
    pub(crate) fn d2d_restore_copies(
        &self,
        state: &PreparedRequestState,
        end: usize,
        actual_slots: &NumericalStateSlots,
        ring_base_ptr: u64,
        ring_slot: usize,
    ) -> PyResult<Vec<(u64, u64, usize)>> {
        let slot_src_base = ring_base_ptr
            .checked_add((ring_slot.checked_mul(self.total_packed_bytes).ok_or_else(authority_changed)?) as u64)
            .ok_or_else(authority_changed)?;
        let mut state_cache: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut win_cache: std::collections::HashMap<(&str, usize, usize), Vec<(usize, usize, usize)>> = std::collections::HashMap::new();
        let mut copies = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let plane_src = slot_src_base
                .checked_add(plane.packed_offset as u64)
                .ok_or_else(authority_changed)?;
            match plane.storage {
                Storage::State => {
                    let slot = if let Some(&cached) = state_cache.get(plane.group.as_str()) {
                        cached
                    } else {
                        let resolved = Self::resident_for(state, plane, actual_slots, true)?;
                        state_cache.insert(plane.group.as_str(), resolved);
                        resolved
                    };
                    let dst = plane.base_ptr
                        .checked_add((slot.checked_mul(plane.row_stride_bytes).ok_or_else(authority_changed)?) as u64)
                        .ok_or_else(authority_changed)?;
                    copies.push((dst, plane_src, plane.row_bytes));
                }
                Storage::Window { tokens, page_size } => {
                    let key = (plane.group.as_str(), tokens, page_size);
                    let geom = if let Some(cached) = win_cache.get(&key) {
                        cached.as_slice()
                    } else {
                        let resolved = window_geometry_for(state, &plane.group, end, tokens, page_size, plane.spec.shape[0], true)?;
                        win_cache.insert(key, resolved);
                        win_cache.get(&key).unwrap().as_slice()
                    };
                    for &(offset, physical, count) in geom {
                        if physical.checked_add(count).is_none_or(|stop| stop > plane.spec.shape[0]) {
                            return Err(PyValueError::new_err("window checkpoint references a slot outside its plane"));
                        }
                        let src = plane_src
                            .checked_add((offset.checked_mul(plane.row_bytes).ok_or_else(authority_changed)?) as u64)
                            .ok_or_else(authority_changed)?;
                        let dst = plane.base_ptr
                            .checked_add((physical.checked_mul(plane.row_stride_bytes).ok_or_else(authority_changed)?) as u64)
                            .ok_or_else(authority_changed)?;
                        let bytes = count.checked_mul(plane.row_bytes).ok_or_else(authority_changed)?;
                        copies.push((dst, src, bytes));
                    }
                }
            }
        }
        Ok(copies)
    }
    pub(crate) fn slice_ring_sources(
        &self,
        py: Python<'_>,
        ring_tensor: &Py<PyAny>,
        ring_slot: usize,
    ) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let row_bytes_tensor = ring_tensor.bind(py).get_item(ring_slot)?;
        let mut result = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let byte_slice = slice(py, &row_bytes_tensor, plane.packed_offset, plane.snapshot_bytes)?;
            let dtype = plane.tensor.bind(py).getattr("dtype")?;
            let mut shape = plane.spec.shape[1..].to_vec();
            if let Storage::Window { tokens, .. } = plane.storage {
                shape.insert(0, tokens);
            }
            let view = byte_slice.call_method1("view", (dtype,))?.call_method1("view", (shape,))?;
            result.push((plane.name.clone(), view.unbind()));
        }
        Ok(result)
    }
    pub(crate) fn terminal_live_sources(
        &self,
        py: Python<'_>,
        state: &PreparedRequestState,
        end: usize,
        actual_slots: &NumericalStateSlots,
        context: ComputeContext,
    ) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let expected_ordinal = if context.host { None } else { Some(context.ordinal) };
        if self.pid != std::process::id() || self.unique_ordinals.iter().any(|&o| o != expected_ordinal) {
            return Err(authority_changed());
        }
        let mut state_cache: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut win_cache: std::collections::HashMap<(&str, usize, usize), Vec<(usize, usize, usize)>> = std::collections::HashMap::new();
        let mut result = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let source = match plane.storage {
                Storage::State => {
                    let slot = if let Some(&cached) = state_cache.get(plane.group.as_str()) {
                        cached
                    } else {
                        let resolved = Self::resident_for(state, plane, actual_slots, true)?;
                        state_cache.insert(plane.group.as_str(), resolved);
                        resolved
                    };
                    plane.tensor.bind(py).get_item(slot)?
                }
                Storage::Window { tokens, page_size } => {
                    let key = (plane.group.as_str(), tokens, page_size);
                    let geom = if let Some(cached) = win_cache.get(&key) {
                        cached.as_slice()
                    } else {
                        let resolved = window_geometry_for(state, &plane.group, end, tokens, page_size, plane.spec.shape[0], true)?;
                        win_cache.insert(key, resolved);
                        win_cache.get(&key).unwrap().as_slice()
                    };
                    let mut shape = plane.spec.shape.clone();
                    shape[0] = tokens;
                    let scratch = plane.tensor.bind(py).call_method1("new_zeros", (shape,))?;
                    for &(offset, physical, count) in geom {
                        let src = slice(py, plane.tensor.bind(py), physical, count)?;
                        slice(py, &scratch, offset, count)?.call_method1("copy_", (src,))?;
                    }
                    scratch
                }
            };
            result.push((plane.name.clone(), source.unbind()));
        }
        Ok(result)
    }
    fn check_row<'a>(&self,batch:&'a NativeForwardBatch,index:usize)->PyResult<&'a RequestRow> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("numerical layout inherited across fork"));}
        batch.check_host()?;
        if !matches!(batch.phase,Phase::Bound|Phase::Accepted) {
            return Err(PyRuntimeError::new_err("numerical layout requires its active original batch borrow"));
        }
        let row=batch.rows.get(index).ok_or_else(authority_changed)?;
        if row._borrowed.is_none() || row.state.compute_admission_closed() {return Err(authority_changed());}
        let expected_ordinal = if row.context.host {None} else {Some(row.context.ordinal)};
        if self.unique_ordinals.iter().any(|&ordinal| ordinal != expected_ordinal) {
            return Err(PyValueError::new_err("numerical tensor plane device differs from the original compute context"));
        }
        Ok(row)
    }
    fn resident(&self,row:&RequestRow,plane:&Plane,actual:&NumericalStateSlots)->PyResult<usize> {
        Self::resident_for(&row.state,plane,actual,false)
    }
    fn resident_for(state:&PreparedRequestState,plane:&Plane,actual:&NumericalStateSlots,terminal:bool)->PyResult<usize> {
        let actual=*actual.get(&plane.group).ok_or_else(||PyValueError::new_err("recurrent numerical projection lacks its actual engine group slot"))?;
        let (resident,_)=state_slot_geometry_for(state,&plane.group,terminal)?;
        if resident!=[actual] || actual==0 || actual>=plane.spec.shape[0] {
            return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));
        }
        Ok(actual)
    }
    pub(crate) fn schema(&self)->std::collections::BTreeMap<String,TensorSpec> {
        self.planes.iter().map(|plane| {
            let mut shape=plane.spec.shape[1..].to_vec();
            if let Storage::Window{tokens,..}=plane.storage {shape.insert(0,tokens);}
            (plane.name.clone(),TensorSpec::contiguous(plane.spec.dtype,shape))
        }).collect()
    }
    /// Pure numerical source materialization after native accepted/capture
    /// planning. All windows use exact native-owned ring geometry. Scratch is
    /// model compute memory and remains retained through the real copy fence.
    pub(crate) fn sources(&self,py:Python<'_>,batch:&mut NativeForwardBatch,index:usize,end:usize,actual_slots:&NumericalStateSlots)
        ->PyResult<Vec<(String,Py<PyAny>)>> {
        let row=self.check_row(batch,index)?;
        let mut result=Vec::with_capacity(self.planes.len());
        // Validate every plane's native geometry before allocating scratch or
        // enqueueing any Tensor copy. These are coordinates, not new authority.
        let mut state_cache: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut win_cache: std::collections::HashMap<(&str, usize, usize), Vec<(usize, usize, usize)>> = std::collections::HashMap::new();
        let mut geometry=Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            geometry.push(match plane.storage {
                Storage::State=>{
                    let slot = if let Some(&cached) = state_cache.get(plane.group.as_str()) {
                        if cached >= plane.spec.shape[0] {
                            return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));
                        }
                        cached
                    } else {
                        let resolved = self.resident(row,plane,actual_slots)?;
                        state_cache.insert(plane.group.as_str(), resolved);
                        resolved
                    };
                    vec![(0,slot,1)]
                },
                Storage::Window{tokens,page_size}=>{
                    let key = (plane.group.as_str(), tokens, page_size);
                    let geom = if let Some(cached) = win_cache.get(&key) {
                        cached.clone()
                    } else {
                        let resolved = window_geometry(&row.state,&plane.group,end,tokens,page_size,plane.spec.shape[0])?;
                        win_cache.insert(key, resolved.clone());
                        resolved
                    };
                    for &(_, physical, count) in &geom {
                        if physical.checked_add(count).is_none_or(|stop| stop > plane.spec.shape[0]) {
                            return Err(PyValueError::new_err("window checkpoint references a slot outside its plane"));
                        }
                    }
                    geom
                },
            });
        }
        batch.materialize_numerical(py,index,|receipt| {
        receipt.retain_numerical_sources(self.planes.iter().map(|plane|plane.tensor.clone_ref(py)).collect());
        for (plane,geometry) in self.planes.iter().zip(geometry) {
            let source=match plane.storage {
                Storage::State=>plane.tensor.bind(py).get_item(geometry[0].1)?,
                Storage::Window{tokens,..}=>{
                    let mut shape=plane.spec.shape.clone();shape[0]=tokens;
                    let scratch=plane.tensor.bind(py).call_method1("new_zeros",(shape,))?;
                    receipt.retain_numerical_sources(vec![scratch.clone().unbind()]);
                    for (offset,physical,count) in geometry {
                        let source=slice(py,plane.tensor.bind(py),physical,count)?;
                        slice(py,&scratch,offset,count)?.call_method1("copy_",(source,))?;
                    }
                    scratch
                },
            };
            result.push((plane.name.clone(),source.unbind()));
        }
        Ok(result)
        })
    }
    /// Only Tensor destinations and logical byte offsets cross the numerical
    /// ABI. Native restore selects source capabilities/segments and owns IO.
    pub(crate) fn restore_targets(&self,py:Python<'_>,batch:&NativeForwardBatch,index:usize,end:usize,actual_slots:&NumericalStateSlots)
        ->PyResult<Vec<(String,Vec<(usize,Py<PyAny>)>)>> {
        let row=self.check_row(batch,index)?;
        self.restore_targets_for(py,&row.state,end,actual_slots,false)
    }
    pub(super) fn clone_numerical(&self,py:Python<'_>)->Self {
        Self{
            pid:self.pid,
            planes:self.planes.iter().map(|p|Plane{
                name:p.name.clone(),group:p.group.clone(),
                tensor:p.tensor.clone_ref(py),spec:p.spec.clone(),ordinal:p.ordinal,storage:p.storage,
                base_ptr:p.base_ptr,row_bytes:p.row_bytes,row_stride_bytes:p.row_stride_bytes,
                packed_offset:p.packed_offset,snapshot_bytes:p.snapshot_bytes,
            }).collect(),
            preflight_groups:self.preflight_groups.clone(),
            unique_ordinals:self.unique_ordinals.clone(),
            can_d2d_pack:self.can_d2d_pack,
            total_packed_bytes:self.total_packed_bytes,
            ring_pool:self.ring_pool.clone(),
        }
    }
    pub(super) fn terminal_restore_targets(&self,py:Python<'_>,state:&PreparedRequestState,end:usize,slots:&NumericalStateSlots,
        context:ComputeContext)->PyResult<Vec<(String,Vec<(usize,Py<PyAny>)>)>> {
        let expected_ordinal = if context.host {None} else {Some(context.ordinal)};
        if self.pid!=std::process::id() || !state.compute_admission_closed() || self.unique_ordinals.iter().any(|&o| o != expected_ordinal) {return Err(authority_changed());}
        self.restore_targets_for(py,state,end,slots,true)
    }
    fn restore_targets_for(&self,py:Python<'_>,state:&PreparedRequestState,end:usize,actual_slots:&NumericalStateSlots,terminal:bool)
        ->PyResult<Vec<(String,Vec<(usize,Py<PyAny>)>)>> {
        let mut state_cache: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut win_cache: std::collections::HashMap<(&str, usize, usize), Vec<(usize, usize, usize)>> = std::collections::HashMap::new();
        let mut result=Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let targets=match plane.storage {
                Storage::State=>{
                    let slot = if let Some(&cached) = state_cache.get(plane.group.as_str()) {
                        if cached >= plane.spec.shape[0] {
                            return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));
                        }
                        cached
                    } else {
                        let resolved = Self::resident_for(state,plane,actual_slots,terminal)?;
                        state_cache.insert(plane.group.as_str(), resolved);
                        resolved
                    };
                    vec![(0,plane.tensor.bind(py).get_item(slot)?.unbind())]
                },
                Storage::Window{tokens,page_size}=>{
                    let row_spec=TensorSpec::contiguous(plane.spec.dtype,plane.spec.shape[1..].to_vec());
                    let bytes=row_spec.byte_len().map_err(crate::client::error)?;
                    let key = (plane.group.as_str(), tokens, page_size);
                    let geom = if let Some(cached) = win_cache.get(&key) {
                        cached.as_slice()
                    } else {
                        let resolved = window_geometry_for(state,&plane.group,end,tokens,page_size,plane.spec.shape[0],terminal)?;
                        win_cache.insert(key, resolved);
                        win_cache.get(&key).unwrap().as_slice()
                    };
                    for &(_, physical, count) in geom {
                        if physical.checked_add(count).is_none_or(|stop| stop > plane.spec.shape[0]) {
                            return Err(PyValueError::new_err("window checkpoint references a slot outside its plane"));
                        }
                    }
                    geom.iter()
                        .map(|&(offset,physical,count)|Ok((offset.checked_mul(bytes).ok_or_else(authority_changed)?,
                            slice(py,plane.tensor.bind(py),physical,count)?.unbind())))
                        .collect::<PyResult<Vec<_>>>()?
                },
            };
            result.push((plane.name.clone(),targets));
        }
        Ok(result)
    }
}

impl NativeNumericalLayout {
    /// Exact native state/workspace roles; no Python slot-map authorization.
    pub(super) fn copy_auxiliary_base(&self,py:Python<'_>,batch:&mut NativeForwardBatch,index:usize,
        group:&str,slots:&NumericalStateSlots,restore:bool)->PyResult<()> {
        let row=self.check_row(batch,index)?;
        let (resident,workspace)=state_slot_geometry(&row.state,group)?;
        if workspace.len()!=1 {return Err(PyValueError::new_err("accepted auxiliary recurrence requires one original workspace"));}
        let mut pairs=Vec::new();
        for plane in self.planes.iter().filter(|plane|plane.group==group && matches!(plane.storage,Storage::State)) {
            let actual=self.resident(row,plane,slots)?;
            if resident!=[actual] || workspace[0]>=plane.spec.shape[0] || workspace[0]==actual {return Err(authority_changed());}
            let left=plane.tensor.bind(py).get_item(actual)?.unbind();
            let right=plane.tensor.bind(py).get_item(workspace[0])?.unbind();
            pairs.push(if restore {(left,right)}else{(right,left)});
        }
        if pairs.is_empty() {return Err(PyValueError::new_err("auxiliary workspace has no declared recurrent planes"));}
        batch.materialize_numerical(py,index,|receipt| {
            for (target,source) in &pairs {
                receipt.retain_numerical_sources(vec![target.clone_ref(py),source.clone_ref(py)]);
                target.bind(py).call_method1("copy_",(source.bind(py),))?;
            }Ok(())
        })
    }
}

impl NativeNumericalLayout {
    pub(super) fn initialize_auxiliary(&self,py:Python<'_>,batch:&mut NativeForwardBatch,index:usize,
        group:&str,slots:&NumericalStateSlots)->PyResult<()> {
        let row=self.check_row(batch,index)?;
        if row.state.resources.lock().forward.initialized_auxiliary.contains(group) {return Ok(());}
        let preserve=preserves_group(&row.state,group)?;
        let (resident,workspace)=state_slot_geometry(&row.state,group)?;
        if resident.len()!=1 || workspace.len()!=1 {return Err(authority_changed());}
        let mut targets=Vec::new();
        for plane in self.planes.iter().filter(|plane|plane.group==group && matches!(plane.storage,Storage::State)) {
            self.resident(row,plane,slots)?;
            for slot in resident.iter().chain(&workspace) {
                if *slot>=plane.spec.shape[0] {return Err(authority_changed());}
                targets.push(plane.tensor.bind(py).get_item(*slot)?.unbind());
            }
        }
        if !preserve {batch.materialize_numerical(py,index,|receipt| {
            receipt.retain_numerical_sources(targets.iter().map(|tensor|tensor.clone_ref(py)).collect());
            for tensor in &targets {tensor.bind(py).call_method0("zero_")?;}Ok(())
        })?;}
        batch.rows[index].state.resources.lock().forward.initialized_auxiliary.insert(group.to_owned());Ok(())
    }
}
