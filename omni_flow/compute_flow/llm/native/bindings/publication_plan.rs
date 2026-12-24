//! Temporary Python argument adapter for the shared native publication plan.
//! Composes original native receipt owners without tensor conversion or a
//! second resource/cursor authority. Python only adapts inputs and completion.
use crate::sequence_cleanup::Failure;
use omni_flow_llm_engine::publication_plan::{PublicationPlan, Residual};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

fn plan_failure(error:std::io::Error)->Failure {
    use omni_flow_data_flow_v2::DataFlowError;
    if error.kind()==std::io::ErrorKind::InvalidInput {DataFlowError::Invalid(error.to_string()).into()}
    else {DataFlowError::Io(error).into()}
}
fn error(e: std::io::Error) -> PyErr {
    if e.kind() == std::io::ErrorKind::InvalidInput {
        PyValueError::new_err(e.to_string())
    } else {
        PyRuntimeError::new_err(e.to_string())
    }
}

pub(crate) type Confirmation = (usize, Option<usize>, Option<usize>, f64, f64, f64);
#[derive(Clone)]
pub(crate) struct Settlement {
    pub(crate) plan: PublicationPlan,
    state: crate::sequence_io_state::SequenceIOState,
    provider: crate::sequence_provider_state::ProviderState,
    publications: crate::publication::PublicationRegistry,
    gate: omni_native_runtime::bindings::keyed_gate::KeyedGate,
    session: String,
    request: String,
    owner: Option<u64>,
    provider_owner: Option<u64>,
    prefill: Option<std::sync::Arc<omni_flow_llm_engine::prefill::PrefillLedger>>,
}
impl Settlement {
    pub(crate) async fn submit(&self, request: crate::sequence_io_state::CapturedRequest) -> Result<(),Failure> {
        let lane=self.gate.lease_native(self.session.clone(),self.owner).await;
        let _lane=match lane {
            Ok(lane)=>lane,
            Err(error)=>{
                let mut errors=vec![plan_failure(std::io::Error::other(error))];
                if let Err(error)=request.discard().await {errors.push(error);}
                return Failure::combine("publication gate and input drain failed",errors,false);
            }
        };
        self.state.publish_owned(&self.provider,&self.publications,request).await
    }
    pub(crate) async fn drain(&self) -> Result<(),Failure> {
        let _lane = self
            .gate
            .lease_native(self.session.clone(), self.owner)
            .await
            .map_err(|error|plan_failure(std::io::Error::other(error)))?;
        self.state
            .sync_owned(
                self.session.clone(),
                &self.provider,
                &self.publications,
                self.provider_owner,
            )
            .await
    }
    pub(crate) async fn confirm(&self) -> Result<Confirmation,Failure> {
        let mut plan = self.plan.clone();
        let start = std::time::Instant::now();
        if let Some(prefill) = &self.prefill {
            plan.verified_kv = plan.verified_kv.max(
                prefill
                    .finish()
                    .await
                    .map_err(Failure::Native)?,
            );
        }
        let prefill_time = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        // One original session lane covers settlement and its confirmed
        // endpoints: no successor can retire this request between them.
        let _lane = self
            .gate
            .lease_native(self.session.clone(), self.owner)
            .await
            .map_err(|error|plan_failure(std::io::Error::other(error)))?;
        self.state
            .sync_owned(
                self.session.clone(),
                &self.provider,
                &self.publications,
                self.provider_owner,
            )
            .await?;
        let drain_time = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let (history, kv) = self.state.lengths_owned(&self.session, &self.request)?;
        plan.check_submitted().map_err(plan_failure)?;
        plan.check_confirmed(history, kv).map_err(plan_failure)?;
        Ok((
            plan.verified_kv,
            history,
            kv,
            prefill_time,
            drain_time,
            start.elapsed().as_secs_f64(),
        ))
    }
    pub(crate) async fn release(&self) -> Result<(),Failure> {
        let _lane = self
            .gate
            .lease_native(self.session.clone(), self.owner)
            .await
            .map_err(|error|plan_failure(std::io::Error::other(error)))?;
        self.state
            .release_owned(
                self.session.clone(),
                self.request.clone(),
                &self.provider,
                &self.publications,
                self.provider_owner,
            )
            .await
    }
}
pub(crate) struct HeldSettlement {
    pub(crate) publications: Settlement,
    pub(crate) writers: std::sync::Arc<omni_flow_llm_engine::writers::HeldWriters>,
}
impl omni_flow_llm_engine::settlement::Settlement for HeldSettlement {
    type Confirmation = Confirmation;
    type Error = Failure;
    async fn confirm(&self) -> Result<Confirmation,Failure> {
        self.publications.confirm().await
    }
    async fn release(&self) -> Result<(),Failure> {
        self.publications.release().await
    }
    async fn finish_writers(&self) -> Result<(),Failure> {
        self.writers
            .finish(false)
            .await
            .map_err(Failure::Native)
    }
}
#[pyclass(name = "NativeHeldPublicationCompletion", frozen)]
pub struct HeldCompletion {
    pid: u32,
    inner: std::sync::Arc<omni_flow_llm_engine::settlement::Completion<HeldSettlement>>,
}
#[pymethods]
impl HeldCompletion {
    fn finish_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "publication completion inherited across fork",
            ));
        }
        let owner = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.finish().await },
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
            Failure::into_python,
            || Ok(()),
        )
    }
}

#[pyclass(name = "NativePublicationPlan", frozen)]
pub struct Plan(pub(crate) PublicationPlan);

#[pymethods]
impl Plan {
    #[new]
    #[pyo3(signature=(*, page_size, lookahead, dependency_rows, whole_pages_only,
        history_enabled, kv_enabled, prefill_len, verified_kv, expected_history,
        expected_kv, submitted_history, submitted_kv))]
    fn new(
        page_size: usize,
        lookahead: usize,
        dependency_rows: usize,
        whole_pages_only: bool,
        history_enabled: bool,
        kv_enabled: bool,
        prefill_len: usize,
        verified_kv: usize,
        expected_history: usize,
        expected_kv: usize,
        submitted_history: usize,
        submitted_kv: usize,
    ) -> Self {
        Self(PublicationPlan {
            page_size,
            lookahead,
            dependency_rows,
            whole_pages_only,
            history_enabled,
            kv_enabled,
            prefill_len,
            verified_kv,
            expected_history,
            expected_kv,
            submitted_history,
            submitted_kv,
        })
    }
    #[pyo3(signature=(*,state,provider,publications,gate,session,request,event_loop,port,owner=None,provider_owner=None,prefill=None))]
    fn confirm_async(
        &self,
        py: Python<'_>,
        state: &crate::sequence_io_state::SequenceIOState,
        provider: &crate::sequence_provider_state::ProviderState,
        publications: &crate::publication::PublicationRegistry,
        gate: &omni_native_runtime::bindings::keyed_gate::KeyedGate,
        session: String,
        request: String,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        owner: Option<u64>,
        provider_owner: Option<u64>,
        prefill: Option<&crate::compute_prefill::Ledger>,
    ) -> PyResult<Py<PyAny>> {
        let context = Settlement {
            plan: self.0.clone(),
            state: state.clone(),
            provider: provider.clone(),
            publications: publications.clone(),
            gate: gate.clone(),
            session,
            request,
            owner,
            provider_owner,
            prefill: prefill.map(|v| v.native.clone()),
        };
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { context.confirm().await },
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
            Failure::into_python,
            || Ok(()),
        )
    }
    #[pyo3(signature=(*,writers,state,provider,publications,gate,session,request,owner=None,provider_owner=None,prefill=None))]
    fn held_completion(
        &self,
        writers: &crate::compute_writers::Writers,
        state: &crate::sequence_io_state::SequenceIOState,
        provider: &crate::sequence_provider_state::ProviderState,
        publications: &crate::publication::PublicationRegistry,
        gate: &omni_native_runtime::bindings::keyed_gate::KeyedGate,
        session: String,
        request: String,
        owner: Option<u64>,
        provider_owner: Option<u64>,
        prefill: Option<&crate::compute_prefill::Ledger>,
    ) -> PyResult<HeldCompletion> {
        writers.check()?;
        Ok(HeldCompletion {
            pid: std::process::id(),
            inner: std::sync::Arc::new(omni_flow_llm_engine::settlement::Completion::new(
                HeldSettlement {
                    publications: Settlement {
                        plan: self.0.clone(),
                        state: state.clone(),
                        provider: provider.clone(),
                        publications: publications.clone(),
                        gate: gate.clone(),
                        session,
                        request,
                        owner,
                        provider_owner,
                        prefill: prefill.map(|v| v.native.clone()),
                    },
                    writers: writers.inner.clone(),
                },
            )),
        })
    }

    fn expected_lengths(&self) -> PyResult<(usize, usize)> {
        self.0.expected_lengths().map_err(error)
    }
    fn check_submitted(&self) -> PyResult<()> {
        self.0.check_submitted().map_err(error)
    }
    #[pyo3(signature=(history,kv))]
    fn check_confirmed(&self, history: Option<usize>, kv: Option<usize>) -> PyResult<()> {
        self.0.check_confirmed(history, kv).map_err(error)
    }
    #[pyo3(signature=(pending,hashes,prefix,available_history,finalized,dependencies,previous,slots,next_slot))]
    fn residual(
        &self,
        py: Python<'_>,
        pending: Vec<u64>,
        hashes: Vec<i128>,
        prefix: usize,
        available_history: usize,
        finalized: bool,
        dependencies: Vec<i128>,
        previous: Option<u64>,
        slots: Vec<u32>,
        next_slot: usize,
    ) -> PyResult<
        Option<(
            (usize, usize, usize, usize, usize, usize),
            Vec<u64>,
            Vec<u32>,
            Option<u64>,
        )>,
    > {
        // Hashing a full chain must not hold the GIL. Inputs are owned only at
        // this transitional adapter; Rust callers pass the original slices.
        py.without_gil(|| {
            let Some(r) = self.0.residual(
                pending.len(),
                hashes.len(),
                prefix,
                available_history,
                finalized,
            )?
            else {
                return Ok(None);
            };
            let batch = self.0.pages(
                &r,
                &pending,
                &hashes,
                &dependencies,
                previous,
                &slots,
                next_slot,
            )?;
            Ok(Some((
                (
                    r.prepared_rows,
                    r.rows,
                    r.kv_rows,
                    r.prefix_rows,
                    r.history_rows,
                    r.regular_history_rows,
                ),
                batch.page_ids,
                batch.slots,
                batch.last_page_id,
            )))
        })
        .map_err(error)
    }
    fn transition(
        &self,
        py: Python<'_>,
        boundaries: (usize, usize, usize, usize, usize, usize),
        finalized: bool,
        page_count: usize,
        next_slot: usize,
        pending_pages: usize,
        prefix_rows: usize,
        history_rows: usize,
    ) -> PyResult<(usize, usize, usize, usize, usize, usize, usize)> {
        let r = Residual {
            prepared_rows: boundaries.0,
            rows: boundaries.1,
            kv_rows: boundaries.2,
            prefix_rows: boundaries.3,
            history_rows: boundaries.4,
            regular_history_rows: boundaries.5,
        };
        py.without_gil(|| {
            self.0.transition(
                &r,
                finalized,
                page_count,
                next_slot,
                pending_pages,
                prefix_rows,
                history_rows,
            )
        })
        .map(|t| {
            (
                t.batch_end,
                t.submitted_kv,
                t.submitted_history,
                t.next_slot,
                t.consumed_hashes,
                t.consumed_pages,
                t.prefix_rows,
            )
        })
        .map_err(error)
    }
    fn check_terminal(&self, kv_end: usize, history_rows: usize) -> PyResult<()> {
        self.0.check_terminal(kv_end, history_rows).map_err(error)
    }
}
