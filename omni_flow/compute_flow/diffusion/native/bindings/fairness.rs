use omni_flow_diffusion_v2::fairness as core;
use parking_lot::Mutex;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;
#[pyclass(name = "NativeFairQueue", frozen)]
pub struct FairQueue {
    pub inner: Arc<Mutex<core::Fairness>>,
}
#[pymethods]
impl FairQueue {
    #[new]
    fn new(priority_weight_step: u64, starvation_ns: u64) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(Mutex::new(
                core::Fairness::new(priority_weight_step, starvation_ns)
                    .map_err(PyValueError::new_err)?,
            )),
        })
    }
    fn service(&self, session_id: &str) -> u64 {
        self.inner.lock().service(session_id)
    }
    fn account(&self, session_id: &str, current_tokens: u64) -> PyResult<()> {
        self.inner
            .lock()
            .account(session_id, current_tokens)
            .map_err(PyValueError::new_err)
    }
    #[pyo3(signature=(session_id,priority,deadline_ns,enqueued_ns,now_ns,enqueue_sequence))]
    fn rank(
        &self,
        session_id: &str,
        priority: i64,
        deadline_ns: Option<u64>,
        enqueued_ns: u64,
        now_ns: u64,
        enqueue_sequence: u64,
    ) -> core::Rank {
        self.inner.lock().rank(
            session_id,
            priority,
            deadline_ns,
            enqueued_ns,
            now_ns,
            enqueue_sequence,
        )
    }
}
