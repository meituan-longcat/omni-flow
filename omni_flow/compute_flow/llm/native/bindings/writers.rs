//! Projection of a fixed held writer set, sharing its original leases/guards.
use omni_flow_llm_engine::writers::{HeldWriters, Writer, Span};
use omni_native_runtime::bindings::{
    future::{bound_owned_future_to_python, NativeCompletionPort},
    python::PythonBoundary as _,
};
use pyo3::prelude::*;
use std::sync::Arc;
#[pyclass(name = "NativeHeldWriters")]
pub struct Writers {
    pid: u32,
    pub(crate) inner: Arc<HeldWriters>,
}
fn span_projection(py:Python<'_>,span:Span,lease:&Py<crate::kv_sequence::KvLease>)
    ->PyResult<Py<PyAny>> {
    let row=pyo3::types::PyDict::new(py);
    row.set_item("lease",lease.bind(py))?;
    row.set_item("first",span.first)?;
    row.set_item("slots",span.slots)?;
    row.set_item("pools",span.pools)?;
    row.set_item("resource_group",span.resource_group)?;
    row.set_item("publishable",span.publishable)?;
    row.set_item("guard",Py::new(py,crate::forward_handoff::ProducerGuard::from_native(span.guard))?)?;
    Ok(row.into_any().unbind())
}
#[pymethods]
impl Writers {
    #[staticmethod]
    fn capture_async(py:Python<'_>,client:&crate::client::Client,
        lease:Py<crate::kv_sequence::KvLease>,first:usize,
        event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let original=lease.borrow(py).inner.clone();
        let client=client.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,
            async move {omni_flow_llm_engine::writers::capture_spans(client,omni_flow_data_flow_v2::sdk::forward_owner::Lease::Kv(original),first).await},
            move |spans,py| {
                let result=pyo3::types::PyList::empty(py);
                for span in spans {
                    result.append(span_projection(py,span,&lease)?)?;
                }
                Ok(result.into_any().unbind())
            },crate::client::error,||Ok(()))
    }
    #[staticmethod]
    fn rewind_async(py:Python<'_>,spans:Vec<Bound<'_,PyAny>>,first:usize,
        event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let mut leases=Vec::with_capacity(spans.len());
        let mut captured=Vec::with_capacity(spans.len());
        for row in spans {
            let lease=row.get_item("lease")?.extract::<Py<crate::kv_sequence::KvLease>>()?;
            let guard=row.get_item("guard")?.extract::<PyRef<'_,crate::forward_handoff::ProducerGuard>>()?.native_handle();
            let original=omni_flow_data_flow_v2::sdk::forward_owner::Lease::Kv(lease.borrow(py).inner.clone());
            if !guard.uses_lease(&original) {
                return Err(pyo3::exceptions::PyValueError::new_err("writer rewind lease projection changed"));
            }
            leases.push(lease);
            captured.push(Span {first:row.get_item("first")?.extract()?,
                slots:row.get_item("slots")?.extract()?,pools:row.get_item("pools")?.extract()?,
                resource_group:row.get_item("resource_group")?.extract()?,
                publishable:row.get_item("publishable")?.extract()?,guard});
        }
        bound_owned_future_to_python(py,event_loop,port,
            async move {omni_flow_llm_engine::writers::rewind_spans(captured,first).await},
            move |spans,py| {
                let result=pyo3::types::PyList::empty(py);
                for (index,span) in spans {result.append(span_projection(py,span,&leases[index])?)?;}
                Ok(result.into_any().unbind())
            },crate::client::error,||Ok(()))
    }
    #[new]
    fn new(
        py: Python<'_>,
        rows: Vec<(
            usize,
            usize,
            bool,
            PyRef<'_, crate::forward_handoff::ProducerGuard>,
            Bound<'_, PyAny>,
            Option<PyRef<'_, crate::compute_sessions::WriterCompletion>>,
        )>,
    ) -> PyResult<Self> {
        let rows = rows
            .into_iter()
            .map(|(first, count, publishable, guard, lease, retirement)| {
                Ok((
                    first,
                    count,
                    publishable,
                    guard.native_handle(),
                    crate::compute_proofs::extract_lease(&lease)?,
                    retirement.map(|value| value.native.clone()),
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let writers = py
            .without_gil(|| {
                rows.into_iter()
                    .map(|(first, count, publishable, guard, lease, retirement)| {
                        Writer::new(first, count, publishable, guard, lease, retirement)
                    })
                    .collect::<omni_flow_data_flow_v2::Result<Vec<_>>>()
            })
            .map_err(crate::client::error)?;
        Ok(Self {
            pid: std::process::id(),
            inner: Arc::new(HeldWriters::new(writers)),
        })
    }
    fn stage_tail_async(
        &self,
        py: Python<'_>,
        index: &crate::compute_proofs::Index,
        slots: Vec<u32>,
        offset: usize,
        end: usize,
        page_size: usize,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.check()?;
        let owner = self.inner.clone();
        let index = index.inner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .stage_tail(&index, &slots, offset, end, page_size)
                    .await
            },
            |(), py| Ok(py.None()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn finish_async(
        &self,
        py: Python<'_>,
        cancel: bool,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.check()?;
        let owner = self.inner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { owner.finish(cancel).await },
            |(), py| Ok(py.None()),
            |error| crate::client::error_ref(&error),
            || Ok(()),
        )
    }
}
impl Writers {
    pub(crate) fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "held writers inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
}
#[pyclass(name = "NativeWriterPreparation")]
#[derive(Clone)]
pub struct Preparation {
    pid: u32,
    sessions: crate::compute_sessions::Sessions,
    session: String,
    gc: String,
    inner: Arc<omni_flow_llm_engine::writers::Preparation>,
}
#[pymethods]
impl Preparation {
    #[staticmethod]
    #[pyo3(signature=(rpc,spans,sessions,session,gc,event_loop,port,participants=None))]
    fn prepare_spans_async(py:Python<'_>,
        rpc:&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc,
        spans:Vec<Py<pyo3::types::PyDict>>,sessions:&crate::compute_sessions::Sessions,
        session:String,gc:String,event_loop:Py<PyAny>,port:&NativeCompletionPort,
        participants:Option<Vec<u64>>)->PyResult<Py<PyAny>> {
        let rpc=rpc.handle();
        let mut groups:Vec<(Self,Vec<(usize,Py<pyo3::types::PyDict>)>)>=Vec::new();
        let mut pending=Vec::new();let mut guards=Vec::new();
        for span in spans {
            let row=span.bind(py);
            let guard=row.get_item("guard")?.ok_or_else(||pyo3::exceptions::PyValueError::new_err("writer span lacks native guard"))?
                .extract::<PyRef<'_,crate::forward_handoff::ProducerGuard>>()?.native_handle();
            match row.get_item("writer_preparation")? {
                Some(value) if !value.is_none()=> {
                    let (original,index)=value.extract::<(Py<Self>,usize)>()?;
                    let original=original.borrow(py);original.check()?;
                    if original.session!=session || original.gc!=gc || !original.sessions.same_owner(sessions)
                        || !original.inner.matches(&rpc,&participants,index,&guard) {
                        return Err(pyo3::exceptions::PyValueError::new_err("writer preparation owner binding changed"));
                    }
                    if let Some((_,rows))=groups.iter_mut().find(|(owner,_)|Arc::ptr_eq(&owner.inner,&original.inner)) {
                        rows.push((index,span));
                    } else {groups.push((original.clone(),vec![(index,span)]));}
                }
                _=>{guards.push(guard);pending.push(span);}
            }
        }
        if !pending.is_empty() {
            let original=Self {pid:std::process::id(),sessions:sessions.clone(),session,gc,
                inner:Arc::new(omni_flow_llm_engine::writers::Preparation::new(guards,rpc,participants))};
            let projection=Py::new(py,original.clone())?;
            let mut rows=Vec::new();
            for (index,span) in pending.into_iter().enumerate() {
                span.bind(py).set_item("writer_preparation",(projection.clone_ref(py),index))?;
                rows.push((index,span));
            }
            groups.push((original,rows));
        }
        bound_owned_future_to_python(py,event_loop,port,async move {
            let mut projections=Vec::new();let mut errors=Vec::new();
            for (owner,rows) in groups {
                let result=owner.inner.prepare(|retirement| {
                    let sessions=owner.sessions.clone();let session=owner.session.clone();let gc=owner.gc.clone();
                    async move {sessions.register_writer(session,gc,retirement).await}
                }).await;
                if let Err(error)=result {errors.push(error);}
                let results=owner.inner.snapshot();
                let handoffs=match owner.inner.handoffs().await {
                    Ok(values)=>Some(values),Err(error)=>{errors.push(error);None}
                };
                for (index,row) in rows {
                    projections.push((row,results[index].0.clone(),handoffs.as_ref().and_then(|values|values[index].clone())));
                }
                if !errors.is_empty(){break;}
            }
            Ok::<_,omni_flow_data_flow_v2::DataFlowError>((projections,errors))
        },move |(rows,errors),py| {
            // Apply partial results before reporting failure/cancel to the SDK.
            // Original Sessions/Preparation already retained these retirements.
            for (row,retirement,handoff) in rows {
                let row=row.bind(py);
                if let Some(native)=retirement {row.set_item("retirement",Py::new(py,crate::compute_sessions::WriterCompletion {native})?)?;}
                if let Some((authority,ticket,capabilities))=handoff {
                    row.set_item("authority",authority)?;row.set_item("ticket",ticket)?;row.set_item("capabilities",capabilities)?;
                }
            }
            let mut errors=errors.into_iter().map(crate::client::error).collect::<Vec<_>>();
            match errors.len() {
                0=>Ok(py.None()),1=>Err(errors.pop().unwrap()),
                _=>Err(PyErr::from_value(py.import("builtins")?.getattr("ExceptionGroup")?
                    .call1(("writer preparation failed",errors))?)),
            }
        },crate::client::error,||Ok(()))
    }
    #[new]
    #[pyo3(signature=(rpc,guards,sessions,session,gc,participants=None))]
    fn new(
        rpc: &omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc,
        guards: Vec<PyRef<'_, crate::forward_handoff::ProducerGuard>>,
        sessions: &crate::compute_sessions::Sessions,
        session: String,
        gc: String,
        participants: Option<Vec<u64>>,
    ) -> Self {
        Self {
            pid: std::process::id(),
            sessions: sessions.clone(),
            session,
            gc,
            inner: Arc::new(omni_flow_llm_engine::writers::Preparation::new(
                guards.into_iter().map(|g| g.native_handle()).collect(),
                rpc.handle(),
                participants,
            )),
        }
    }
    fn prepare_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.check()?;
        let owner = self.inner.clone();
        let sessions = self.sessions.clone();
        let session = self.session.clone();
        let gc = self.gc.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                owner
                    .prepare(|retirement| {
                        let sessions = sessions.clone();
                        let session = session.clone();
                        let gc = gc.clone();
                        async move { sessions.register_writer(session, gc, retirement).await }
                    })
                    .await
            },
            |(), py| Ok(py.None()),
            crate::client::error,
            || Ok(()),
        )
    }
    fn handoffs_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check()?;
        let owner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.handoffs().await},
            |values,py|Ok(values.into_pyobject(py)?.into_any().unbind()),crate::client::error,||Ok(()))
    }
    fn registered(&self, py: Python<'_>, index: usize) -> PyResult<bool> {
        self.check()?;
        py.without_gil(|| self.inner.registered(index))
            .map_err(crate::client::error)
    }
    #[getter]
    fn results(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(Option<crate::compute_sessions::WriterCompletion>, bool)>> {
        self.check()?;
        Ok(py
            .without_gil(|| self.inner.snapshot())
            .into_iter()
            .map(|(value, registered)| {
                (
                    value.map(|native| crate::compute_sessions::WriterCompletion { native }),
                    registered,
                )
            })
            .collect())
    }
}
impl Preparation {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "writer preparation inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
}
