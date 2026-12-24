//! One native fair queue and fixed numerical worker. Owned QueuedCompute tickets
//! retain payloads and cleanup through physical completion, including close.
use super::super::python::PythonBoundary as _;
use super::stream_state::{self, Key, NativeStore, Store};
use super::{
    BusinessSession, Cleanup, Owner as WorkOwner, Phase, QueuedCompute, State as WorkState,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyList, PyTuple},
};
use std::{
    collections::{HashSet, VecDeque},
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Generic,
    Begin,
    Chunk,
    Abort,
    Sweep,
}
struct Item {
    serial: u64,
    key: Key,
    display: Py<PyAny>,
    kind: Kind,
    sequence: u64,
    priority: i32,
    final_chunk: bool,
    empty_final: bool,
    batch: Mutex<Option<Py<PyAny>>>,
    temporaries: Mutex<Vec<Py<PyAny>>>,
    enqueued: f64,
    work: QueuedCompute,
}
struct Streams {
    store: Arc<Store>,
    create: Py<PyAny>,
    batch_key: Py<PyAny>,
    apply: Py<PyAny>,
    finalize: Py<PyAny>,
    abort: Py<PyAny>,
    response: Py<PyAny>,
    activate: Py<PyAny>,
    interval: Option<Duration>,
}
struct Callbacks {
    process: Py<PyAny>,
    item_type: Py<PyAny>,
    initialize: Option<Py<PyAny>>,
    failure_fence: Option<Py<PyAny>>,
    completion_fence: Option<Py<PyAny>>,
}
struct State {
    quarantined: bool,
    worker_ident: u64,
    queue: VecDeque<Arc<Item>>,
    cancelled: Vec<QueuedCompute>,
    serial: u64,
    revision: u64,
    sealed: bool,
    ready: bool,
    done: bool,
    error: Option<PyErr>,
    close: Option<QueuedCompute>,
}
struct Scheduler {
    pid: u32,
    state: Mutex<State>,
    changed: Condvar,
    callbacks: Mutex<Option<Callbacks>>,
    business: BusinessSession,
    streams: Mutex<Option<Arc<Streams>>>,
    max: usize,
    wait: Duration,
    prioritize_first_chunk: bool,
    origin: Instant,
    epoch: f64,
}
fn work(payload: Py<PyAny>, business: BusinessSession, cleanup: Option<Cleanup>) -> QueuedCompute {
    QueuedCompute {
        owner: Arc::new(WorkOwner {
            pid: std::process::id(),
            state: Mutex::new(WorkState {
                phase: Phase::Queued,
                payload: Some(payload),
                cleanup,
                result: None,
                waiters: vec![],
                cancelled: false,
                succeeded: false,
            }),
            changed: Condvar::new(),
            business,
        }),
    }
}
impl Scheduler {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            Err(PyRuntimeError::new_err(
                "stream compute inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
    fn callback(&self, py: Python<'_>, which: usize) -> PyResult<Option<Py<PyAny>>> {
        let callbacks = self.callbacks.lock().unwrap();
        let c = callbacks
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("stream worker is closed"))?;
        Ok(match which {
            0 => Some(c.process.clone_ref(py)),
            1 => Some(c.item_type.clone_ref(py)),
            2 => c.initialize.as_ref().map(|v| v.clone_ref(py)),
            3 => c.failure_fence.as_ref().map(|v| v.clone_ref(py)),
            _ => c.completion_fence.as_ref().map(|v| v.clone_ref(py)),
        })
    }
    fn complete_device(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(fence) = self.callback(py, 4)? {
            if let Err(original) = fence.call0(py) {
                let error = py
                    .import("omni_flow.utils.native_runtime.errors")?
                    .getattr("EngineTerminalUnconfirmed")?
                    .call1((format!("stream completion was not confirmed: {original}"),))?;
                let error = PyErr::from_value(error);
                error.set_cause(py, Some(original));
                {
                    let mut state = self.state.lock().unwrap();
                    state.quarantined = true;
                    state.error = Some(error.clone_ref(py));
                }
                return Err(error);
            }
        }
        Ok(())
    }
    fn settle_success(&self, py: Python<'_>, items: &[Arc<Item>]) -> PyResult<()> {
        let Some(streams) = self.streams() else {
            return Ok(());
        };
        for item in items {
            match item.kind {
                Kind::Chunk => {
                    streams.store.settle(py, &item.key, item.sequence, true)?;
                    if item.final_chunk {
                        streams
                            .store
                            .finalize(py, &item.key, Some(item.sequence + 1))?;
                    }
                }
                Kind::Abort => {
                    let removed = streams.store.records.lock().unwrap().remove(&item.key);
                    drop(removed);
                }
                _ => (),
            }
        }
        Ok(())
    }
    fn streams(&self) -> Option<Arc<Streams>> {
        self.streams.lock().unwrap().clone()
    }
    fn require(&self, py: Python<'_>) -> PyResult<()> {
        self.check()?;
        let state = self.state.lock().unwrap();
        match &state.error {
            Some(error) => Err(error.clone_ref(py)),
            None => Ok(()),
        }
    }
    fn enqueue(
        &self,
        py: Python<'_>,
        key: Key,
        display: Py<PyAny>,
        kind: Kind,
        payload: Py<PyAny>,
        batch: Option<Py<PyAny>>,
        sequence: u64,
        priority: i32,
        final_chunk: bool,
        empty_final: bool,
        cleanup: Option<Cleanup>,
    ) -> PyResult<QueuedCompute> {
        let ticket = work(payload, self.business.clone(), cleanup);
        if let Err(error) = self.require(py) {
            ticket.reject(py, error.into_value(py).into_any())?;
            return Ok(ticket);
        }
        let accepted = {
            let mut state = self.state.lock().unwrap();
            if state.sealed {
                false
            } else {
                let serial = state.serial;
                state.serial += 1;
                state.revision += 1;
                state.queue.push_back(Arc::new(Item {
                    serial,
                    key,
                    display,
                    kind,
                    sequence,
                    priority,
                    final_chunk,
                    empty_final,
                    batch: Mutex::new(batch),
                    temporaries: Mutex::new(vec![]),
                    enqueued: self.epoch + self.origin.elapsed().as_secs_f64(),
                    work: ticket.clone(),
                }));
                true
            }
        };
        if accepted {
            self.changed.notify_all();
        } else {
            ticket.reject(
                py,
                PyRuntimeError::new_err("decoder micro-batch queue is closed")
                    .into_value(py)
                    .into_any(),
            )?;
        }
        Ok(ticket)
    }
    fn snapshot(&self) -> Vec<Arc<Item>> {
        self.state.lock().unwrap().queue.iter().cloned().collect()
    }
    fn choose(self: &Arc<Self>, py: Python<'_>) -> PyResult<(Vec<Arc<Item>>, Option<Duration>)> {
        let snapshot = self.snapshot();
        let mut heads = vec![];
        let mut keys = HashSet::new();
        for item in snapshot {
            if keys.insert(item.key.clone()) {
                heads.push(item);
            }
        }
        if heads.is_empty() {
            return Ok((vec![], None));
        }
        let anchor = if self.prioritize_first_chunk {
            heads
                .iter()
                .min_by(|left, right| {
                    let l_ctrl = left.kind != Kind::Generic && left.kind != Kind::Chunk;
                    let r_ctrl = right.kind != Kind::Generic && right.kind != Kind::Chunk;
                    r_ctrl
                        .cmp(&l_ctrl)
                        .then_with(|| left.priority.cmp(&right.priority))
                        .then_with(|| left.serial.cmp(&right.serial))
                })
                .cloned()
                .unwrap()
        } else {
            heads[0].clone()
        };
        if anchor.kind != Kind::Generic && anchor.kind != Kind::Chunk {
            return Ok((vec![anchor.clone()], Some(Duration::ZERO)));
        }
        if anchor.kind == Kind::Chunk && anchor.empty_final {
            return Ok((vec![anchor], Some(Duration::ZERO)));
        }
        let streams = self.streams();
        if let Some(pos) = heads.iter().position(|item| item.serial == anchor.serial) {
            if pos != 0 {
                let chosen = heads.remove(pos);
                heads.insert(0, chosen);
            }
        }
        let mut compatible = vec![];
        for item in heads {
            if item.kind != anchor.kind || (item.kind == Kind::Chunk && item.empty_final) {
                continue;
            }
            if item.kind == Kind::Chunk && item.batch.lock().unwrap().is_none() {
                let active = {
                    let state = item.work.owner.state.lock().unwrap();
                    state.payload.as_ref().map(|p| p.clone_ref(py))
                };
                if let Some(payload) = active {
                    let streams = streams.as_ref().ok_or_else(|| {
                        PyRuntimeError::new_err("ordered stream contract is missing")
                    })?;
                    let state = {
                        let records = streams.store.records.lock().unwrap();
                        records.get(&item.key).map(|r| r.state.clone_ref(py))
                    };
                    let result = match state {
                        Some(state) => streams.batch_key.call1(py, (payload, state)),
                        None => Err(streams.store.error(
                            py,
                            "UnknownStreamError",
                            format!("unknown decoder stream: {:?}", item.key),
                        )),
                    };
                    match result {
                        Ok(key) => *item.batch.lock().unwrap() = Some(key),
                        Err(error) => {
                            self.remove(&[item.serial]);
                            if item.work.claim()? && self.fail(py, &[item.clone()], error) {
                                return Ok((vec![], Some(Duration::ZERO)));
                            }
                            continue;
                        }
                    }
                } else {
                    self.remove(&[item.serial]);
                    item.work.wait(py, None)?;
                    continue;
                }
            }
            let left = anchor
                .batch
                .lock()
                .unwrap()
                .as_ref()
                .map(|v| v.clone_ref(py));
            let right = item.batch.lock().unwrap().as_ref().map(|v| v.clone_ref(py));
            let same = match (left, right) {
                (Some(left), Some(right)) => left.bind(py).eq(right.bind(py))?,
                _ => false,
            };
            if same {
                compatible.push(item);
                if compatible.len() == self.max {
                    break;
                }
            }
        }
        if compatible.is_empty() {
            return Ok((vec![], Some(Duration::ZERO)));
        }
        let age = (self.epoch + self.origin.elapsed().as_secs_f64() - anchor.enqueued).max(0.);
        let left = self.wait.saturating_sub(Duration::from_secs_f64(age));
        let ready =
            compatible.len() >= self.max || left.is_zero() || self.state.lock().unwrap().sealed;
        Ok((
            if ready { compatible } else { vec![] },
            Some(if ready { Duration::ZERO } else { left }),
        ))
    }
    fn remove(&self, serials: &[u64]) {
        let removed = {
            let mut state = self.state.lock().unwrap();
            let mut kept = VecDeque::new();
            let mut removed = vec![];
            while let Some(item) = state.queue.pop_front() {
                if serials.contains(&item.serial) {
                    removed.push(item);
                } else {
                    kept.push_back(item);
                }
            }
            state.queue = kept;
            removed
        };
        drop(removed);
    }
    fn sweep(&self, py: Python<'_>, all: bool) -> PyResult<Vec<Py<PyAny>>> {
        let Some(streams) = self.streams() else {
            return Ok(vec![]);
        };
        streams.activate.call0(py)?;
        let now = streams.store.now(py)?;
        let mut values = {
            let mut records = streams.store.records.lock().unwrap();
            records
                .iter_mut()
                .filter_map(|(key, r)| {
                    if r.leased.is_none()
                        && r.pending == 0
                        && (all || r.expires.is_some_and(|end| end <= now) || r.abort_requested)
                    {
                        r.abort_requested = true;
                        Some((
                            r.serial,
                            key.clone(),
                            r.key.clone_ref(py),
                            r.state.clone_ref(py),
                        ))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut keys = vec![];
        let mut first = None;
        values.sort_by_key(|(serial, _, _, _)| *serial);
        for (_, identity, key, state) in values {
            match streams.abort.call1(py, (state,)) {
                Ok(_) => {
                    self.complete_device(py)?;
                    let removed = streams.store.records.lock().unwrap().remove(&identity);
                    drop(removed);
                    keys.push(key);
                }
                Err(error) => {
                    if first.is_none() {
                        first = Some(error);
                    }
                }
            }
        }
        match first {
            Some(error) => Err(error),
            None => Ok(keys),
        }
    }

    fn process(&self, py: Python<'_>, items: &[Arc<Item>]) -> PyResult<Vec<Py<PyAny>>> {
        let Some(first) = items.first() else {
            return Ok(vec![]);
        };
        let streams = self.streams();
        if first.kind == Kind::Generic {
            let values = items
                .iter()
                .map(|item| {
                    let batch = item
                        .batch
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|v| v.clone_ref(py))
                        .unwrap_or_else(|| py.None());
                    self.callback(py, 1)?.unwrap().call1(
                        py,
                        (
                            item.display.clone_ref(py),
                            batch,
                            item.enqueued,
                            Py::new(py, item.work.clone())?,
                        ),
                    )
                })
                .collect::<PyResult<Vec<_>>>()?;
            return self
                .callback(py, 0)?
                .unwrap()
                .call1(py, (PyList::new(py, values)?,))?
                .extract(py);
        }
        let streams =
            streams.ok_or_else(|| PyRuntimeError::new_err("ordered stream contract is missing"))?;
        streams.activate.call0(py)?;
        match first.kind {
            Kind::Begin => {
                let input = first.work.payload(py)?;
                let input = input.bind(py).downcast::<PyTuple>()?;
                let context = input.get_item(0)?;
                let ttl = input.get_item(1)?.extract::<Option<f64>>()?;
                let state = streams.create.call1(py, (context,))?;
                first.temporaries.lock().unwrap().push(state.clone_ref(py));
                if let Err(error) = streams.store.begin(
                    py,
                    first.key.clone(),
                    first.display.clone_ref(py),
                    state.clone_ref(py),
                    0,
                    ttl,
                ) {
                    streams.abort.call1(py, (state,))?;
                    return Err(error);
                }
                // The begin ticket itself retains the new state until the
                // device fence, so abort/TTL cannot remove it while creating.
                {
                    let mut records = streams.store.records.lock().unwrap();
                    records.get_mut(&first.key).unwrap().pending += 1;
                }
                let store = streams.store.clone();
                let key = first.key.clone();
                first.work.owner.state.lock().unwrap().cleanup =
                    Some(Cleanup::Native(Box::new(move |py| {
                        store.release_pending(py, &key).map(|_| ())
                    })));
                Ok(vec![state])
            }
            Kind::Abort => {
                let state = {
                    let records = streams.store.records.lock().unwrap();
                    if let Some(record) = records.get(&first.key) {
                        if record.leased.is_some() || record.pending != 0 {
                            return Err(PyRuntimeError::new_err(
                                "stream abort reached an undrained physical fence",
                            ));
                        }
                    }
                    records.get(&first.key).map(|r| r.state.clone_ref(py))
                };
                let found = state.is_some();
                if let Some(state) = state {
                    streams.abort.call1(py, (state,))?;
                }
                Ok(vec![found
                    .into_pyobject(py)?
                    .to_owned()
                    .into_any()
                    .unbind()])
            }
            Kind::Sweep => Ok(vec![PyTuple::new(py, self.sweep(py, false)?)?
                .into_any()
                .unbind()]),
            Kind::Chunk => {
                let mut states = vec![];
                let result = (|| -> PyResult<Vec<Py<PyAny>>> {
                    for item in items {
                        // Admission retained the original state before abort sealed
                        // this stream. Already accepted work keeps its right to drain.
                        let state = streams
                            .store
                            .reserve_accepted(py, &item.key, item.sequence)?;
                        states.push(state);
                    }
                    let chunks = items
                        .iter()
                        .map(|i| i.work.payload(py))
                        .collect::<PyResult<Vec<_>>>()?;
                    if items.len() == 1 && items[0].final_chunk {
                        let frame_count = chunks[0]
                            .bind(py)
                            .getattr("frame_count")
                            .ok()
                            .and_then(|v| v.extract::<usize>().ok());
                        if frame_count == Some(0) {
                            let item = &items[0];
                            let state = &states[0];
                            let tail = streams.finalize.call1(py, (state.clone_ref(py),))?;
                            let mut parts = vec![];
                            if !tail.is_none(py) {
                                item.temporaries.lock().unwrap().push(tail.clone_ref(py));
                                parts.push(tail);
                            }
                            return Ok(vec![streams
                                .response
                                .call1(py, (PyTuple::new(py, parts)?, true))?]);
                        }
                    }
                    let outputs: Vec<Py<PyAny>> = self
                        .callback(py, 0)?
                        .unwrap()
                        .call1(
                            py,
                            (
                                PyList::new(py, &chunks)?,
                                PyList::new(py, &states)?,
                                PyList::new(
                                    py,
                                    items.iter().map(|i| {
                                        (self.epoch + self.origin.elapsed().as_secs_f64()
                                            - i.enqueued)
                                            .max(0.)
                                    }),
                                )?,
                            ),
                        )?
                        .extract(py)?;
                    if outputs.len() != items.len() {
                        return Err(PyRuntimeError::new_err(
                            "decoder batch output cardinality mismatch",
                        ));
                    }
                    for (item, output) in items.iter().zip(outputs.iter()) {
                        item.temporaries.lock().unwrap().push(output.clone_ref(py));
                    }
                    let mut responses = vec![];
                    for ((item, state), output) in items.iter().zip(states.iter()).zip(outputs) {
                        let chunk = item.work.payload(py)?;
                        streams
                            .apply
                            .call1(py, (state.clone_ref(py), chunk, output.clone_ref(py)))?;
                        let mut parts = vec![output];
                        if item.final_chunk {
                            let tail = streams.finalize.call1(py, (state.clone_ref(py),))?;
                            if !tail.is_none(py) {
                                item.temporaries.lock().unwrap().push(tail.clone_ref(py));
                                parts.push(tail);
                            }
                        }
                        responses.push(
                            streams
                                .response
                                .call1(py, (PyTuple::new(py, parts)?, item.final_chunk))?,
                        );
                    }
                    Ok(responses)
                })();
                result
            }
            Kind::Generic => unreachable!(),
        }
    }
    fn fail(self: &Arc<Self>, py: Python<'_>, items: &[Arc<Item>], mut error: PyErr) -> bool {
        let mut unknown = self.state.lock().unwrap().quarantined;
        if !unknown {
            if let Ok(Some(fence)) = self.callback(py, 3) {
                match fence.call0(py) {
                    Ok(_) => {
                        let _ = py
                            .import("omni_flow.utils.native_runtime.errors")
                            .and_then(|m| {
                                m.call_method1("clear_completed_frames", (error.value(py),))
                            });
                    }
                    Err(failed) => {
                        let original = error;
                        error = py
                            .import("omni_flow.utils.native_runtime.errors")
                            .and_then(|m| m.getattr("EngineTerminalUnconfirmed"))
                            .and_then(|class| {
                                class.call1((format!(
                                    "stream compute physical completion failed: {failed}"
                                ),))
                            })
                            .map(PyErr::from_value)
                            .unwrap_or_else(|e| e);
                        error.set_cause(py, Some(original));
                        {
                            let mut state = self.state.lock().unwrap();
                            state.error = Some(error.clone_ref(py));
                            state.quarantined = true;
                        }
                        unknown = true;
                        // Unknown can never drop the original state/payload owner.
                    }
                }
            }
        }
        if !unknown {
            if let Some(streams) = self.streams() {
                for item in items {
                    let leased = streams
                        .store
                        .records
                        .lock()
                        .unwrap()
                        .get(&item.key)
                        .and_then(|r| r.leased);
                    if leased == Some(item.sequence) && item.kind == Kind::Chunk {
                        let _ = streams.store.settle(py, &item.key, item.sequence, false);
                    }
                }
            }
            if let Ok(detached) = py
                .import("omni_flow.utils.native_runtime.errors")
                .and_then(|m| m.call_method1("detached_error", (error.value(py),)))
            {
                error = PyErr::from_value(detached);
            }
        }
        for item in items {
            let value = error.clone_ref(py).into_value(py).into_any();
            if unknown {
                let _ = item.work.quarantine(py, value);
                std::mem::forget(item.clone());
            } else {
                let held = std::mem::take(&mut *item.temporaries.lock().unwrap());
                drop(held);
                let _ = item.work.complete(py, None, Some(value));
            }
        }
        unknown
    }
    fn run(self: Arc<Self>) {
        let initialized = super::super::python::with_python(|py| {
            let ident = py
                .import("threading")?
                .call_method0("get_ident")?
                .extract()?;
            self.state.lock().unwrap().worker_ident = ident;
            match self.callback(py, 2)? {
                Some(callback) => callback.call0(py).map(|_| ()),
                None => Ok(()),
            }
        });
        {
            let mut state = self.state.lock().unwrap();
            state.ready = true;
            if let Err(error) = initialized {
                state.error = Some(error);
                state.done = true;
            }
        }
        self.changed.notify_all();
        if self.state.lock().unwrap().done {
            return;
        }
        let mut swept = Instant::now();
        loop {
            let closed = {
                let state = self.state.lock().unwrap();
                state.sealed || state.error.is_some()
            };
            if closed {
                break;
            }
            let interval = self.streams().and_then(|s| s.interval);
            if interval.is_some_and(|v| swept.elapsed() >= v) {
                let result = super::super::python::with_python(|py| self.sweep(py, false));
                swept = Instant::now();
                if let Err(error) = result {
                    super::super::python::with_python(|py| {
                        self.state.lock().unwrap().error = Some(error.clone_ref(py));
                    });
                    break;
                }
            }
            let revision = self.state.lock().unwrap().revision;
            let selected = super::super::python::with_python(|py| self.choose(py));
            let (items, wait) = match selected {
                Ok(value) => value,
                Err(error) => {
                    super::super::python::with_python(|py| {
                        self.state.lock().unwrap().error = Some(error.clone_ref(py))
                    });
                    break;
                }
            };
            if items.is_empty() {
                let state = self.state.lock().unwrap();
                if state.sealed || state.error.is_some() {
                    break;
                }
                if state.revision != revision {
                    continue;
                }
                let remaining = interval.map(|v| v.saturating_sub(swept.elapsed()));
                let timeout = match (wait, remaining) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if timeout.is_some_and(|v| v.is_zero()) {
                    continue;
                }
                if let Some(timeout) = timeout {
                    drop(self.changed.wait_timeout(state, timeout).unwrap());
                } else {
                    drop(self.changed.wait(state).unwrap());
                }
                continue;
            }
            self.remove(&items.iter().map(|i| i.serial).collect::<Vec<_>>());
            let failed = super::super::python::with_python(|py| -> PyResult<bool> {
                let mut active = vec![];
                for item in items {
                    if item.work.claim()? {
                        active.push(item);
                    } else {
                        item.work.wait(py, None)?;
                    }
                }
                if active.is_empty() {
                    return Ok(false);
                }
                match self.process(py, &active) {
                    Ok(outputs) => {
                        // Preserve every returned value, including a malformed
                        // excess result, until its numerical stream is joined.
                        if let Some(first) = active.first() {
                            for value in &outputs {
                                first.temporaries.lock().unwrap().push(value.clone_ref(py));
                            }
                        }
                        if outputs.len() != active.len() {
                            return Ok(self.fail(
                                py,
                                &active,
                                PyRuntimeError::new_err(
                                    "decoder batch returned wrong number of outputs",
                                ),
                            ));
                        }
                        // Keep even successful output owners through their
                        // stream completion. A failed fence must not drop them.
                        for (item, value) in active.iter().zip(outputs.iter()) {
                            item.temporaries.lock().unwrap().push(value.clone_ref(py));
                        }
                        if active.iter().any(|item| item.kind != Kind::Sweep) {
                            if let Err(error) = self.complete_device(py) {
                                return Ok(self.fail(py, &active, error));
                            }
                        }
                        if let Err(error) = self.settle_success(py, &active) {
                            return Ok(self.fail(py, &active, error));
                        }
                        for (item, value) in active.iter().zip(outputs) {
                            let held = std::mem::take(&mut *item.temporaries.lock().unwrap());
                            drop(held);
                            item.work.complete(py, Some(value), None)?;
                        }
                        Ok(false)
                    }
                    Err(error) => Ok(self.fail(py, &active, error)),
                }
            });
            match failed {
                Ok(false) => (),
                Ok(true) => break,
                Err(error) => {
                    super::super::python::with_python(|py| {
                        self.state.lock().unwrap().error = Some(error.clone_ref(py))
                    });
                    break;
                }
            }
        }
        super::super::python::with_python(|py| {
            let (pending, cancelled) = {
                let mut state = self.state.lock().unwrap();
                state.sealed = true;
                (
                    state.queue.drain(..).collect::<Vec<_>>(),
                    std::mem::take(&mut state.cancelled),
                )
            };
            for item in &pending {
                let _ = item.work.cancel(py);
            }
            for item in &pending {
                let _ = item.work.wait(py, None);
            }
            for item in cancelled {
                let _ = item.wait(py, None);
            }
            let mut failure = self
                .state
                .lock()
                .unwrap()
                .error
                .as_ref()
                .map(|e| e.clone_ref(py));
            let quarantined = self.state.lock().unwrap().quarantined;
            let cleanup = if !quarantined {
                self.sweep(py, true).map(|_| ())
            } else {
                Err(PyRuntimeError::new_err(
                    "stream worker retains unconfirmed state",
                ))
            };
            if quarantined {
                std::mem::forget(self.clone());
            }
            if let Err(error) = cleanup {
                if failure.is_none() {
                    failure = Some(error);
                }
                if !quarantined {
                    std::mem::forget(self.clone());
                }
            } else {
                let streams = self.streams.lock().unwrap().take();
                let callbacks = self.callbacks.lock().unwrap().take();
                drop(streams);
                drop(callbacks);
            }
            let close = {
                let mut state = self.state.lock().unwrap();
                if let Some(error) = &failure {
                    state.error = Some(error.clone_ref(py));
                }
                state.close.clone()
            };
            if let Some(close) = close {
                let _ = close.complete(
                    py,
                    Some(py.None()),
                    failure.map(|e| e.into_value(py).into_any()),
                );
            }
            self.state.lock().unwrap().done = true;
            self.changed.notify_all();
        });
    }
    fn close(&self, py: Python<'_>) -> PyResult<QueuedCompute> {
        self.check()?;
        let mut state = self.state.lock().unwrap();
        if let Some(close) = &state.close {
            return Ok(close.clone());
        }
        let close = work(py.None(), self.business.clone(), None);
        close.claim()?;
        state.sealed = true;
        state.revision += 1;
        state.close = Some(close.clone());
        // The worker may already have failed. Preserve that original failure.
        if state.done {
            let error = state.error.as_ref().map(|e| e.clone_ref(py));
            drop(state);
            close.complete(
                py,
                Some(py.None()),
                error.map(|e| e.into_value(py).into_any()),
            )?;
        } else {
            drop(state);
            self.changed.notify_all();
        }
        Ok(close)
    }
}
#[pyclass(
    name = "NativeStreamingCompute",
    module = "omni_flow.utils.native_runtime"
)]
struct NativeScheduler {
    owner: Arc<Scheduler>,
}
#[pymethods]
impl NativeScheduler {
    #[new]
    #[pyo3(signature=(process_batch,business,item_type,max_batch_size=8,max_wait_ms=5.,initialize=None,failure_fence=None,thread_name="omni-stream-compute",completion_fence=None,prioritize_first_chunk=false))]
    fn new(
        py: Python<'_>,
        process_batch: Py<PyAny>,
        business: PyRef<'_, BusinessSession>,
        item_type: Py<PyAny>,
        max_batch_size: usize,
        max_wait_ms: f64,
        initialize: Option<Py<PyAny>>,
        failure_fence: Option<Py<PyAny>>,
        thread_name: &str,
        completion_fence: Option<Py<PyAny>>,
        prioritize_first_chunk: bool,
    ) -> PyResult<Self> {
        if max_batch_size == 0 || !max_wait_ms.is_finite() || max_wait_ms < 0. {
            return Err(PyValueError::new_err("invalid stream batch size or wait"));
        }
        if business.pid() != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "stream business session inherited across fork",
            ));
        }
        let wait = Duration::try_from_secs_f64(max_wait_ms / 1000.)
            .map_err(|_| PyValueError::new_err("stream batch wait overflow"))?;
        let owner = Arc::new(Scheduler {
            pid: std::process::id(),
            state: Mutex::new(State {
                quarantined: false,
                worker_ident: 0,
                queue: VecDeque::new(),
                cancelled: vec![],
                serial: 0,
                revision: 0,
                sealed: false,
                ready: false,
                done: false,
                error: None,
                close: None,
            }),
            changed: Condvar::new(),
            callbacks: Mutex::new(Some(Callbacks {
                process: process_batch,
                item_type,
                initialize,
                failure_fence,
                completion_fence,
            })),
            business: business.clone(),
            streams: Mutex::new(None),
            max: max_batch_size,
            wait,
            prioritize_first_chunk,
            origin: Instant::now(),
            epoch: py.import("time")?.call_method0("monotonic")?.extract()?,
        });
        let run = owner.clone();
        std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || run.run())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.without_gil(|| {
            let mut state = owner.state.lock().unwrap();
            while !state.ready {
                state = owner.changed.wait(state).unwrap();
            }
        });
        owner.require(py)?;
        Ok(Self { owner })
    }
    #[pyo3(signature=(store,create,batch_key,apply,finalize,abort,response,activate,sweep_interval=None))]
    fn bind_streams(
        &self,
        store: PyRef<'_, NativeStore>,
        create: Py<PyAny>,
        batch_key: Py<PyAny>,
        apply: Py<PyAny>,
        finalize: Py<PyAny>,
        abort: Py<PyAny>,
        response: Py<PyAny>,
        activate: Py<PyAny>,
        sweep_interval: Option<f64>,
    ) -> PyResult<()> {
        self.owner.check()?;
        store.inner.check()?;
        let interval = sweep_interval
            .map(|v| {
                if !v.is_finite() || v <= 0. {
                    return Err(PyValueError::new_err(
                        "sweep interval must be finite and > 0",
                    ));
                }
                Duration::try_from_secs_f64(v)
                    .map_err(|_| PyValueError::new_err("sweep interval overflow"))
            })
            .transpose()?;
        let mut state = self.owner.state.lock().unwrap();
        if state.serial != 0 || state.sealed {
            return Err(PyRuntimeError::new_err(
                "stream contract must be bound before admission",
            ));
        }
        let mut bound = self.owner.streams.lock().unwrap();
        if bound.is_some() {
            return Err(PyRuntimeError::new_err("stream contract already bound"));
        }
        *bound = Some(Arc::new(Streams {
            store: store.inner.clone(),
            create,
            batch_key,
            apply,
            finalize,
            abort,
            response,
            activate,
            interval,
        }));
        drop(bound);
        state.revision += 1;
        drop(state);
        self.owner.changed.notify_all();
        Ok(())
    }
    #[pyo3(signature=(stream_key,batch_key,payload,on_complete=None,priority=1))]
    fn submit(
        &self,
        py: Python<'_>,
        stream_key: Py<PyAny>,
        batch_key: Py<PyAny>,
        payload: Py<PyAny>,
        on_complete: Option<Py<PyAny>>,
        priority: i32,
    ) -> PyResult<QueuedCompute> {
        self.owner.enqueue(
            py,
            stream_state::key(stream_key.bind(py))?,
            stream_key,
            Kind::Generic,
            payload,
            Some(batch_key),
            0,
            priority,
            false,
            false,
            on_complete.map(Cleanup::Python),
        )
    }
    #[pyo3(signature=(stream_key,context,ttl_seconds=None))]
    fn begin(
        &self,
        py: Python<'_>,
        stream_key: Py<PyAny>,
        context: Py<PyAny>,
        ttl_seconds: Option<f64>,
    ) -> PyResult<QueuedCompute> {
        let payload = PyTuple::new(
            py,
            [context, ttl_seconds.into_pyobject(py)?.into_any().unbind()],
        )?
        .into_any()
        .unbind();
        self.owner.enqueue(
            py,
            stream_state::key(stream_key.bind(py))?,
            stream_key,
            Kind::Begin,
            payload,
            None,
            0,
            0,
            false,
            false,
            None,
        )
    }
    fn submit_chunk(&self, py: Python<'_>, chunk: Py<PyAny>) -> PyResult<QueuedCompute> {
        self.owner.require(py)?;
        let streams = self
            .owner
            .streams()
            .ok_or_else(|| PyRuntimeError::new_err("stream contract missing"))?;
        let display = chunk.bind(py).getattr("stream_key")?.unbind();
        let key = stream_state::key(display.bind(py))?;
        let sequence: u64 = chunk.bind(py).getattr("sequence_no")?.extract()?;
        let final_chunk: bool = chunk.bind(py).getattr("is_final")?.extract()?;
        let frame_count: Option<usize> = chunk
            .bind(py)
            .getattr("frame_count")
            .ok()
            .and_then(|value| value.extract().ok())
            .flatten();
        let empty_final = final_chunk && frame_count == Some(0);
        streams.store.retain(py, &key)?;
        let store = streams.store.clone();
        let release_key = key.clone();
        let cleanup = Cleanup::Native(Box::new(move |py| {
            store.release_pending(py, &release_key).map(|_| ())
        }));
        let priority = if sequence == 0 { 0 } else { 1 };
        self.owner.enqueue(
            py,
            key,
            display,
            Kind::Chunk,
            chunk,
            None,
            sequence,
            priority,
            final_chunk,
            empty_final,
            Some(cleanup),
        )
    }
    fn abort(&self, py: Python<'_>, stream_key: Py<PyAny>) -> PyResult<QueuedCompute> {
        self.owner.require(py)?;
        let key = stream_state::key(stream_key.bind(py))?;
        if let Some(streams) = self.owner.streams() {
            let mut records = streams.store.records.lock().unwrap();
            if let Some(record) = records.get_mut(&key) {
                record.abort_requested = true;
            }
        }
        self.owner.enqueue(
            py,
            key,
            stream_key,
            Kind::Abort,
            py.None(),
            None,
            0,
            0,
            false,
            false,
            None,
        )
    }
    fn sweep(&self, py: Python<'_>) -> PyResult<QueuedCompute> {
        self.owner.enqueue(
            py,
            Default::default(),
            py.None(),
            Kind::Sweep,
            py.None(),
            None,
            0,
            1,
            false,
            false,
            None,
        )
    }
    fn close(&self, py: Python<'_>) -> PyResult<QueuedCompute> {
        self.owner.close(py)
    }
    #[getter]
    fn closed(&self) -> PyResult<bool> {
        self.owner.check()?;
        Ok(self.owner.state.lock().unwrap().done)
    }
    #[getter]
    fn sweep_interval(&self) -> PyResult<Option<f64>> {
        self.owner.check()?;
        Ok(self
            .owner
            .streams()
            .and_then(|s| s.interval)
            .map(|v| v.as_secs_f64()))
    }
    #[getter]
    fn worker_ident(&self) -> PyResult<u64> {
        self.owner.check()?;
        Ok(self.owner.state.lock().unwrap().worker_ident)
    }
    fn require_confirmed(&self, py: Python<'_>) -> PyResult<()> {
        self.owner.require(py)
    }
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeScheduler>()
}
