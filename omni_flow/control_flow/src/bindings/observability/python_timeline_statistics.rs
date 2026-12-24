//! Direct native statistics and report values; dict conversion is an explicit export boundary.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use super::{encode, output, parse, values};
use crate::observability::{
    aggregate::WindowedStat,
    report::{self, GlobalReport},
    stats::{RunningStat, TDigest},
    StatSnapshot,
};
use indexmap::IndexMap;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::{Arc, Mutex};
#[pyclass(name = "NativeTDigest", module = "omni_flow.control_flow._native")]
pub(super) struct NativeTDigest {
    digest: Arc<Mutex<TDigest>>,
}
#[pymethods]
impl NativeTDigest {
    #[new]
    #[pyo3(signature=(delta=100.0))]
    fn new(delta: f64) -> Self {
        Self {
            digest: Arc::new(Mutex::new(TDigest::new(delta))),
        }
    }
    #[pyo3(signature=(value,weight=1.0))]
    fn add(&self, py: Python<'_>, value: f64, weight: f64) {
        py.without_gil(|| self.digest.lock().unwrap().add(value, weight));
    }
    #[pyo3(signature=(other=None))]
    fn merge(&self, py: Python<'_>, other: Option<&Self>) {
        let Some(other) = other else {
            return;
        };
        let other = py.without_gil(|| other.digest.lock().unwrap().clone());
        py.without_gil(|| self.digest.lock().unwrap().merge(&other));
    }
    fn quantile(&self, py: Python<'_>, q: f64) -> f64 {
        py.without_gil(|| self.digest.lock().unwrap().quantile(q))
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || encode(self.digest.lock().unwrap().to_value()))
    }
    #[staticmethod]
    fn from_dict(raw: &Bound<'_, PyAny>) -> PyResult<Self> {
        let value = values::input(raw)?;
        Ok(Self {
            digest: Arc::new(Mutex::new(
                TDigest::from_value(&value).map_err(|e| PyValueError::new_err(e.to_string()))?,
            )),
        })
    }
    #[getter]
    fn delta(&self) -> f64 {
        self.digest.lock().unwrap().delta
    }
}
#[pyclass(
    name = "NativeRunningStat",
    module = "omni_flow.control_flow._native"
)]
pub(super) struct NativeRunningStat {
    stat: Mutex<RunningStat>,
    // Only SDK-visible aliases share a digest. Pure Rust statistical values
    // retain their ordinary deep Clone semantics for windows and aggregation.
    digest: Mutex<Arc<Mutex<TDigest>>>,
    digest_object: Mutex<Py<NativeTDigest>>,
}
impl NativeRunningStat {
    fn from_stat(py: Python<'_>, mut stat: RunningStat) -> PyResult<Self> {
        let digest = Arc::new(Mutex::new(std::mem::take(&mut stat.digest)));
        let object = Py::new(
            py,
            NativeTDigest {
                digest: digest.clone(),
            },
        )?;
        Ok(Self {
            stat: Mutex::new(stat),
            digest: Mutex::new(digest),
            digest_object: Mutex::new(object),
        })
    }
    fn snapshot(&self) -> RunningStat {
        let state = self.stat.lock().unwrap();
        let mut stat = state.clone();
        let digest = self.digest.lock().unwrap().clone();
        stat.digest = digest.lock().unwrap().clone();
        stat
    }
}
#[pymethods]
impl NativeRunningStat {
    #[new]
    #[pyo3(signature=(count=0,total=0.0,vmin=f64::INFINITY,vmax=f64::NEG_INFINITY,digest=None))]
    fn new(
        py: Python<'_>,
        count: u64,
        total: f64,
        vmin: f64,
        vmax: f64,
        digest: Option<Py<NativeTDigest>>,
    ) -> PyResult<Self> {
        let digest = match digest {
            Some(value) => value,
            None => Py::new(py, NativeTDigest::new(100.0))?,
        };
        let handle = digest.borrow(py).digest.clone();
        Ok(Self {
            stat: Mutex::new(RunningStat {
                count,
                total,
                vmin,
                vmax,
                ..Default::default()
            }),
            digest: Mutex::new(handle),
            digest_object: Mutex::new(digest),
        })
    }
    fn add(&self, py: Python<'_>, value: f64) {
        py.without_gil(|| {
            let mut stat = self.stat.lock().unwrap();
            let digest = self.digest.lock().unwrap().clone();
            stat.add_scalar(value);
            digest.lock().unwrap().add(value, 1.0);
        });
    }
    #[pyo3(signature=(other=None))]
    fn merge(&self, py: Python<'_>, other: Option<&Self>) {
        let Some(other) = other else {
            return;
        };
        let other = py.without_gil(|| other.snapshot());
        py.without_gil(|| {
            if other.count == 0 {
                return;
            }
            let mut stat = self.stat.lock().unwrap();
            let digest = self.digest.lock().unwrap().clone();
            stat.merge_scalar(&other);
            digest.lock().unwrap().merge(&other.digest);
        });
    }
    fn pct(&self, py: Python<'_>, q: f64) -> f64 {
        py.without_gil(|| {
            self.digest
                .lock()
                .unwrap()
                .clone()
                .lock()
                .unwrap()
                .quantile(q)
        })
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || encode(self.snapshot().to_value()))
    }
    #[getter]
    fn digest(&self, py: Python<'_>) -> Py<NativeTDigest> {
        self.digest_object.lock().unwrap().clone_ref(py)
    }
    #[setter]
    fn set_digest(&self, py: Python<'_>, other: Py<NativeTDigest>) {
        *self.digest.lock().unwrap() = other.borrow(py).digest.clone();
        *self.digest_object.lock().unwrap() = other;
    }
    #[staticmethod]
    fn from_dict(raw: &Bound<'_, PyAny>) -> PyResult<Self> {
        let value = values::input(raw)?;
        let stat =
            RunningStat::from_value(&value).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::from_stat(raw.py(), stat)
    }
    #[pyo3(signature=(qs=None))]
    fn percentiles(&self, py: Python<'_>, qs: Option<Vec<f64>>) -> PyResult<Py<PyAny>> {
        let qs = qs.unwrap_or_else(|| vec![0.1, 0.5, 0.9, 0.99]);
        let digest = self.digest.lock().unwrap().clone();
        let pairs = py.without_gil(|| {
            let mut digest = digest.lock().unwrap();
            qs.into_iter()
                .map(|q| (q, digest.quantile(q)))
                .collect::<Vec<_>>()
        });
        let out = PyDict::new(py);
        for (q, value) in pairs {
            out.set_item(q, value)?;
        }
        Ok(out.into_any().unbind())
    }
    #[getter]
    fn count(&self) -> u64 {
        self.stat.lock().unwrap().count
    }
    #[getter]
    fn total(&self) -> f64 {
        self.stat.lock().unwrap().total
    }
    #[getter]
    fn vmin(&self) -> f64 {
        self.stat.lock().unwrap().vmin
    }
    #[getter]
    fn vmax(&self) -> f64 {
        self.stat.lock().unwrap().vmax
    }
    #[getter]
    fn avg(&self) -> f64 {
        self.stat.lock().unwrap().avg()
    }
}
#[pyclass(
    name = "NativeWindowedStat",
    module = "omni_flow.control_flow._native"
)]
pub(super) struct NativeWindowedStat {
    stat: Mutex<WindowedStat>,
}
#[pymethods]
impl NativeWindowedStat {
    #[new]
    #[pyo3(signature=(bucket_sec=10,n_buckets=90))]
    fn new(bucket_sec: i64, n_buckets: usize) -> PyResult<Self> {
        if bucket_sec <= 0 || n_buckets == 0 {
            return Err(PyValueError::new_err("window buckets must be positive"));
        }
        Ok(Self {
            stat: Mutex::new(WindowedStat::new(bucket_sec, n_buckets)),
        })
    }
    fn add(&self, py: Python<'_>, value: f64, now_wall: f64) {
        py.without_gil(|| self.stat.lock().unwrap().add(value, now_wall));
    }
    fn window(&self, py: Python<'_>, span_sec: i64, now_wall: f64) -> PyResult<NativeRunningStat> {
        let stat = py.without_gil(|| self.stat.lock().unwrap().window(span_sec, now_wall));
        NativeRunningStat::from_stat(py, stat)
    }
}

// The map owns native statistic handles, not serialized Python dictionaries.
// data exposes those same handles so callers can inspect/update a statistic
// without copying its digest or maintaining a second statistics authority.
type SnapshotHandles = IndexMap<String, IndexMap<String, Py<NativeRunningStat>>>;
#[pyclass(
    name = "NativeStatSnapshot",
    module = "omni_flow.control_flow._native"
)]
pub(super) struct NativeStatSnapshot {
    data: Mutex<SnapshotHandles>,
}
impl NativeStatSnapshot {
    pub(super) fn from_snapshot(py: Python<'_>, snapshot: StatSnapshot) -> PyResult<Self> {
        let mut data = IndexMap::new();
        for (name, windows) in snapshot.data {
            let mut entries = IndexMap::new();
            for (window, stat) in windows {
                entries.insert(
                    window,
                    Py::new(py, NativeRunningStat::from_stat(py, stat)?)?,
                );
            }
            data.insert(name, entries);
        }
        Ok(Self {
            data: Mutex::new(data),
        })
    }
    fn snapshot(&self, py: Python<'_>) -> StatSnapshot {
        let data = self.data.lock().unwrap();
        StatSnapshot {
            data: data
                .iter()
                .map(|(name, windows)| {
                    (
                        name.clone(),
                        windows
                            .iter()
                            .map(|(window, stat)| (window.clone(), stat.borrow(py).snapshot()))
                            .collect(),
                    )
                })
                .collect(),
        }
    }
}
#[pymethods]
impl NativeStatSnapshot {
    #[new]
    #[pyo3(signature=(data=None))]
    fn new(data: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut out = IndexMap::new();
        if let Some(data) = data {
            for (name, windows) in data.iter() {
                let mut entries = IndexMap::new();
                for (window, stat) in windows.downcast::<PyDict>()?.iter() {
                    entries.insert(window.extract()?, stat.extract::<Py<NativeRunningStat>>()?);
                }
                out.insert(name.extract()?, entries);
            }
        }
        Ok(Self {
            data: Mutex::new(out),
        })
    }
    #[getter]
    fn data(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = PyDict::new(py);
        for (name, windows) in self.data.lock().unwrap().iter() {
            let entries = PyDict::new(py);
            for (window, stat) in windows {
                entries.set_item(window, stat.clone_ref(py))?;
            }
            result.set_item(name, entries)?;
        }
        Ok(result.into_any().unbind())
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let snapshot = self.snapshot(py);
        output(py, || encode(snapshot))
    }
    #[staticmethod]
    fn from_dict(raw: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_snapshot(raw.py(), parse(values::input(raw)?)?)
    }
    fn merge(&self, py: Python<'_>, other: &Self) -> PyResult<()> {
        let mut left = self.snapshot(py);
        let right = other.snapshot(py);
        py.without_gil(|| left.merge(&right));
        let next = Self::from_snapshot(py, left)?;
        *self.data.lock().unwrap() = next.data.into_inner().unwrap();
        Ok(())
    }
}

#[pyclass(
    name = "NativeGlobalReport",
    module = "omni_flow.control_flow._native"
)]
pub(super) struct NativeGlobalReport {
    report: Mutex<GlobalReport>,
}
#[pymethods]
impl NativeGlobalReport {
    #[new]
    fn new() -> Self {
        Self {
            report: Mutex::new(GlobalReport::default()),
        }
    }
    #[staticmethod]
    fn from_dict(raw: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            report: Mutex::new(parse(values::input(raw)?)?),
        })
    }
    fn merge_role(&self, py: Python<'_>, role: &str, snap: &NativeStatSnapshot) {
        let snap = snap.snapshot(py);
        py.without_gil(|| self.report.lock().unwrap().merge_role(role, snap));
    }
    #[getter]
    fn roles(&self, py: Python<'_>) -> Vec<String> {
        py.without_gil(|| self.report.lock().unwrap().roles())
    }
    fn snapshot_for(&self, py: Python<'_>, role: &str) -> PyResult<NativeStatSnapshot> {
        let snap = py.without_gil(|| self.report.lock().unwrap().snapshot_for(role));
        NativeStatSnapshot::from_snapshot(py, snap)
    }
    #[pyo3(signature=(windows=None))]
    fn render_text(&self, py: Python<'_>, windows: Option<Vec<String>>) -> String {
        let windows = windows.unwrap_or_else(|| vec!["cum".into(), "w60".into()]);
        py.without_gil(|| self.report.lock().unwrap().render_text(&windows))
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, || Ok(self.report.lock().unwrap().to_value()))
    }
}

#[pyfunction]
#[pyo3(signature=(snap,role="",windows=None))]
fn timeline_render_local(
    py: Python<'_>,
    snap: &NativeStatSnapshot,
    role: &str,
    windows: Option<Vec<String>>,
) -> String {
    let snap = snap.snapshot(py);
    let windows = windows.unwrap_or_else(|| vec!["cum".into(), "w60".into()]);
    py.without_gil(|| report::render_local(&snap, role, &windows))
}

#[pyfunction]
fn timeline_merge_results(
    py: Python<'_>,
    results: &Bound<'_, PyAny>,
) -> PyResult<NativeGlobalReport> {
    let results = parse(values::input(results)?)?;
    let report = py
        .without_gil(|| crate::observability::collector::merge_results(&results))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(NativeGlobalReport {
        report: Mutex::new(report),
    })
}
#[pyfunction]
fn timeline_request_trace_report(
    py: Python<'_>,
    traces: &Bound<'_, PyAny>,
) -> PyResult<NativeGlobalReport> {
    let traces: Vec<serde_json::Value> = parse(values::input(traces)?)?;
    let report = py
        .without_gil(|| crate::observability::collector::request_trace_report(&traces))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(NativeGlobalReport {
        report: Mutex::new(report),
    })
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeStatSnapshot>()?;
    module.add_class::<NativeGlobalReport>()?;
    module.add_function(wrap_pyfunction!(timeline_render_local, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_merge_results, module)?)?;
    module.add_function(wrap_pyfunction!(timeline_request_trace_report, module)?)?;
    Ok(())
}
