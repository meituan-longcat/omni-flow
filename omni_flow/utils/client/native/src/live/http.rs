use omni_native_runtime::bindings::python::PythonBoundary;
use super::*;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[pyclass]
pub struct NativeHttpPool {
    pub(super) permits: Arc<tokio::sync::Semaphore>,
}
#[pymethods]
impl NativeHttpPool {
    #[new]
    fn new(limit: usize) -> PyResult<Self> {
        if limit == 0 {
            return Err(PyRuntimeError::new_err(
                "HTTP connection limit must be positive",
            ));
        }
        Ok(Self {
            permits: Arc::new(tokio::sync::Semaphore::new(limit)),
        })
    }
}
#[derive(Deserialize)]
struct Spec {
    url: String,
    method: String,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    connect_timeout: Option<f64>,
    socket_timeout: Option<f64>,
    read_timeout: Option<f64>,
    total_timeout: Option<f64>,
    #[serde(default)]
    redirects: bool,
    #[serde(default = "verify")]
    verify_tls: bool,
}
fn verify() -> bool {
    true
}
struct State {
    response: Option<hyper::body::Incoming>,
    driver: Option<tokio::task::JoinHandle<std::result::Result<(), hyper::Error>>>,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
    started: bool,
    finished: bool,
    read_timeout: Option<Duration>,
    deadline: Option<tokio::time::Instant>,
    deadline_task: Option<tokio::task::JoinHandle<()>>,
}
impl State {
    async fn drain(&mut self) {
        if let Some(timer) = self.deadline_task.take() {
            timer.abort();
            let _ = timer.await;
        }
        self.drain_io().await;
    }
    async fn drain_io(&mut self) {
        self.response.take();
        if let Some(driver) = self.driver.take() {
            driver.abort();
            let _ = driver.await;
        }
        self.permit.take();
        self.finished = true;
    }
}
#[pyclass]
pub struct NativeHttpExchange {
    state: Arc<Mutex<State>>,
    stop: Stop,
    pool: Arc<tokio::sync::Semaphore>,
    started: Arc<AtomicU64>,
    drained: Arc<AtomicU64>,
    expired: Arc<AtomicBool>,
}
#[pymethods]
impl NativeHttpExchange {
    #[new]
    fn new(pool: &NativeHttpPool) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                response: None,
                driver: None,
                permit: None,
                started: false,
                finished: false,
                read_timeout: None,
                deadline: None,
                deadline_task: None,
            })),
            stop: Stop::new(),
            pool: pool.permits.clone(),
            started: Arc::new(AtomicU64::new(0)),
            drained: Arc::new(AtomicU64::new(0)),
            expired: Arc::new(AtomicBool::new(false)),
        }
    }
    fn timing(&self) -> (u64, u64) {
        (
            self.started.load(Ordering::Acquire),
            self.drained.load(Ordering::Acquire),
        )
    }
    fn call_async(
        &self,
        py: Python<'_>,
        op: String,
        spec: String,
        body: Vec<u8>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let state = self.state.clone();
        let stop = self.stop.clone();
        let pool = self.pool.clone();
        let started = self.started.clone();
        let drained = self.drained.clone();
        let expired = self.expired.clone();
        if op == "close" {
            stop.stop();
        }
        bind(py, event_loop, port, async move {
            let state_owner = state.clone();
            let mut state = state.lock().await;
            if op == "close" {
                state.drain().await;
                if started.load(Ordering::Acquire) > 0 && drained.load(Ordering::Acquire) == 0 {
                    drained.store(crate::now(), Ordering::Release);
                }
                return Ok(("{}".into(), vec![]));
            }
            let deadline = state.deadline;
            let operation = async {
                match op.as_str() {
                    "start" => {
                        if state.started {
                            return Err("HTTP exchange already started".into());
                        }
                        state.started = true;
                        started.store(crate::now(), Ordering::Release);
                        let mut spec: Spec =
                            serde_json::from_str(&spec).map_err(|e| e.to_string())?;
                        state.read_timeout = duration(spec.read_timeout)?;
                        state.deadline = duration(spec.total_timeout)?
                            .map(deadline_after).transpose()?;
                        if let Some(at) = state.deadline {
                            let state_owner = state_owner.clone();
                            let stop = stop.clone();
                            let expired = expired.clone();
                            let drained = drained.clone();
                            state.deadline_task = Some(tokio::spawn(async move {
                                tokio::select! {biased;_=stop.cancelled()=>return, _=tokio::time::sleep_until(at)=>{}}
                                expired.store(true, Ordering::Release);
                                stop.stop();
                                let mut state = state_owner.lock().await;
                                // Do not join this timer from itself. Explicit close joins it
                                // after this physical drain, or aborts it before taking ownership.
                                state.drain_io().await;
                                if drained.load(Ordering::Acquire) == 0 {
                                    drained.store(crate::now(), Ordering::Release);
                                }
                            }));
                        }
                        let connect_deadline = duration(spec.connect_timeout)?
                            .map(deadline_after).transpose()?;
                        let remaining = min_timeout(
                            state.deadline.map(|at| {
                                at.saturating_duration_since(tokio::time::Instant::now())
                            }),
                            duration(spec.connect_timeout)?,
                        );
                        state.permit = Some(
                            timed(remaining, pool.acquire_owned())
                                .await?
                                .map_err(|e| e.to_string())?,
                        );
                        if let Some(at) = connect_deadline {
                            let remaining =
                                at.saturating_duration_since(tokio::time::Instant::now());
                            if remaining.is_zero() {
                                return Err("native HTTP connect timeout".into());
                            }
                            spec.connect_timeout = Some(remaining.as_secs_f64());
                        }
                        start(&mut state, spec, body).await
                    }
                    "read" => {
                        if state.finished {
                            return Ok(("{\"eof\":true}".into(), vec![]));
                        }
                        let timeout = state.read_timeout;
                        loop {
                            let response =
                                state.response.as_mut().ok_or("HTTP exchange not started")?;
                            let frame = timed(timeout, response.frame()).await?;
                            match frame {
                                Some(Ok(frame)) => {
                                    if let Ok(data) = frame.into_data() {
                                        if !data.is_empty() {
                                            return Ok(("{}".into(), data.to_vec()));
                                        }
                                    }
                                }
                                Some(Err(error)) => return Err(error.to_string()),
                                None => {
                                    state.drain().await;
                                    return Ok(("{\"eof\":true}".into(), vec![]));
                                }
                            }
                        }
                    }
                    _ => Err("unknown HTTP operation".into()),
                }
            };
            // Total request budget includes consumer backpressure between reads.
            // start establishes the deadline; its own total budget is inside start.
            let expires = async {
                match deadline {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            let result = tokio::select! {biased; _=stop.cancelled()=>Err(if expired.load(Ordering::Acquire) {"native HTTP timeout"} else {"HTTP exchange cancelled"}.into()), _=expires=>Err("native HTTP timeout".into()), result=operation=>result};
            if result.is_err() {
                state.drain().await;
            }
            if state.finished
                && started.load(Ordering::Acquire) > 0
                && drained.load(Ordering::Acquire) == 0
            {
                drained.store(crate::now(), Ordering::Release);
            }
            result
        })
    }
}
impl Drop for NativeHttpExchange {
    fn drop(&mut self) {
        self.stop.stop();
        let state = self.state.clone();
        let _ = omni_native_runtime::io::submit(async move {
            state.lock().await.drain().await;
        });
    }
}
fn duration(value: Option<f64>) -> Result<Option<Duration>> {
    value
        .map(|v| {
            if v.is_finite() && v > 0.0 {
                let duration = Duration::try_from_secs_f64(v)
                    .map_err(|_| "timeout exceeds native duration range".to_owned())?;
                deadline_after(duration)?;
                Ok(duration)
            } else {
                Err("timeout must be finite and positive".into())
            }
        })
        .transpose()
}
fn min_timeout(a: Option<Duration>, b: Option<Duration>) -> Option<Duration> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, None) => a,
        (None, b) => b,
    }
}
async fn timed<F: std::future::Future>(timeout: Option<Duration>, future: F) -> Result<F::Output> {
    match timeout {
        Some(d) => tokio::time::timeout_at(deadline_after(d)?, future)
            .await
            .map_err(|_| "native HTTP timeout".into()),
        None => Ok(future.await),
    }
}
async fn start(state: &mut State, mut spec: Spec, mut body: Vec<u8>) -> Result<Output> {
    let total = state
        .deadline
        .map(|at| at.saturating_duration_since(tokio::time::Instant::now()));
    timed(total, async {
        let mut url = url::Url::parse(&spec.url).map_err(|e| e.to_string())?;
        for hop in 0..=10 {
            state.response.take();
            if let Some(driver) = state.driver.take() {
                driver.abort();
                let _ = driver.await;
            }
            state.finished = false;
            let connect = async {
                let socket = crate::transport::connect(url.as_str(), spec.verify_tls)
                    .await
                    .map_err(|e| e.to_string())?;
                hyper::client::conn::http1::handshake::<_, Full<Bytes>>(TokioIo::new(socket))
                    .await
                    .map_err(|e| e.to_string())
            };
            let (mut sender, driver) = timed(
                min_timeout(
                    duration(spec.connect_timeout)?,
                    duration(spec.socket_timeout)?,
                ),
                connect,
            )
            .await??;
            state.driver = Some(tokio::spawn(driver));
            let uri: hyper::Uri = url
                .as_str()
                .parse::<hyper::Uri>()
                .map_err(|e| e.to_string())?;
            let mut request = hyper::Request::builder()
                .method(spec.method.as_str())
                .uri(uri.path_and_query().map(|x| x.as_str()).unwrap_or("/"))
                .header("host", uri.authority().ok_or("missing authority")?.as_str());
            for (key, value) in &spec.headers {
                request = request.header(key, value);
            }
            let request = request
                .body(Full::new(Bytes::from(body.clone())))
                .map_err(|e| e.to_string())?;
            let response = timed(state.read_timeout, sender.send_request(request))
                .await?
                .map_err(|e| e.to_string())?;
            let status = response.status().as_u16();
            if spec.redirects && matches!(status, 301 | 302 | 303 | 307 | 308) {
                if let Some(location) = response.headers().get("location") {
                    if hop == 10 {
                        return Err("too many HTTP redirects".into());
                    }
                    let next = url
                        .join(location.to_str().map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                    if next.origin() != url.origin() {
                        spec.headers.retain(|k, _| {
                            !matches!(
                                k.to_ascii_lowercase().as_str(),
                                "authorization" | "cookie" | "proxy-authorization" | "host"
                            )
                        });
                    }
                    if status == 303 && spec.method != "HEAD"
                        || matches!(status, 301 | 302) && spec.method == "POST"
                    {
                        spec.method = "GET".into();
                        body.clear();
                        spec.headers.retain(|k, _| {
                            !matches!(
                                k.to_ascii_lowercase().as_str(),
                                "content-length" | "content-type"
                            )
                        });
                    }
                    drop(response);
                    url = next;
                    continue;
                }
            }
            let headers = response
                .headers()
                .iter()
                .map(|(k, v)| {
                    (
                        k.as_str().to_owned(),
                        String::from_utf8_lossy(v.as_bytes()).into_owned(),
                    )
                })
                .collect::<BTreeMap<_, _>>();
            let metadata =
                serde_json::json!({"status":status,"headers":headers,"url":url.as_str()})
                    .to_string();
            state.response = Some(response.into_body());
            return Ok((metadata, vec![]));
        }
        Err("too many HTTP redirects".into())
    })
    .await?
}



struct PooledHttp1Conn {
    sender: hyper::client::conn::http1::SendRequest<Full<Bytes>>,
    driver: tokio::task::JoinHandle<std::result::Result<(), hyper::Error>>,
}

impl PooledHttp1Conn {
    fn is_reusable(&self) -> bool {
        !self.sender.is_closed() && !self.driver.is_finished()
    }
    async fn drain(&mut self) {
        self.driver.abort();
        let _ = (&mut self.driver).await;
    }
}

#[pyclass]
pub struct NativeSyncHttpClient {
    idle: Arc<Mutex<BTreeMap<(String, String, bool), Vec<PooledHttp1Conn>>>>,
    max_idle_per_origin: usize,
}

#[pymethods]
impl NativeSyncHttpClient {
    #[new]
    #[pyo3(signature=(max_idle_per_origin=32))]
    fn new(max_idle_per_origin: usize) -> Self {
        Self {
            idle: Arc::new(Mutex::new(BTreeMap::new())),
            max_idle_per_origin: max_idle_per_origin.max(1),
        }
    }

    #[pyo3(signature=(url,method,body,headers_json,timeout_s,verify_tls=true))]
    fn request(
        &self,
        py: Python<'_>,
        url: String,
        method: String,
        body: Vec<u8>,
        headers_json: String,
        timeout_s: f64,
        verify_tls: bool,
    ) -> PyResult<(u16, String, Vec<u8>, u64, u64, u64)> {
        let headers: BTreeMap<String, String> = serde_json::from_str(&headers_json)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let idle = self.idle.clone();
        let max_idle = self.max_idle_per_origin;
        let res = py.without_gil(|| {
            let pending = omni_native_runtime::io::submit(async move {
                sync_request_pooled(idle, max_idle, url, method, body, headers, timeout_s, verify_tls).await
            })
            .map_err(|e| e.to_string())?;
            omni_native_runtime::task::block_on(async move {
                pending.await.ok_or_else(|| "native IO stopped".to_owned())?
            })
        });
        res.map_err(PyRuntimeError::new_err)
    }
}

async fn sync_request_pooled(
    idle: Arc<Mutex<BTreeMap<(String, String, bool), Vec<PooledHttp1Conn>>>>,
    max_idle: usize,
    url: String,
    method: String,
    body: Vec<u8>,
    headers: BTreeMap<String, String>,
    timeout_s: f64,
    verify_tls: bool,
) -> Result<(u16, String, Vec<u8>, u64, u64, u64)> {
    let total_dur = duration(Some(timeout_s))?;
    let parsed: hyper::Uri = url.parse().map_err(|e: hyper::http::uri::InvalidUri| e.to_string())?;
    let scheme = parsed.scheme_str().ok_or("missing URL scheme")?.to_owned();
    let authority = parsed.authority().ok_or("missing URL authority")?.as_str().to_owned();
    let target = parsed.path_and_query().map_or("/", |v| v.as_str()).to_owned();
    let key = (scheme, authority.clone(), verify_tls);

    timed(total_dur, async move {
        for attempt in 0..2 {
            let mut conn_opt: Option<PooledHttp1Conn> = {
                let mut map = idle.lock().await;
                let entry = map.entry(key.clone()).or_default();
                let mut found = None;
                while let Some(c) = entry.pop() {
                    if c.is_reusable() {
                        found = Some(c);
                        break;
                    }
                }
                found
            };
            let reused = conn_opt.is_some();
            let mut conn = match conn_opt.take() {
                Some(c) => c,
                None => {
                    let socket = crate::transport::connect(&url, verify_tls)
                        .await
                        .map_err(|e| e.to_string())?;
                    let (sender, driver) =
                        hyper::client::conn::http1::handshake::<_, Full<Bytes>>(TokioIo::new(socket))
                            .await
                            .map_err(|e| e.to_string())?;
                    PooledHttp1Conn {
                        sender,
                        driver: tokio::spawn(driver),
                    }
                }
            };
            let mut req_builder = hyper::Request::builder()
                .method(method.as_str())
                .uri(&target)
                .header("host", &authority)
                .header("connection", "keep-alive");
            for (k, v) in &headers {
                if !k.eq_ignore_ascii_case("host") && !k.eq_ignore_ascii_case("connection") {
                    req_builder = req_builder.header(k.as_str(), v.as_str());
                }
            }
            let req = req_builder
                .body(Full::new(Bytes::from(body.clone())))
                .map_err(|e| e.to_string())?;
            let start_ns = crate::now();
            let resp = match conn.sender.send_request(req).await {
                Ok(r) => r,
                Err(e) => {
                    conn.drain().await;
                    if reused && attempt == 0 {
                        continue;
                    }
                    return Err(e.to_string());
                }
            };
            let headers_ns = crate::now();
            let status = resp.status().as_u16();
            let keep_alive = resp.version() != hyper::Version::HTTP_10
                && !resp
                    .headers()
                    .get_all(hyper::header::CONNECTION)
                    .iter()
                    .filter_map(|v| v.to_str().ok())
                    .flat_map(|v| v.split(','))
                    .any(|t| t.trim().eq_ignore_ascii_case("close"));
            let resp_headers: BTreeMap<String, String> = resp
                .headers()
                .iter()
                .map(|(k, v)| (k.as_str().to_owned(), String::from_utf8_lossy(v.as_bytes()).into_owned()))
                .collect();
            let resp_headers_json = serde_json::to_string(&resp_headers).map_err(|e| e.to_string())?;
            let collected = match resp.into_body().collect().await {
                Ok(b) => b.to_bytes().to_vec(),
                Err(e) => {
                    conn.drain().await;
                    return Err(e.to_string());
                }
            };
            let drained_ns = crate::now();
            if keep_alive && conn.is_reusable() {
                let mut map = idle.lock().await;
                let entry = map.entry(key).or_default();
                if entry.len() < max_idle {
                    entry.push(conn);
                } else {
                    drop(map);
                    conn.drain().await;
                }
            } else {
                conn.drain().await;
            }
            return Ok((status, resp_headers_json, collected, start_ns, headers_ns, drained_ns));
        }
        Err("pooled HTTP retry exhausted".into())
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_range_errors_do_not_panic() {
        for value in [f64::MAX, f64::INFINITY, f64::NAN, -1.0, 0.0] {
            assert!(duration(Some(value)).is_err());
        }
        assert!(duration(None).unwrap().is_none());
        assert_eq!(duration(Some(0.5)).unwrap(), Some(Duration::from_millis(500)));
        assert!(deadline_after(Duration::MAX).is_err());
    }

    #[tokio::test]
    async fn clock_overflow_rejects_before_polling_io() {
        let polled = std::sync::atomic::AtomicBool::new(false);
        let result = timed(Some(Duration::MAX), async {
            polled.store(true, Ordering::Release);
        }).await;
        assert!(result.unwrap_err().contains("native clock range"));
        assert!(!polled.load(Ordering::Acquire));
    }
}
