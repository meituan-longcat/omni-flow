//! External HTTP ownership. Parsing, keep-alive, bounded streaming, websocket IO,
//! disconnect and server drain run on the shared native IO runtime.
//! A route may call a native graph plan directly or an explicit business adapter.
use futures_util::{FutureExt, SinkExt, StreamExt};
use http_body_util::BodyExt;
use hyper::{body::{Body, Bytes, Frame, Incoming}, Request, Response};
use hyper_util::rt::{TokioIo, TokioTimer};
use std::{collections::HashMap, future::Future, io, net::SocketAddr, pin::Pin,
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, task::{Context, Poll}, time::Duration};
use tokio::sync::{mpsc, oneshot};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use tokio_tungstenite::tungstenite::{protocol::{Role, WebSocketConfig}, Message};

type BoxFuture = Pin<Box<dyn Future<Output = io::Result<()>> + Send>>;
pub type Handler = Arc<dyn Fn(HttpRequest, Arc<Exchange>) -> BoxFuture + Send + Sync>;
pub type Routes = HashMap<(String, String), Handler>;
pub struct HttpRequest {
    pub method: String,
    pub uri: String,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
    pub json: Option<std::result::Result<serde_json::Value,String>>,
    pub peer: SocketAddr,
}
/// Shared startup admission, applied before either native or Python handlers.
/// Readiness changes affect new requests; already admitted work keeps its lifetime.
pub struct ReadinessGate {
    ready: AtomicBool,
    header: String,
    token: String,
}
impl ReadinessGate {
    pub fn new(header: String, token: String) -> Self {
        Self { ready: AtomicBool::new(false), header, token }
    }
    pub fn ready(&self) -> bool { self.ready.load(Ordering::Acquire) }
    pub fn set_ready(&self, ready: bool) { self.ready.store(ready, Ordering::Release); }
    pub fn wrap(self: &Arc<Self>, handler: Handler) -> Handler {
        let gate = self.clone();
        Arc::new(move |request, exchange| {
            let admitted = gate.ready() || request.headers.iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(&gate.header))
                .is_some_and(|(_, value)| value == &gate.token);
            if admitted { return handler(request, exchange); }
            Box::pin(async move {
                exchange.start(503, vec![("content-type".into(), "application/json".into()),
                    ("retry-after".into(), "1".into())])?;
                exchange.write(Bytes::from_static(br#"{"status":"warming_up","error":"Service warmup is not complete"}"#)).await?;
                exchange.finish().await
            })
        })
    }
}

/// Fixed-size ingress milestones; disabled captures allocate no trace state.
/// Binding the graph identity reuses the existing timeline export and clock.
pub struct HttpTrace {
    events: Mutex<Vec<(&'static str,f64)>>,
    flushed: AtomicBool,
    binding: Mutex<Option<(crate::observability::TimelineRecorder,crate::observability::SpanKey)>>,
}
impl HttpTrace {
    fn new()->Option<Arc<Self>> {
        (crate::observability::config::is_enabled() || crate::observability::first_output::FirstOutput::enabled()).then(||Arc::new(Self {
            events:Mutex::new(vec![("http_headers_received",crate::observability::monotonic_now())]),
            binding:Mutex::new(None),flushed:AtomicBool::new(false),
        }))
    }
    pub fn mark(&self,tag:&'static str) {
        let mut events=self.events.lock().unwrap();
        if !events.iter().any(|(name,_)|*name==tag) {
            events.push((tag,crate::observability::monotonic_now()));
        }
        drop(events);
        if matches!(tag,"http_handler_drained"|"http_body_closed") {self.flush();}
    }
    fn flush(&self) {
        let events=self.events.lock().unwrap();
        if !events.iter().any(|(tag,_)|*tag=="http_handler_drained")
            || !events.iter().any(|(tag,_)|*tag=="http_body_closed") {return;}
        let Some((recorder,key))=self.binding.lock().unwrap().clone() else {return;};
        if self.flushed.swap(true,Ordering::AcqRel) {return;}
        let snapshot=events.clone();drop(events);
        if let Some(request)=key.request_key() {
            crate::observability::first_output::record_timestamps("http",&request,&snapshot);
        }
        for (tag,ts) in snapshot {recorder.record(key.clone(),tag,None,Some(ts));}
        recorder.close_span(&key);
    }
    pub fn bind(&self,recorder:crate::observability::TimelineRecorder,key:crate::observability::SpanKey) {
        let mut binding=self.binding.lock().unwrap();
        if binding.is_none() {*binding=Some((recorder,key));}
    }
}
struct Head {status: u16, headers: Vec<(String, String)>}
enum Chunk {Data(Bytes), End, Error}
/// One request owns its output channel and cancellation token. No request state
/// is recycled while a handler or response body still holds a reference.
pub struct Exchange {
    pub trace: Option<Arc<HttpTrace>>,
    head: Mutex<Option<oneshot::Sender<Head>>>,
    finished: Arc<AtomicBool>,
    output: mpsc::Sender<Chunk>,
    pub cancelled: CancellationToken,
    upgrade: Mutex<Option<hyper::upgrade::OnUpgrade>>,
    websocket_key: Option<String>,
    tracker: TaskTracker,
}
impl Exchange {
    pub fn start(&self, status: u16, headers: Vec<(String,String)>) -> io::Result<()> {
        hyper::StatusCode::from_u16(status).map_err(io::Error::other)?;
        for (key, value) in &headers {
            hyper::header::HeaderName::from_bytes(key.as_bytes()).map_err(io::Error::other)?;
            hyper::header::HeaderValue::from_str(value).map_err(io::Error::other)?;
        }
        if let Some(trace)=&self.trace {trace.mark("http_response_headers");}
        self.head.lock().unwrap().take().ok_or_else(||io::Error::other("response already started"))?
            .send(Head {status, headers}).map_err(|_|io::Error::new(io::ErrorKind::BrokenPipe,"HTTP disconnected"))
    }
    async fn send(&self, chunk: Chunk) -> io::Result<()> {
        tokio::select! {biased;
            _ = self.cancelled.cancelled() => Err(io::Error::new(io::ErrorKind::BrokenPipe,"HTTP disconnected")),
            result = self.output.send(chunk) => result.map_err(|_|io::Error::new(io::ErrorKind::BrokenPipe,"HTTP output closed")),
        }
    }
    /// Nonblocking submission needs no completion observer when capacity is
    /// already available. A failed reservation has no side effects or copies.
    pub fn try_write(&self, bytes:&[u8], eof:bool)->io::Result<bool> {
        if bytes.len()>64*1024 || (eof && !bytes.is_empty()) {return Ok(false);}
        if self.cancelled.is_cancelled() {return Err(io::Error::new(io::ErrorKind::BrokenPipe,"HTTP disconnected"));}
        if bytes.is_empty() && !eof {return Ok(true);}
        let permit=match self.output.try_reserve() {
            Ok(permit)=>permit,
            Err(mpsc::error::TrySendError::Full(_))=>return Ok(false),
            Err(mpsc::error::TrySendError::Closed(_))=>return Err(io::Error::new(io::ErrorKind::BrokenPipe,"HTTP output closed")),
        };
        let chunk=if eof {
            self.finished.store(true,Ordering::Release);Chunk::End
        } else {
            if let Some(trace)=&self.trace {trace.mark("http_first_body_submitted");}
            Chunk::Data(Bytes::copy_from_slice(bytes))
        };
        permit.send(chunk);Ok(true)
    }
    pub async fn write(&self, bytes: Bytes) -> io::Result<()> {
        if !bytes.is_empty() {if let Some(trace)=&self.trace {trace.mark("http_first_body_submitted");}}
        // The bound is bytes as well as messages; a single media frame cannot
        // defeat channel backpressure by holding the entire response queue.
        for offset in (0..bytes.len()).step_by(64 * 1024) {
            self.send(Chunk::Data(bytes.slice(offset..(offset+64*1024).min(bytes.len())))).await?;
        }
        Ok(())
    }
    pub async fn finish(&self) -> io::Result<()> {self.finished.store(true,Ordering::Release);self.send(Chunk::End).await}
    async fn failed(&self) {
        if self.head.lock().unwrap().is_some() {
            let _ = self.start(500, vec![("content-type".into(), "text/plain".into())]);
            let _ = self.write(Bytes::from_static(b"Internal Server Error")).await;
            let _ = self.finish().await;
        } else {let _ = self.send(Chunk::Error).await;}
    }
    pub async fn websocket(self: &Arc<Self>, max_size: usize, heartbeat: Option<f64>) -> io::Result<Arc<WebSocket>> {
        let key = self.websocket_key.as_ref().ok_or_else(||io::Error::other("invalid websocket upgrade"))?;
        let upgrade = self.upgrade.lock().unwrap().take().ok_or_else(||io::Error::other("upgrade already consumed"))?;
        self.start(101, vec![("connection".into(),"Upgrade".into()), ("upgrade".into(),"websocket".into()),
            ("sec-websocket-accept".into(),tokio_tungstenite::tungstenite::handshake::derive_accept_key(key.as_bytes()))])?;
        self.finish().await?;
        let stream = upgrade.await.map_err(io::Error::other)?;
        let config = WebSocketConfig::default().max_message_size(Some(max_size)).max_frame_size(Some(max_size));
        let socket = tokio_tungstenite::WebSocketStream::from_raw_socket(TokioIo::new(stream), Role::Server, Some(config)).await;
        let (send, mut commands) = mpsc::channel::<WsCommand>(8);
        let (messages, receive) = mpsc::channel(8);
        let cancel = self.cancelled.clone();
        let result = Arc::new(WebSocket {send, receive:tokio::sync::Mutex::new(receive), cancelled:cancel.clone()});
        let connection = format!("{:p}", Arc::as_ptr(&result));
        self.tracker.spawn(async move {
            let (mut writer, mut reader) = socket.split();
            let interval = heartbeat.filter(|v|v.is_finite() && *v>0.0).map(Duration::from_secs_f64);
            let mut heartbeat = tokio::time::interval(interval.unwrap_or(Duration::from_secs(86400)));
            heartbeat.tick().await;
            let mut ping_pending = false;
            let started = std::time::Instant::now();
            let (reason, error) = loop {
                tokio::select! {biased;
                    _ = cancel.cancelled() => break ("cancelled", None),
                    command = commands.recv() => match command {
                        Some(command) => {
                            let close = matches!(command.message,Message::Close(_));
                            let sent = ws_send(&mut writer,command.message,&cancel).await;
                            let error = sent.as_ref().err().map(ToString::to_string);
                            let _ = command.done.send(sent);
                            if error.is_some() {break ("send_failed", error);}
                            if close {break ("close_sent", None);}
                        },
                        None => break ("senders_closed", None),
                    },
                    message = reader.next() => match message {
                        Some(Ok(Message::Pong(_))) => {ping_pending=false;},
                        Some(Ok(Message::Ping(value))) => {
                            if let Err(error)=ws_send(&mut writer,Message::Pong(value),&cancel).await {
                                break ("pong_failed", Some(error.to_string()));
                            }
                        },
                        Some(Ok(message)) => {
                            let close=matches!(message,Message::Close(_));
                            tokio::select! {
                                _=cancel.cancelled()=>break ("cancelled", None),
                                sent=messages.send(message)=>if sent.is_err(){break ("receiver_closed", None);}
                            }
                            if close {
                                tokio::select! {_=cancel.cancelled()=>{}, _=writer.flush()=>{}}
                                break ("peer_close", None);
                            }
                        },
                        Some(Err(error)) => break ("receive_failed", Some(error.to_string())),
                        None => break ("peer_eof", None),
                    },
                    _ = heartbeat.tick(), if interval.is_some() => {
                        if ping_pending {break ("heartbeat_timeout", None);}
                        if let Err(error)=ws_send(&mut writer,Message::Ping(Bytes::new()),&cancel).await {
                            break ("ping_failed", Some(error.to_string()));
                        }
                        ping_pending=true;
                    }
                }
            };
            // Bounded terminal diagnostics; no frame payloads or per-ping logs.
            eprintln!("[detail.websocket.exit] {}", serde_json::json!({"pid":std::process::id(),
                "connection":connection,"elapsed_ms":started.elapsed().as_millis(),"reason":reason,"error":error,
                "ping_pending":ping_pending}));
            // Wakes Python receives, but does not drop the business task: its
            // owner observes cancellation and waits for graph physical drain.
            cancel.cancel();
        });
        Ok(result)
    }
}
async fn ws_send<S>(writer:&mut S,message:Message,cancel:&CancellationToken)->io::Result<()>
where S:futures_util::Sink<Message>+Unpin, S::Error:std::error::Error+Send+Sync+'static {
    tokio::select! {biased;
        _=cancel.cancelled()=>Err(io::Error::new(io::ErrorKind::BrokenPipe,"websocket closed")),
        sent=writer.send(message)=>sent.map_err(io::Error::other),
    }
}
struct WsCommand {message: Message, done: oneshot::Sender<io::Result<()>>}
pub struct WebSocket {
    send:mpsc::Sender<WsCommand>, receive:tokio::sync::Mutex<mpsc::Receiver<Message>>,
    pub cancelled:CancellationToken,
}
impl WebSocket {
    pub async fn send(&self,message:Message)->io::Result<()> {
        let (done,result)=oneshot::channel();
        tokio::select! {biased; _=self.cancelled.cancelled()=>return Err(io::Error::new(io::ErrorKind::BrokenPipe,"websocket closed")),
            sent=self.send.send(WsCommand {message,done})=>sent.map_err(io::Error::other)?, }
        result.await.map_err(io::Error::other)?
    }
    pub async fn receive(&self)->Option<Message> {
        let mut receiver=self.receive.lock().await;
        tokio::select! {value=receiver.recv()=>value, _=self.cancelled.cancelled()=>receiver.try_recv().ok()}
    }
}
struct StreamBody {receiver:mpsc::Receiver<Chunk>, cancelled:CancellationToken, ended:bool, finished:Arc<AtomicBool>, trace:Option<Arc<HttpTrace>>}
impl Body for StreamBody {
    type Data=Bytes; type Error=io::Error;
    fn poll_frame(mut self:Pin<&mut Self>,cx:&mut Context<'_>)->Poll<Option<io::Result<Frame<Bytes>>>> {
        if self.ended {return Poll::Ready(None);}
        match self.receiver.poll_recv(cx) {
            Poll::Ready(Some(Chunk::Data(bytes)))=>{
                if let Some(trace)=&self.trace {trace.mark("http_first_body_polled");}
                Poll::Ready(Some(Ok(Frame::data(bytes))))
            },
            Poll::Ready(Some(Chunk::End))=>{self.ended=true;Poll::Ready(None)},
            Poll::Ready(Some(Chunk::Error)|None)=>{self.cancelled.cancel();self.ended=true;Poll::Ready(Some(Err(io::Error::other("HTTP handler stopped"))))},
            Poll::Pending=>Poll::Pending,
        }
    }
    fn is_end_stream(&self)->bool {self.ended}
}
impl Drop for StreamBody {fn drop(&mut self) {if let Some(trace)=&self.trace {trace.mark("http_body_closed");}if !self.ended && !self.finished.load(Ordering::Acquire) {self.cancelled.cancel();}}}

pub struct HttpServer {pub address:SocketAddr, cancel:CancellationToken, done:futures_util::future::Shared<Pin<Box<dyn Future<Output=Result<(),String>> + Send>>>}
impl HttpServer {
    pub fn start(host:&str,port:u16,routes:Routes,max_body:usize)->io::Result<Self> {
        let listener=std::net::TcpListener::bind((host,port))?;
        listener.set_nonblocking(true)?;
        let address=listener.local_addr()?;
        let cancel=CancellationToken::new();let stop=cancel.clone();let routes=Arc::new(routes);
        let done=omni_native_runtime::io::submit(async move {
            let listener=match tokio::net::TcpListener::from_std(listener) {Ok(v)=>v,Err(_)=>return};
            let tracker=TaskTracker::new();
            loop {
                tokio::select! {biased;
                    _=stop.cancelled()=>break,
                    accepted=listener.accept()=> {
                        let Ok((socket,peer))=accepted else {break};
                        let _=socket.set_nodelay(true);
                        let routes=routes.clone();let stop=stop.clone();let tasks=tracker.clone();
                        tracker.spawn(async move {
                            let connection_cancel=stop.child_token();
                            let token=connection_cancel.clone();
                            let service=hyper::service::service_fn(move |request|serve(request,peer,routes.clone(),max_body,token.clone(),tasks.clone()));
                            let mut builder=hyper::server::conn::http1::Builder::new();
                            // Hyper starts this timer while awaiting the next request,
                            // including an entirely idle keep-alive connection. Preserve
                            // the previous HTTP server's 3630-second idle retention;
                            // 30 seconds silently broke pooled discovery/control clients.
                            builder.keep_alive(true).half_close(false).timer(TokioTimer::new()).header_read_timeout(Duration::from_secs(crate::hyperparams::transport::HTTP_KEEPALIVE_HEADER_TIMEOUT_S));
                            let connection=builder.serve_connection(TokioIo::new(socket),service).with_upgrades();
                            tokio::pin!(connection);
                            tokio::select! {_=stop.cancelled()=>{}, _=&mut connection=>{}}
                            // Upgraded connections have their own exchange token;
                            // HTTP bodies signal disconnect through Drop.
                        });
                    }
                }
            }
            stop.cancel();tracker.close();tracker.wait().await;
        })?;
        // Every observer joins the same original IO completion receipt. A lost
        // receipt remains a failure for retries, never an implicit success.
        let done=async move {done.await.ok_or_else(||"HTTP server IO completion was lost".to_owned())}.boxed().shared();
        Ok(Self {address,cancel,done})
    }
    pub fn stop(&self) {self.cancel.cancel();}
    pub async fn drained(&self)->Result<(),String> {self.done.clone().await}
}
impl Drop for HttpServer {fn drop(&mut self){self.stop();}}
async fn serve(mut request:Request<Incoming>,peer:SocketAddr,routes:Arc<Routes>,max_body:usize,
               cancel:CancellationToken,tracker:TaskTracker)->Result<Response<StreamBody>,io::Error> {
    let (head,result)=oneshot::channel();let (output,receiver)=mpsc::channel(8);
    let token=cancel.child_token();
    let key=if request.method()==hyper::Method::GET
        && request.headers().get("upgrade").is_some_and(|v|v.as_bytes().eq_ignore_ascii_case(b"websocket"))
        && request.headers().get("connection").and_then(|v|v.to_str().ok()).is_some_and(|v|v.split(',').any(|s|s.trim().eq_ignore_ascii_case("upgrade")))
        && request.headers().get("sec-websocket-version").is_some_and(|v|v=="13") {
        request.headers().get("sec-websocket-key").and_then(|v|v.to_str().ok()).filter(|v|base64::decode(v).is_ok_and(|v|v.len()==16)).map(str::to_owned)
    } else {None};
    let exchange=Arc::new(Exchange {trace:HttpTrace::new(),head:Mutex::new(Some(head)),finished:Arc::new(AtomicBool::new(false)),output,cancelled:token.clone(),
        upgrade:Mutex::new(if key.is_some(){Some(hyper::upgrade::on(&mut request))}else{None}),websocket_key:key,tracker:tracker.clone()});
    let mut body=StreamBody {receiver,cancelled:token,ended:false,finished:exchange.finished.clone(),trace:exchange.trace.clone()};
    let method=request.method().as_str().to_owned();let path=request.uri().path().to_owned();
    let handler=routes.get(&(method.clone(),path.clone())).or_else(||if method=="HEAD" {routes.get(&("GET".into(),path.clone()))}else{None}).cloned();
    let head_only=method=="HEAD";
    let parse_json=request.headers().get("content-type").and_then(|v|v.to_str().ok())
        .is_some_and(|v|v.split(';').next().is_some_and(|v|v.trim().eq_ignore_ascii_case("application/json")));
    let uri=request.uri().to_string();
    let headers=request.headers().iter().map(|(k,v)|(k.to_string(),v.as_bytes().iter().map(|v|char::from(*v)).collect())).collect();
    // Limited collects incrementally and rejects chunked as well as declared
    // oversized bodies before dispatching any business work.
    let input=http_body_util::Limited::new(request.into_body(),max_body).collect().await;
    if let Some(trace)=&exchange.trace {trace.mark("http_body_received");}
    match input {
        Err(error) => {let status=if error.is::<http_body_util::LengthLimitError>(){413}else{400};exchange.start(status,vec![("connection".into(),"close".into())])?;exchange.finish().await?;},
        Ok(input) => if let Some(handler)=handler {
            let body=input.to_bytes();
            let json=if parse_json {
                // Small JSON payloads take sub-microseconds to parse; avoid a
                // cross-thread queue hop for them while keeping large payloads
                // off the IO readiness reactor.
                const INLINE_JSON_PARSE_LIMIT: usize = crate::hyperparams::transport::HTTP_INLINE_JSON_PARSE_LIMIT_BYTES;
                if body.len() <= INLINE_JSON_PARSE_LIMIT {
                    if let Some(trace)=&exchange.trace {
                        trace.mark("http_json_parse_queued");
                        trace.mark("http_json_parse_running");
                    }
                    let value = serde_json::from_slice::<serde_json::Value>(&body).map_err(|e|e.to_string());
                    if let Some(trace)=&exchange.trace {
                        trace.mark("http_json_parsed");
                        trace.mark("http_json_parse_resumed");
                    }
                    Some(value)
                } else {
                    let bytes=body.clone();let trace=exchange.trace.clone();
                    let (ready,parsed)=omni_native_runtime::promise::promise();
                    // Separate continuation admission, parse execution wall time and
                    // completion/wakeup delay without changing the parser owner.
                    if let Some(trace)=&trace {trace.mark("http_json_parse_queued");}
                    crate::support::task::Task::spawn_background(async move {
                        if let Some(trace)=&trace {trace.mark("http_json_parse_running");}
                        let value=serde_json::from_slice::<serde_json::Value>(&bytes).map_err(|e|e.to_string());
                        if let Some(trace)=trace {trace.mark("http_json_parsed");}
                        ready.resolve(value);
                    });
                    let parsed=parsed.await;
                    if let Some(trace)=&exchange.trace {trace.mark("http_json_parse_resumed");}
                    Some(parsed.ok_or_else(||io::Error::other("HTTP JSON parser stopped"))?)
                }
            } else {None};
            let request=HttpRequest {method,uri,headers,body,json,peer};
            let owner=exchange.clone();
            if let Some(trace)=&owner.trace {trace.mark("http_route_dispatch");}
            tracker.spawn(async move {
                if let Err(error)=handler(request,owner.clone()).await {
                    eprintln!("[native.http] handler failed: {error}");
                    owner.failed().await;
                }
                if let Some(trace)=&owner.trace {trace.mark("http_handler_drained");}
            });
        } else {
            let status=if routes.keys().any(|(_,p)|p==&path){405}else{404};
            exchange.start(status,vec![])?;exchange.finish().await?;
        }
    }
    // The body guard exists before awaiting the headers, so a disconnect while
    // an adapter is awaiting admission also cancels that request.
    let head=result.await.map_err(io::Error::other)?;
    if head_only || head.status==101 || head.status==204 || head.status==304 {body.ended=true;}
    let mut response=Response::builder().status(head.status);
    for (key,value) in head.headers {
        // Hyper owns framing. Python adapters may describe chunking but cannot
        // write a second transfer framing layer.
        if !key.eq_ignore_ascii_case("transfer-encoding"){response=response.header(key,value);}
    }
    response.body(body).map_err(io::Error::other)
}
