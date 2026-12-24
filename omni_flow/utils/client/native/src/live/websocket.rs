use super::*;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot, Notify, OwnedSemaphorePermit, Semaphore};

const INCOMING_MESSAGES: usize = 32;
struct Inbound {
    output: (String, bytes::Bytes),
    _bytes: OwnedSemaphorePermit,
}
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{client::IntoClientRequest, protocol::WebSocketConfig, Message},
};
#[derive(Deserialize)]
struct Spec {
    url: String,
    connect_timeout: f64,
    max_message_size: usize,
    heartbeat: f64,
    #[serde(default)]
    headers: std::collections::BTreeMap<String, String>,
}
struct Command {
    message: Message,
    done: oneshot::Sender<Result<()>>,
}
struct State {
    started: bool,
    task: Option<tokio::task::JoinHandle<()>>,
    commands: Option<mpsc::Sender<Command>>,
}
#[pyclass]
pub struct NativeWebSocket {
    state: Arc<Mutex<State>>,
    stop: Stop,
    pool: Arc<Semaphore>,
    incoming: Arc<Mutex<Option<mpsc::Receiver<Inbound>>>>,
    error: Arc<std::sync::Mutex<Option<String>>>,
}
#[pymethods]
impl NativeWebSocket {
    #[new]
    fn new(pool: &super::http::NativeHttpPool) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                started: false,
                task: None,
                commands: None,
            })),
            stop: Stop::new(),
            pool: pool.permits.clone(),
            incoming: Arc::new(Mutex::new(None)),
            error: Arc::new(std::sync::Mutex::new(None)),
        }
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
        let incoming = self.incoming.clone();
        let error = self.error.clone();
        if op == "close" {
            stop.stop();
        }
        bind(py, event_loop, port, async move {
            match op.as_str() {
                "start" => {
                    let mut state = state.lock().await;
                    if state.started {
                        return Err("WebSocket already started".into());
                    }
                    state.started = true;
                    let spec: Spec = serde_json::from_str(&spec).map_err(|e| e.to_string())?;
                    if !spec.connect_timeout.is_finite()
                        || spec.connect_timeout <= 0.0
                        || !spec.heartbeat.is_finite()
                        || spec.heartbeat <= 0.0
                        || spec.max_message_size == 0
                    {
                        return Err("invalid WebSocket limits".into());
                    }
                    let connect_timeout = Duration::try_from_secs_f64(spec.connect_timeout)
                        .map_err(|_| "invalid WebSocket connect timeout")?;
                    let heartbeat = Duration::try_from_secs_f64(spec.heartbeat)
                        .map_err(|_| "invalid WebSocket heartbeat")?;
                    let io_budget = heartbeat
                        .checked_mul(2)
                        .ok_or("WebSocket heartbeat is too large")?;
                    // Validate the native clock domain before opening a socket.
                    deadline_after(connect_timeout)?;
                    deadline_after(io_budget)?;
                    let byte_limit = spec
                        .max_message_size
                        .checked_mul(2)
                        .and_then(|limit| u32::try_from(limit).ok())
                        .ok_or("WebSocket incoming byte bound is too large")?;
                    let mut request = spec.url.into_client_request().map_err(|e| e.to_string())?;
                    for (name, value) in spec.headers {
                        request.headers_mut().insert(
                            name.parse::<hyper::header::HeaderName>()
                                .map_err(|e| e.to_string())?,
                            value
                                .parse()
                                .map_err(|e: hyper::header::InvalidHeaderValue| e.to_string())?,
                        );
                    }
                    let config = WebSocketConfig::default()
                        .max_message_size(Some(spec.max_message_size))
                        .max_frame_size(Some(spec.max_message_size));
                    let connect = async {
                        let permit = pool
                            .acquire_owned()
                            .await
                            .map_err(|_| "WebSocket connection pool closed")?;
                        let (socket, _) = connect_async_with_config(request, Some(config), false)
                            .await
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>((socket, permit))
                    };
                    let (mut socket, permit) = tokio::select! {_=stop.cancelled()=>return Err("WebSocket cancelled".into()), result=tokio::time::timeout_at(deadline_after(connect_timeout)?,connect)=>result.map_err(|_|"WebSocket connect timeout".to_string())??};
                    let (send, recv) = mpsc::channel(INCOMING_MESSAGES);
                    *incoming.lock().await = Some(recv);
                    let (commands, command_rx) = mpsc::channel(1);
                    state.commands = Some(commands);
                    let stop_owner = stop.clone();
                    state.task = Some(tokio::spawn(async move {
                        let _permit = permit;
                        let result = tokio::select! {biased;_ = stop_owner.cancelled()=>Ok(()), result=run(&mut socket,send,command_rx,heartbeat,io_budget,byte_limit)=>result};
                        let _ =
                            tokio::time::timeout(Duration::from_millis(500), socket.close(None))
                                .await;
                        crate::websocket::force_transport_close(&mut socket);
                        drop(socket);
                        if let Err(err) = result {
                            *error.lock().unwrap() = Some(err);
                        }
                        // The socket is closed and dropped before the join completes. Wake all pending command/read observers.
                        stop_owner.stop();
                    }));
                    Ok(("{}".into(), vec![]))
                }
                "read" => {
                    let mut incoming = incoming.lock().await;
                    let receiver = incoming.as_mut().ok_or("WebSocket not started")?;
                    let value = receiver.recv().await;
                    if let Some(value) = value {
                        Ok((value.output.0, value.output.1.to_vec()))
                    } else {
                        join_owner(&state, &error).await?;
                        if let Some(error) = error.lock().unwrap().clone() {
                            Err(error)
                        } else {
                            Ok(("{\"type\":\"close\"}".into(), vec![]))
                        }
                    }
                }
                "text" | "binary" => {
                    let commands = state
                        .lock()
                        .await
                        .commands
                        .clone()
                        .ok_or("WebSocket not started")?;
                    let message = if op == "text" {
                        Message::Text(String::from_utf8(body).map_err(|e| e.to_string())?.into())
                    } else {
                        Message::Binary(body.into())
                    };
                    let (done, ack) = oneshot::channel();
                    let result = async {
                        tokio::select! {biased; _=stop.cancelled()=>return Err("WebSocket closed".into()), result=commands.send(Command{message,done})=>result.map_err(|_|"WebSocket closed".to_string())?};
                        tokio::select! {biased; _=stop.cancelled()=>return Err("WebSocket closed".into()), result=ack=>result.map_err(|_|"WebSocket closed".to_string())??};
                        Ok(("{}".into(), vec![]))
                    }.await;
                    if result.is_err() {
                        join_owner(&state, &error).await?;
                        if let Some(reason) = error.lock().unwrap().clone() {
                            return Err(reason);
                        }
                    }
                    result
                }
                "close" => {
                    let result = join_owner(&state, &error).await;
                    // Join under the state lock before dropping queued payloads;
                    // a pending read may own incoming while awaiting the same fence.
                    // Even a failed join has physically dropped the socket.
                    incoming.lock().await.take();
                    result?;
                    Ok(("{}".into(), vec![]))
                }
                _ => Err("unknown WebSocket operation".into()),
            }
        })
    }
}
impl Drop for NativeWebSocket {
    fn drop(&mut self) {
        self.stop.stop();
        let state = self.state.clone();
        let error = self.error.clone();
        let _ = omni_native_runtime::io::submit(async move {
            // Drop has no observer, but preserves the original error authority.
            let _ = join_owner(&state, &error).await;
        });
    }
}
async fn join_owner(state: &Mutex<State>, error: &std::sync::Mutex<Option<String>>) -> Result<()> {
    // Retain this lock across the join: task=None becomes visible only after
    // physical close. Concurrent close/read/send observers share the fence.
    let mut state = state.lock().await;
    state.commands.take();
    if let Some(task) = state.task.take() {
        if let Err(failure) = task.await {
            let reason = format!("WebSocket owner failed: {failure}");
            let mut saved = error.lock().unwrap();
            // Keep an earlier transport error as well as the real JoinError.
            let reason = match saved.as_ref() {
                Some(previous) => format!("{previous}; {reason}"),
                None => reason,
            };
            *saved = Some(reason.clone());
            return Err(reason);
        }
    }
    Ok(())
}

async fn run(
    socket: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    incoming: mpsc::Sender<Inbound>,
    mut commands: mpsc::Receiver<Command>,
    heartbeat: Duration,
    io_budget: Duration,
    byte_limit: u32,
) -> Result<()> {
    let (mut writer, mut reader) = socket.split();
    let flush = Arc::new(Notify::new());
    let reader_flush = flush.clone();
    let byte_budget = Arc::new(Semaphore::new(byte_limit as usize));
    let (received, last_received) = watch::channel(tokio::time::Instant::now());
    let (backpressure, paused_read) = watch::channel(false);
    let (ping, mut pings) = mpsc::channel(1);
    let read = async {
        loop {
            let Some(message) = reader.next().await else {
                return Ok::<(), String>(());
            };
            let message = message.map_err(|e| e.to_string())?;
            received.send_replace(tokio::time::Instant::now());
            let output = match message {
                Message::Text(value) => Some((
                    "{\"type\":\"text\"}".into(),
                    Message::Text(value).into_data(),
                )),
                Message::Binary(value) => Some(("{\"type\":\"binary\"}".into(), value)),
                Message::Close(_) => return Ok(()),
                // tungstenite queues the matching Pong; the independent writer
                // flushes it even while the application is not consuming data.
                Message::Ping(_) => {
                    reader_flush.notify_one();
                    None
                }
                _ => None,
            };
            if let Some(output) = output {
                let size =
                    u32::try_from(output.1.len()).map_err(|_| "WebSocket message is too large")?;
                // Preserve bounded backpressure for ordinary bursts. Both the
                // byte reservation and enqueue share one finite wait budget.
                // While paused here we cannot read a peer Pong, so heartbeat
                // receive expiry must defer to this slow-consumer deadline.
                backpressure.send_replace(true);
                let enqueue = tokio::time::timeout_at(deadline_after(io_budget)?, async {
                    let bytes = byte_budget
                        .clone()
                        .acquire_many_owned(size)
                        .await
                        .map_err(|_| "WebSocket incoming byte budget closed")?;
                    incoming
                        .send(Inbound {
                            output,
                            _bytes: bytes,
                        })
                        .await
                        .map_err(|_| "WebSocket incoming receiver closed")
                })
                .await;
                // Give the reader a full liveness window after a local pause;
                // elapsed downstream wait is not evidence of an unresponsive peer.
                received.send_replace(tokio::time::Instant::now());
                backpressure.send_replace(false);
                match enqueue {
                    Ok(Ok(())) => {}
                    Ok(Err(_)) => return Ok(()),
                    Err(_) => {
                        return Err("WebSocket slow consumer: incoming backpressure timeout".into())
                    }
                }
            }
        }
    };
    let write = async {
        loop {
            tokio::select! {
                _=flush.notified()=>{
                    tokio::time::timeout_at(deadline_after(io_budget)?,writer.flush()).await
                        .map_err(|_|"WebSocket flush timeout")?.map_err(|e|e.to_string())?;
                },
                ping=pings.recv()=>{
                    let Some(ping)=ping else {return Ok::<(),String>(());};
                    tokio::time::timeout_at(deadline_after(io_budget)?,writer.send(ping)).await
                        .map_err(|_|"WebSocket heartbeat write timeout")?.map_err(|e|e.to_string())?;
                },
                command=commands.recv()=>{
                    let Some(command)=command else {return Ok(());};
                    let result=tokio::time::timeout_at(deadline_after(io_budget)?,writer.send(command.message)).await
                        .map_err(|_|"WebSocket write timeout".to_owned())
                        .and_then(|result|result.map_err(|e|e.to_string()));
                    let error=result.as_ref().err().cloned();
                    let _=command.done.send(result);
                    if let Some(error)=error {return Err(error);}
                },
            }
        }
    };
    let heartbeat_owner = async {
        let mut interval = tokio::time::interval(heartbeat);
        interval.tick().await;
        loop {
            interval.tick().await;
            if !*paused_read.borrow() && last_received.borrow().elapsed() > io_budget {
                return Err::<(), String>("WebSocket heartbeat timeout".into());
            }
            match ping.try_send(Message::Ping(Vec::new().into())) {
                Ok(()) | Err(mpsc::error::TrySendError::Full(_)) => {}
                Err(mpsc::error::TrySendError::Closed(_)) => return Ok(()),
            }
        }
    };
    tokio::select! {result=read=>result,result=write=>result,result=heartbeat_owner=>result}
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn panicked_owner_join_reports_failure_after_socket_and_permit_drop() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (client, peer) = tokio::join!(
            tokio::net::TcpStream::connect(listener.local_addr().unwrap()), listener.accept());
        let client = client.unwrap();
        let (mut peer, _) = peer.unwrap();
        let pool = Arc::new(Semaphore::new(1));
        let permit = pool.clone().acquire_owned().await.unwrap();
        let task = tokio::spawn(async move {
            let _socket = client;
            let _permit = permit;
            panic!("injected owner panic after acquiring real IO resources");
        });
        let state = Mutex::new(State { started: true, task: Some(task), commands: None });
        let error = std::sync::Mutex::new(Some("original transport failure".into()));
        let reason = join_owner(&state, &error).await.unwrap_err();
        assert!(reason.contains("original transport failure"));
        assert!(reason.contains("WebSocket owner failed"));
        assert!(reason.contains("injected owner panic"));
        let mut byte = [0u8; 1];
        assert_eq!(tokio::time::timeout(Duration::from_secs(2), peer.read(&mut byte)).await.unwrap().unwrap(), 0);
        assert_eq!(pool.available_permits(), 1);
        assert!(state.lock().await.task.is_none());
        // The next observer shares the completed physical fence and original
        // error authority; taking the task once must not erase its failure.
        join_owner(&state, &error).await.unwrap();
        assert_eq!(error.lock().unwrap().as_ref(), Some(&reason));
    }

    #[tokio::test]
    async fn cancelled_owner_join_is_an_error_and_releases_real_socket() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (client, peer) = tokio::join!(
            tokio::net::TcpStream::connect(listener.local_addr().unwrap()), listener.accept());
        let client = client.unwrap();
        let (mut peer, _) = peer.unwrap();
        let (started, ready) = oneshot::channel();
        let task = tokio::spawn(async move {
            let _socket = client;
            let _ = started.send(());
            std::future::pending::<()>().await;
        });
        ready.await.unwrap();
        task.abort();
        let state = Mutex::new(State { started: true, task: Some(task), commands: None });
        let error = std::sync::Mutex::new(None);
        let reason = join_owner(&state, &error).await.unwrap_err();
        assert!(reason.contains("WebSocket owner failed") && reason.contains("cancelled"));
        let mut byte = [0u8; 1];
        assert_eq!(tokio::time::timeout(Duration::from_secs(2), peer.read(&mut byte)).await.unwrap().unwrap(), 0);
        assert_eq!(error.lock().unwrap().as_ref(), Some(&reason));
    }
}
