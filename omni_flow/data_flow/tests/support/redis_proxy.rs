//! Real Redis connection-fault fixture. Drops one selected Lua call before apply or
//! after reading the actual server reply; it never invents a Redis response.
use std::{io::{self, Read, Write}, net::Shutdown, os::unix::net::{UnixListener, UnixStream},
    sync::{Arc, Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}}, thread, time::Duration};

#[derive(Clone, Copy)]
pub enum DropReply { BeforeApply = 1, AfterApply = 2, DelayedApply = 3 }

pub struct Proxy {
    pub url: String,
    mode: Arc<AtomicUsize>,
    dropped: Arc<AtomicUsize>,
    observed: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    streams: Arc<Mutex<Vec<UnixStream>>>,
    delayed: Arc<Mutex<Vec<Vec<u8>>>>,
    upstream_url: String,
    worker: Option<thread::JoinHandle<()>>,
    _dir: tempfile::TempDir,
}
impl Proxy {
    pub fn new(upstream_url: &str) -> Self {
        Self::for_operation(upstream_url, "release")
    }
    pub fn for_operation(upstream_url: &str, operation: &'static str) -> Self {
        let upstream = upstream_url.strip_prefix("redis+unix://").expect("fixture Unix Redis").to_owned();
        let dir = tempfile::tempdir().unwrap(); let path = dir.path().join("proxy.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let observed = Arc::new(AtomicUsize::new(0));
        let mode = Arc::new(AtomicUsize::new(0)); let dropped = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false)); let streams = Arc::new(Mutex::new(Vec::new()));
        let delayed = Arc::new(Mutex::new(Vec::new()));
        let worker = {
            let observed = observed.clone();
            let (mode, dropped, stop, streams) = (mode.clone(), dropped.clone(), stop.clone(), streams.clone());
            let delayed = delayed.clone();
            thread::spawn(move || {
                let mut clients = Vec::new();
                while let Ok((mut client, _)) = listener.accept() {
                    if stop.load(Ordering::Acquire) { break; }
                    client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                    client.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
                    streams.lock().unwrap().push(client.try_clone().unwrap());
                    let mut backend = UnixStream::connect(&upstream).unwrap();
                    backend.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                    backend.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
                    let (mode, dropped) = (mode.clone(), dropped.clone());
                    let observed = observed.clone();
                    let delayed = delayed.clone();
                    clients.push(thread::spawn(move || {
                        while let Ok(command) = frame(&mut client) {
                            let value = redis::parse_redis_value(&command).unwrap();
                            let args: Vec<Vec<u8>> = redis::from_redis_value(&value).unwrap();
                            let selected = args.first().is_some_and(|s| s == b"EVAL" || s == b"EVALSHA") && args.get(2)
                                .and_then(|n| std::str::from_utf8(n).ok()?.parse::<usize>().ok())
                                .and_then(|n| args.get(3 + n)).is_some_and(|op| op == operation.as_bytes());
                            if selected { observed.fetch_add(1, Ordering::AcqRel); }
                            let fault = if selected { mode.swap(0, Ordering::AcqRel) } else { 0 };
                            if fault == DropReply::BeforeApply as usize {
                                dropped.fetch_add(1, Ordering::Release); break;
                            }
                            if fault == DropReply::DelayedApply as usize {
                                delayed.lock().unwrap().push(command);
                                dropped.fetch_add(1, Ordering::Release); break;
                            }
                            if backend.write_all(&command).is_err() { break; }
                            let Ok(reply) = frame(&mut backend) else { break; };
                            if fault == DropReply::AfterApply as usize {
                                let value = redis::parse_redis_value(&reply).unwrap();
                                let value = value.extract_error().expect("injected ACK loss requires successful Redis apply");
                                if operation == "release" { assert_eq!(redis::from_redis_value::<String>(&value).unwrap(), "ok"); }
                                dropped.fetch_add(1, Ordering::Release); break;
                            }
                            if client.write_all(&reply).is_err() { break; }
                        }
                        let _ = client.shutdown(Shutdown::Both);
                    }));
                }
                for client in clients { client.join().unwrap(); }
            })
        };
        Self { url: format!("redis+unix://{}", path.display()), mode, dropped, observed, stop, streams, delayed,
            upstream_url: upstream_url.into(),
            worker: Some(worker), _dir: dir }
    }
    pub fn arm(&self, mode: DropReply) { assert_eq!(self.mode.swap(mode as usize, Ordering::AcqRel), 0); }
    pub fn observed(&self) -> usize { self.observed.load(Ordering::Acquire) }
    pub fn dropped(&self) -> usize { self.dropped.load(Ordering::Acquire) }
    /// Deliver the original bytes only when the test requests it, without sleeps.
    pub fn deliver_delayed(&self) -> Vec<bool> {
        use redis::ConnectionLike;
        let packets = std::mem::take(&mut *self.delayed.lock().unwrap());
        let mut connection = redis::Client::open(self.upstream_url.as_str()).unwrap().get_connection().unwrap();
        packets.iter().map(|packet| connection.req_packed_command(packet)
            .and_then(redis::Value::extract_error).is_ok()).collect()
    }
}
impl Drop for Proxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for stream in self.streams.lock().unwrap().iter() { let _ = stream.shutdown(Shutdown::Both); }
        let _ = UnixStream::connect(self.url.strip_prefix("redis+unix://").unwrap());
        if let Some(worker) = self.worker.take() { worker.join().unwrap(); }
    }
}

fn frame(reader: &mut UnixStream) -> io::Result<Vec<u8>> {
    fn read(reader: &mut UnixStream, out: &mut Vec<u8>, depth: usize) -> io::Result<()> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid/bounded fixture RESP2 frame");
        if depth > 16 || out.len() > 16 * 1024 * 1024 { return Err(invalid()); }
        let mut byte = [0]; reader.read_exact(&mut byte)?; let tag = byte[0]; out.push(tag);
        let mut line = Vec::new();
        loop {
            reader.read_exact(&mut byte)?; line.push(byte[0]);
            if line.ends_with(b"\r\n") { break; }
            if line.len() > 16 * 1024 { return Err(invalid()); }
        }
        out.extend_from_slice(&line);
        match tag {
            b'+' | b'-' | b':' => Ok(()),
            b'*' | b'$' => {
                let size: i64 = std::str::from_utf8(&line[..line.len()-2]).map_err(|_| invalid())?
                    .parse().map_err(|_| invalid())?;
                if size == -1 { return Ok(()); }
                if size < 0 || size > 8 * 1024 * 1024 { return Err(invalid()); }
                if tag == b'*' {
                    if size > 16384 { return Err(invalid()); }
                    for _ in 0..size { read(reader, out, depth + 1)?; }
                } else {
                    let start = out.len(); let end = start + size as usize + 2;
                    if end > 16 * 1024 * 1024 { return Err(invalid()); }
                    out.resize(end, 0); reader.read_exact(&mut out[start..])?;
                    if &out[end-2..] != b"\r\n" { return Err(invalid()); }
                }
                Ok(())
            }
            _ => Err(invalid()),
        }
    }
    let mut output = Vec::new(); read(reader, &mut output, 0)?; Ok(output)
}
