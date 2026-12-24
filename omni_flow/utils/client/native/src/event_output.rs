//! Optional live presentation feed. Network clocks and transport ownership stay
//! on the request owner. Encoding/stdout drain runs on a separate native task.
//! The feed shares the batch lifetime, never callbacks into Python.
use crate::{Error, Record};
use serde::Serialize;
use std::collections::BTreeMap;
use std::{
    io::{self, Write},
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
};
use tokio::{
    io::unix::AsyncFd,
    sync::{mpsc, watch},
    task::JoinHandle,
};

#[derive(Clone)]
pub struct Observer {
    sender: mpsc::UnboundedSender<Notice>,
}
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Notice {
    Headers {
        request_id: String,
        start_ns: u64,
        headers_ns: Option<u64>,
        status: u16,
        headers: BTreeMap<String, String>,
    },
    Frame {
        request_id: String,
        event: Frame,
    },
    Drained {
        request_id: String,
        terminal_ns: Option<u64>,
        drained_ns: u64,
        error: Option<String>,
    },
}
#[derive(Serialize)]
struct Frame {
    observed_ns: u64,
    #[serde(serialize_with = "crate::serialize_bytes")]
    data_base64: Vec<u8>,
}
impl Observer {
    pub fn emit(&self, kind: &str, row: &Record) -> Result<(), Error> {
        let notice = match kind {
            "headers" => Notice::Headers {
                request_id: row.id.clone(),
                start_ns: row.start_ns,
                headers_ns: row.headers_ns,
                status: row.status,
                headers: row.response_headers.clone(),
            },
            "frame" => {
                let frame = row.events.last().ok_or("observer frame missing")?;
                Notice::Frame {
                    request_id: row.id.clone(),
                    event: Frame {
                        observed_ns: frame.observed_ns,
                        data_base64: frame.data.clone(),
                    },
                }
            }
            "drained" => Notice::Drained {
                request_id: row.id.clone(),
                terminal_ns: row.terminal_ns,
                drained_ns: row.drained_ns,
                error: row.error.clone(),
            },
            _ => return Err("unknown native observer event".into()),
        };
        self.sender
            .send(notice)
            .map_err(|_| "native presentation consumer stopped".into())
    }
}
/// Stdout pipes use readiness directly: tokio::io::stdout delegates writes to
/// an uncancellable blocking syscall, which can survive a task abort forever.
enum Output {
    Ready(AsyncFd<OwnedFd>),
    File(std::sync::Arc<std::sync::Mutex<std::fs::File>>),
}
impl Output {
    fn stdout() -> io::Result<Self> {
        let raw = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        if unsafe { libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let kind = unsafe { stat.assume_init() }.st_mode & libc::S_IFMT;
        if kind == libc::S_IFREG
            || (kind == libc::S_IFCHR && unsafe { libc::isatty(fd.as_raw_fd()) } == 0)
        {
            return Ok(Self::File(std::sync::Arc::new(std::sync::Mutex::new(
                fd.into(),
            ))));
        }
        // dup shares file-status flags with the launcher's open file
        // description (notably an inherited TTY). Reopen this descriptor to
        // obtain independent nonblocking ownership, without changing shell IO.
        drop(fd);
        let raw = unsafe {
            libc::open(
                c"/proc/self/fd/1".as_ptr(),
                libc::O_WRONLY | libc::O_CLOEXEC | libc::O_NONBLOCK,
            )
        };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        Ok(Self::Ready(AsyncFd::new(fd)?))
    }
    async fn write(
        &self,
        mut bytes: &[u8],
        stop: &mut watch::Receiver<bool>,
        presentation: &mut watch::Receiver<bool>,
    ) -> Result<(), Error> {
        match self {
            Self::File(file) => {
                let file = file.clone();
                let bytes = bytes.to_vec();
                // Regular-file IO cannot be cancelled halfway through a real
                // syscall. Retain and await its physical completion fence.
                omni_native_runtime::io::submit_blocking(move || {
                    file.lock()
                        .map_err(|_| io::Error::other("stdout lock poisoned"))?
                        .write_all(&bytes)
                })?
                .await
                .ok_or("native stdout file owner stopped")??;
            }
            Self::Ready(fd) => {
                while !bytes.is_empty() {
                    let mut ready = tokio::select! {
                        biased;
                        _ = stop.wait_for(|value| *value) => return Err("event presentation interrupted".into()),
                        _ = presentation.wait_for(|value| *value) => return Err("event presentation drain deadline".into()),
                        ready = fd.writable() => ready?,
                    };
                    match ready.try_io(|fd| {
                        let written = unsafe {
                            libc::write(
                                fd.get_ref().as_raw_fd(),
                                bytes.as_ptr().cast(),
                                bytes.len(),
                            )
                        };
                        if written < 0 {
                            Err(io::Error::last_os_error())
                        } else {
                            Ok(written as usize)
                        }
                    }) {
                        Ok(Ok(0)) => {
                            return Err(
                                io::Error::new(io::ErrorKind::WriteZero, "stdout closed").into()
                            )
                        }
                        Ok(Ok(count)) => bytes = &bytes[count..],
                        Ok(Err(error)) if error.kind() == io::ErrorKind::Interrupted => {}
                        Ok(Err(error)) => return Err(error.into()),
                        Err(_) => {}
                    }
                }
            }
        }
        Ok(())
    }
}

pub fn start(
    mut stop: watch::Receiver<bool>,
    mut presentation: watch::Receiver<bool>,
) -> (Observer, JoinHandle<Result<(), Error>>) {
    let (sender, mut receive) = mpsc::unbounded_channel::<Notice>();
    let writer = tokio::spawn(async move {
        let stdout = Output::stdout()?;
        loop {
            let notice = tokio::select! {
                biased;
                _ = stop.wait_for(|value| *value) => return Err("event presentation interrupted".into()),
                _ = presentation.wait_for(|value| *value) => return Err("event presentation drain deadline".into()),
                notice = receive.recv() => match notice { Some(notice) => notice, None => break },
            };
            let mut line = serde_json::to_vec(&notice)?;
            line.push(b'\n');
            stdout.write(&line, &mut stop, &mut presentation).await?;
        }
        Ok(())
    });
    (Observer { sender }, writer)
}
