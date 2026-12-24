//! Generic bounded admission and native log-failure cancellation policy.
//! A grace deadline cancels IO owners; it never detaches physical drain work.
use crate::Error;
use serde::Deserialize;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailureLog {
    pub path: PathBuf,
    #[serde(default)]
    pub offset: u64,
    pub poll_s: f64,
    /// OR of clauses; every literal in one clause must occur in a complete line.
    pub clauses: Vec<Vec<String>>,
    #[serde(default)]
    pub whitespace_tokens: Vec<String>,
    #[serde(default)]
    pub case_insensitive: bool,
}
impl FailureLog {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.poll_s.is_finite()
            || self.poll_s <= 0.0
            || (self.clauses.is_empty() && self.whitespace_tokens.is_empty())
            || self
                .clauses
                .iter()
                .any(|c| c.is_empty() || c.iter().any(String::is_empty))
        {
            return Err("invalid native failure log contract".into());
        }
        if self
            .whitespace_tokens
            .iter()
            .any(|token| token.is_empty() || token.chars().any(char::is_whitespace))
        {
            return Err("failure log token must be a nonempty whitespace-delimited token".into());
        }
        Duration::try_from_secs_f64(self.poll_s)?;
        Ok(())
    }
}
fn strip_ansi(input: &str) -> String {
    let mut out = String::new();
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.next() == Some('[') {
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}
struct LogCursor {
    spec: FailureLog,
    offset: u64,
    identity: Option<(u64, u64)>,
    pending: Vec<u8>,
}
impl LogCursor {
    fn new(spec: FailureLog) -> Self {
        Self {
            offset: spec.offset,
            spec,
            identity: None,
            pending: Vec::new(),
        }
    }
    /// Scan only bytes visible at the metadata snapshot. Finalization never
    /// follows future appends or treats an unfinished line as a failure.
    async fn poll_visible(&mut self) -> Result<Option<String>, Error> {
        use std::os::unix::fs::MetadataExt;
        use tokio::io::{AsyncReadExt, AsyncSeekExt};
        let mut file = match tokio::fs::File::open(&self.spec.path).await {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let meta = file.metadata().await?;
        let key = (meta.dev(), meta.ino());
        if self.identity.is_some_and(|old| old != key) || meta.len() < self.offset {
            self.offset = 0;
            self.pending.clear();
        }
        self.identity = Some(key);
        file.seek(std::io::SeekFrom::Start(self.offset)).await?;
        let mut appended = Vec::new();
        file.take(meta.len().saturating_sub(self.offset))
            .read_to_end(&mut appended)
            .await?;
        self.offset += appended.len() as u64;
        self.pending.extend(appended);
        while let Some(end) = self
            .pending
            .iter()
            .position(|byte| *byte == b'\n' || *byte == b'\r')
        {
            let raw: Vec<_> = self.pending.drain(..=end).collect();
            let line = strip_ansi(&String::from_utf8_lossy(&raw));
            let compare = |value: &str| {
                if self.spec.case_insensitive {
                    value.to_lowercase()
                } else {
                    value.to_owned()
                }
            };
            let candidate = compare(&line);
            if self
                .spec
                .clauses
                .iter()
                .any(|clause| clause.iter().all(|part| candidate.contains(&compare(part))))
                || self.spec.whitespace_tokens.iter().any(|token| {
                    candidate
                        .split_whitespace()
                        .any(|word| word == compare(token))
                })
            {
                return Ok(Some(format!(
                    "native failure log: {}",
                    serde_json::json!({"path":self.spec.path,
                    "byte_offset":self.offset-self.pending.len() as u64-raw.len() as u64,"line":line.trim_end()})
                )));
            }
        }
        Ok(None)
    }
}
fn remember_failure(
    reason: &Arc<std::sync::Mutex<Option<String>>>,
    admission: &AtomicBool,
    failure: String,
) {
    let mut first = reason.lock().unwrap();
    if first.is_none() {
        *first = Some(failure);
    }
    admission.store(true, Ordering::Release);
}

pub struct Gate {
    pub stop: tokio::sync::watch::Receiver<bool>,
    pub admission: Arc<AtomicBool>,
    pub trigger: tokio::sync::mpsc::UnboundedSender<String>,
    pub reason: Arc<std::sync::Mutex<Option<String>>>,
    owner: tokio::task::JoinHandle<()>,
    log: Option<tokio::task::JoinHandle<()>>,
    log_cursor: Option<Arc<tokio::sync::Mutex<LogCursor>>>,
    events: Arc<tokio::sync::Mutex<tokio::sync::mpsc::UnboundedReceiver<String>>>,
}
impl Gate {
    pub fn start(
        mut signal: tokio::sync::watch::Receiver<bool>,
        log: Option<FailureLog>,
        grace: f64,
    ) -> Self {
        let (cancel, stop) = tokio::sync::watch::channel(false);
        let (trigger, events) = tokio::sync::mpsc::unbounded_channel();
        let events = Arc::new(tokio::sync::Mutex::new(events));
        let admission = Arc::new(AtomicBool::new(false));
        let closed = admission.clone();
        let reason = Arc::new(std::sync::Mutex::new(None));
        let result = reason.clone();
        let log_cursor = log.map(|spec| Arc::new(tokio::sync::Mutex::new(LogCursor::new(spec))));
        let log = log_cursor.as_ref().map(|cursor| {
            let cursor = cursor.clone();
            let trigger = trigger.clone();
            let reason = reason.clone();
            let admission = admission.clone();
            tokio::spawn(async move {
                loop {
                    let (observed, delay) = {
                        let mut cursor = cursor.lock().await;
                        let delay = cursor.spec.poll_s;
                        (cursor.poll_visible().await, delay)
                    };
                    let failure = match observed {
                        Ok(Some(reason)) => Some(reason),
                        Ok(None) => None,
                        Err(error) => Some(format!("native failure log IO: {error}")),
                    };
                    if let Some(failure) = failure {
                        // Observation is authoritative before notification. A
                        // later owner-task abort cannot erase an observed fatal.
                        remember_failure(&reason, &admission, failure.clone());
                        let _ = trigger.send(failure);
                        break;
                    }
                    tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                }
            })
        });
        let owner_events = events.clone();
        let owner = tokio::spawn(async move {
            let mut events = owner_events.lock().await;
            tokio::select! {
                _=async { let _=signal.wait_for(|v|*v).await; }=>{closed.store(true,Ordering::Release);},
                Some(failure)=events.recv()=>{
                    remember_failure(&result,&closed,failure);
                    drop(events);
                    tokio::select! { _=async { let _=signal.wait_for(|v|*v).await; }=>{}, _=tokio::time::sleep(Duration::from_secs_f64(grace))=>{} }
                },
            }
            let _ = cancel.send(true);
        });
        Self {
            stop,
            admission,
            trigger,
            reason,
            owner,
            log,
            log_cursor,
            events,
        }
    }
    /// Called after request owners and their HTTP drivers have drained. The
    /// final visible-file snapshot belongs to cleanup, outside request/batch
    /// clocks; it is a finite scan rather than another polling grace period.
    pub async fn finish(self) -> Option<String> {
        if let Some(log) = self.log {
            log.abort();
            let _ = log.await;
        }
        self.owner.abort();
        let _ = self.owner.await;
        let mut events = self.events.lock().await;
        while let Ok(failure) = events.try_recv() {
            remember_failure(&self.reason, &self.admission, failure);
        }
        drop(events);
        if let Some(cursor) = self.log_cursor {
            let observed = cursor.lock().await.poll_visible().await;
            let failure = match observed {
                Ok(Some(reason)) => Some(reason),
                Ok(None) => None,
                Err(error) => Some(format!("native failure log IO: {error}")),
            };
            if let Some(failure) = failure {
                remember_failure(&self.reason, &self.admission, failure);
            }
        }
        self.reason.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    fn log_file(text: &str) -> (PathBuf, FailureLog) {
        let path = std::env::temp_dir().join(format!(
            "omni-failure-gate-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, text).unwrap();
        let spec = FailureLog {
            path: path.clone(),
            offset: 0,
            poll_s: 3600.0,
            clauses: vec![vec!["FATAL".into()]],
            whitespace_tokens: vec![],
            case_insensitive: false,
        };
        (path, spec)
    }
    #[tokio::test]
    async fn observed_failure_survives_an_unscheduled_cancellation_relay() {
        let (path, spec) = log_file("FATAL already observed\n");
        let (_source, stop) = tokio::sync::watch::channel(false);
        let gate = Gate::start(stop, Some(spec), 0.0);
        gate.owner.abort();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !gate.log.as_ref().unwrap().is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(gate
            .reason
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .contains("already observed"));
        assert!(gate.admission.load(Ordering::Acquire));
        assert!(gate.finish().await.unwrap().contains("already observed"));
        std::fs::remove_file(path).unwrap();
    }
    #[tokio::test]
    async fn finalization_drains_notifications_even_if_relay_never_runs() {
        let (_source, stop) = tokio::sync::watch::channel(false);
        let gate = Gate::start(stop, None, 3600.0);
        gate.owner.abort();
        gate.trigger
            .send("observed fatal notification".into())
            .unwrap();
        assert_eq!(
            gate.finish().await.as_deref(),
            Some("observed fatal notification")
        );
    }
    #[tokio::test]
    async fn finalization_scans_visible_complete_lines_without_another_poll_delay() {
        let (path, spec) = log_file("old INFO\n");
        let (_source, stop) = tokio::sync::watch::channel(false);
        let gate = Gate::start(stop, Some(spec), 3600.0);
        gate.log.as_ref().unwrap().abort();
        std::fs::write(&path, "FATAL visible at drain\n").unwrap();
        let failure = tokio::time::timeout(Duration::from_secs(2), gate.finish())
            .await
            .unwrap()
            .unwrap();
        assert!(failure.contains("visible at drain"));
        std::fs::remove_file(path).unwrap();
    }
    #[tokio::test]
    async fn finalization_retains_offset_and_ignores_incomplete_line() {
        let old = "FATAL historical\n";
        let (path, mut spec) = log_file(old);
        spec.offset = old.len() as u64;
        let (_source, stop) = tokio::sync::watch::channel(false);
        let gate = Gate::start(stop, Some(spec), 0.0);
        gate.log.as_ref().unwrap().abort();
        std::fs::write(&path, format!("{old}FATAL incomplete")).unwrap();
        assert!(gate.finish().await.is_none());
        std::fs::remove_file(path).unwrap();
    }
}
