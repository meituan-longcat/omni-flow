use super::*;
mod shm_transport;
use crate::{
    io::receipt::Receipt,
    promise::{promise, Resolver},
};
use std::{
    collections::VecDeque,
    ffi::{c_char, c_void, CStr, CString},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};
// The C header is the complete ABI. No C++ type/vtable layout crosses here.
type Done = unsafe extern "C" fn(*mut c_void, u32, *const u8, usize);
#[repr(C)]
struct Api {
    version: u32,
    size: u32,
    torch_abi: u64,
    max_frame_bytes: u64,
    bind: Option<unsafe extern "C" fn(*mut c_void, i64, i64, *mut c_char, usize) -> *mut c_void>,
    release: Option<unsafe extern "C" fn(*mut c_void)>,
    submit: Option<unsafe extern "C" fn(*mut c_void, u32, *const u8, usize, *mut c_void, Done)>,
}
#[repr(C)]
struct Prefix {
    version: u32,
    size: u32,
}
// Inline small GATHER payloads alongside the collective header so typical
// per-step scheduler/driver agreements (usually 150-500 bytes) complete in a
// single Gloo allgather round-trip instead of two. Larger payloads fall back
// transparently to the second allgather wave.
const INLINE_GATHER_BYTES: usize = crate::limits::TORCH_COLLECTIVE_INLINE_GATHER_BYTES;

struct Library {
    pid: u32,
    handle: *mut c_void,
    api: &'static Api,
}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}
struct Native {
    library: Arc<Library>,
    context: *mut c_void,
    pid: u32,
}
unsafe impl Send for Native {}
unsafe impl Sync for Native {}
impl Drop for Native {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            unsafe {
                (self.library.api.release.expect("validated release"))(self.context);
            }
        }
    }
}
enum OpResponder {
    Promise(Resolver<Result<Vec<u8>, Error>>),
    Direct(Box<dyn FnOnce(Result<Vec<u8>, Error>) + Send>),
}
impl OpResponder {
    fn resolve(self, result: Result<Vec<u8>, Error>) {
        match self {
            Self::Promise(resolver) => {
                let _ = resolver.resolve(result);
            }
            Self::Direct(callback) => callback(result),
        }
    }
}
struct QueuedOp {
    kind: u8,
    sequence: u64,
    payload: Vec<u8>,
    resolve: OpResponder,
}
struct QueueState {
    active: bool,
    pending: VecDeque<QueuedOp>,
}
enum CallbackPhase {
    ShmProbe {
        probe: shm_transport::ProbeContext,
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
    },
    ShmConfirm {
        probe: shm_transport::ProbeContext,
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
    },
    Wave1 {
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
        header_width: usize,
        inline_cap: usize,
    },
    Wave2Max,
    Wave2Gather {
        width: usize,
        lengths: Vec<usize>,
    },
}
enum ShmState {
    Uninitialized,
    Active(Arc<shm_transport::ShmTransport>),
    Disabled,
}
struct Callback {
    group: Arc<Group>,
    resolve: OpResponder,
    phase: CallbackPhase,
}
unsafe extern "C" fn complete(context: *mut c_void, status: u32, data: *const u8, length: usize) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let callback = unsafe { Box::from_raw(context.cast::<Callback>()) };
        let result = if length > LIMIT || (length > 0 && data.is_null()) {
            Err(Error::unknown("native collective reply bound"))
        } else {
            let bytes = if length == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(data, length) }
            };
            match status {
                0 => Ok(bytes),
                1 => Err(Error::invalid(String::from_utf8_lossy(bytes))),
                _ => Err(Error::unknown(String::from_utf8_lossy(bytes))),
            }
        };
        let group = callback.group;
        let resolve = callback.resolve;
        match (callback.phase, result) {
            (_, Err(error)) => group.finish_op(resolve, Err(error)),
            (
                CallbackPhase::ShmProbe {
                    mut probe,
                    kind,
                    sequence,
                    payload,
                },
                Ok(rows),
            ) => {
                let confirm_bytes = probe.process_probe_rows(rows);
                group.dispatch_gloo_callback(
                    GATHER,
                    confirm_bytes.to_vec(),
                    resolve,
                    CallbackPhase::ShmConfirm {
                        probe,
                        kind,
                        sequence,
                        payload,
                    },
                );
            }
            (
                CallbackPhase::ShmConfirm {
                    probe,
                    kind,
                    sequence,
                    payload,
                },
                Ok(rows),
            ) => {
                let next_state = match probe.finalize_confirm(rows) {
                    Some(transport) => ShmState::Active(transport),
                    None => ShmState::Disabled,
                };
                *group.shm.lock().unwrap() = next_state;
                group.dispatch_op_after_probe(kind, sequence, payload, resolve);
            }
            (
                CallbackPhase::Wave1 {
                    kind,
                    sequence,
                    payload,
                    header_width,
                    inline_cap,
                },
                Ok(rows),
            ) => match parse_header_rows(
                &group.identity,
                kind,
                sequence,
                rows,
                header_width,
                inline_cap,
            ) {
                Err(error) => group.finish_op(resolve, Err(error)),
                Ok((_, Some(inline_result))) => group.finish_op(resolve, Ok(inline_result)),
                Ok((lengths, None)) => {
                    group.continue_wave2(kind, payload, lengths, resolve);
                }
            },
            (CallbackPhase::Wave2Max, Ok(bytes)) => group.finish_op(resolve, Ok(bytes.to_vec())),
            (CallbackPhase::Wave2Gather { width, lengths }, Ok(rows)) => {
                if rows.len() != width * lengths.len() {
                    group.finish_op(
                        resolve,
                        Err(Error::unknown("collective data rank coverage differs")),
                    );
                } else {
                    let total_bytes: usize = lengths.iter().map(|&len| 8 + len).sum();
                    let mut out = Vec::with_capacity(total_bytes);
                    for (row, length) in rows.chunks_exact(width).zip(lengths) {
                        put(&mut out, length as u64);
                        out.extend_from_slice(&row[..length]);
                    }
                    if out.len() > LIMIT - 6 {
                        group.finish_op(
                            resolve,
                            Err(Error::invalid("collective result frame exceeds contract")),
                        );
                    } else {
                        group.finish_op(resolve, Ok(out));
                    }
                }
            }
        }
    }));
}
/// Same original native group. The FIFO queue is execution sequencing only; MM
/// resources and request retirement remain owned by the caller's original owner.
pub struct Group {
    native: Arc<Native>,
    pub identity: Identity,
    max_pending: usize,
    queue: Mutex<QueueState>,
    shm: Mutex<ShmState>,
    unknown: AtomicBool,
    pid: u32,
}
impl Group {
    /// Startup only, GIL held. The object must be the actual original cpu_group;
    /// members are obtained from its existing startup registration, never IDs
    /// guessed from rank/offset. No collective or group creation is performed.
    pub unsafe fn bind_python(
        group: *mut c_void,
        identity: Identity,
        path: &std::path::Path,
        max_pending: usize,
    ) -> Result<Arc<Self>, Error> {
        use std::os::unix::ffi::OsStrExt;
        identity.validate()?;
        if max_pending == 0 {
            return Err(Error::invalid("empty submission capacity"));
        }
        let path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::invalid("bridge path contains NUL"))?;
        // NODELETE keeps callback code mapped through the final foreign stack
        // return even when the last observer drops during an inline callback.
        let handle = unsafe {
            libc::dlopen(
                path.as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
            )
        };
        if handle.is_null() {
            let message = unsafe { libc::dlerror() };
            return Err(Error::invalid(if message.is_null() {
                "native collective library load failed".into()
            } else {
                unsafe { CStr::from_ptr(message) }
                    .to_string_lossy()
                    .into_owned()
            }));
        }
        let symbol = unsafe { libc::dlsym(handle, c"omni_torch_collective_v1".as_ptr()) };
        if symbol.is_null() {
            unsafe {
                libc::dlclose(handle);
            };
            return Err(Error::invalid("native collective ABI symbol absent"));
        }
        let entry: unsafe extern "C" fn() -> *const Prefix = unsafe { std::mem::transmute(symbol) };
        let pointer = unsafe { entry() };
        let Some(prefix) = (unsafe { pointer.as_ref() }) else {
            unsafe {
                libc::dlclose(handle);
            };
            return Err(Error::invalid("null native collective ABI"));
        };
        if prefix.version != 1 || prefix.size as usize != std::mem::size_of::<Api>() {
            unsafe {
                libc::dlclose(handle);
            };
            return Err(Error::invalid(
                "native collective ABI version/size mismatch",
            ));
        }
        let api = unsafe { &*pointer.cast::<Api>() };
        if api.max_frame_bytes != LIMIT as u64
            || api.bind.is_none()
            || api.release.is_none()
            || api.submit.is_none()
        {
            unsafe {
                libc::dlclose(handle);
            };
            return Err(Error::invalid("native collective ABI function absent"));
        }
        let library = Arc::new(Library {
            pid: std::process::id(),
            handle,
            api,
        });
        let mut error = [0 as c_char; 4096];
        let context = unsafe {
            (api.bind.expect("validated bind"))(
                group,
                identity.rank as i64,
                identity.members.len() as i64,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if context.is_null() {
            return Err(Error::invalid(
                unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
            ));
        }
        let pid = std::process::id();
        let initial_shm = if shm_transport::shm_enabled()
            && identity.members.len() >= 2
            && identity.members.len() <= shm_transport::MAX_SHM_RANKS
        {
            ShmState::Uninitialized
        } else {
            ShmState::Disabled
        };
        Ok(Arc::new(Self {
            native: Arc::new(Native {
                library,
                context,
                pid,
            }),
            identity,
            max_pending,
            queue: Mutex::new(QueueState {
                active: false,
                pending: VecDeque::new(),
            }),
            shm: Mutex::new(initial_shm),
            unknown: AtomicBool::new(false),
            pid,
        }))
    }
    fn submit_native(
        self: &Arc<Self>,
        kind: u8,
        bytes: &[u8],
        resolve: OpResponder,
        phase: CallbackPhase,
    ) {
        let callback = Box::into_raw(Box::new(Callback {
            group: self.clone(),
            resolve,
            phase,
        }));
        unsafe {
            (self.native.library.api.submit.expect("validated submit"))(
                self.native.context,
                u32::from(kind),
                bytes.as_ptr(),
                bytes.len(),
                callback.cast(),
                complete,
            );
        }
    }
    fn dispatch_gloo_callback(
        self: Arc<Self>,
        kind: u8,
        bytes: Vec<u8>,
        resolve: OpResponder,
        phase: CallbackPhase,
    ) {
        crate::task::Task::spawn_background(async move {
            self.submit_native(kind, &bytes, resolve, phase);
        });
    }
    fn continue_wave2(
        self: Arc<Self>,
        kind: u8,
        payload: Vec<u8>,
        lengths: Vec<usize>,
        resolve: OpResponder,
    ) {
        if kind == MAX {
            if payload.is_empty() {
                self.finish_op(resolve, Ok(Vec::new()));
            } else {
                self.dispatch_gloo_callback(MAX, payload, resolve, CallbackPhase::Wave2Max);
            }
        } else {
            let width = lengths.iter().copied().max().unwrap().max(1);
            if width
                .checked_mul(lengths.len())
                .is_none_or(|count| count > LIMIT)
            {
                self.finish_op(
                    resolve,
                    Err(Error::invalid(
                        "gathered collective payload exceeds contract",
                    )),
                );
            } else {
                let mut input = payload;
                input.resize(width, 0);
                self.dispatch_gloo_callback(
                    GATHER,
                    input,
                    resolve,
                    CallbackPhase::Wave2Gather { width, lengths },
                );
            }
        }
    }
    fn handle_shm_outcome(
        self: Arc<Self>,
        kind: u8,
        payload: Vec<u8>,
        resolve: OpResponder,
        outcome: Result<shm_transport::ShmOutcome, Error>,
    ) {
        match outcome {
            Ok(shm_transport::ShmOutcome::Resolved(bytes)) => self.finish_op(resolve, Ok(bytes)),
            Ok(shm_transport::ShmOutcome::NeedGlooWave2 { lengths }) => {
                self.continue_wave2(kind, payload, lengths, resolve);
            }
            Err(error) => self.finish_op(resolve, Err(error)),
        }
    }
    fn dispatch_op_after_probe(
        self: Arc<Self>,
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
        resolve: OpResponder,
    ) {
        let op = QueuedOp {
            kind,
            sequence,
            payload,
            resolve,
        };
        crate::task::Task::spawn_background(async move {
            self.start_op(op);
        });
    }
    fn start_gloo_wave1(self: Arc<Self>, op: QueuedOp) {
        let mut header_buf = header(&self.identity, op.kind, op.sequence, op.payload.len());
        let header_width = header_buf.len();
        let inline_cap = inline_gather_capacity(op.kind, header_width, self.identity.members.len());
        if inline_cap > 0 {
            header_buf.reserve(inline_cap);
            if op.payload.len() <= inline_cap {
                header_buf.extend_from_slice(&op.payload);
            }
            header_buf.resize(header_width + inline_cap, 0);
        }
        self.submit_native(
            GATHER,
            &header_buf,
            op.resolve,
            CallbackPhase::Wave1 {
                kind: op.kind,
                sequence: op.sequence,
                payload: op.payload,
                header_width,
                inline_cap,
            },
        );
    }
    fn start_op(self: Arc<Self>, op: QueuedOp) {
        if self.unknown.load(Ordering::Acquire) {
            self.finish_op(
                op.resolve,
                Err(Error::unknown("original collective group is quarantined")),
            );
            return;
        }
        let active_shm = {
            let mut state = self.shm.lock().unwrap();
            match &*state {
                ShmState::Active(transport) => Some(Ok(transport.clone())),
                ShmState::Disabled => None,
                ShmState::Uninitialized => {
                    *state = ShmState::Disabled;
                    Some(Err(()))
                }
            }
        };
        match active_shm {
            Some(Ok(transport)) => {
                match transport.begin_op(&self.identity, op.kind, op.sequence, &op.payload) {
                    Err(error) => self.finish_op(op.resolve, Err(error)),
                    Ok(wait) => {
                        if let Some(outcome) = transport.try_poll_inline(&self.identity, &wait) {
                            self.handle_shm_outcome(op.kind, op.payload, op.resolve, outcome);
                        } else {
                            let group = self;
                            let group_err = group.clone();
                            let transport_err = transport.clone();
                            if let Err(err) = crate::io::submit_blocking(move || {
                                let outcome =
                                    transport.wait_futex_blocking(&group.identity, &wait);
                                group.handle_shm_outcome(op.kind, op.payload, op.resolve, outcome);
                            }) {
                                group_err.unknown.store(true, Ordering::Release);
                                transport_err.mark_aborted();
                                eprintln!(
                                    "shm collective blocking wait dispatch failed: {err}"
                                );
                            }
                        }
                    }
                }
            }
            Some(Err(())) => {
                let (probe_bytes, probe) = shm_transport::ProbeContext::prepare(
                    self.identity.rank,
                    self.identity.members.len(),
                );
                self.submit_native(
                    GATHER,
                    &probe_bytes,
                    op.resolve,
                    CallbackPhase::ShmProbe {
                        probe,
                        kind: op.kind,
                        sequence: op.sequence,
                        payload: op.payload,
                    },
                );
            }
            None => {
                self.start_gloo_wave1(op);
            }
        }
    }
    fn finish_op(
        self: Arc<Self>,
        resolve: OpResponder,
        result: Result<Vec<u8>, Error>,
    ) {
        if result.as_ref().is_err_and(|error| error.unconfirmed) {
            self.unknown.store(true, Ordering::Release);
            if let ShmState::Active(transport) = &*self.shm.lock().unwrap() {
                transport.mark_aborted();
            }
        }
        let next = {
            let mut state = self.queue.lock().unwrap();
            if let Some(next) = state.pending.pop_front() {
                Some(next)
            } else {
                state.active = false;
                None
            }
        };
        resolve.resolve(result);
        if let Some(next) = next {
            let group = self;
            crate::task::Task::spawn_background(async move {
                group.start_op(next);
            });
        }
    }
    fn enqueue_op(
        self: &Arc<Self>,
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
        resolve: OpResponder,
    ) -> Result<(), (Error, OpResponder)> {
        if self.pid != std::process::id() {
            return Err((
                Error::unknown("collective group inherited across fork"),
                resolve,
            ));
        }
        let op = QueuedOp {
            kind,
            sequence,
            payload,
            resolve,
        };
        let immediate = {
            let mut state = self.queue.lock().unwrap();
            if state.pending.len() + usize::from(state.active) >= self.max_pending {
                return Err((Error::unknown("submission lane capacity"), op.resolve));
            }
            if !state.active {
                state.active = true;
                Some(op)
            } else {
                state.pending.push_back(op);
                None
            }
        };
        if let Some(op) = immediate {
            self.clone().start_op(op);
        }
        Ok(())
    }
    pub(crate) fn submit(
        self: &Arc<Self>,
        kind: u8,
        sequence: u64,
        payload: Vec<u8>,
    ) -> Result<Receipt<Result<Vec<u8>, Error>>, Error> {
        let (resolve, pending) = promise();
        self.enqueue_op(kind, sequence, payload, OpResponder::Promise(resolve))
            .map_err(|(error, _)| error)?;
        Ok(Receipt::new(pending))
    }
    pub fn export(self: &Arc<Self>) -> crate::service_abi::ExportedService {
        crate::service_abi::ExportedService::new(Arc::new(Provider(self.clone())))
    }
}
fn header(identity: &Identity, kind: u8, sequence: u64, length: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    put(&mut bytes, 0x4f46544300000001);
    put(&mut bytes, sequence);
    put(&mut bytes, u64::from(kind));
    put(&mut bytes, length as u64);
    bytes.extend(identity.encode());
    bytes
}
fn inline_gather_capacity(kind: u8, header_width: usize, members: usize) -> usize {
    if kind != GATHER || members == 0 {
        return 0;
    }
    let per_rank_cap = LIMIT / members;
    if header_width >= per_rank_cap {
        return 0;
    }
    INLINE_GATHER_BYTES.min(per_rank_cap - header_width)
}
fn parse_header_rows(
    identity: &Identity,
    kind: u8,
    sequence: u64,
    rows: &[u8],
    header_width: usize,
    inline_cap: usize,
) -> Result<(Vec<usize>, Option<Vec<u8>>), Error> {
    let expected = header(identity, kind, sequence, 0);
    if header_width != expected.len() {
        return Err(Error::unknown("collective header width mismatch"));
    }
    let row_width = header_width
        .checked_add(inline_cap)
        .ok_or_else(|| Error::unknown("collective header width overflow"))?;
    if rows.len() != row_width * identity.members.len() {
        return Err(Error::unknown("collective header rank coverage differs"));
    }
    let mut lengths = Vec::with_capacity(identity.members.len());
    for (rank, full_row) in rows.chunks_exact(row_width).enumerate() {
        let row = &full_row[..header_width];
        if row[..24] != expected[..24] || row[40..] != expected[40..] {
            return Err(Error::unknown(
                "collective sequence/kind/member identity differs across ranks",
            ));
        }
        let mut source = &row[24..32];
        let length = number(&mut source)?;
        let mut source = &row[32..40];
        if number(&mut source)? != rank {
            return Err(Error::unknown("collective original rank order differs"));
        }
        if length > LIMIT - 14 || (kind == MAX && length % 8 != 0) {
            return Err(Error::invalid("collective payload count exceeds contract"));
        }
        lengths.push(length);
    }
    if kind == MAX && lengths.iter().any(|len| *len != lengths[0]) {
        return Err(Error::invalid("collective MAX shapes differ across ranks"));
    }
    if kind == GATHER
        && lengths
            .iter()
            .try_fold(6usize, |total, length| {
                total.checked_add(8)?.checked_add(*length)
            })
            .is_none_or(|total| total > LIMIT)
    {
        return Err(Error::invalid(
            "gathered rank frames exceed service response bound",
        ));
    }
    if kind == GATHER && inline_cap > 0 && lengths.iter().all(|&len| len <= inline_cap) {
        let total_bytes: usize = lengths.iter().map(|&len| 8 + len).sum();
        let mut result = Vec::with_capacity(total_bytes);
        for (full_row, &length) in rows.chunks_exact(row_width).zip(&lengths) {
            put(&mut result, length as u64);
            result.extend_from_slice(&full_row[header_width..header_width + length]);
        }
        if result.len() > LIMIT - 6 {
            return Err(Error::invalid("collective result frame exceeds contract"));
        }
        return Ok((lengths, Some(result)));
    }
    Ok((lengths, None))
}

struct Provider(Arc<Group>);
impl crate::service_abi::Service for Provider {
    fn execution_contract(&self) -> ExecutionContract {
        ExecutionContract::NATIVE
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn submit_direct(
        &self,
        bytes: Vec<u8>,
        complete: Box<dyn FnOnce(Vec<u8>) + Send>,
    ) -> Result<(), (Vec<u8>, Box<dyn FnOnce(Vec<u8>) + Send>)> {
        let parsed = (|| -> Result<Result<Vec<u8>, (u8, u64, Vec<u8>)>, Error> {
            if self.0.pid != std::process::id() {
                return Err(Error::unknown("collective service inherited across fork"));
            }
            if bytes.get(..5) != Some(MAGIC.as_slice()) {
                return Err(Error::invalid("collective request protocol differs"));
            }
            let kind = *bytes
                .get(5)
                .ok_or_else(|| Error::invalid("collective command absent"))?;
            if kind == 0 {
                if bytes.len() != 6 {
                    return Err(Error::invalid("collective describe trailing bytes"));
                }
                return Ok(Ok(self.0.identity.encode()));
            }
            if kind != GATHER && kind != MAX {
                return Err(Error::invalid("collective command unsupported"));
            }
            let mut source = &bytes[6..];
            let sequence = number(&mut source)? as u64;
            Ok(Err((kind, sequence, source.to_vec())))
        })();
        match parsed {
            Err(error) => complete(reply(Err(error))),
            Ok(Ok(value)) => complete(reply(Ok(value))),
            Ok(Err((kind, sequence, payload))) => {
                let responder = OpResponder::Direct(Box::new(move |result| {
                    complete(reply(result));
                }));
                if let Err((error, responder)) =
                    self.0.enqueue_op(kind, sequence, payload, responder)
                {
                    responder.resolve(Err(error));
                }
            }
        }
        Ok(())
    }
    fn call(&self, bytes: Vec<u8>) -> crate::service_abi::ServiceFuture {
        // Preserve this provider's admission order before its own first poll.
        // The shared ABI may dispatch concurrent calls in a different order;
        // the original scheduler owner must serialize and await group commands.
        // No IO is polled here.
        let admitted = (|| -> Result<Result<Vec<u8>, Receipt<Result<Vec<u8>, Error>>>, Error> {
            if self.0.pid != std::process::id() {
                return Err(Error::unknown("collective service inherited across fork"));
            }
            if bytes.get(..5) != Some(MAGIC.as_slice()) {
                return Err(Error::invalid("collective request protocol differs"));
            }
            let kind = *bytes
                .get(5)
                .ok_or_else(|| Error::invalid("collective command absent"))?;
            if kind == 0 {
                if bytes.len() != 6 {
                    return Err(Error::invalid("collective describe trailing bytes"));
                }
                return Ok(Ok(self.0.identity.encode()));
            }
            if kind != GATHER && kind != MAX {
                return Err(Error::invalid("collective command unsupported"));
            }
            let mut source = &bytes[6..];
            let sequence = number(&mut source)? as u64;
            Ok(Err(self.0.submit(kind, sequence, source.to_vec())?))
        })();
        Box::pin(async move {
            reply(match admitted {
                Err(error) => Err(error),
                Ok(Ok(value)) => Ok(value),
                Ok(Err(receipt)) => match receipt.observe(true).await {
                    Err(error) => Err(Error::unknown(error.to_string())),
                    Ok(None) => Err(Error::unknown("collective owned receipt absent")),
                    Ok(Some(value)) => value,
                },
            })
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn lengths(identity: &Identity, kind: u8, sequence: u64, rows: &[u8]) -> Result<Vec<usize>, Error> {
        let width = header(identity, kind, sequence, 0).len();
        parse_header_rows(identity, kind, sequence, rows, width, 0).map(|(lens, _)| lens)
    }
    // Frame-only tests are not physical Gloo/TP evidence.
    #[test]
    fn native_header_checks_every_rank_sequence_shape_and_original_members() {
        let first = Identity {
            rank: 0,
            members: vec![7, 3],
        };
        let second = Identity {
            rank: 1,
            members: first.members.clone(),
        };
        let gather = |kind, sequence, a, b| {
            [
                header(&first, kind, sequence, a),
                header(&second, kind, sequence, b),
            ]
            .concat()
        };
        assert_eq!(
            lengths(&first, GATHER, 41, &gather(GATHER, 41, 0, 16)).unwrap(),
            vec![0, 16]
        );
        assert_eq!(
            lengths(&first, MAX, 41, &gather(MAX, 41, 8, 8)).unwrap(),
            vec![8, 8]
        );
        assert!(
            !lengths(&first, MAX, 41, &gather(MAX, 41, 8, 16))
                .unwrap_err()
                .unconfirmed
        );
        assert!(
            lengths(&first, GATHER, 42, &gather(GATHER, 41, 0, 16))
                .unwrap_err()
                .unconfirmed
        );
        let wrong = Identity {
            rank: 1,
            members: vec![3, 7],
        };
        let rows = [header(&first, GATHER, 41, 0), header(&wrong, GATHER, 41, 0)].concat();
        assert!(lengths(&first, GATHER, 41, &rows).unwrap_err().unconfirmed);
        let rows = [header(&first, GATHER, 41, 0), header(&first, GATHER, 41, 0)].concat();
        assert!(lengths(&first, GATHER, 41, &rows).unwrap_err().unconfirmed);
        assert!(lengths(&first, GATHER, 41, &[]).unwrap_err().unconfirmed);
        assert!(
            !lengths(&first, GATHER, 41, &gather(GATHER, 41, LIMIT, 0))
                .unwrap_err()
                .unconfirmed
        );
        // Include rank lengths and the service reply header in the bound,
        // before launching the actual payload collective.
        assert!(
            !lengths(&first, GATHER, 41, &gather(GATHER, 41, LIMIT - 14, 0))
                .unwrap_err()
                .unconfirmed
        );
        assert_eq!(
            lengths(&first, GATHER, 41, &gather(GATHER, 41, LIMIT - 22, 0)).unwrap(),
            vec![LIMIT - 22, 0]
        );
    }

    #[test]
    fn inline_gather_resolves_small_payloads_in_one_round_and_defers_oversized() {
        let first = Identity {
            rank: 0,
            members: vec![0, 1],
        };
        let second = Identity {
            rank: 1,
            members: vec![0, 1],
        };
        let hwidth = header(&first, GATHER, 7, 0).len();
        let cap = inline_gather_capacity(GATHER, hwidth, 2);
        assert_eq!(cap, INLINE_GATHER_BYTES);
        let mut r0 = header(&first, GATHER, 7, 5);
        r0.extend_from_slice(b"hello");
        r0.resize(hwidth + cap, 0);
        let mut r1 = header(&second, GATHER, 7, 3);
        r1.extend_from_slice(b"bye");
        r1.resize(hwidth + cap, 0);
        let combined = [r0, r1].concat();
        let (lens, inlined) = parse_header_rows(&first, GATHER, 7, &combined, hwidth, cap).unwrap();
        assert_eq!(lens, vec![5, 3]);
        let bytes = inlined.expect("small payloads must resolve inline");
        let mut slice = bytes.as_slice();
        assert_eq!(number(&mut slice).unwrap(), 5);
        assert_eq!(&slice[..5], b"hello");
        slice = &slice[5..];
        assert_eq!(number(&mut slice).unwrap(), 3);
        assert_eq!(&slice[..3], b"bye");
        assert!(slice[3..].is_empty());

        // When any rank exceeds inline_cap, return None so caller performs the second gather.
        let mut big0 = header(&first, GATHER, 8, cap + 1);
        big0.resize(hwidth + cap, 0);
        let mut small1 = header(&second, GATHER, 8, 3);
        small1.extend_from_slice(b"bye");
        small1.resize(hwidth + cap, 0);
        let (lens2, inlined2) =
            parse_header_rows(&first, GATHER, 8, &[big0, small1].concat(), hwidth, cap).unwrap();
        assert_eq!(lens2, vec![cap + 1, 3]);
        assert!(inlined2.is_none());
    }
}
