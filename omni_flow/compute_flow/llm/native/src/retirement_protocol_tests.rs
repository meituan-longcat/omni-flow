use super::*;
use crate::control::{ControlTransport, LocalControl};
use omni_native_runtime::{io::correlated_rpc::RpcOwner, task::block_on};
use std::sync::{atomic::{AtomicU64, AtomicUsize, Ordering}, mpsc, Mutex};

fn address() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!("inproc://retirement-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))
}
fn reply(success: bool, tp: Option<usize>) -> Vec<u8> {
    let mut bytes = vec![];
    rmpv::encode::write_value(&mut bytes, &rmpv::Value::Array(vec![
        "RpcReqOutput".into(), rmpv::Value::Nil, rmpv::Value::Nil,
        success.into(), "worker outcome".into(),
        tp.map(|count| rmpv::Value::Array((0..count).map(|_| rmpv::Value::Binary(vec![])).collect()))
            .unwrap_or(rmpv::Value::Nil),
    ])).unwrap();
    bytes
}
fn retirement(rpc: impl Into<ControlTransport>, stages: Option<Vec<u64>>, tp: usize) -> Retirement {
    let payload = crate::control::encode_request("drain_session_writer",
        serde_json::Map::from_iter([("ticket".into(), "original".into())]), stages.is_some()).unwrap();
    Retirement::new_with_tp_size(rpc, stages, tp, payload, None).unwrap()
}

#[test]
fn routed_retirement_uses_actual_nonzero_stages_and_waits_for_every_physical_reply() {
    let context = zmq::Context::new();
    let endpoint = address();
    let owner = RpcOwner::open(&context, &endpoint, true, true, 16, 2000).unwrap();
    assert!(owner.handle().is_routed());
    // The previous production binding omitted this roster and failed before dispatch.
    let error = block_on(owner.handle().request(vec![])).unwrap_err();
    assert_eq!(error, "routed native RPC requires explicit participants");
    let (entered, received) = mpsc::channel();
    let (release, physical) = mpsc::channel();
    let mut physical = Some(physical);
    let peers = [4u64, 9].into_iter().map(|stage| {
        let context = context.clone(); let endpoint = endpoint.clone(); let entered = entered.clone();
        let physical = if stage == 9 { physical.take() } else { None };
        std::thread::spawn(move || {
            let peer = context.socket(zmq::DEALER).unwrap();
            peer.set_identity(&stage.to_le_bytes()).unwrap(); peer.set_rcvtimeo(5000).unwrap();
            peer.connect(&endpoint).unwrap(); peer.send(&b"omni-native-rpc-ready-v1"[..], 0).unwrap();
            let parts = peer.recv_multipart(0).unwrap(); assert_eq!(parts.len(), 2);
            let input = rmpv::decode::read_value(&mut std::io::Cursor::new(&parts[1])).unwrap();
            assert_eq!(input.as_array().unwrap()[6].as_bool(), Some(true));
            entered.send(stage).unwrap();
            if let Some(physical) = physical { physical.recv_timeout(std::time::Duration::from_secs(5)).unwrap(); }
            peer.send_multipart([parts[0].as_slice(), reply(true, Some(2)).as_slice()], 0).unwrap();
        })
    }).collect::<Vec<_>>();
    let retirement = Arc::new(retirement(owner.handle(), Some(vec![9, 4]), 2));
    let accepted = retirement.clone();
    let completion = omni_native_runtime::task::submit_owned(async move { accepted.run().await }).unwrap();
    received.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    received.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert!(!completion.is_ready(), "a partial stage ACK cannot confirm worker drain");
    release.send(()).unwrap();
    block_on(completion).unwrap().unwrap();
    assert!(block_on(retirement.run()).is_ok(), "the same physical receipt is cached");
    for peer in peers { peer.join().unwrap(); }
    block_on(owner.close_owned()).unwrap();
}

struct Local {
    replies: Mutex<Vec<(u64, Vec<u8>)>>,
    calls: AtomicUsize,
}
impl LocalControl for Local {
    fn request(&self, _: Vec<u8>, _: Option<Vec<u64>>) -> std::pin::Pin<Box<dyn std::future::Future<Output=std::result::Result<Vec<(u64,Vec<u8>)>,String>>+Send>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let replies = self.replies.lock().unwrap().clone();
        Box::pin(async move { Ok(replies) })
    }
}
#[test]
fn retirement_rejects_missing_stage_malformed_tp_and_worker_error_without_caching_success() {
    for (bad, unknown) in [
        (vec![(3, reply(true, Some(2)))], true),
        (vec![(3, reply(true, Some(2))), (8, reply(true, Some(1)))], true),
        (vec![(3, reply(false, Some(2))), (8, reply(true, Some(2)))], false),
    ] {
        let local = Arc::new(Local { replies: Mutex::new(bad), calls: AtomicUsize::new(0) });
        let retirement = retirement(ControlTransport::Local(local.clone()), Some(vec![3,8]), 2);
        let error = block_on(retirement.run()).unwrap_err();
        assert_eq!(matches!(error, DataFlowError::Quarantined(_)), unknown);
        assert!(!block_on(retirement.progress.lock_async()).drained);
        *local.replies.lock().unwrap() = vec![(3, reply(true, Some(2))), (8, reply(true, Some(2)))];
        block_on(retirement.run()).unwrap();
        assert_eq!(local.calls.load(Ordering::SeqCst), 2);
    }
}
#[test]
fn nonrouted_and_local_legacy_retirement_keep_their_original_reply_protocol() {
    let local = Arc::new(Local { replies: Mutex::new(vec![(0, reply(true, None))]), calls: AtomicUsize::new(0) });
    block_on(retirement(ControlTransport::Local(local), None, 1).run()).unwrap();
    let context = zmq::Context::new(); let endpoint = address();
    let peer = context.socket(zmq::ROUTER).unwrap(); peer.set_rcvtimeo(5000).unwrap(); peer.bind(&endpoint).unwrap();
    let owner = RpcOwner::open(&context, &endpoint, false, false, 16, 0).unwrap();
    assert!(!owner.handle().is_routed());
    let responder = std::thread::spawn(move || {
        let parts = peer.recv_multipart(0).unwrap(); assert_eq!(parts.len(), 3);
        let input = rmpv::decode::read_value(&mut std::io::Cursor::new(&parts[2])).unwrap();
        assert_eq!(input.as_array().unwrap()[6].as_bool(), Some(false));
        peer.send_multipart([parts[0].as_slice(), parts[1].as_slice(), reply(true, None).as_slice()], 0).unwrap();
    });
    block_on(retirement(owner.handle(), None, 1).run()).unwrap();
    responder.join().unwrap(); block_on(owner.close_owned()).unwrap();
}

#[test]
fn same_binding_rejects_changed_tp_geometry_before_reusing_cached_retirement() {
    let local = Arc::new(Local { replies: Mutex::new(vec![(3, reply(true, Some(2)))]), calls: AtomicUsize::new(0) });
    let rpc = ControlTransport::Local(local);
    let original = retirement(rpc.clone(), Some(vec![3]), 2);
    let changed = retirement(rpc, Some(vec![3]), 3);
    assert!(original.check_same_binding(&original.clone()).is_ok());
    assert!(matches!(original.check_same_binding(&changed), Err(DataFlowError::Invalid(_))));
}
