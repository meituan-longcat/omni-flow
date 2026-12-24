//! Routing isolation, independent of resource ownership. Real SDK/Unix pools
//! are bounded to one connection each; the peer holds an original reply open.
use super::*;
fn request(client:&RpcClient,control:bool)->Value {
    if control {json!({"method":"health"})}else{
        json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":client.owner().unwrap(),"request":1,"operations":[1]}})
    }
}
fn run(occupied_control:bool) {
    let directory=tempfile::tempdir().unwrap();let socket=directory.path().join("mm");
    let owner_thread=owner(&socket);let data=UnixListener::bind(&socket).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let (occupied,independent)=if occupied_control {(control,data)}else{(data,control)};
    let (entered,started)=mpsc::channel();let (release,gate)=mpsc::channel();
    let busy=thread::spawn(move|| {
        let (mut stream,_)=occupied.accept().unwrap();let value=line(&mut stream);
        assert_eq!(value["method"],if occupied_control {"health"}else{"transfer"});
        if !occupied_control {assert_eq!(value["request"]["operation"],"retire_native_operations");}
        entered.send(()).unwrap();gate.recv_timeout(Duration::from_secs(5)).unwrap();
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"reclaimed\":1}}\n").unwrap();
    });
    let idle=thread::spawn(move|| {
        let (mut stream,_)=independent.accept().unwrap();let value=line(&mut stream);
        assert_eq!(value["request"]["operation"],if occupied_control {"retire_native_operations"}else{"cancel_request"});
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"cancelled\":true,\"reclaimed\":1}}\n").unwrap();
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits {data_connections:1,control_connections:1,..Default::default()}).unwrap());
    let first=client.clone();let original=request(&client,occupied_control);
    let pending=omni_native_runtime::task::submit_owned(async move {first.call_async(original).await}).unwrap();
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let next=client.clone();let wire=if occupied_control {request(&client,false)}else {
        json!({"method":"transfer","request":{"operation":"cancel_request","owner":client.owner().unwrap(),"request":1}})
    };
    let (done,received)=mpsc::channel();
    omni_native_runtime::task::submit_owned(async move {let _=done.send(next.call_async(wire).await);}).unwrap();
    // Always unblock the original peer before asserting, including a regression.
    let outcome=received.recv_timeout(Duration::from_secs(2));release.send(()).unwrap();
    omni_native_runtime::task::block_on(pending).unwrap().unwrap();
    assert!(outcome.expect("independent protocol class waited for occupied pool").is_ok());
    busy.join().unwrap();idle.join().unwrap();client.close();drop(client);owner_thread.join().unwrap();
}
#[test]
fn bulk_receipt_compaction_does_not_lease_reserved_control_connections() {run(true);}
#[test]
fn cancellation_progresses_while_bulk_compaction_connection_is_busy() {run(false);}

// Hold one real connection until the pressure query has completed on the
// other lane. No timing threshold claims a latency improvement; the channel
// ordering proves that unrelated held work no longer serializes the probe.
fn pressure_with_occupied_lane(occupied_control:bool) {
    let directory=tempfile::tempdir().unwrap();let socket=directory.path().join("mm");
    let owner_thread=owner(&socket);let data=UnixListener::bind(&socket).unwrap();
    let control=UnixListener::bind(control_socket(&socket)).unwrap();
    let (occupied,independent)=if occupied_control {(control,data)}else{(data,control)};
    let (entered,started)=mpsc::channel();let (release,gate)=mpsc::channel();
    let busy=thread::spawn(move|| {
        let (mut stream,_)=occupied.accept().unwrap();let value=line(&mut stream);
        assert_eq!(value["method"],if occupied_control {"health"}else{"inspect_pools"});
        entered.send(()).unwrap();gate.recv_timeout(Duration::from_secs(5)).unwrap();
        stream.write_all(b"{\"status\":\"ok\",\"data\":{}}\n").unwrap();
    });
    let idle=thread::spawn(move|| {
        let (mut stream,_)=independent.accept().unwrap();let value=line(&mut stream);
        assert_eq!(value["method"],"admission_pressure");
        assert_eq!(value["pools"],json!(["declared-pool"]));
        stream.write_all(b"{\"status\":\"ok\",\"data\":{\"blocked\":[\"declared-pool\"]}}\n").unwrap();
    });
    let client=Arc::new(RpcClient::connect(&socket,RpcLimits {data_connections:1,control_connections:1,..Default::default()}).unwrap());
    let first=client.clone();
    let wire=if occupied_control {json!({"method":"health"})}else{json!({"method":"inspect_pools","pools":[],"max_records":1})};
    let pending=omni_native_runtime::task::submit_owned(async move {first.call_async(wire).await}).unwrap();
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let _binding=client.bind_admission_pools([(true,"declared-pool".to_owned())]);
    let next=client.clone();let (done,received)=mpsc::channel();
    omni_native_runtime::task::submit_owned(async move {let _=done.send(next.check_admission_pressure(false,true,1).await);}).unwrap();
    let outcome=received.recv_timeout(Duration::from_secs(2));release.send(()).unwrap();
    omni_native_runtime::task::block_on(pending).unwrap().unwrap();
    assert!(matches!(outcome.expect("pressure query waited for occupied lane"),Err(DataFlowError::Busy(_))),"fresh blocked result must still reject admission");
    busy.join().unwrap();idle.join().unwrap();drop(_binding);client.close();drop(client);owner_thread.join().unwrap();
}
#[test]
fn pressure_uses_data_while_control_reply_is_pending() {pressure_with_occupied_lane(true);}
#[test]
fn pressure_keeps_control_fallback_while_data_reply_is_pending() {pressure_with_occupied_lane(false);}
