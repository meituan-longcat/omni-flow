//! A separate test binary deliberately holds *all* inherited FDs before exec.
//! Do not move this into the parallel lib harness: that would artificially pin
//! other tests' unrelated flock files and RPC sockets for the whole assertion.
#[path = "support/inherited_fds.rs"] mod inherited_fds;
use omni_flow_data_flow_v2::service::{client::ClientConnection, owner::OwnerHandle, protocol::owner_socket};
use std::{io::{BufRead, BufReader, Read, Write}, os::unix::net::UnixListener, thread, time::Duration};

#[test]
fn rpc_and_owner_disconnect_before_unrelated_child_execs() {
    for valid in [true, false] {
        let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("service");
        let listener = UnixListener::bind(owner_socket(&socket)).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            // The client thread's connected socket already exists when fork
            // copies this process's descriptors. Keep them until after EOF.
            let _inherited = inherited_fds::InheritedFds::fork();
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            if valid {writeln!(stream,"{}",serde_json::json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})).unwrap();}
            else {stream.write_all(b"not-json\n").unwrap();}
            assert_eq!(stream.read(&mut [0;1]).unwrap(), 0, "must not wait for child exec/exit");
        });
        let result = OwnerHandle::connect(&socket, Duration::from_secs(2));
        assert_eq!(result.is_ok(), valid);
        drop(result);
        server.join().unwrap();
    }
    let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("rpc");
    let listener = UnixListener::bind(&socket).unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _inherited = inherited_fds::InheritedFds::fork();
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        stream.write_all(b"ok\n").unwrap();
        assert_eq!(stream.read(&mut [0;1]).unwrap(), 0, "RPC scope must end before child exec/exit");
    });
    let mut client = BufReader::new(ClientConnection::connect(&socket).unwrap());
    let mut response = String::new(); client.read_line(&mut response).unwrap();
    assert_eq!(response, "ok\n"); drop(client); server.join().unwrap();
}
