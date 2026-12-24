use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    time::{Duration, Instant},
};

#[test]
fn graph_business_finish_requires_system_finish_and_http_eof() {
    let root = std::env::temp_dir().join(format!("omni-client-protocol-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let payload = root.join("payload.jsonl");
    std::fs::write(&payload, "{}\n").unwrap();
    let prefix = concat!(
        "{\"kind\":\"wait\",\"data\":{\"output_tokens\":[1,2]}}\n",
        "{\"kind\":\"finish\",\"data\":{\"output_tokens\":[1,2]}}\n"
    );
    let terminal =
        "{\"kind\":\"finish\",\"data\":{\"__system_finish__\":[],\"full_output_tokens\":[1,2]}}\n";
    for (name, suffix, truncated, expected_error) in [
        ("complete", terminal, false, None),
        ("business_only", "", false, Some("incomplete stream")),
        ("drain_error", "{\"kind\":\"error\",\"error\":\"physical drain failed\"}\n", false, Some("physical drain failed")),
        ("truncated_http", terminal, true, Some("error")),
        ("wrong_marker_value", "{\"kind\":\"finish\",\"data\":{\"__system_finish__\":true}}\n", false, Some("invalid physical SYSTEM_FINISH marker")),
        ("marker_on_wait", "{\"kind\":\"wait\",\"data\":{\"__system_finish__\":[]}}\n", false, Some("invalid physical SYSTEM_FINISH marker")),
        ("error_marker", "{\"kind\":\"error\",\"data\":{\"__system_finish__\":[]},\"error\":\"physical failure\"}\n", false, Some("physical failure")),
        ("terminal_then_data", concat!("{\"kind\":\"finish\",\"data\":{\"__system_finish__\":[]}}\n", "{\"kind\":\"wait\",\"data\":{\"output_tokens\":[3]}}\n"), false, Some("after terminal")),
        ("wrong_final_tokens", "{\"kind\":\"finish\",\"data\":{\"__system_finish__\":[],\"full_output_tokens\":[1,3]}}\n", false, Some("terminal tokens disagree")),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let body = format!("{prefix}{suffix}");
        let server = std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            let (mut stream, _) = loop {
                match listener.accept() {
                    Ok(connection) => break connection,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => panic!("client did not connect: {error}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut received = Vec::new();
            let mut buf = [0u8; 4096];
            while !received.windows(4).any(|w| w == b"\r\n\r\n") {
                let count = stream.read(&mut buf).unwrap();
                assert!(count > 0);
                received.extend_from_slice(&buf[..count]);
            }
            let header_end = received.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
            let headers = std::str::from_utf8(&received[..header_end]).unwrap();
            let length = headers.lines().filter_map(|line| line.split_once(':'))
                .find(|(key, _)| key.eq_ignore_ascii_case("content-length"))
                .unwrap().1.trim().parse::<usize>().unwrap();
            // Consume the request body before closing, so an unread body cannot
            // turn the deliberately well-formed EOF cases into a socket reset.
            while received.len() < header_end + length {
                let count = stream.read(&mut buf).unwrap();
                assert!(count > 0);
                received.extend_from_slice(&buf[..count]);
            }
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len() + usize::from(truncated), body).unwrap();
            stream.flush().unwrap();
        });
        let output = root.join(name);
        let result = Command::new(env!("CARGO_BIN_EXE_omni-framework-benchmark"))
            .env("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS","0")
            .args(["--url", &format!("http://{address}"), "--path", "/graph",
                "--payloads", payload.to_str().unwrap(), "--protocol", "ndjson",
                "--token-pointer", "/data/output_tokens", "--token-mode", "delta",
                "--output", output.to_str().unwrap(), "--concurrency", "1",
                "--requests", "1", "--warmup", "0", "--stream-items", "2",
                "--stream-start", "1", "--timeout", "5"])
            .output().unwrap();
        server.join().unwrap();
        let row: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(output.join("requests.jsonl")).unwrap()).unwrap();
        assert_eq!(result.status.success(), expected_error.is_none(), "{name}: {row}");
        assert_eq!(row["tokens"], 2, "business finish must not recount tokens");
        assert!(row.get("first_output_diagnostics").is_none(),"explicit OFF must not turn on timing probes");
        if let Some(error) = expected_error {
            assert!(row["error"].as_str().unwrap().contains(error), "{name}: {row}");
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}
