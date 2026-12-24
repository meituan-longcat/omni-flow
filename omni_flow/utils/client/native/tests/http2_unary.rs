//! The generic unary framing contract is independent of Triton business adapters.
use bytes::Bytes;
use futures_util::stream;
use http_body_util::StreamBody;
use hyper::{body::Frame, service::service_fn, Response};
use hyper_util::rt::{TokioExecutor, TokioIo};
use std::{
    convert::Infallible,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

#[tokio::test]
async fn unary_http2_requires_one_complete_message_and_success_trailers() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    for (wire, status, passed) in [
        (vec![0, 0, 0, 0, 1, 42], Some("0"), true),
        (vec![0, 0, 0, 0, 1, 42], Some("13"), false),
        (vec![0, 0, 0, 0, 1, 42], None, false),
        (vec![0, 0, 0, 0, 1, 42, 0, 0, 0, 0, 1, 43], Some("0"), false),
        (vec![0, 0, 0, 0, 2, 42], Some("0"), false),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let expected = wire.clone();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let service = service_fn(move |_request| {
                let mut frames = vec![Ok::<_, Infallible>(Frame::data(Bytes::from(wire.clone())))];
                if let Some(status) = status {
                    let mut trailers = hyper::HeaderMap::new();
                    trailers.insert("grpc-status", status.parse().unwrap());
                    frames.push(Ok(Frame::trailers(trailers)));
                }
                async move {
                    Ok::<_, Infallible>(
                        Response::builder()
                            .header("content-type", "application/grpc")
                            .body(StreamBody::new(stream::iter(frames)))
                            .unwrap(),
                    )
                }
            });
            let _ = hyper::server::conn::http2::Builder::new(TokioExecutor::new())
                .serve_connection(TokioIo::new(socket), service)
                .await;
        });
        let directory = std::env::temp_dir().join(format!(
            "omni-unary-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("input.body"), [0u8; 5]).unwrap();
        let plan = serde_json::json!({"version":1,"concurrency":1,"warmup_concurrency":1,"timeout_s":2,
            "requests":[{"id":"unary-0","url":format!("http://{address}/rpc"),"headers":{"content-type":"application/grpc","te":"trailers"},
                "body_file":"input.body","framing":"grpc_unary","terminal":null}]});
        let path = directory.join("plan.json");
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        let report = omni_flow_client::run(omni_flow_client::Plan::read(&path).unwrap())
            .await
            .unwrap();
        assert_eq!(
            report.passed, passed,
            "wire={expected:?}, status={status:?}, error={:?}",
            report.requests[0].error
        );
        if passed {
            assert_eq!(report.requests[0].events.len(), 1);
            assert_eq!(report.requests[0].events[0].data, vec![42]);
        }
        assert!(report.requests[0].drained_ns >= report.requests[0].start_ns);
        // Native driver's physical join must also allow the actual peer owner to exit.
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap();
        std::fs::remove_dir_all(directory).unwrap();
    }
}
