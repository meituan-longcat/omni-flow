//! Disposable Redis fixture shared by metadata and native lifecycle gates.
use std::{
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub struct Server {
    child: Child,
    pub url: String,
    _dir: tempfile::TempDir,
}
impl Server {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("redis.sock");
        let binary = std::env::var("REDIS_SERVER_BIN").unwrap_or_else(|_| {
            if Path::new("/opt/omni-flow/redis/usr/bin/redis-server").exists() {
                "/opt/omni-flow/redis/usr/bin/redis-server".into()
            } else {
                "redis-server".into()
            }
        });
        let child = Command::new(binary)
            .args([
                "--port",
                "0",
                "--save",
                "",
                "--appendonly",
                "no",
                "--daemonize",
                "no",
                "--unixsocket",
            ])
            .arg(&socket)
            .args(["--unixsocketperm", "700"])
            .current_dir(dir.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("install redis-server or set REDIS_SERVER_BIN");
        let mut server = Self {
            child,
            url: format!("redis+unix://{}", socket.display()),
            _dir: dir,
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if server.child.try_wait().unwrap().is_some() {
                panic!("test Redis exited during startup");
            }
            if redis::Client::open(server.url.as_str())
                .unwrap()
                .get_connection()
                .is_ok()
            {
                return server;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("test Redis startup timed out")
    }
    pub fn raw(&self) -> redis::Connection {
        redis::Client::open(self.url.as_str())
            .unwrap()
            .get_connection()
            .unwrap()
    }
    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}
