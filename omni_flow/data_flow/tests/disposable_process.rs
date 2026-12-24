#[path = "support/disposable_child.rs"] mod disposable_child;
use std::{io::{BufRead, BufReader, Read, Write}, os::fd::{AsRawFd, FromRawFd, OwnedFd},
    process::{Command, Stdio}};

#[test]
fn aborting_fixture_owner_also_terminates_its_disposable_child() {
    let mut owner = disposable_child::spawn(Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "fixture_owner", "--nocapture"])
        .env("OMNI_DFV2_ABORT_FIXTURE", "1").stdin(Stdio::piped()).stdout(Stdio::piped())).unwrap();
    let mut output = BufReader::new(owner.0.stdout.take().unwrap());
    let pid = loop {
        let mut line = String::new(); assert!(output.read_line(&mut line).unwrap() > 0);
        if let Some(pid) = line.trim().strip_prefix("fixture_child_pid=") { break pid.parse::<i32>().unwrap(); }
    };
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) } as i32;
    assert!(fd >= 0, "pidfd_open: {}", std::io::Error::last_os_error());
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    owner.0.stdin.take().unwrap().write_all(b"abort").unwrap();
    assert!(!owner.0.wait().unwrap().success());
    let mut event = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    assert_eq!(unsafe { libc::poll(&mut event, 1, 5000) }, 1, "orphan child stayed alive");
    assert_ne!(event.revents & libc::POLLIN, 0);
}

#[test]
fn fixture_owner() {
    if std::env::var_os("OMNI_DFV2_ABORT_FIXTURE").is_none() { return; }
    // Disposable subprocess stands in for a registered-memory probe. Parent
    // abort intentionally skips Rust Drop, as a C++ exception previously did.
    let child = disposable_child::spawn(Command::new("sleep").arg("60")).unwrap();
    println!("fixture_child_pid={}", child.0.id()); std::io::stdout().flush().unwrap();
    let mut command = [0; 5]; std::io::stdin().read_exact(&mut command).unwrap();
    assert_eq!(&command, b"abort"); std::process::abort();
}
