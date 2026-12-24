//! Deployment process ownership and physical exit are independent of the
//! thread-group leader's procfs state. A zombie leader can still have live
//! threads, device mappings and outstanding kernel work.
use std::{collections::HashMap, fs, io, os::{fd::{AsFd, AsRawFd, OwnedFd}, unix::fs::MetadataExt}, path::{Path,PathBuf}, time::{Duration, Instant}};

const OWNER: &[u8] = crate::limits::DEPLOY_PROCESS_OWNER_ENV_PREFIX;
const DIRECTORY: &[u8] = crate::limits::DEPLOY_PROCESS_DIRECTORY_ENV_PREFIX;
const MARKER: &str = crate::limits::DEPLOY_PROCESS_OWNER_MARKER;

struct Directory {device:u64,inode:u64,token:Vec<u8>}
fn register_directory(environment:&[u8],directories:&mut HashMap<PathBuf,Directory>)->io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let field=|prefix:&[u8]|environment.split(|b|*b==0).find_map(|v|v.strip_prefix(prefix));
    let Some(path)=field(DIRECTORY) else {return Ok(())};
    let token=field(OWNER).ok_or_else(||io::Error::other("owned directory lacks process token"))?;
    let path=PathBuf::from(std::ffi::OsStr::from_bytes(path));
    if !path.is_absolute() || path.parent().is_none() || path.components().any(|part|matches!(part,std::path::Component::ParentDir|std::path::Component::CurDir)) {return Err(io::Error::other("owned directory must be an absolute non-root path"));}
    let metadata=match fs::symlink_metadata(&path) {
        Ok(value)=>value,
        Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(()),
        Err(e)=>return Err(e),
    };
    if !metadata.is_dir() || metadata.uid()!=unsafe {libc::getuid()} {return Err(io::Error::other("owned directory identity is invalid"));}
    let marker=match fs::symlink_metadata(path.join(MARKER)) {
        Ok(value)=>value,
        Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(()),
        Err(e)=>return Err(e),
    };
    if !marker.is_file() || marker.uid()!=metadata.uid() || fs::read(path.join(MARKER))?!=token {
        return Err(io::Error::other("owned directory registration does not match process token"));
    }
    if let Some(original)=directories.get(&path) {
        if (original.device,original.inode)!=(metadata.dev(),metadata.ino()) || original.token!=token {
            return Err(io::Error::other("owned directory identity changed"));
        }
    } else {directories.insert(path,Directory {device:metadata.dev(),inode:metadata.ino(),token:token.to_vec()});}
    Ok(())
}
fn cleanup_directories(directories:&mut HashMap<PathBuf,Directory>)->io::Result<()> {
    let mut removed=Vec::new();
    for (path,original) in directories.iter() {
        let metadata=match fs::symlink_metadata(path) {Ok(v)=>v,Err(e) if e.kind()==io::ErrorKind::NotFound=>{removed.push(path.clone());continue;},Err(e)=>return Err(e)};
        if !metadata.is_dir() || (metadata.dev(),metadata.ino())!=(original.device,original.inode)
            || fs::read(path.join(MARKER))?!=original.token {
            return Err(io::Error::other("refusing cleanup of replaced deployment directory"));
        }
        fs::remove_dir_all(path)?;removed.push(path.clone());
    }
    for path in removed {directories.remove(&path);}
    Ok(())
}

fn exited(fd: &OwnedFd) -> io::Result<bool> {
    let mut poll = libc::pollfd {fd:fd.as_raw_fd(),events:libc::POLLIN,revents:0};
    let result=unsafe {libc::poll(&mut poll,1,0)};
    if result<0 {return Err(io::Error::last_os_error());}
    if poll.revents & libc::POLLNVAL != 0 {return Err(io::Error::from_raw_os_error(libc::EBADF));}
    Ok(poll.revents & (libc::POLLIN|libc::POLLHUP) != 0)
}

fn owned_environment(path: &Path, tokens: &[String], uid:u32) -> io::Result<Option<Vec<u8>>> {
    let metadata=match fs::metadata(path) {Ok(value)=>value,Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(None),Err(e)=>return Err(e)};
    // Privileged processes may have our real UID but root-owned procfs data.
    if metadata.uid()!=uid {return Ok(None);}
    let bytes=match fs::read(path) {Ok(value)=>value,Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(None),Err(e)=>return Err(e)};
    let matches=bytes.split(|b|*b==0).any(|entry|entry.strip_prefix(OWNER)
        .is_some_and(|token|tokens.iter().any(|owned|owned.as_bytes()==token)));
    Ok(matches.then_some(bytes))
}

fn process_environment(path:&Path,tokens:&[String],uid:u32)->io::Result<Option<Vec<u8>>> {
    if let Some(environment)=owned_environment(&path.join("environ"),tokens,uid)? {return Ok(Some(environment));}
    // A zombie leader can lose its address space before other threads exit.
    let tasks=match fs::read_dir(path.join("task")) {Ok(tasks)=>tasks,Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(None),Err(e)=>return Err(e)};
    for task in tasks {
        if let Some(environment)=owned_environment(&task?.path().join("environ"),tokens,uid)? {return Ok(Some(environment));}
    }
    Ok(None)
}

fn capture(tokens:&[String], held:&mut HashMap<i32,OwnedFd>,directories:&mut HashMap<PathBuf,Directory>)->io::Result<()> {
    let uid=unsafe {libc::getuid()};
    for entry in fs::read_dir("/proc")? {
        let entry=entry?;
        let Some(pid)=entry.file_name().to_str().and_then(|v|v.parse::<i32>().ok()) else {continue};
        if held.contains_key(&pid) {continue;}
        let metadata=match entry.metadata() {Ok(value)=>value,Err(e) if e.kind()==io::ErrorKind::NotFound=>continue,Err(e)=>return Err(e)};
        if metadata.uid()!=uid {continue;}
        let fd=match super::open_pidfd(pid) {Ok(fd)=>fd,Err(e) if e.raw_os_error()==Some(libc::ESRCH)=>continue,Err(e)=>return Err(e)};
        if exited(&fd)? {continue;}
        let Some(environment)=process_environment(&entry.path(),tokens,uid)? else {continue};
        if pid==std::process::id() as i32 {return Err(io::Error::other("cleanup process inherited target ownership"));}
        // Recheck the original handle after procfs inspection; PID reuse cannot
        // cause a signal to target a replacement process.
        if !exited(&fd)? {register_directory(&environment,directories)?;held.insert(pid,fd);}
    }
    Ok(())
}

pub struct Fence {tokens:Vec<String>,held:HashMap<i32,OwnedFd>,directories:HashMap<PathBuf,Directory>}
impl Fence {
    pub fn capture(tokens:Vec<String>)->io::Result<Self> {
    if tokens.is_empty() || tokens.iter().any(|v|v.len()!=32 || !v.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,"invalid deployment process ownership"));
    }
    let mut held=HashMap::new();let mut directories=HashMap::new();capture(&tokens,&mut held,&mut directories)?;
    Ok(Self {tokens,held,directories})
    }
    pub async fn drain(&mut self,timeout:Duration)->io::Result<()> {
    let tokens=&self.tokens;let held=&mut self.held;
    let deadline=Instant::now().checked_add(timeout).ok_or_else(||io::Error::new(io::ErrorKind::InvalidInput,"invalid process drain timeout"))?;
    loop {
        capture(tokens,held,&mut self.directories)?;
        let mut finished=Vec::new();
        for (&pid,fd) in held.iter() {
            if exited(fd)? {finished.push(pid);continue;}
            if let Err(e)=super::signal_pidfd(fd.as_fd(),libc::SIGKILL) {
                if e.raw_os_error()!=Some(libc::ESRCH) {return Err(e);}
            }
        }
        for pid in finished {held.remove(&pid);}
        if held.is_empty() {
            // A dying parent may have forked after the preceding procfs scan.
            // Rescan after every retained parent has physically exited.
            capture(tokens,held,&mut self.directories)?;
            if held.is_empty() {return cleanup_directories(&mut self.directories);}
        }
        if Instant::now()>=deadline {return Err(io::Error::new(io::ErrorKind::TimedOut,format!("owned deployment processes did not physically exit: {:?}",held.keys().collect::<Vec<_>>())));}
        // All waiting is native. Retain pidfds even after environ disappears.
        crate::io::sleep(Duration::from_millis(50)).await?;
    }
}

}
pub async fn drain_owned(tokens:Vec<String>,timeout:Duration)->io::Result<()> {
    Fence::capture(tokens)?.drain(timeout).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::{BufRead,BufReader},process::{Command,Stdio}};

    #[test]
    fn replaced_directory_registration_is_not_deleted() {
        let directory=std::env::temp_dir().join(format!("omni-process-registration-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&directory).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
        let _cleanup=Cleanup(directory.clone());
        let token="0123456789abcdef0123456789abcdef";
        fs::write(directory.join(MARKER),token).unwrap();
        fs::write(directory.join("keep"),"original").unwrap();
        let environment=format!("OMNI_FLOW_DEPLOY_PROCESS_OWNER={token}\0OMNI_FLOW_DEPLOY_PROCESS_DIRECTORY={}\0",directory.display());
        let mut directories=HashMap::new();register_directory(environment.as_bytes(),&mut directories).unwrap();
        fs::write(directory.join(MARKER),"another-owner").unwrap();
        assert!(cleanup_directories(&mut directories).is_err());
        assert!(directory.join("keep").exists());assert_eq!(directories.len(),1);
        fs::write(directory.join(MARKER),token).unwrap();
        cleanup_directories(&mut directories).unwrap();assert!(!directory.exists());
    }

    #[test]
    fn zombie_leader_with_live_thread_requires_physical_exit() {
        let token=format!("{:032x}",std::process::id());
        let directory=std::env::temp_dir().join(format!("omni-process-fence-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&directory).unwrap();fs::write(directory.join(MARKER),&token).unwrap();
        fs::write(directory.join("service.json"),"{}").unwrap();
        struct DirectoryCleanup(PathBuf);
        impl Drop for DirectoryCleanup {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
        let _directory_cleanup=DirectoryCleanup(directory.clone());
        let mut child=Command::new("/usr/bin/python3").args(["-c",r#"
import ctypes,threading,time,os
threading.Thread(target=lambda:time.sleep(60)).start()
print(os.getpid(),flush=True)
ctypes.CDLL(None).pthread_exit(None)
"#]).env("OMNI_FLOW_DEPLOY_PROCESS_OWNER",&token).env("OMNI_FLOW_DEPLOY_PROCESS_DIRECTORY",&directory).stdout(Stdio::piped()).spawn().unwrap();
        struct Cleanup<'a>(&'a mut std::process::Child);
        impl Drop for Cleanup<'_> {fn drop(&mut self){let _=self.0.kill();let _=self.0.wait();}}
        let cleanup=Cleanup(&mut child);
        let mut line=String::new();BufReader::new(cleanup.0.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let pid=cleanup.0.id() as i32;let fd=super::super::open_pidfd(pid).unwrap();
        let path=std::path::PathBuf::from(format!("/proc/{pid}"));
        let deadline=Instant::now()+Duration::from_secs(5);
        while !fs::read_to_string(path.join("status")).unwrap().contains("State:\tZ") {
            assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!exited(&fd).unwrap(),"leader death is not process exit");
        assert!(process_environment(&path,&[token.clone()],unsafe {libc::getuid()}).unwrap().is_some());
        crate::task::block_on(drain_owned(vec![token],Duration::from_secs(5))).unwrap();
        assert!(exited(&fd).unwrap());
        assert!(!directory.exists(),"owned files must retire only after physical exit");
        assert!(cleanup.0.wait().unwrap().code().is_none());
    }
}
