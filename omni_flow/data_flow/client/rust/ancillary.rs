//! Linux Unix-domain descriptor transport. Never serialize a process-local FD.
use crate::types::{DataFlowError, Result};
use std::{io, os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd}, os::unix::net::UnixStream};

pub(crate) const MAX_FDS_PER_MESSAGE: usize = 252;
pub(crate) const MAX_HOST_FDS: usize = 512;

/// Send the first bytes of a frame together with one FD. The caller handles
/// partial writes and must not resend the FD after any positive result.
pub(crate) fn send(stream: &UnixStream, bytes: &[u8], fds: &[RawFd]) -> io::Result<usize> {
    if bytes.is_empty() {return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty ancillary frame"));}
    if fds.len()>MAX_FDS_PER_MESSAGE {return Err(io::Error::new(io::ErrorKind::InvalidInput,"native FD batch bound"));}
    let mut iov = libc::iovec {iov_base: bytes.as_ptr().cast_mut().cast(), iov_len: bytes.len()};
    let mut control = [0usize; 140];
    let mut message: libc::msghdr = unsafe {std::mem::zeroed()};
    message.msg_iov = &mut iov; message.msg_iovlen = 1;
    if !fds.is_empty() {
        let fd_bytes=std::mem::size_of_val(fds);
        message.msg_control = control.as_mut_ptr().cast();
        message.msg_controllen = unsafe {libc::CMSG_SPACE(fd_bytes as u32)} as usize;
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET; (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(fd_bytes as u32) as usize;
            std::ptr::copy_nonoverlapping(fds.as_ptr().cast::<u8>(),libc::CMSG_DATA(header),fd_bytes);
        }
    }
    let n = unsafe {libc::sendmsg(stream.as_raw_fd(), &message, libc::MSG_NOSIGNAL)};
    if n < 0 {Err(io::Error::last_os_error())} else {Ok(n as usize)}
}

/// Receive frame bytes and owned descriptors together. Even rejected/truncated
/// control messages close every delivered FD. CLOEXEC is atomic with receipt.
pub(crate) fn receive(stream: &impl AsRawFd, bytes: &mut [u8]) -> Result<(usize, Vec<OwnedFd>)> {
    let mut iov = libc::iovec {iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len()};
    let mut control = [0usize; 140];
    let mut message: libc::msghdr = unsafe {std::mem::zeroed()};
    message.msg_iov = &mut iov; message.msg_iovlen = 1;
    message.msg_control = control.as_mut_ptr().cast(); message.msg_controllen = std::mem::size_of_val(&control);
    let n = unsafe {libc::recvmsg(stream.as_raw_fd(), &mut message, libc::MSG_CMSG_CLOEXEC)};
    if n < 0 {return Err(io::Error::last_os_error().into());}
    let mut fds = Vec::new(); let mut invalid = message.msg_flags & (libc::MSG_CTRUNC | libc::MSG_TRUNC) != 0;
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&message);
        while !header.is_null() {
            let base = libc::CMSG_LEN(0) as usize;
            if (*header).cmsg_level != libc::SOL_SOCKET || (*header).cmsg_type != libc::SCM_RIGHTS || (*header).cmsg_len < base {
                invalid = true;
            } else {
                let count = (*header).cmsg_len - base;
                invalid |= count % std::mem::size_of::<RawFd>() != 0;
                for index in 0..count / std::mem::size_of::<RawFd>() {
                    let fd = std::ptr::read_unaligned(libc::CMSG_DATA(header).cast::<RawFd>().add(index));
                    fds.push(OwnedFd::from_raw_fd(fd));
                }
            }
            header = libc::CMSG_NXTHDR(&message, header);
        }
    }
    if invalid {return Err(DataFlowError::Invalid("truncated or invalid native ancillary frame".into()));}
    Ok((n as usize, fds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, io::{Read, Seek, SeekFrom, Write}};
    #[test]
    fn real_fd_is_received_cloexec_and_survives_sender_close() {
        let (sender, receiver) = UnixStream::pair().unwrap();
        let mut file = tempfile::tempfile().unwrap(); file.write_all(b"native bytes").unwrap();
        assert_eq!(send(&sender, b"{}\n", &[file.as_raw_fd()]).unwrap(), 3); drop(file);
        let mut bytes = [0;32]; let (n, mut fds) = receive(&receiver, &mut bytes).unwrap();
        assert_eq!(&bytes[..n], b"{}\n"); assert_eq!(fds.len(), 1);
        assert_ne!(unsafe {libc::fcntl(fds[0].as_raw_fd(), libc::F_GETFD)} & libc::FD_CLOEXEC, 0);
        let mut file = File::from(fds.pop().unwrap()); file.seek(SeekFrom::Start(0)).unwrap();
        let mut contents = String::new(); file.read_to_string(&mut contents).unwrap(); assert_eq!(contents, "native bytes");
    }
    #[test]
    fn device_descriptor_frame_does_not_require_a_host_fd() {
        let (sender, receiver) = UnixStream::pair().unwrap();
        send(&sender, b"device\n", &[]).unwrap(); let mut bytes = [0;32];
        let (n, fds) = receive(&receiver, &mut bytes).unwrap(); assert_eq!(n, 7); assert!(fds.is_empty());
    }
}
