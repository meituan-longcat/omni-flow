//! Shared HTTP socket establishment for batch and live clients.
//! Certificate policy is explicit; the default callers always verify peers.
use tokio::io::{AsyncRead, AsyncWrite};
pub(crate) trait Socket: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Socket for T {}

pub(crate) async fn connect(url: &str, verify_tls: bool) -> Result<Box<dyn Socket>, crate::Error> {
    let url = url::Url::parse(url)?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("expected HTTP(S) URL".into());
    }
    let host = url.host().ok_or("missing URL host")?.to_string();
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let socket = tokio::net::TcpStream::connect((
        host,
        url.port_or_known_default().ok_or("missing URL port")?,
    ))
    .await?;
    socket.set_nodelay(true)?;
    if url.scheme() == "https" {
        let mut builder = native_tls::TlsConnector::builder();
        builder.danger_accept_invalid_certs(!verify_tls);
        builder.danger_accept_invalid_hostnames(!verify_tls);
        let connector = tokio_native_tls::TlsConnector::from(builder.build()?);
        Ok(Box::new(connector.connect(host, socket).await?))
    } else {
        Ok(Box::new(socket))
    }
}
