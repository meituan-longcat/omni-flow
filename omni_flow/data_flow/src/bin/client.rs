use omni_flow_data_flow_v2::Result;
use std::env;
use std::io::{BufRead, BufReader, Write};
use omni_flow_data_flow_v2::service::client::ClientConnection;

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let socket = args.next().unwrap_or_else(|| "/tmp/omni-data-flow-v2/service.sock".into());
    let request = args.next().unwrap_or_else(|| r#"{"method":"health"}"#.into());
    serde_json::from_str::<serde_json::Value>(&request)?;
    let mut socket = std::path::PathBuf::from(socket);
    if serde_json::from_str::<omni_flow_data_flow_v2::service::protocol::ServiceRequest>(&request)
        .is_ok_and(|request| request.is_control()) {
        socket = omni_flow_data_flow_v2::service::protocol::control_socket(&socket);
    }
    let mut stream = ClientConnection::connect(&socket)?;
    stream.write_all(request.as_bytes())?; stream.write_all(b"\n")?; stream.flush()?;
    let mut response = String::new(); BufReader::new(stream).read_line(&mut response)?;
    print!("{response}"); Ok(())
}
