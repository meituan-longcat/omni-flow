use std::{io, io::Read};
fn main() -> io::Result<()> {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    let (_, rows) = omni_flow_llm_engine::wire::batch_response(&bytes)?;
    serde_json::to_writer(io::stdout(), &rows)?;
    Ok(())
}
