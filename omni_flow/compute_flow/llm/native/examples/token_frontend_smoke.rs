//! Startup/integration probe, not a production role implementation.
//! stdin: one JSON token request per line; stdout: ready/output/completed records.
use omni_flow_llm_engine::{TokenEngine, TokenRequest};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
fn emit(value: Value) -> io::Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &value)?;
    out.write_all(b"\n")?;
    out.flush()
}
fn required<'a>(value: &'a Value, key: &str) -> io::Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("missing {key}")))
}
fn integer(value: &Value, key: &str) -> io::Result<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("missing {key}")))
}
fn main() -> io::Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 4 || args[0] != "--scheduler-input" || args[2] != "--tokenizer-output" {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,"usage: token_frontend_smoke --scheduler-input ipc://PATH --tokenizer-output ipc://PATH"));
    }
    let engine = TokenEngine::bind(&args[1], &args[3], 8, true, 1)?;
    emit(
        json!({"event":"ready","protocol_version":1,"scheduler_input_ipc_name":args[1],"tokenizer_ipc_name":args[3]}),
    )?;
    for line in io::stdin().lock().lines() {
        let value: Value = serde_json::from_str(&line?)?;
        let rid = required(&value, "rid")?.to_owned();
        let input_ids = value
            .get("input_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "input_ids array required"))?
            .iter()
            .map(|id| {
                id.as_i64()
                    .and_then(|id| i32::try_from(id).ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid token ID"))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let max_new_tokens =
            u32::try_from(integer(&value, "max_new_tokens")?).map_err(io::Error::other)?;
        let vocab_size = u32::try_from(integer(&value, "vocab_size")?).map_err(io::Error::other)?;
        let context_len =
            usize::try_from(integer(&value, "context_len")?).map_err(io::Error::other)?;
        let routed_dp_rank = value
            .get("routed_dp_rank")
            .filter(|v| !v.is_null())
            .map(|_| {
                integer(&value, "routed_dp_rank")
                    .and_then(|v| u32::try_from(v).map_err(io::Error::other))
            })
            .transpose()?;
        let routing_key = value
            .get("routing_key")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut generation = engine.generate(TokenRequest { sampling_state:None,input_token_domain: Default::default(),
            rid: rid.clone(),
            input_ids,
            max_new_tokens,
            sampling_params: serde_json::from_value(
                value
                    .get("sampling_params")
                    .cloned()
                    .unwrap_or_else(|| json!({"temperature": 0.0})),
            )?,
            vocab_size,
            context_len,
            routed_dp_rank,
            routing_key,
            options: value
                .get("options")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?,
        })?;
        omni_native_runtime::task::block_on(async {
            while let Some(output) = generation.next().await {
                let output = output?;
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &output.batch).map_err(io::Error::other)?;
                let hex = bytes
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                emit(
                    json!({"event":"output","rid":rid,"row":output.row,"terminal":output.terminal,"msgpack_hex":hex}),
                )?;
            }
            let result = (&mut generation.completion)
                .await
                .ok_or_else(|| io::Error::other("native completion owner stopped"))?;
            emit(
                json!({"event":"completed","rid":rid,"error":result.err().map(|error|error.to_string())}),
            )
        })?;
    }
    Ok(())
}
