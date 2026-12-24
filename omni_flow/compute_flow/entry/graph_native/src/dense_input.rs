//! Optional native preprocessing of a random dense input facet. The original
//! graph Forward and request tmp producer own admission, cancellation and IO.
//! This module never reads or writes history, invents a cursor, or calls a model.
use crate::{invalid, RequestContext, TensorOutputStorage};
use omni_flow_control::{runtime::models::Fields, Error, Result};
use omni_flow_data_flow_v2::{
    sdk::{
        graph_output,
        output::{ConcatenateRows, DenseTensor, OutputBridge},
    },
    tmp_param::TensorSpec,
    weight_share::Dtype,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, sync::OnceLock, time::Instant};
use tokio_util::sync::CancellationToken;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    pub dtype: Dtype,
    pub width: usize,
    pub max_rows: usize,
    pub max_bytes: usize,
    /// Content only; neither request identity nor model identity changes policy.
    pub content_seed: u64,
}
impl Config {
    pub(crate) fn validate(&self) -> Result<()> {
        if !matches!(
            self.dtype,
            Dtype::F16 | Dtype::Bf16 | Dtype::F32 | Dtype::F64
        ) || self.width == 0
            || self.max_rows == 0
            || self.max_bytes == 0
        {
            return Err(invalid(
                "random_dense_input requires floating dtype and positive bounds",
            ));
        }
        let bytes = self
            .row_bytes()?
            .checked_mul(self.max_rows)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| invalid("random dense input size overflow"))?;
        if bytes > self.max_bytes || self.chunk_rows()? == 0 {
            return Err(invalid(
                "random dense input exceeds declared bytes or native frame",
            ));
        }
        Ok(())
    }
    fn row_bytes(&self) -> Result<usize> {
        self.width
            .checked_mul(self.dtype.bytes())
            .ok_or_else(|| invalid("dense row overflow"))
    }
    fn chunk_rows(&self) -> Result<usize> {
        // The existing dense ABI has a 32MiB bound including metadata. Keep
        // half its frame for payload and bounded framing; never truncate rows.
        Ok((omni_native_runtime::DEFAULT_MAX_FRAME_BYTES / 2) / self.row_bytes()?)
    }
    fn check_rows(&self, rows: usize) -> Result<()> {
        if rows == 0
            || rows > self.max_rows
            || self
                .row_bytes()?
                .checked_mul(rows)
                .is_none_or(|n| n > self.max_bytes)
        {
            return Err(invalid("random dense input rows outside schema bounds"));
        }
        Ok(())
    }
}
fn cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Settled)
    } else {
        Ok(())
    }
}
/// SplitMix64 is a deterministic content generator, not an identity/hash or RNG
/// authority. Absolute element indices keep chunking independent of the bytes.
fn random(seed: u64, index: usize) -> u64 {
    let mut x = seed.wrapping_add((index as u64).wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn generate(
    config: &Config,
    start: usize,
    rows: usize,
    cancel: &CancellationToken,
) -> Result<DenseTensor> {
    let count = rows
        .checked_mul(config.width)
        .ok_or_else(|| invalid("dense element overflow"))?;
    let first = start
        .checked_mul(config.width)
        .ok_or_else(|| invalid("dense offset overflow"))?;
    let bytes = count
        .checked_mul(config.dtype.bytes())
        .ok_or_else(|| invalid("dense bytes overflow"))?;
    let mut out = Vec::with_capacity(bytes);
    for i in 0..count {
        if i % 4096 == 0 {
            cancelled(cancel)?;
        }
        let r = random(config.content_seed, first + i);
        // Construct bounded finite IEEE values directly; no model embedding
        // lookup, JSON numeric payload or implicit dtype conversion occurs.
        match config.dtype {
            Dtype::F16 => out.extend_from_slice(
                &(0x3400u16 | (r as u16 & 0x03ff) | ((r >> 48) as u16 & 0x8000)).to_le_bytes(),
            ),
            Dtype::Bf16 => out.extend_from_slice(
                &(0x3e80u16 | (r as u16 & 0x007f) | ((r >> 48) as u16 & 0x8000)).to_le_bytes(),
            ),
            Dtype::F32 => out.extend_from_slice(
                &(0x3e800000u32 | (r as u32 & 0x007fffff) | ((r >> 32) as u32 & 0x80000000))
                    .to_le_bytes(),
            ),
            Dtype::F64 => out.extend_from_slice(
                &(0x3fd0000000000000u64 | (r & 0x000fffffffffffff) | (r & 0x8000000000000000))
                    .to_le_bytes(),
            ),
            _ => return Err(invalid("unsupported random dense input dtype")),
        }
    }
    cancelled(cancel)?;
    Ok(DenseTensor {
        spec: TensorSpec::contiguous(config.dtype, vec![rows, config.width]),
        bytes: out,
    })
}
fn tokens(value: &Value) -> Result<Vec<i32>> {
    value
        .as_array()
        .ok_or_else(|| invalid("dense facet requires a token vector"))?
        .iter()
        .map(|id| {
            id.as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .filter(|v| *v >= 0)
                .ok_or_else(|| invalid("dense facet requires nonnegative int32 token IDs"))
        })
        .collect()
}
fn controls(
    ids: &[i32],
    existing: &Fields,
    storage: TensorOutputStorage,
) -> Result<(Fields, BTreeMap<String, DenseTensor>)> {
    // Text parsers explicitly emit zero modality counts. Only that neutral
    // frame may gain this configured facet; an existing modality declaration
    // must never be reinterpreted or overwritten as random dense input.
    for name in [
        "modality_count",
        "image_count",
        "video_count",
        "audio_count",
        "modality_offset",
        "modality_source_length",
    ] {
        if existing.get(name).is_some_and(|value| value != &json!(0)) {
            return Err(invalid(format!("dense facet conflicts with {name}")));
        }
    }
    let scalar_values = serde_json::Map::from_iter([
        ("modality_count".into(), json!(1)),
        ("modality_offset".into(), json!(0)),
        ("modality_source_length".into(), json!(ids.len())),
    ]);
    let mut values = serde_json::Map::new();
    let mut tensors = BTreeMap::new();
    // The original text default uses IDs for both identities. Explicit aligned
    // input/hash vectors remain distinct, and must never be replaced silently.
    for name in ["pad_token_id", "hash_id"] {
        if let Some(value) = existing.get(name) {
            let aligned = if name == "pad_token_id" {
                tokens(value)? == ids
            } else {
                value.as_array().is_some_and(|hashes| {
                    hashes.len() == ids.len()
                        && hashes
                            .iter()
                            .all(|hash| hash.as_i64().is_some() || hash.as_u64().is_some())
                })
            };
            if !aligned {
                return Err(invalid("dense facet identity row mismatch"));
            }
        } else {
            match storage {
                TensorOutputStorage::RequestTmp => {
                    // tokens() already validated every element as nonnegative
                    // int32. Encode those exact bytes without rebuilding two
                    // owned JSON number trees solely to encode them again.
                    tensors.insert(
                        name.into(),
                        DenseTensor {
                            spec: TensorSpec::contiguous(Dtype::I32, vec![ids.len()]),
                            bytes: ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
                        },
                    );
                }
                TensorOutputStorage::Inline => {
                    values.insert(name.into(), json!(ids));
                }
            }
        }
    }
    let types = &[("pad_token_id", Dtype::I32), ("hash_id", Dtype::I32)];
    let mut controls = graph_output::fields(scalar_values).map_err(invalid)?;
    controls.extend(graph_output::typed_fields(values, types).map_err(invalid)?);
    Ok((controls, tensors))
}
struct Trace {
    start: Instant,
    identity_ms: f64,
    position: usize,
    dtype: Dtype,
    width: usize,
    generate_ms: f64,
    publish_ms: f64,
    concat_ms: f64,
    rows: usize,
    chunks: usize,
    request: String,
    session: String,
    complete: bool,
}
impl Trace {
    fn new(context: &RequestContext, config: &Config) -> Option<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        ON.get_or_init(|| std::env::var("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS").as_deref() == Ok("1"))
            .then(|| Self {
                start: Instant::now(),
                identity_ms: 0.,
                position: 0,
                dtype: config.dtype,
                width: config.width,
                generate_ms: 0.,
                publish_ms: 0.,
                concat_ms: 0.,
                rows: 0,
                chunks: 0,
                request: context.request_id.clone(),
                session: context.session_id.clone(),
                complete: false,
            })
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        eprintln!(
            "[detail.entry.dense_input] {}",
            json!({"pid":std::process::id(),"request":self.request,"session":self.session,
            "rows":self.rows,"position":self.position,"dtype":self.dtype,"width":self.width,
            "identity_projection_ms":self.identity_ms,"chunks":self.chunks,"generation_await_ms":self.generate_ms,"publish_await_ms":self.publish_ms,
            "concat_await_ms":self.concat_ms,"total_ms":self.start.elapsed().as_secs_f64()*1000.,"complete":self.complete,
            "is_completion_proof":false})
        );
    }
}

/// Pure projection before the existing parser publishes token IDs. This
/// avoids publishing IDs solely to read them back for dense input generation.
pub(crate) struct Plan {
    ids: Vec<i32>,
    position: usize,
    controls: Fields,
    control_tensors: BTreeMap<String, DenseTensor>,
    trace: Option<Trace>,
}
pub(crate) fn plan(
    config: &Config,
    fields: &Fields,
    context: &RequestContext,
    storage: TensorOutputStorage,
) -> Result<Plan> {plan_columns(config,fields,context,storage,None)}
pub(crate) fn plan_typed(config:&Config,fields:&Fields,context:&RequestContext,
    storage:TensorOutputStorage,ids:&[u32])->Result<Plan> {
    plan_columns(config,fields,context,storage,Some(ids))
}
fn plan_columns(config:&Config,fields:&Fields,context:&RequestContext,
    storage:TensorOutputStorage,typed:Option<&[u32]>)->Result<Plan> {
    let mut trace = Trace::new(context, config);
    if [
        "ext_emb",
        "modality_emb",
        "visual_emb",
        "image_emb",
        "audio_emb",
        "video_emb",
    ]
    .iter()
    .any(|name| fields.contains_key(*name))
    {
        return Err(invalid(
            "random dense input cannot overwrite an existing tensor facet",
        ));
    }
    let ids=match typed {
        Some(ids)=>ids.iter().map(|id|i32::try_from(*id)
            .map_err(|_|invalid("dense facet requires nonnegative int32 token IDs"))).collect::<Result<Vec<_>>>()?,
        None=>tokens(fields.get("full_text_ids").ok_or_else(||invalid("dense input requires full_text_ids"))?)?,
    };
    config.check_rows(ids.len())?;
    let position = fields
        .get("request_step")
        .and_then(Value::as_u64)
        .and_then(|step| usize::try_from(step).ok())
        .ok_or_else(|| {
            invalid("random dense input requires an explicit nonnegative request_step")
        })?;
    if position
        .checked_add(ids.len())
        .is_none_or(|end| end > config.max_rows)
    {
        return Err(invalid(
            "dense input position and rows exceed configured context",
        ));
    }
    let (controls, control_tensors) = controls(&ids, fields, storage)?;
    if let Some(trace) = &mut trace {
        trace.rows = ids.len();
        trace.position = position;
        trace.identity_ms = trace.start.elapsed().as_secs_f64() * 1000.;
    }
    Ok(Plan {
        ids,
        position,
        controls,
        control_tensors,
        trace,
    })
}
pub(crate) async fn prepare(
    config: &Config,
    output: &OutputBridge,
    context: &RequestContext,
    mut fields: Fields,
    input: Plan,
    cancel: &CancellationToken,
) -> Result<Fields> {
    cancelled(cancel)?;
    let Plan {
        ids,
        position,
        controls: mut facet_controls,
        control_tensors,
        mut trace,
    } = input;
    let mut parts = vec![];
    for start in (0..ids.len()).step_by(config.chunk_rows()?) {
        cancelled(cancel)?;
        let rows = (ids.len() - start).min(config.chunk_rows()?);
        let source = config.clone();
        let cancelled_generation = cancel.clone();
        let begin = trace.as_ref().map(|_| Instant::now());
        let tensor = omni_native_runtime::task::submit_business_cpu(move || {
            generate(&source, position + start, rows, &cancelled_generation)
        })
        .map_err(invalid)?
        .await;
        if let (Some(trace), Some(begin)) = (&mut trace, begin) {
            trace.generate_ms += begin.elapsed().as_secs_f64() * 1000.;
        }
        let tensor = tensor.ok_or_else(|| invalid("random dense input worker stopped"))??;
        cancelled(cancel)?;
        let begin = trace.as_ref().map(|_| Instant::now());
        // Accepted publish is always awaited to its original native completion,
        // including cancellation. Partial outputs remain original request tmp
        // resources; graph owner failure cleanup, not this module, retires them.
        let published = output
            .publish_dense(
                context.request_id.clone(),
                Some(context.session_id.clone()),
                BTreeMap::from([("ext_emb".into(), tensor)]),
            )
            .await;
        if let (Some(trace), Some(begin)) = (&mut trace, begin) {
            trace.publish_ms += begin.elapsed().as_secs_f64() * 1000.;
            trace.chunks += 1;
        }
        let mut published = published.map_err(crate::native_io_error)?;
        let items = published
            .remove("ext_emb")
            .and_then(|value| match value {
                Value::Array(items) => Some(items),
                _ => None,
            })
            .ok_or_else(|| invalid("dense output descriptor absent"))?;
        parts.extend(items);
        cancelled(cancel)?;
    }
    let embedding = if parts.len() == 1 {
        // Preserve the full original adapter dictionary on the common single
        // chunk path, including any compatible transport metadata fields.
        parts
    } else {
        let begin = trace.as_ref().map(|_| Instant::now());
        let combined = output
            .concatenate_rows(ConcatenateRows {
                version: 1,
                operation: "concatenate_rows".into(),
                request: context.request_id.clone(),
                session: Some(context.session_id.clone()),
                fields: BTreeMap::from([(
                    "ext_emb".into(),
                    parts
                        .iter()
                        .map(|item| serde_json::from_value(item["value"].clone()).map_err(invalid))
                        .collect::<Result<_>>()?,
                )]),
                dtypes: Default::default(),
                row_selection: Default::default(),
                shapes: Default::default(),
            })
            .await;
        if let (Some(trace), Some(begin)) = (&mut trace, begin) {
            trace.concat_ms = begin.elapsed().as_secs_f64() * 1000.;
        }
        let mut combined = combined.map_err(crate::native_io_error)?;
        combined
            .remove("ext_emb")
            .and_then(|v| v.as_array().cloned())
            .ok_or_else(|| invalid("dense concatenation descriptor absent"))?
    };
    cancelled(cancel)?;
    // Full-length identity columns have their own original tmp publication.
    // Do not couple their frame budget to a bounded embedding chunk.
    if !control_tensors.is_empty() {
        let names=control_tensors.keys().cloned().collect::<Vec<_>>();
        let begin=trace.as_ref().map(|_|Instant::now());
        let published=output.publish_dense(context.request_id.clone(),
            Some(context.session_id.clone()),control_tensors).await;
        if let (Some(trace),Some(begin))=(&mut trace,begin) {
            trace.publish_ms+=begin.elapsed().as_secs_f64()*1000.;
        }
        let mut published=published.map_err(crate::native_io_error)?;
        for name in names {
            let descriptor=published.remove(&name)
                .ok_or_else(||invalid("dense identity output descriptor absent"))?;
            facet_controls.insert(name,descriptor);
        }
        cancelled(cancel)?;
    }
    fields.extend(facet_controls);
    fields.insert("ext_emb".into(), Value::Array(embedding));
    if let Some(trace) = &mut trace {
        trace.complete = true;
    }
    Ok(fields)
}

#[cfg(test)]
#[path = "dense_input_tests.rs"]
mod tests;
