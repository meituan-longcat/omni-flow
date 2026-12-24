//! Scheduler rows projected without Python object conversion. Raw optional
//! columns remain owned by the batch; tensor descriptors are not copied here.
use crate::{
    accounting::{Boundaries, Delta, GenerationAccounting},
    TokenOutput,
};
use rmpv::Value;
use std::io;

pub use crate::hyperparams::{NATIVE_CUSTOMIZED_METADATA_COLUMN, NATIVE_OUTPUT_METADATA_COLUMN};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn row(output: &TokenOutput, column: usize) -> io::Result<&Value> {
    output
        .batch
        .as_array()
        .and_then(|columns| columns.get(column))
        .and_then(Value::as_array)
        .and_then(|rows| rows.get(output.row))
        .ok_or_else(|| invalid("scheduler output column/row missing"))
}

fn count(output: &TokenOutput, column: usize) -> io::Result<usize> {
    row(output, column)?
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("scheduler count is not a platform-sized unsigned integer"))
}

fn optional_stat_count(
    output: &TokenOutput,
    direct_column: usize,
    stats_field: usize,
) -> io::Result<Option<usize>> {
    let columns = output
        .batch
        .as_array()
        .ok_or_else(|| invalid("scheduler batch type"))?;
    if let Some(col) = columns.get(direct_column).filter(|v| !v.is_nil()) {
        let rows = col
            .as_array()
            .ok_or_else(|| invalid("scheduler count column type"))?;
        let val = rows
            .get(output.row)
            .ok_or_else(|| invalid("scheduler count row missing"))?;
        return val
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| invalid("scheduler count is not a platform-sized unsigned integer"));
    }
    if let Some(col) = columns.get(34).filter(|v| !v.is_nil()) {
        let rows = col
            .as_array()
            .ok_or_else(|| invalid("scheduler request_stats column type"))?;
        let stat = rows
            .get(output.row)
            .ok_or_else(|| invalid("scheduler request_stats row missing"))?;
        if stat.is_nil() {
            return Ok(None);
        }
        let fields = stat
            .as_array()
            .ok_or_else(|| invalid("scheduler request_stats row type"))?;
        return fields
            .get(stats_field)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| invalid("scheduler request_stats count invalid"));
    }
    Ok(None)
}

fn row_token_ids(output: &TokenOutput) -> io::Result<Vec<i64>> {
    let columns = output
        .batch
        .as_array()
        .ok_or_else(|| invalid("scheduler batch type"))?;
    let flat = columns
        .get(4)
        .ok_or_else(|| invalid("scheduler output_ids_flat missing"))?;
    let offsets = columns
        .get(5)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("scheduler output_ids_offsets missing"))?;
    let start = offsets
        .get(output.row)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("scheduler output_ids_offsets start missing"))?;
    let end = offsets
        .get(output.row + 1)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("scheduler output_ids_offsets end missing"))?;
    if end < start {
        return Err(invalid("scheduler output_ids_offsets range invalid"));
    }
    token_ids_slice(flat, start, end)
}

/// Same-host msgspec array extension. Signed/unsigned 32/64-bit IDs are all
/// accepted, but never reinterpret unsigned overflow as a negative token ID.
fn token_ids_slice(value: &Value, start: usize, end: usize) -> io::Result<Vec<i64>> {
    let Value::Ext(1, bytes) = value else {
        return Err(invalid("scheduler IDs are not an array extension"));
    };
    if bytes.len() < 6 || bytes[..5] != [0, 0, 0, 2, 0xa1] {
        return Err(invalid("scheduler token array metadata"));
    }
    let width = match bytes[5] {
        b'i' | b'I' => 4,
        b'q' | b'Q' => 8,
        _ => return Err(invalid("unsupported scheduler token array type")),
    };
    let payload = &bytes[6..];
    if payload.len() % width != 0 {
        return Err(invalid("scheduler token array byte length"));
    }
    let total = payload.len() / width;
    if end > total {
        return Err(invalid("scheduler token array slice out of bounds"));
    }
    payload[start * width..end * width]
        .chunks_exact(width)
        .map(|chunk| {
            let id = match bytes[5] {
                b'i' => i64::from(i32::from_ne_bytes(chunk.try_into().unwrap())),
                b'I' => i64::from(u32::from_ne_bytes(chunk.try_into().unwrap())),
                b'q' => i64::from_ne_bytes(chunk.try_into().unwrap()),
                b'Q' => i64::try_from(u64::from_ne_bytes(chunk.try_into().unwrap()))
                    .map_err(|_| invalid("scheduler token ID overflow"))?,
                _ => unreachable!(),
            };
            if id < 0 {
                return Err(invalid("negative scheduler token ID"));
            }
            Ok(id)
        })
        .collect()
}

/// Abort is handled after native receipt ingestion and before ID selection.
/// An aborted callback may legitimately carry no newly sampled token rows.
pub fn abort_message(output: &TokenOutput) -> io::Result<Option<String>> {
    let reason = row(output, 3)?;
    if reason.is_nil() {
        return Ok(None);
    }
    let fields = reason
        .as_map()
        .ok_or_else(|| invalid("scheduler finish reason type"))?;
    let kind = fields
        .iter()
        .find(|(key, _)| key.as_str() == Some("type"))
        .and_then(|(_, value)| value.as_str())
        .ok_or_else(|| invalid("scheduler finish reason lacks type"))?;
    if kind != "abort" {
        return Ok(None);
    }
    if !output.terminal {
        return Err(invalid("scheduler abort lacks terminal projection"));
    }
    let message = fields
        .iter()
        .find(|(key, _)| key.as_str() == Some("message"))
        .and_then(|(_, value)| value.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("SGLang aborted the request");
    Ok(Some(message.to_owned()))
}

/// Explicit scheduler schema fields, independent of model identity. Hidden
/// states replay a cumulative prefix; routed experts are one squeezed packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryField { HiddenStates, RoutedExperts, IndexerTopk }
impl AuxiliaryField {
    pub fn name(self)->&'static str {match self {
        Self::HiddenStates=>"hidden_states",Self::RoutedExperts=>"routed_experts",Self::IndexerTopk=>"indexer_topk"}}
    pub fn cumulative(self)->bool {matches!(self,Self::HiddenStates)}
    pub fn single(self)->bool {matches!(self,Self::RoutedExperts)}
    pub fn packets<'a>(self,output:&'a TokenOutput)->io::Result<Vec<&'a Value>> {
        let column=match self {Self::HiddenStates=>23,Self::RoutedExperts=>24,Self::IndexerTopk=>25};
        let columns=output.batch.as_array().ok_or_else(||invalid("scheduler batch type"))?;
        let Some(values)=columns.get(column).filter(|value|!value.is_nil()) else{return Ok(vec![])};
        let value=values.as_array().and_then(|rows|rows.get(output.row))
            .ok_or_else(||invalid("auxiliary metadata row absent"))?;
        if value.is_nil(){return Ok(vec![]);}
        let packets=if self.single(){vec![value]}else{value.as_array()
            .ok_or_else(||invalid("auxiliary packets must be a list"))?.iter().collect()};
        if packets.iter().any(|packet|packet.as_map().is_none()) {
            return Err(invalid("native auxiliary output requires prepared row descriptors"));
        }
        Ok(packets)
    }
}

pub struct GenerationFrame {
    /// Retains the original batch and optional typed output columns.
    pub source: TokenOutput,
    pub token_ids: Vec<i64>,
    /// Content identities from completed output storage; distinct from model IDs.
    pub hash_ids: Vec<i128>,
    pub mismatched_engine_ids: Option<Vec<i128>>,
    pub boundaries: Delta,
    pub prompt_tokens: usize,
    pub reasoning_tokens: usize,
    pub cached_tokens: usize,
}
impl GenerationFrame {
    pub fn abort_message(&self) -> io::Result<Option<String>> {
        abort_message(&self.source)
    }
    pub fn forward_packets(
        &self,
        pp: usize,
        tp: usize,
    ) -> io::Result<Vec<crate::forward_metadata::Packet>> {
        self.native_metadata()?
            .map(|value| crate::forward_metadata::parse(value, pp, tp))
            .transpose()
            .map(Option::unwrap_or_default)
    }
    /// Borrow the plain metadata row from the owned batch without Pickle or a
    /// Python object conversion. Missing append-only columns mean no metadata.
    pub fn native_metadata(&self) -> io::Result<Option<&Value>> {
        self.optional_metadata(NATIVE_OUTPUT_METADATA_COLUMN)
    }
    /// Generic model-authored metadata (including scalar probability heads).
    /// The original batch owns these values through graph output consumption.
    /// No Python callback or unpickling participates in this projection.
    pub fn customized_info(&self) -> io::Result<Option<&Value>> {
        self.scoped_metadata("tokens")
    }
    /// Cumulative request metadata is independent of the sampled-token cursor.
    pub fn request_metadata(&self) -> io::Result<Option<&Value>> {
        self.scoped_metadata("request")
    }
    fn scoped_metadata(&self, scope: &str) -> io::Result<Option<&Value>> {
        let Some(value) = self.optional_metadata(NATIVE_CUSTOMIZED_METADATA_COLUMN)? else {
            return Ok(None);
        };
        let fields = value
            .as_map()
            .ok_or_else(|| invalid("customized output scope type"))?;
        let selected = fields
            .iter()
            .find(|(key, _)| key.as_str() == Some(scope))
            .map(|(_, value)| value)
            .ok_or_else(|| invalid("customized output scope missing"))?;
        if selected.as_map().is_none() {
            return Err(invalid("customized output scope is not a map"));
        }
        Ok(Some(selected))
    }
    fn optional_metadata(&self, column: usize) -> io::Result<Option<&Value>> {
        let columns = self
            .source
            .batch
            .as_array()
            .ok_or_else(|| invalid("scheduler batch type"))?;
        match columns.get(column) {
            None | Some(Value::Nil) => Ok(None),
            Some(_) => {
                let value = row(&self.source, column)?;
                if value.is_nil() {
                    Ok(None)
                } else if value.as_map().is_some() {
                    Ok(Some(value))
                } else {
                    Err(invalid("native output metadata row type"))
                }
            }
        }
    }
    pub fn finish_reason(&self) -> io::Result<&Value> {
        row(&self.source, 3)
    }
    pub fn decoded_text(&self) -> io::Result<&str> {
        Ok("")
    }
}

/// Per-activation output arithmetic only. This does not own MM resources and
/// cannot declare physical completion from a token terminal.
pub struct OutputCursor {
    accounting: GenerationAccounting,
    observed: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    terminal: bool,
    suppress_sample: bool,
}
impl OutputCursor {
    pub fn new(boundaries: Boundaries) -> io::Result<Self> {
        Ok(Self {
            prompt_tokens: boundaries.prefill,
            cached_tokens: 0,
            suppress_sample: boundaries.suppress_sample,
            accounting: GenerationAccounting::new(boundaries)?,
            observed: 0,
            terminal: false,
        })
    }
    pub fn sample_range(&self, output: &TokenOutput) -> io::Result<(usize,usize)> {
        let count=count(output,8)?.checked_sub(self.observed)
            .ok_or_else(||invalid("completion count regressed"))?;
        Ok((if self.suppress_sample {0} else {self.observed},
            if self.suppress_sample {0} else {count}))
    }
    pub fn consume(
        &mut self,
        output: TokenOutput,
        completed_rows: Option<usize>,
    ) -> io::Result<GenerationFrame> {
        self.consume_completed(output, completed_rows, None, None)
    }
    /// Storage slices are already physically completed by the original stream owner.
    /// They describe this callback delta, not cumulative transport buffers.
    pub fn consume_completed(
        &mut self, output: TokenOutput, completed_rows: Option<usize>,
        buffered_ids: Option<&[i128]>, buffered_hashes: Option<&[i128]>,
    ) -> io::Result<GenerationFrame> {
        if self.terminal {
            return Err(invalid("scheduler output follows terminal"));
        }
        // SGLang 1.0.0 BatchTokenIDOutput carries reasoning_tokens at column 7,
        // completion_tokens at column 8, and prompt/cached counts either in
        // request_stats (column 34, sent on first/retracted/final rows) or
        // direct RUST-sink columns 35/36.
        let reasoning_tokens = count(&output, 7)?;
        let cumulative = count(&output, 8)?;
        let prompt_tokens = optional_stat_count(&output, 35, 0)?.unwrap_or(self.prompt_tokens);
        let cached_tokens = optional_stat_count(&output, 36, 1)?.unwrap_or(self.cached_tokens);
        let delta = cumulative
            .checked_sub(self.observed)
            .ok_or_else(|| invalid("completion count regressed"))?;
        let resolved = if self.suppress_sample {
            // Suppressed prefill/forward-only samples have no logical output
            // row. Match the production adapter: do not require transport IDs
            // for a row that will never be consumed or published.
            crate::output_ids::Resolved {ids: Vec::new(), hashes: Vec::new(), mismatched_engine: None}
        } else {
            let ids = row_token_ids(&output)?.into_iter().map(i128::from).collect::<Vec<_>>();
            crate::output_ids::resolve(&ids, buffered_ids, buffered_hashes, self.observed, delta)?
        };
        let token_ids = resolved.ids.into_iter().map(|id| {
            i64::try_from(id).ok()
                .ok_or_else(|| invalid("completed model token ID out of range"))
        }).collect::<io::Result<Vec<_>>>()?;
        let terminal = !row(&output, 3)?.is_nil();
        if terminal != output.terminal {
            return Err(invalid("scheduler terminal projection mismatch"));
        }
        // Validate every row field before advancing either cursor. A failed
        // callback must not partially consume the sample or publication range.
        let boundaries = self.accounting.observe(cumulative, completed_rows)?;
        self.observed = cumulative;
        self.prompt_tokens = prompt_tokens;
        self.cached_tokens = cached_tokens;
        self.terminal = terminal;
        Ok(GenerationFrame {
            source: output,
            token_ids,
            hash_ids: resolved.hashes,
            mismatched_engine_ids: resolved.mismatched_engine,
            boundaries,
            prompt_tokens,
            reasoning_tokens,
            cached_tokens,
        })
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::*;
    use std::sync::Arc;
    fn callback(count: usize, terminal: bool) -> TokenOutput {
        let mut columns = vec![Value::Nil; 37];
        columns[3] = Value::Array(vec![if terminal {
            Value::Map(vec![("type".into(), "length".into())])
        } else {
            Value::Nil
        }]);
        // Suppressed callbacks need no token transport, even when the engine
        // reports its internal fake sample in completion_tokens.
        columns[4] = Value::Ext(1, vec![0, 0, 0, 2, 0xa1, b'q']);
        columns[5] = Value::Array(vec![0.into(), 0.into()]);
        for (column, value) in [(7, 0), (8, count), (35, 7), (36, 4)] {
            columns[column] = Value::Array(vec![Value::from(value as u64)]);
        }
        TokenOutput {
            batch: Arc::new(Value::Array(columns)),
            row: 0,
            terminal,
        }
    }
    #[test]
    fn completed_identity_slices_override_missing_transport_and_keep_wide_hashes() {
        let mut cursor = OutputCursor::new(Boundaries {
            prefill: 7, page_size: 4, verified_kv: 4, lookahead: 0,
            intermediate: false, prefill_role: false, prefill_only: false, suppress_sample: false,
        }).unwrap();
        let first = cursor.consume_completed(callback(2, false), Some(2),
            Some(&[11, 12]), Some(&[u64::MAX as i128, -7])).unwrap();
        assert_eq!(first.token_ids, [11, 12]);
        assert_eq!(first.hash_ids, [u64::MAX as i128, -7]);
        // Invalid buffer identity must not advance the cursor or accounting.
        assert!(cursor.consume_completed(callback(3, false), Some(3),
            Some(&[i128::MAX]), None).is_err());
        let next = cursor.consume_completed(callback(3, true), Some(3),
            Some(&[13]), None).unwrap();
        assert_eq!(next.token_ids, [13]);
        assert_eq!(next.hash_ids, [13]);
    }
    #[test]
    fn suppressed_callbacks_require_no_ids_but_keep_count_and_terminal_checks() {
        let boundaries = Boundaries {
            prefill: 7,
            page_size: 4,
            verified_kv: 4,
            lookahead: 0,
            intermediate: true,
            prefill_role: false,
            prefill_only: false,
            suppress_sample: true,
        };
        let mut cursor = OutputCursor::new(boundaries.clone()).unwrap();
        let frame = cursor.consume(callback(1, false), Some(0)).unwrap();
        assert!(frame.token_ids.is_empty());
        assert_eq!(
            (frame.boundaries.history_end, frame.boundaries.kv_end),
            (7, 4)
        );
        assert!(cursor.consume(callback(0, false), Some(0)).is_err());
        assert!(cursor
            .consume(callback(1, true), Some(0))
            .unwrap()
            .token_ids
            .is_empty());
        assert!(cursor.consume(callback(1, true), Some(0)).is_err());
        let mut ordinary = OutputCursor::new(Boundaries {
            suppress_sample: false,
            ..boundaries
        })
        .unwrap();
        assert!(ordinary.consume(callback(1, false), Some(1)).is_err());
    }
}

#[cfg(test)]
mod auxiliary_tests {
    use super::*;
    use std::sync::Arc;
    #[test]
    fn optional_fields_and_actual_row_shapes_are_preserved() {
        let mut cols=vec![Value::Nil;26];
        let packet=Value::Map(vec![("field".into(),"hidden_states".into())]);
        cols[23]=Value::Array(vec![Value::Array(vec![packet.clone()])]);
        cols[24]=Value::Array(vec![packet.clone()]);
        let output=TokenOutput {batch:Arc::new(Value::Array(cols)),row:0,terminal:false};
        assert_eq!(AuxiliaryField::HiddenStates.packets(&output).unwrap(),vec![&packet]);
        assert_eq!(AuxiliaryField::RoutedExperts.packets(&output).unwrap(),vec![&packet]);
        assert!(AuxiliaryField::IndexerTopk.packets(&output).unwrap().is_empty());
        let invalid=TokenOutput {row:1,..output};
        assert!(AuxiliaryField::HiddenStates.packets(&invalid).is_err());
    }
    #[test]
    fn raw_tensor_payload_cannot_bypass_native_prepared_output_contract() {
        let mut cols=vec![Value::Nil;24];
        cols[23]=Value::Array(vec![Value::Array(vec![Value::Array(vec![1.into()])])]);
        let output=TokenOutput {batch:Arc::new(Value::Array(cols)),row:0,terminal:false};
        assert!(AuxiliaryField::HiddenStates.packets(&output).is_err());
    }
}
