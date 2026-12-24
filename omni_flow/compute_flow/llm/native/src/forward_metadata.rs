//! Parse scheduler publication metadata before touching any producer or cursor.
//! Consume request-level receipts; pipeline scheduling belongs to the engine.
pub use rmpv::Value;
use std::io;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn map(value: &Value) -> io::Result<&[(Value, Value)]> {
    value
        .as_map()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid("native forward metadata must be a map"))
}
fn field<'a>(value: &'a Value, key: &str) -> io::Result<Option<&'a Value>> {
    let mut found = None;
    for (name, item) in map(value)? {
        if name.as_str() == Some(key) {
            if found.is_some() {
                return Err(invalid("duplicate native forward metadata field"));
            }
            found = Some(item);
        }
    }
    Ok(found)
}
fn array(value: &Value) -> io::Result<&[Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid("native forward metadata sequence type"))
}
fn rows<'a>(value: &'a Value, key: &str) -> io::Result<&'a [Value]> {
    field(value, key)?
        .map(array)
        .transpose()
        .map(|rows| rows.unwrap_or(&[]))
}
fn number(value: &Value) -> io::Result<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("native forward boundary must be an unsigned integer"))
}
fn end(value: &Value, key: &str) -> io::Result<usize> {
    field(value, key)?
        .map(number)
        .transpose()
        .map(|n| n.unwrap_or(0))
}
fn ticket(value: &Value) -> io::Result<String> {
    value
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| invalid("native forward producer ticket must be nonempty"))
}
fn slots(value: &Value) -> io::Result<Vec<u32>> {
    array(value)?
        .iter()
        .map(|slot| {
            slot.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| invalid("native forward slot must be uint32"))
        })
        .collect()
}
#[derive(Debug, PartialEq, Eq)]
pub struct Record {
    pub ticket: String,
    pub slots: Option<Vec<u32>>,
    pub end: usize,
    /// Current parent-tail snapshot, distinct from incremental frozen children.
    pub replace: bool,
}
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Packet {
    pub end: usize,
    pub operations: Vec<u64>,
    pub prefill_tickets: Vec<String>,
    pub records: Vec<Record>,
}
/// Snapshot of the existing bookkeeper's submission frontier. Validation never
/// changes an MM lease, verifies IO, or grants write authority.
pub struct Frontier {
    pub offset: usize,
    pub prefill_len: usize,
    pub page_size: usize,
    pub hash_rows: usize,
    pub pending_pages: usize,
    pub full_page_ids: usize,
}
pub struct Advance {
    pub rows: usize,
    pub pages: usize,
    pub last_page_index: Option<usize>,
}
/// Preflight every snapshot before the caller submits the first receipt. The
/// returned deltas are applied only after each original submission succeeds.
pub fn prepare(packets: Vec<Packet>, mut frontier: Frontier) -> io::Result<Vec<(Packet, Advance)>> {
    if frontier.page_size == 0 {
        return Err(invalid("native prefill page size must be positive"));
    }
    let mut prepared = Vec::with_capacity(packets.len());
    for packet in packets {
        let count = packet.end.saturating_sub(frontier.offset);
        let pages = count / frontier.page_size;
        let mut last_page_index = None;
        if count != 0 {
            if packet.end > frontier.prefill_len
                || count % frontier.page_size != 0
                || count > frontier.hash_rows
            {
                return Err(invalid(
                    "native prefill receipt boundary differs from input",
                ));
            }
            if pages > frontier.pending_pages {
                return Err(invalid(
                    "native prefill receipt exceeds prepared complete pages",
                ));
            }
            let index = (packet.end / frontier.page_size)
                .checked_sub(1)
                .filter(|index| *index < frontier.full_page_ids)
                .ok_or_else(|| invalid("native prefill receipt exceeds prepared content IDs"))?;
            last_page_index = Some(index);
            frontier.offset = packet.end;
            frontier.hash_rows -= count;
            frontier.pending_pages -= pages;
        }
        prepared.push((
            packet,
            Advance {
                rows: count,
                pages,
                last_page_index,
            },
        ));
    }
    Ok(prepared)
}
impl Packet {
    fn contribution(&mut self, value: &Value) -> io::Result<()> {
        let boundary = end(value, "native_prefill_end")?;
        if boundary != 0 {
            if self.end != 0 && self.end != boundary {
                return Err(invalid(
                    "native prefill receipt boundaries differ",
                ));
            }
            self.end = boundary;
        }
        for operation in rows(value, "native_prefill_publications")? {
            self.operations.push(
                operation.as_u64().filter(|n| *n != 0).ok_or_else(|| {
                    invalid("native prefill publication operation must be positive")
                })?,
            );
        }
        for producer in rows(value, "native_prefill_proofs")? {
            self.prefill_tickets.push(ticket(producer)?);
        }
        for record in rows(value, "native_complete_proofs")? {
            let producer = field(record, "ticket")?
                .ok_or_else(|| invalid("native complete proof lacks ticket"))?;
            self.records.push(Record {
                ticket: ticket(producer)?,
                slots: field(record, "slots")?
                    .filter(|v| !v.is_nil())
                    .map(slots)
                    .transpose()?,
                end: end(record, "end")?,
                replace: false,
            });
        }
        if let Some(producer) = field(value, "native_sequence_producer")?
            .filter(|v| !v.is_nil() && v.as_str() != Some(""))
        {
            self.records.push(Record {
                ticket: ticket(producer)?,
                slots: Some(
                    field(value, "native_sequence_slots")?
                        .map(slots)
                        .transpose()?
                        .unwrap_or_default(),
                ),
                end: end(value, "native_sequence_end")?,
                replace: true,
            });
        }
        Ok(())
    }
}
/// Consume one request-level receipt. Old stage envelopes must fail explicitly:
/// ignoring them would discard physical completion proofs while reporting success.
pub fn parse(value: &Value, pp: usize, tp: usize) -> io::Result<Vec<Packet>> {
    if pp == 0 || tp == 0 {
        return Err(invalid("native forward startup roster is empty"));
    }
    for key in ["pp_stage_extra_infos", "pp_forward_extra_infos", "tp_rank_extra_infos"] {
        if field(value, key)?.is_some() {
            return Err(invalid("stage-level publication metadata is unsupported; expected request-level receipts"));
        }
    }
    let mut result = Packet::default();
    result.contribution(value)?;
    Ok(vec![result])
}
#[cfg(test)]
mod tests {
    use super::*;
    fn frontier() -> Frontier {
        Frontier { offset: 64, prefill_len: 192, page_size: 64,
            hash_rows: 128, pending_pages: 2, full_page_ids: 3 }
    }
    #[test]
    fn frontier_preflight_handles_replay_and_incremental_snapshots() {
        let packets = [64,128,128,192].into_iter().map(|end| Packet { end, ..Packet::default() }).collect();
        let result = prepare(packets, frontier()).unwrap();
        assert_eq!(result.iter().map(|(_, a)| (a.rows,a.pages,a.last_page_index)).collect::<Vec<_>>(),
            vec![(0,0,None),(64,1,Some(1)),(0,0,None),(64,1,Some(2))]);
        for bad in [191,256] {
            let packets = [128,bad].into_iter().map(|end| Packet { end, ..Packet::default() }).collect();
            assert!(prepare(packets,frontier()).is_err());
        }
    }
    #[test]
    fn absent_prepared_pages_or_content_ids_cannot_produce_an_advance() {
        for missing_ids in [false,true] {
            let mut state = frontier();
            if missing_ids { state.full_page_ids = 1; } else { state.pending_pages = 0; }
            assert!(prepare(vec![Packet { end:128, ..Packet::default() }],state).is_err());
        }
    }
    fn object(fields: Vec<(&str, Value)>) -> Value {
        Value::Map(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }
    #[test]
    fn flat_receipts_preserve_operations_and_terminal_tail() {
        let root = object(vec![
            ("native_prefill_end", 64.into()),
            ("native_prefill_publications", Value::Array(vec![12.into(), 13.into()])),
            ("native_sequence_producer", "tail".into()),
            ("native_sequence_slots", Value::Array(vec![7.into()])),
            ("native_sequence_end", 65.into()),
        ]);
        let parsed = parse(&root, 1, 2).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].operations, vec![12, 13]);
        assert_eq!(parsed[0].end, 64);
        assert_eq!(parsed[0].records, vec![Record {
            ticket: "tail".into(), slots: Some(vec![7]), end: 65, replace: true,
        }]);
    }
    #[test]
    fn retired_stage_protocol_cannot_silently_discard_receipts() {
        for key in ["pp_stage_extra_infos", "pp_forward_extra_infos", "tp_rank_extra_infos"] {
            assert!(parse(&object(vec![(key, Value::Array(vec![]))]), 2, 2).is_err());
        }
    }
    #[test]
    fn proof_slot_absence_and_empty_projection_are_distinct() {
        let record = |fields| object(fields);
        let parsed = parse(
            &object(vec![(
                "native_complete_proofs",
                Value::Array(vec![
                    record(vec![("ticket", "first".into()), ("end", 65.into())]),
                    record(vec![
                        ("ticket", "second".into()),
                        ("end", 65.into()),
                        ("slots", Value::Array(vec![])),
                    ]),
                ]),
            )]),
            1,
            1,
        )
        .unwrap();
        assert_eq!(parsed[0].records[0].slots, None);
        assert_eq!(parsed[0].records[1].slots, Some(vec![]));
    }
    #[test]
    fn malformed_geometry_and_ambiguous_envelopes_are_rejected() {
        for bad in [
            (-1).into(),
            Value::Boolean(true),
            Value::F64(64.0),
            "64".into(),
        ] {
            assert!(parse(&object(vec![("native_prefill_end", bad)]), 1, 1).is_err());
        }
        assert!(parse(
            &object(vec![
                ("native_prefill_end", 1.into()),
                ("native_prefill_end", 2.into())
            ]),
            1,
            1
        )
        .is_err());
        assert!(parse(&object(vec![]), 0, 1).is_err());
        let rank = object(vec![
            ("tp_rank_extra_infos", Value::Array(vec![Value::Nil])),
            ("unknown", Value::Nil),
        ]);
        assert!(parse(
            &object(vec![("pp_stage_extra_infos", Value::Array(vec![rank]))]),
            1,
            1
        )
        .is_err());
        let proof = object(vec![
            ("ticket", "writer".into()),
            ("end", 65.into()),
            ("slots", Value::Array(vec![u64::MAX.into()])),
        ]);
        assert!(parse(
            &object(vec![("native_complete_proofs", Value::Array(vec![proof]))]),
            1,
            1
        )
        .is_err());
    }
}
