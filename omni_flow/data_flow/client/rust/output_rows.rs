//! Validate completed-row notifications against an already admitted layout.
//! Notifications do not grant access or prove IO completion; the original
//! producer and prepared-buffer owners retain those responsibilities.
use crate::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

#[derive(Debug, Deserialize)]
pub struct Notification {
    pub format: String,
    pub start: usize,
    pub end: usize,
    pub names: Vec<String>,
}

/// Model-output rows may have independent cursors and a squeezed single-row
/// shape. This preserves the existing engine_outputs.resolve_outputs contract.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct AuxiliaryNotification {
    pub field: String,
    pub start: usize,
    pub end: usize,
    pub shape: Vec<usize>,
}
pub fn plan_auxiliary(field: &str, shape: &[usize], packets: &[AuxiliaryNotification],
    expected_start: usize) -> Result<usize> {
    let capacity = shape.first().copied().ok_or_else(||DataFlowError::Invalid("auxiliary output requires row dimension".into()))?;
    let mut cursor = expected_start;
    for packet in packets {
        let rows = packet.end.checked_sub(packet.start).filter(|rows|*rows>0);
        let dense_shape = rows.map(|rows|std::iter::once(rows).chain(shape[1..].iter().copied()).collect::<Vec<_>>());
        if packet.field != field || packet.start != cursor || packet.end > capacity
            || dense_shape.as_ref().is_none_or(|dense| packet.shape != *dense
                && !(rows == Some(1) && packet.shape == shape[1..])) {
            return Err(DataFlowError::Invalid("engine output notification has invalid field/range/shape".into()));
        }
        cursor = packet.end;
    }
    Ok(cursor)
}
/// Validate the whole callback before adapting any tensor. Contiguous packets
/// can use one view/copy range; no allocation, copy or completion is performed.
pub fn plan(
    fields: &[(String, usize)],
    packets: &[Notification],
    expected_start: Option<usize>,
) -> Result<Range<usize>> {
    let names: HashMap<_, _> = fields
        .iter()
        .map(|(name, rows)| (name.as_str(), *rows))
        .collect();
    if names.len() != fields.len() {
        return Err(DataFlowError::Invalid(
            "prepared output layout repeats fields".into(),
        ));
    }
    let start = expected_start
        .or_else(|| packets.first().map(|row| row.start))
        .unwrap_or(0);
    let mut end = start;
    for packet in packets {
        let selected: HashSet<_> = packet.names.iter().map(String::as_str).collect();
        if packet.format != "prepared_stream_v1"
            || packet.start != end
            || packet.end <= packet.start
            || selected.len() != packet.names.len()
            || selected.len() != names.len()
            || !selected
                .iter()
                .all(|name| names.get(name).is_some_and(|rows| packet.end <= *rows))
        {
            return Err(DataFlowError::Invalid(
                format!("prepared output notification does not match original request buffers or contiguous range: expected_start={end}, fields={fields:?}, packet={packet:?}"),
            ));
        }
        end = packet.end;
    }
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packet(start: usize, end: usize) -> Notification {
        Notification {
            format: "prepared_stream_v1".into(),
            start,
            end,
            names: vec!["ids".into(), "scores".into()],
        }
    }
    #[test]
    fn merged_callbacks_preserve_layout_and_complete_range() {
        let fields = vec![("ids".into(), 8), ("scores".into(), 8)];
        assert_eq!(
            plan(&fields, &[packet(0, 3), packet(3, 8)], Some(0)).unwrap(),
            0..8
        );
        assert_eq!(plan(&fields, &[packet(3, 5)], None).unwrap(), 3..5);
        assert_eq!(plan(&fields, &[], Some(7)).unwrap(), 7..7);
    }
    #[test]
    fn invalid_later_packet_rejects_entire_batch() {
        let fields = vec![("ids".into(), 8), ("scores".into(), 7)];
        for next in [packet(4, 5), packet(2, 5), packet(3, 3), packet(3, 8)] {
            assert!(plan(&fields, &[packet(0, 3), next], Some(0)).is_err());
        }
        let mut repeated = packet(0, 3);
        repeated.names.push("ids".into());
        assert!(plan(&fields, &[repeated], None).is_err());
        assert!(plan(&fields, &[packet(0, 1)], Some(1)).is_err());
        let mut foreign = packet(0, 3);
        foreign.names[1] = "other".into();
        assert!(plan(&fields, &[foreign], None).is_err());
    }
    #[test]
    fn auxiliary_packets_preserve_dense_and_squeezed_shapes() {
        let first=AuxiliaryNotification {field:"hidden".into(),start:0,end:3,shape:vec![3,4]};
        let last=AuxiliaryNotification {field:"hidden".into(),start:3,end:4,shape:vec![4]};
        assert_eq!(plan_auxiliary("hidden",&[8,4],&[first.clone(),last.clone()],0).unwrap(),4);
        assert_eq!(plan_auxiliary("hidden",&[8,4],&[last.clone()],3).unwrap(),4);
        assert!(plan_auxiliary("hidden",&[8,4],&[last.clone()],0).is_err());
        assert!(plan_auxiliary("other",&[8,4],&[first.clone()],0).is_err());
        assert!(plan_auxiliary("hidden",&[2,4],&[first.clone()],0).is_err());
        let mut invalid=last;invalid.shape=vec![1,1,4];
        assert!(plan_auxiliary("hidden",&[8,4],&[first,invalid],0).is_err());
    }
}
