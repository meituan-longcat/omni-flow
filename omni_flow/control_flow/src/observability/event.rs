use crate::protocol::ids::RequestKey;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum IndexKey {
    Integer(i128),
    Float(u64),
    Other(String),
}
impl IndexKey {
    fn new(value: &Value) -> Self {
        match value {
            Value::Bool(value) => Self::Integer(i128::from(*value)),
            Value::Number(number) => {
                if let Some(value) = number.as_i64() {
                    return Self::Integer(i128::from(value));
                }
                if let Some(value) = number.as_u64() {
                    return Self::Integer(i128::from(value));
                }
                if let Some(value) = number.as_f64().filter(|value| value.is_finite()) {
                    if value.fract() == 0.0 && value >= i128::MIN as f64 && value < -(i128::MIN as f64) {
                        Self::Integer(value as i128)
                    } else {
                        Self::Float(value.to_bits())
                    }
                } else {
                    Self::Other(number.to_string())
                }
            }
            _ => Self::Other(value.to_string()),
        }
    }
    fn numeric_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Integer(a), Self::Integer(b)) => Some(a.cmp(b)),
            (Self::Integer(a), Self::Float(b)) => (*a as f64).partial_cmp(&f64::from_bits(*b)),
            (Self::Float(a), Self::Integer(b)) => f64::from_bits(*a).partial_cmp(&(*b as f64)),
            (Self::Float(a), Self::Float(b)) => f64::from_bits(*a).partial_cmp(&f64::from_bits(*b)),
            _ => None,
        }
    }
    fn is_zero(&self) -> bool {
        matches!(self, Self::Integer(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn event(tag: &str, ts: f64, seq: u64, index: Value) -> Event {
        Event {
            tag: tag.into(),
            ts,
            seq,
            attrs: Some(Map::from_iter([("yield_idx".into(), index)])),
        }
    }

    #[test]
    fn yield_sort_retains_integer_precision_above_f64() {
        let mut span = Span::new(SpanKey::default());
        span.events = vec![
            event("_yield", 2.0, 0, json!(9_007_199_254_740_993_u64)),
            event("_yield", 1.0, 1, json!(9_007_199_254_740_992_u64)),
        ];
        assert_eq!(span.metric_intervals(), vec![("_yield→_yield".into(), 1.0)]);
    }

    #[test]
    fn send_pairing_uses_python_numeric_key_equality() {
        for (begin, done, first) in [
            (json!(1), json!(1.0), false),
            (json!(1.0), json!(true), false),
            (json!(false), json!(-0.0), true),
            (json!(-0.0), json!(0), true),
        ] {
            let mut span = Span::new(SpanKey::default());
            span.events = vec![
                event("_send_begin", 1.0, 0, begin),
                event("_send_done", 3.0, 1, done),
            ];
            assert_eq!(
                span.metric_intervals(),
                vec![
                    ("downstream_dispatch_wait".into(), 2.0),
                    (
                        if first {
                            "first_output_dispatch_wait"
                        } else {
                            "subsequent_output_dispatch_wait"
                        }
                        .into(),
                        2.0,
                    ),
                ]
            );
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpanKey {
    pub gc_id: String,
    pub role: String,
    pub node: String,
    pub activation_id: String,
    #[serde(default)]
    pub or_group: String,
    #[serde(default)]
    pub session_id: String,
}
impl SpanKey {
    pub fn for_request(
        request: &RequestKey,
        role: impl Into<String>,
        node: impl Into<String>,
        activation: impl Into<String>,
        group: impl Into<String>,
    ) -> Self {
        Self {
            gc_id: request.gc_id().into(),
            session_id: request.session_id().into(),
            role: role.into(),
            node: node.into(),
            activation_id: activation.into(),
            or_group: group.into(),
        }
    }
    pub fn request_key(&self) -> Option<RequestKey> {
        RequestKey::new(&self.session_id, &self.gc_id).ok()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub tag: String,
    #[serde(with = "super::float")]
    pub ts: f64,
    pub seq: u64,
    #[serde(default)]
    pub attrs: Option<Map<String, Value>>,
}
impl Event {
    fn index(&self) -> Value {
        self.attrs
            .as_ref()
            .and_then(|a| a.get("yield_idx"))
            .cloned()
            .unwrap_or_else(|| Value::from(self.seq))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Span {
    pub span_key: SpanKey,
    #[serde(default)]
    pub events: Vec<Event>,
    #[serde(default)]
    #[serde(with = "super::float::optional")]
    pub remote_send_wall: Option<f64>,
    #[serde(default)]
    #[serde(with = "super::float::optional")]
    pub arrive_wall: Option<f64>,
    #[serde(default)]
    #[serde(with = "super::float::named_values")]
    pub values: Vec<(String, f64)>,
    #[serde(default)]
    pub closed: bool,
}
impl Span {
    pub fn new(key: SpanKey) -> Self {
        Self {
            span_key: key,
            events: vec![],
            remote_send_wall: None,
            arrive_wall: None,
            values: vec![],
            closed: false,
        }
    }
    pub fn intervals(&self) -> Vec<(String, String, f64)> {
        self.events
            .windows(2)
            .map(|w| (w[0].tag.clone(), w[1].tag.clone(), w[1].ts - w[0].ts))
            .collect()
    }
    pub fn metric_intervals(&self) -> Vec<(String, f64)> {
        let mut out = vec![];
        let multi = |e: &&Event| matches!(e.tag.as_str(), "_yield" | "_frame_prepared" | "_send_begin" | "_send_done") || e.tag.starts_with("_prepare_") || e.tag.starts_with("_route_");
        let chain: Vec<_> = self.events.iter().filter(|e| !multi(e)).collect();
        for w in chain.windows(2) {
            let dt = w[1].ts - w[0].ts;
            if dt >= 0.0 {
                out.push((
                    format!(
                        "{}→{}",
                        w[0].tag.strip_prefix('_').unwrap_or(&w[0].tag),
                        w[1].tag.strip_prefix('_').unwrap_or(&w[1].tag)
                    ),
                    dt,
                ));
            }
        }
        let mut yields: Vec<_> = self
            .events
            .iter()
            .filter(|e| e.tag == "_yield")
            .map(|e| (IndexKey::new(&e.index()), e))
            .collect();
        // yield_idx is a numerical stream ordinal in every existing hook.
        yields.sort_by(|(a_index, a), (b_index, b)| {
            a_index
                .numeric_cmp(b_index)
                .unwrap_or_else(|| a.seq.cmp(&b.seq))
        });
        for w in yields.windows(2) {
            out.push(("_yield→_yield".into(), w[1].1.ts - w[0].1.ts));
        }
        let begins: HashMap<_, _> = self
            .events
            .iter()
            .filter(|e| e.tag == "_send_begin")
            .map(|e| (IndexKey::new(&e.index()), e))
            .collect();
        let prepared: HashMap<_, _> = self.events.iter()
            .filter(|e| e.tag == "_frame_prepared")
            .map(|e| (IndexKey::new(&e.index()), e)).collect();
        for (idx, yielded) in &yields {
            if let Some(frame) = prepared.get(idx) {
                if frame.ts >= yielded.ts {
                    out.push(("frame_prepare".into(), frame.ts - yielded.ts));
                }
                if let Some(begin) = begins.get(idx) {
                    if begin.ts >= frame.ts {
                        out.push(("frame_ready_to_send".into(), begin.ts - frame.ts));
                    }
                }
            }
        }
        for e in self.events.iter().filter(|e| e.tag == "_send_done") {
            let idx = IndexKey::new(&e.index());
            if let Some(begin) = begins.get(&idx) {
                let dt = e.ts - begin.ts;
                out.push(("downstream_dispatch_wait".into(), dt));
                out.push((
                    if idx.is_zero() {
                        "first_output_dispatch_wait"
                    } else {
                        "subsequent_output_dispatch_wait"
                    }
                    .into(),
                    dt,
                ));
            }
        }
        out
    }
    pub fn cross_role_dt(&self) -> Option<f64> {
        Some(self.arrive_wall? - self.remote_send_wall?)
    }
    pub fn total_dt(&self) -> Option<f64> {
        let mut total = self.events.last()?.ts - self.events.first()?.ts;
        if let Some(cross) = self.cross_role_dt().filter(|v| *v >= 0.0) {
            total += cross;
        }
        if total >= 0.0 {
            Some(total)
        } else {
            None
        }
    }
}
