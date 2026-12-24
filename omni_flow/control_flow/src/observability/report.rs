use super::{stats::RunningStat, StatSnapshot};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GlobalReport {
    pub by_role: IndexMap<String, StatSnapshot>,
}
impl GlobalReport {
    pub fn merge_role(&mut self, role: &str, snap: StatSnapshot) {
        self.by_role.entry(role.into()).or_default().merge(&snap);
    }
    pub fn roles(&self) -> Vec<String> {
        let mut roles: Vec<_> = self.by_role.keys().cloned().collect();
        roles.sort();
        roles
    }
    pub fn snapshot_for(&self, role: &str) -> StatSnapshot {
        self.by_role.get(role).cloned().unwrap_or_default()
    }
    pub fn to_value(&self) -> Value {
        let mut roles = Map::new();
        for (role, snap) in &self.by_role {
            let mut grouped = Map::new();
            for (name, wins) in &snap.data {
                let (group, metric) = split_group(name);
                grouped
                    .entry(group)
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .unwrap()
                    .insert(metric, json!(wins));
            }
            roles.insert(role.clone(), Value::Object(grouped));
        }
        Value::Object(roles)
    }
    pub fn render_text(&self, windows: &[String]) -> String {
        let mut blocks = vec!["===== GLOBAL TIMELINE =====".into()];
        for role in self.roles() {
            blocks.push(format!("\n--- role={role} ---"));
            blocks.push(render_rows(&self.by_role[&role], windows));
        }
        blocks.join("\n")
    }
}
pub fn split_group(metric: &str) -> (String, String) {
    let parts: Vec<_> = metric.split('/').collect();
    if parts.len() >= 3 {
        (format!("{}/{}", parts[0], parts[1]), parts[2..].join("/"))
    } else if parts.len() == 2 {
        (parts[0].into(), parts[1].into())
    } else {
        ("".into(), metric.into())
    }
}
fn fmt_ms(v: f64) -> String {
    if v.is_nan() {
        "  -  ".into()
    } else if v * 1000.0 >= 1000.0 {
        format!("{v:.2}s")
    } else {
        format!("{:.2}ms", v * 1000.0)
    }
}
fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}
pub fn render_rows(snap: &StatSnapshot, windows: &[String]) -> String {
    let mut lines = vec![format!(
        "  {:<34} {:<5} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "metric", "win", "count", "avg", "p10", "p50", "p90", "p99", "max"
    )];
    let mut names: Vec<_> = snap.data.keys().collect();
    names.sort();
    for name in names {
        let mut first = true;
        for win in windows {
            if let Some(st) = snap.data[name].get(win).filter(|s| s.count > 0) {
                let mut st: RunningStat = st.clone();
                let p = [0.1, 0.5, 0.9, 0.99].map(|q| st.pct(q));
                lines.push(format!(
                    "  {:<34} {:<5} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
                    if first { name.as_str() } else { "" },
                    win,
                    fmt_count(st.count),
                    fmt_ms(st.avg()),
                    fmt_ms(p[0]),
                    fmt_ms(p[1]),
                    fmt_ms(p[2]),
                    fmt_ms(p[3]),
                    fmt_ms(st.vmax)
                ));
                first = false;
            }
        }
    }
    lines.join("\n")
}
pub fn render_local(snap: &StatSnapshot, role: &str, windows: &[String]) -> String {
    format!(
        "=== timeline (role={}) ===\n{}",
        if role.is_empty() { "?" } else { role },
        render_rows(snap, windows)
    )
}
