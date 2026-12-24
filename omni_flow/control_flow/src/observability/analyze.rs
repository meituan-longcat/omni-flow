//! Unit-aware report analysis, using the same native mergeable statistics.
use super::stats::RunningStat;
use serde_json::Value;
#[derive(Clone)]
struct Row {
    role: String,
    group: String,
    name: String,
    stat: RunningStat,
    p50: f64,
    p90: f64,
    p99: f64,
}
fn fmt_ms(v: f64) -> String {
    if v * 1000.0 < 1000.0 {
        format!("{:.2}ms", v * 1000.0)
    } else {
        format!("{v:.2}s")
    }
}
fn significant(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let exponent = v.abs().log10().floor() as i32;
    if !(-4..3).contains(&exponent) {
        let s = format!("{:.2}", v / 10f64.powi(exponent));
        let s = s.trim_end_matches('0').trim_end_matches('.');
        format!("{s}e{exponent:+03}")
    } else {
        let decimals = (2 - exponent).max(0) as usize;
        let s = format!("{v:.decimals$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s
        }
    }
}
fn fmt_value(name: &str, v: f64) -> String {
    let bare = name.trim_start_matches('#');
    if bare.ends_with("_ms") {
        format!("{v:.2}ms")
    } else if bare.ends_with("_bytes") {
        if v >= 1024.0 {
            format!("{:.2}KiB", v / 1024.0)
        } else {
            format!("{v:.0}B")
        }
    } else {
        significant(v)
    }
}
pub fn summarize_report(
    report: &Value,
    window: &str,
    top: usize,
    budget: Option<f64>,
) -> Result<String, String> {
    let mut rows = vec![];
    let roles = report
        .as_object()
        .ok_or("timeline report must be an object")?;
    for (role, groups) in roles {
        for (group, metrics) in groups
            .as_object()
            .ok_or("timeline groups must be objects")?
        {
            for (name, windows) in metrics
                .as_object()
                .ok_or("timeline metrics must be objects")?
            {
                if let Some(raw) = windows.get(window).filter(|v| {
                    v.get("count")
                        .and_then(Value::as_u64)
                        .is_some_and(|v| v > 0)
                }) {
                    let mut stat = RunningStat::from_value(raw).map_err(|e| e.to_string())?;
                    let (p50, p90, p99) = (stat.pct(0.5), stat.pct(0.9), stat.pct(0.99));
                    rows.push(Row {
                        role: role.clone(),
                        group: group.clone(),
                        name: name.clone(),
                        stat,
                        p50,
                        p90,
                        p99,
                    });
                }
            }
        }
    }
    if rows.is_empty() {
        return Ok(format!("timeline: no samples in window '{window}'"));
    }
    let mut lines = vec![format!("Timeline summary (window={window})")];
    let mut totals: Vec<_> = rows.iter().filter(|r| r.name == "total").collect();
    totals.sort_by(|a, b| b.p90.total_cmp(&a.p90));
    if !totals.is_empty() {
        lines.push("".into());
        lines.push("Interface lifecycle spans:".into());
        for row in totals.into_iter().take(top) {
            let budget = if let Some(budget) = budget {
                if budget == 0.0 {
                    return Err("float division by zero".into());
                }
                let ratio = row.p90 * 1000.0 / budget;
                format!(
                    "  budget={ratio:.2}x{}",
                    if ratio > 1.0 { " OVER" } else { "" }
                )
            } else {
                String::new()
            };
            lines.push(format!(
                "  {}/{:<36} n={:<5} avg={:>9} p50={:>9} p90={:>9} p99={:>9} max={:>9}{budget}",
                row.role,
                row.group,
                row.stat.count,
                fmt_ms(row.stat.avg()),
                fmt_ms(row.p50),
                fmt_ms(row.p90),
                fmt_ms(row.p99),
                fmt_ms(row.stat.vmax)
            ));
        }
    }
    let dispatch: std::collections::HashMap<_, _> = rows
        .iter()
        .filter(|r| r.name == "downstream_dispatch_wait")
        .map(|r| ((&r.role, &r.group), r))
        .collect();
    let mut tails: Vec<_> = rows
        .iter()
        .filter(|r| {
            r.name.ends_with("→iface_end")
                && r.name != "iface_begin→iface_end"
                && r.p90 >= 0.005
                && dispatch
                    .get(&(&r.role, &r.group))
                    .is_some_and(|d| r.p90 > d.p90 * 1.5)
        })
        .collect();
    tails.sort_by(|a, b| b.p90.total_cmp(&a.p90));
    if !tails.is_empty() {
        lines.push("".into());
        lines.push("Post-output lifecycle waits (not pure user-code time):".into());
        for row in tails.into_iter().take(top) {
            let d = dispatch[&(&row.role, &row.group)];
            lines.push(format!("  {}/{} after {}: avg={} p90={}; dispatch avg={}. The remainder can be lease/descendant completion wait.",row.role,row.group,row.name.split('→').next().unwrap_or(""),fmt_ms(row.stat.avg()),fmt_ms(row.p90),fmt_ms(d.stat.avg())));
        }
    }
    let mut phases: Vec<_> = rows
        .iter()
        .filter(|r| !r.name.starts_with('#') && r.name != "total")
        .collect();
    phases.sort_by(|a, b| b.p90.total_cmp(&a.p90));
    if !phases.is_empty() {
        lines.push("".into());
        lines.push(format!(
            "Slowest phases (top {} by p90):",
            top.min(phases.len())
        ));
        for row in phases.into_iter().take(top) {
            lines.push(format!(
                "  {}/{}/{}  n={} avg={} p90={} max={}",
                row.role,
                row.group,
                row.name,
                row.stat.count,
                fmt_ms(row.stat.avg()),
                fmt_ms(row.p90),
                fmt_ms(row.stat.vmax)
            ));
        }
    }
    let mut values: Vec<_> = rows.iter().filter(|r| r.name.starts_with('#')).collect();
    values.sort_by(|a, b| {
        b.name
            .trim_start_matches('#')
            .ends_with("_ms")
            .cmp(&a.name.trim_start_matches('#').ends_with("_ms"))
            .then_with(|| b.p90.total_cmp(&a.p90))
            .then_with(|| b.stat.count.cmp(&a.stat.count))
    });
    if !values.is_empty() {
        lines.push("".into());
        lines.push(format!(
            "Recorded values (top {}; *_ms by p90):",
            top.min(values.len())
        ));
        for row in values.into_iter().take(top) {
            lines.push(format!(
                "  {}/{}/{}  n={} avg={} p90={} max={}",
                row.role,
                row.group,
                row.name,
                row.stat.count,
                fmt_value(&row.name, row.stat.avg()),
                fmt_value(&row.name, row.p90),
                fmt_value(&row.name, row.stat.vmax)
            ));
        }
    }
    Ok(lines.join("\n"))
}
