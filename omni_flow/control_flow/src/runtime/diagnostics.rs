//! Opt-in diagnostic formatting is separate from reducer decisions and payloads.
pub type DiagnosticSink = std::sync::Arc<dyn Fn(Vec<String>) + Send + Sync>;
pub fn enabled() -> bool {
    std::env::var("OMNI_FLOW_RUNTIME_DIAGNOSTICS")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}
pub fn fields_tuple<'a>(values: impl Iterator<Item = &'a String>) -> String {
    let mut values = values.collect::<Vec<_>>();
    values.sort();
    let more = values.len() > 16;
    let mut parts = values
        .into_iter()
        .take(16)
        .map(|v| format!("'{}'", v.replace('\\', "\\\\").replace('\'', "\\'")))
        .collect::<Vec<_>>();
    if more {
        parts.push("'...+more'".into());
    }
    let suffix = if parts.len() == 1 { "," } else { "" };
    format!("({}{suffix})", parts.join(", "))
}
#[cfg(test)]
mod tests {
    #[test]
    fn field_detail_is_bounded_and_never_reads_values() {
        let v = (0..20).map(|i| format!("field{i}")).collect::<Vec<_>>();
        let raw = super::fields_tuple(v.iter());
        assert!(raw.contains("...+more"));
        assert_eq!(raw.matches("field").count(), 16);
    }
}
