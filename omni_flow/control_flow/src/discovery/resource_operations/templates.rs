//! Trusted resource shapes are independent of physical placement. The plan
//! still names exact devices, and inventory admission proves they are freed.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "placement", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlacementTemplate {
    Exact { resources: ResourceVector },
    SingleNode { cpu_microcores: u64, accelerator_kind: Option<String>, accelerator_count: u32 },
}
impl PlacementTemplate {
    pub(super) fn validate(&self) -> Result<()> {
        match self {
            Self::Exact { resources } => valid_resources(resources),
            Self::SingleNode { cpu_microcores, accelerator_kind, accelerator_count } => {
                if (*cpu_microcores == 0 && *accelerator_count == 0)
                    || (accelerator_kind.is_some() != (*accelerator_count > 0))
                    || accelerator_kind.as_ref().is_some_and(|kind| kind.is_empty()) {
                    return Err(invalid("invalid single-node placement shape"));
                }
                Ok(())
            }
        }
    }
    pub fn matches(&self, resources: &ResourceVector) -> bool {
        match self {
            Self::Exact { resources: expected } => expected == resources,
            _ => Self::shape(resources).is_ok_and(|(shape, _)| shape == *self),
        }
    }
    pub(super) fn validate_member(&self, member: &ManagedInstance) -> Result<()> {
        if !self.matches(&member.resources) { return Err(invalid("member disagrees with placement shape")); }
        if matches!(self, Self::SingleNode { .. }) {
            let (_, exclusive) = Self::shape(&member.resources)?;
            if member.execution.as_ref().is_some_and(|group| group.members != 1)
                || member.exclusive_resources != exclusive {
                return Err(invalid("single-node launch requires independent execution and exact device ownership"));
            }
        }
        Ok(())
    }
    fn shape(resources: &ResourceVector) -> Result<(Self, BTreeSet<String>)> {
        valid_resources(resources)?;
        let mut node = None;
        let mut cpu = 0;
        let mut kind = None;
        let mut devices = BTreeSet::new();
        for (key, amount) in &resources.quantities {
            let fields: Vec<serde_json::Value> = serde_json::from_str(key).map_err(|_| invalid("unknown placement resource"))?;
            let current = fields.first().and_then(|value| value.as_str()).filter(|value| !value.is_empty())
                .ok_or_else(|| invalid("missing placement node"))?;
            if node.as_ref().is_some_and(|old| old != current) { return Err(invalid("placement spans nodes")); }
            node = Some(current.to_owned());
            // Require the canonical resource identity emitted by the launcher.
            if serde_json::to_string(&fields).map_err(|error| invalid(error.to_string()))? != *key {
                return Err(invalid("noncanonical placement identity"));
            }
            match fields.get(1).and_then(|value| value.as_str()) {
                Some("cpu_microcores") if fields.len() == 2 => cpu = *amount,
                Some("accelerator") if fields.len() == 4 && *amount == 1 => {
                    let current_kind = fields[2].as_str().filter(|value| !value.is_empty()).ok_or_else(|| invalid("invalid accelerator kind"))?;
                    if fields[3].as_u64().is_none_or(|id| id > u32::MAX as u64)
                        || kind.as_ref().is_some_and(|old| old != current_kind) {
                        return Err(invalid("invalid accelerator placement"));
                    }
                    kind = Some(current_kind.to_owned());
                    devices.insert(key.clone());
                }
                _ => return Err(invalid("unknown placement resource")),
            }
        }
        let count = u32::try_from(devices.len()).map_err(|_| invalid("too many devices"))?;
        Ok((Self::SingleNode { cpu_microcores: cpu, accelerator_kind: kind, accelerator_count: count }, devices))
    }
}

/// Never infer a gang's launch contract from an individual worker. Conflicting
/// replica shapes are unavailable until the owner supplies an explicit template.
pub(super) fn registered_templates(instances: &BTreeMap<String, ManagedInstance>) -> BTreeMap<String, PlacementTemplate> {
    let mut shapes: BTreeMap<String, Option<PlacementTemplate>> = BTreeMap::new();
    for member in instances.values() {
        let candidate = PlacementTemplate::shape(&member.resources).ok().map(|(shape, _)| shape)
            .filter(|shape| shape.validate_member(member).is_ok());
        shapes.entry(member.role.clone()).and_modify(|previous| {
            if *previous != candidate { *previous = None; }
        }).or_insert(candidate);
    }
    shapes.into_iter().filter_map(|(role, shape)| shape.map(|shape| (role, shape))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_physical_identities_cannot_match_a_shape() {
        let shape = PlacementTemplate::SingleNode {cpu_microcores: 0,
            accelerator_kind: Some("GPU".into()), accelerator_count: 1};
        for key in [
            r#"["node", "accelerator", "GPU", 1]"#,
            r#"["node","accelerator","GPU",-1]"#,
            r#"["node","accelerator","GPU",4294967296]"#,
            r#"["node","accelerator","GPU","1"]"#,
            r#"["","accelerator","GPU",1]"#,
            r#"["node","accelerator","GPU",1,"extra"]"#,
            r#"["node","accelerator","TPU",1]"#,
        ] {
            assert!(!shape.matches(&ResourceVector {quantities: [(key.into(), 1)].into()}), "{key}");
        }
        assert!(shape.matches(&ResourceVector {quantities: [(r#"["node","accelerator","GPU",1]"#.into(), 1)].into()}));
    }

    #[test]
    fn placement_shape_cannot_combine_cpu_and_device_from_different_nodes() {
        let shape = PlacementTemplate::SingleNode {cpu_microcores: 1,
            accelerator_kind: Some("GPU".into()), accelerator_count: 1};
        let resources = ResourceVector {quantities: [
            (r#"["node-a","cpu_microcores"]"#.into(), 1),
            (r#"["node-b","accelerator","GPU",1]"#.into(), 1),
        ].into()};
        assert!(!shape.matches(&resources));
    }
}
