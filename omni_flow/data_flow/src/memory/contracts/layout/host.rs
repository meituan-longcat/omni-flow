use super::BoundPlan;
use crate::core::contract::ContractError;
use std::collections::{BTreeMap, BTreeSet};

pub struct HostPage<'a> {
    pub sources: BTreeMap<String, &'a [u8]>,
    pub targets: BTreeMap<String, &'a mut [u8]>,
}

impl BoundPlan {
    /// Executes a logical batch over native borrowed Host buffers. Validates
    /// the entire batch before the first write; no intermediate tensor or
    /// per-atom allocation. Rust borrows prohibit source/destination aliasing.
    /// Placement is a distributed scheduling recommendation; this local
    /// executor runs either side's arithmetic when all buffers are mapped here.
    /// GPU/IPC/TE and non-contiguous registered views need their own adapters.
    pub fn execute_host(&self, sources: &BTreeMap<String, &[u8]>, targets: &mut BTreeMap<String, &mut [u8]>) -> Result<(), ContractError> {
        self.validate_batch_size(1)?;
        self.validate_host(sources, targets)?;
        self.copy_host(sources, targets);
        Ok(())
    }

    /// All pages validated before mutating any destination. This is bounded
    /// byte execution, not distributed metadata publication or capacity admission.
    pub fn execute_host_batch(&self, pages: &mut [HostPage<'_>]) -> Result<(), ContractError> {
        self.validate_batch_size(pages.len())?;
        for page in pages.iter() { self.validate_host(&page.sources, &page.targets)?; }
        for page in pages { self.copy_host(&page.sources, &mut page.targets); }
        Ok(())
    }

    fn validate_host(&self, sources: &BTreeMap<String, &[u8]>, targets: &BTreeMap<String, &mut [u8]>) -> Result<(), ContractError> {
        let required_sources: BTreeSet<_> = self.copies.iter().flat_map(|c| c.route.sources.iter()).collect();
        if sources.keys().collect::<BTreeSet<_>>() != required_sources
            || targets.len() != self.plan.targets.len() {
            return Err(ContractError("physical binding set mismatch"));
        }
        // Validate every bound source and every target, not just the first wave.
        for source in &self.plan.sources {
            if required_sources.contains(&source.spec.id)
                && sources[&source.spec.id].len() != source.layout.bytes() as usize {
                return Err(ContractError("source buffer byte extent mismatch"));
            }
        }
        for target in &self.plan.targets {
            if targets.get(&target.spec.id).is_none_or(|bytes| bytes.len() != target.layout.bytes() as usize) {
                return Err(ContractError("target buffer byte extent mismatch"));
            }
        }
        Ok(())
    }

    fn copy_host(&self, sources: &BTreeMap<String, &[u8]>, targets: &mut BTreeMap<String, &mut [u8]>) {
        for (target, copy) in self.plan.targets.iter().zip(&self.copies) {
            let output = targets.get_mut(&target.spec.id).unwrap();
            if let Some(index) = copy.direct_source {
                output.copy_from_slice(sources[&self.plan.sources[index].spec.id]);
                continue;
            }
            let width = target.layout.post_bytes as usize;
            for atom in &copy.atoms {
                let source = &self.plan.sources[atom.source];
                let input = sources[&source.spec.id];
                for t in 0..target.layout.spec.tensor.page_size {
                    for mid in 0..target.layout.mid {
                        let src = source.layout.offset(atom.source_position, t, mid);
                        let dst = target.layout.offset(atom.target_position, t, mid);
                        output[dst..dst + width].copy_from_slice(&input[src..src + width]);
                    }
                }
            }
        }
    }
}
