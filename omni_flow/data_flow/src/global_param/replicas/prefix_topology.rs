//! Unified logical prefix topology shared across all local tiers of a `ReplicaStore`.
//!
//! Lookup stays on the O(1) 64-shard flat `PageDirectory`; this lightweight tree
//! tracks `(parent_id, depth, resident_tiers, tier_children[T], union_children)`
//! so every tier evicts cleanly tail-to-head (or allows backed sparse demotion
//! for Hi-Sparse) while last-copy deletion always preserves `L1 U CPU U SSD`
//! prefix closure with zero orphan fragments.
use crate::global_param::tier_cost::TierEvictionPolicy;
use crate::memory::Location;
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PrefixNamespace {
    pub parameter: Arc<str>,
    pub revision: Arc<str>,
    pub schema: Arc<str>,
}

impl PrefixNamespace {
    pub fn new(parameter: Arc<str>, revision: Arc<str>, schema: Arc<str>) -> Self {
        Self {
            parameter,
            revision,
            schema,
        }
    }
}

#[derive(Clone, Debug)]
struct PrefixNode {
    parent: Option<u64>,
    parent_exact: bool,
    children: Vec<u64>,
    depth: u32,
    resident_tiers: Vec<Location>,
    tier_children: HashMap<Location, u32, ahash::RandomState>,
    union_children: u32,
    touched: Instant,
}

impl PrefixNode {
    fn new(now: Instant) -> Self {
        Self {
            parent: None,
            parent_exact: false,
            children: Vec::new(),
            depth: 0,
            resident_tiers: Vec::new(),
            tier_children: HashMap::with_hasher(ahash::RandomState::default()),
            union_children: 0,
            touched: now,
        }
    }

    #[inline]
    fn is_last_resident_tier(&self, tier: &Location) -> bool {
        self.resident_tiers.len() <= 1 && self.has_tier(tier)
    }

    #[inline]
    fn has_tier(&self, tier: &Location) -> bool {
        self.resident_tiers.iter().any(|loc| loc == tier)
    }

    #[inline]
    fn tier_child_count(&self, tier: &Location) -> u32 {
        self.tier_children.get(tier).copied().unwrap_or(0)
    }

    #[inline]
    fn is_tier_active(&self, tier: &Location) -> bool {
        self.has_tier(tier) || self.tier_child_count(tier) > 0
    }

    #[inline]
    fn is_union_active(&self) -> bool {
        !self.resident_tiers.is_empty() || self.union_children > 0
    }
}

#[derive(Default)]
struct PrefixTree {
    nodes: HashMap<u64, PrefixNode, ahash::RandomState>,
}

impl PrefixTree {
    const MAX_SKELETON_NODES: usize = 262_144;
    const MAX_ANCESTOR_HOPS: usize = 16_384;

    fn would_create_cycle(&self, child_id: u64, candidate_parent: u64) -> bool {
        if child_id == candidate_parent {
            return true;
        }
        let mut cursor = Some(candidate_parent);
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            if node_id == child_id {
                return true;
            }
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                return true;
            }
            cursor = self.nodes.get(&node_id).and_then(|node| node.parent);
        }
        false
    }

    fn propagate_tier_activate(&mut self, start_parent: Option<u64>, tier: &Location) {
        let mut cursor = start_parent;
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            let Some(node) = self.nodes.get_mut(&node_id) else {
                break;
            };
            let was_active = node.is_tier_active(tier);
            *node.tier_children.entry(tier.clone()).or_insert(0) += 1;
            if was_active {
                break;
            }
            cursor = node.parent;
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                break;
            }
        }
    }

    fn propagate_tier_deactivate(&mut self, start_parent: Option<u64>, tier: &Location) {
        let mut cursor = start_parent;
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            let Some(node) = self.nodes.get_mut(&node_id) else {
                break;
            };
            let remove = if let Some(count) = node.tier_children.get_mut(tier) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if remove {
                node.tier_children.remove(tier);
            }
            if node.is_tier_active(tier) {
                break;
            }
            cursor = node.parent;
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                break;
            }
        }
    }

    fn propagate_union_activate(&mut self, start_parent: Option<u64>) {
        let mut cursor = start_parent;
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            let Some(node) = self.nodes.get_mut(&node_id) else {
                break;
            };
            let was_active = node.is_union_active();
            node.union_children = node.union_children.saturating_add(1);
            if was_active {
                break;
            }
            cursor = node.parent;
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                break;
            }
        }
    }

    fn propagate_union_deactivate(&mut self, start_parent: Option<u64>) {
        let mut cursor = start_parent;
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            let Some(node) = self.nodes.get_mut(&node_id) else {
                break;
            };
            node.union_children = node.union_children.saturating_sub(1);
            if node.is_union_active() {
                break;
            }
            cursor = node.parent;
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                break;
            }
        }
    }

    fn ensure_node(&mut self, page_id: u64, now: Instant) -> &mut PrefixNode {
        self.nodes
            .entry(page_id)
            .or_insert_with(|| PrefixNode::new(now))
    }

    fn prune_skeleton_if_needed(&mut self) {
        if self.nodes.len() <= Self::MAX_SKELETON_NODES {
            return;
        }
        self.nodes.retain(|_, node| {
            !node.resident_tiers.is_empty()
                || node.union_children > 0
                || !node.tier_children.is_empty()
        });
        let surviving: HashSet<u64, ahash::RandomState> = self.nodes.keys().copied().collect();
        for node in self.nodes.values_mut() {
            if node.parent.is_some_and(|pid| !surviving.contains(&pid)) {
                node.parent = None;
                node.parent_exact = false;
            }
            node.children.retain(|cid| surviving.contains(cid));
        }
    }

    fn update_subtree_depths(&mut self, root_id: u64) {
        let mut stack = vec![root_id];
        let mut visited = 0usize;
        while let Some(node_id) = stack.pop() {
            visited += 1;
            if visited > Self::MAX_ANCESTOR_HOPS {
                break;
            }
            let (depth, children) = match self.nodes.get(&node_id) {
                Some(node) => (node.depth, node.children.clone()),
                None => continue,
            };
            for child_id in children {
                if let Some(child) = self.nodes.get_mut(&child_id) {
                    child.depth = depth.saturating_add(1);
                    stack.push(child_id);
                }
            }
        }
    }

    fn register_edge(&mut self, parent_id: u64, child_id: u64, exact: bool, now: Instant) {
        if parent_id == child_id {
            return;
        }
        let existing = self
            .nodes
            .get(&child_id)
            .and_then(|node| node.parent.map(|pid| (pid, node.parent_exact)));
        let detach_old = if let Some((existing_parent, existing_exact)) = existing {
            if existing_parent == parent_id {
                if exact && !existing_exact {
                    if let Some(node) = self.nodes.get_mut(&child_id) {
                        node.parent_exact = true;
                    }
                }
                return;
            }
            if existing_exact || !exact {
                return;
            }
            Some(existing_parent)
        } else {
            None
        };
        if self.would_create_cycle(child_id, parent_id) {
            return;
        }
        self.ensure_node(parent_id, now);
        let parent_depth = self.nodes.get(&parent_id).map_or(0, |node| node.depth);
        let (active_tiers, union_active) = {
            let child = self.ensure_node(child_id, now);
            let mut tiers: Vec<Location> = child.resident_tiers.clone();
            for tier in child.tier_children.keys() {
                if !tiers.contains(tier) {
                    tiers.push(tier.clone());
                }
            }
            (tiers, child.is_union_active())
        };
        if let Some(old_parent_id) = detach_old {
            if let Some(old_parent) = self.nodes.get_mut(&old_parent_id) {
                if let Some(pos) = old_parent.children.iter().position(|&cid| cid == child_id) {
                    old_parent.children.swap_remove(pos);
                }
            }
            if union_active {
                self.propagate_union_deactivate(Some(old_parent_id));
            }
            for tier in &active_tiers {
                self.propagate_tier_deactivate(Some(old_parent_id), tier);
            }
        }
        {
            let child = self.ensure_node(child_id, now);
            child.parent = Some(parent_id);
            child.parent_exact = exact;
            child.depth = parent_depth.saturating_add(1);
        }
        if let Some(parent) = self.nodes.get_mut(&parent_id) {
            if !parent.children.contains(&child_id) {
                parent.children.push(child_id);
            }
        }
        if union_active {
            self.propagate_union_activate(Some(parent_id));
        }
        for tier in &active_tiers {
            self.propagate_tier_activate(Some(parent_id), tier);
        }
        if detach_old.is_some() {
            self.update_subtree_depths(child_id);
        }
    }

    fn register_sequence_with_mode(&mut self, page_ids: &[u64], exact: bool, now: Instant) {
        if page_ids.is_empty() {
            return;
        }
        self.prune_skeleton_if_needed();
        self.ensure_node(page_ids[0], now);
        for window in page_ids.windows(2) {
            self.register_edge(window[0], window[1], exact, now);
        }
        if let Some(&tail) = page_ids.last() {
            self.touch_chain(tail, now);
        }
    }

    fn touch_chain(&mut self, leaf_id: u64, now: Instant) {
        let mut cursor = Some(leaf_id);
        let mut steps = 0usize;
        while let Some(node_id) = cursor {
            let Some(node) = self.nodes.get_mut(&node_id) else {
                break;
            };
            if now <= node.touched {
                break;
            }
            node.touched = now;
            cursor = node.parent;
            steps += 1;
            if steps > Self::MAX_ANCESTOR_HOPS {
                break;
            }
        }
    }

    fn mark_resident(&mut self, page_id: u64, tier: &Location, now: Instant) {
        let (became_tier_active, became_union_active, parent_id) = {
            let node = self.ensure_node(page_id, now);
            if node.has_tier(tier) {
                (false, false, node.parent)
            } else {
                let was_tier_active = node.is_tier_active(tier);
                let was_union_active = node.is_union_active();
                node.resident_tiers.push(tier.clone());
                (!was_tier_active, !was_union_active, node.parent)
            }
        };
        if became_union_active {
            self.propagate_union_activate(parent_id);
        }
        if became_tier_active {
            self.propagate_tier_activate(parent_id, tier);
        }
        self.touch_chain(page_id, now);
    }

    fn mark_evicted(&mut self, page_id: u64, tier: &Location) {
        let (became_tier_inactive, became_union_inactive, parent_id) = {
            let Some(node) = self.nodes.get_mut(&page_id) else {
                return;
            };
            let Some(pos) = node.resident_tiers.iter().position(|loc| loc == tier) else {
                return;
            };
            node.resident_tiers.swap_remove(pos);
            (!node.is_tier_active(tier), !node.is_union_active(), node.parent)
        };
        if became_tier_inactive {
            self.propagate_tier_deactivate(parent_id, tier);
        }
        if became_union_inactive {
            self.propagate_union_deactivate(parent_id);
        }
        self.prune_skeleton_if_needed();
    }
}

#[derive(Default)]
pub struct PrefixTopology {
    trees: RwLock<HashMap<PrefixNamespace, Arc<RwLock<PrefixTree>>, ahash::RandomState>>,
}

impl PrefixTopology {
    const TOUCH_THROTTLE: Duration = crate::global_param::limits::RECLAIM_HOTNESS_TOUCH_THROTTLE;

    fn tree_for_read(&self, namespace: &PrefixNamespace) -> Option<Arc<RwLock<PrefixTree>>> {
        self.trees.read().get(namespace).cloned()
    }

    fn tree_for_write(&self, namespace: &PrefixNamespace) -> Arc<RwLock<PrefixTree>> {
        if let Some(existing) = self.trees.read().get(namespace).cloned() {
            return existing;
        }
        let mut guard = self.trees.write();
        guard
            .entry(namespace.clone())
            .or_insert_with(|| Arc::new(RwLock::new(PrefixTree::default())))
            .clone()
    }

    pub fn register_sequence(&self, namespace: &PrefixNamespace, page_ids: &[u64]) {
        if page_ids.is_empty() {
            return;
        }
        let now = Instant::now();
        if let Some(tree_lock) = self.tree_for_read(namespace) {
            let tree = tree_lock.read();
            let all_present_and_exact = tree.nodes.contains_key(&page_ids[0])
                && page_ids.windows(2).all(|w| {
                    w[0] == w[1]
                        || tree
                            .nodes
                            .get(&w[1])
                            .is_some_and(|child| child.parent == Some(w[0]) && child.parent_exact)
                });
            if all_present_and_exact {
                let fresh = page_ids
                    .last()
                    .and_then(|tail| tree.nodes.get(tail))
                    .is_some_and(|node| now.saturating_duration_since(node.touched) < Self::TOUCH_THROTTLE);
                if fresh {
                    return;
                }
            }
            drop(tree);
            tree_lock.write().register_sequence_with_mode(page_ids, true, now);
            return;
        }
        let tree_lock = self.tree_for_write(namespace);
        tree_lock.write().register_sequence_with_mode(page_ids, true, now);
    }

    /// Register a single-stripe partial sequence (e.g. standalone DCP rank
    /// staging `[P0, P2, P4]` without yet seeing odd peer pages `[P1, P3]`).
    /// Enforces tail-to-head eviction immediately while allowing a later
    /// authoritative full global sequence `[P0, P1, P2, P3, P4]` to cleanly
    /// re-parent edges without leaving orphaned interior nodes.
    pub fn register_strided_hint_sequence(&self, namespace: &PrefixNamespace, page_ids: &[u64]) {
        if page_ids.is_empty() {
            return;
        }
        let now = Instant::now();
        let tree_lock = self.tree_for_write(namespace);
        tree_lock.write().register_sequence_with_mode(page_ids, false, now);
    }

    pub fn mark_resident_batch(
        &self,
        namespace: &PrefixNamespace,
        page_ids: &[u64],
        tier: &Location,
    ) {
        if page_ids.is_empty() {
            return;
        }
        let now = Instant::now();
        let tree_lock = self.tree_for_write(namespace);
        let mut tree = tree_lock.write();
        for &page_id in page_ids {
            tree.mark_resident(page_id, tier, now);
        }
    }

    pub fn mark_evicted_batch(
        &self,
        namespace: &PrefixNamespace,
        page_ids: &[u64],
        tier: &Location,
    ) {
        if page_ids.is_empty() {
            return;
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return;
        };
        let mut tree = tree_lock.write();
        for &page_id in page_ids {
            tree.mark_evicted(page_id, tier);
        }
        let empty = tree.nodes.is_empty();
        drop(tree);
        if empty {
            let mut guard = self.trees.write();
            if guard.get(namespace).is_some_and(|cur| Arc::ptr_eq(cur, &tree_lock) && cur.read().nodes.is_empty()) {
                guard.remove(namespace);
            }
        }
    }

    pub fn touch_prefix(&self, namespace: &PrefixNamespace, page_ids: &[u64], now: Instant) {
        if page_ids.is_empty() {
            return;
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return;
        };
        {
            let tree = tree_lock.read();
            let needs_touch = page_ids.iter().rev().any(|&pid| {
                tree.nodes
                    .get(&pid)
                    .is_some_and(|node| now.saturating_duration_since(node.touched) >= Self::TOUCH_THROTTLE)
            });
            if !needs_touch {
                return;
            }
        }
        let mut tree = tree_lock.write();
        for &page_id in page_ids.iter().rev() {
            tree.touch_chain(page_id, now);
        }
    }

    pub fn node_touched_and_depth(
        &self,
        namespace: &PrefixNamespace,
        page_id: u64,
    ) -> Option<(Instant, u32)> {
        let tree_lock = self.tree_for_read(namespace)?;
        let tree = tree_lock.read();
        let node = tree.nodes.get(&page_id)?;
        Some((node.touched, node.depth))
    }

    /// Check whether `page_id` may be evicted from `tier` under `policy` and `backed`.
    /// - `backed == false` (final local copy deletion): ALWAYS requires `tier_children[tier] == 0`
    ///   AND `union_children == 0` (global prefix closure across L1 U CPU U SSD).
    /// - `backed == true` (demotion while a complete local backup exists):
    ///   - `PrefixTailOnly`: requires `tier_children[tier] == 0` (tail-to-head on `tier`).
    ///   - `SparseBackedDemotion`: permits evicting backed interior pages (Hi-Sparse).
    pub fn can_evict_fine_page(
        &self,
        namespace: &PrefixNamespace,
        page_id: u64,
        tier: &Location,
        backed: bool,
        policy: TierEvictionPolicy,
    ) -> bool {
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return true;
        };
        let tree = tree_lock.read();
        let Some(node) = tree.nodes.get(&page_id) else {
            return true;
        };
        if backed && policy == TierEvictionPolicy::SparseBackedDemotion {
            return true;
        }
        if node.tier_child_count(tier) > 0 {
            return false;
        }
        if !backed && node.is_last_resident_tier(tier) && node.union_children > 0 {
            return false;
        }
        true
    }

    /// For a unified DP Master managing striped CP/DCP pools across multiple
    /// ranks/nodes (e.g. Node A `dcp0=[P0,P2,P4,P6]` + Node B `dcp1=[P1,P3,P5,P7]`),
    /// when unbacked eviction of `page_id` on `tier` is blocked solely by active
    /// descendants residing on `sibling_tiers` (and NOT on any colder/other tier),
    /// return those sibling descendants in deepest-leaf-first (post-order) order
    /// so DP Master can retire them in lockstep before retiring `page_id`.
    pub fn collect_sibling_tail_victims(
        &self,
        namespace: &PrefixNamespace,
        page_id: u64,
        tier: &Location,
        sibling_tiers: &[Location],
        max_victims: usize,
    ) -> Option<Vec<(u64, Location)>> {
        if sibling_tiers.is_empty() || max_victims == 0 {
            return None;
        }
        let tree_lock = self.tree_for_read(namespace)?;
        let tree = tree_lock.read();
        let root = tree.nodes.get(&page_id)?;
        if root.tier_child_count(tier) > 0 || !root.is_last_resident_tier(tier) || root.union_children == 0 {
            return None;
        }
        let sibling_set: HashSet<&Location, ahash::RandomState> = sibling_tiers.iter().collect();
        let mut victims: Vec<(u64, Location)> = Vec::new();
        let mut visited: HashSet<u64, ahash::RandomState> = HashSet::with_hasher(ahash::RandomState::default());
        let mut stack: Vec<(u64, bool)> = root.children.iter().copied().map(|cid| (cid, false)).collect();
        while let Some((nid, expanded)) = stack.pop() {
            let Some(node) = tree.nodes.get(&nid) else {
                continue;
            };
            if !node.is_union_active() {
                continue;
            }
            if expanded {
                for loc in &node.resident_tiers {
                    if !sibling_set.contains(loc) {
                        return None;
                    }
                    victims.push((nid, loc.clone()));
                    if victims.len() > max_victims {
                        return None;
                    }
                }
            } else {
                if !visited.insert(nid) {
                    continue;
                }
                if visited.len() > PrefixTree::MAX_ANCESTOR_HOPS {
                    return None;
                }
                if node.has_tier(tier) || node.tier_child_count(tier) > 0 {
                    return None;
                }
                if node.resident_tiers.iter().any(|loc| !sibling_set.contains(loc)) {
                    return None;
                }
                stack.push((nid, true));
                for &cid in &node.children {
                    stack.push((cid, false));
                }
            }
        }
        (!victims.is_empty()).then_some(victims)
    }

    /// Collect ALL active external descendants across other local tiers (`loc != tier`)
    /// that currently block unbacked last-copy eviction of `mounted_page_ids` (with
    /// full block template `full_page_ids`) on `tier`, in strict deepest-leaf-first
    /// post-order. Returns `None` if `tier` still holds external children of the set
    /// (never bypasses within-tier tail-to-head order), if `tier` is not the last
    /// resident copy of any member in `mounted_page_ids`, if there are no external
    /// union descendants, or if victim count exceeds `max_victims`.
    pub fn collect_union_tail_victims_for_set(
        &self,
        namespace: &PrefixNamespace,
        mounted_page_ids: &[u64],
        full_page_ids: &[u64],
        tier: &Location,
        max_victims: usize,
    ) -> Option<Vec<(u64, Location)>> {
        if mounted_page_ids.is_empty() || max_victims == 0 {
            return None;
        }
        let tree_lock = self.tree_for_read(namespace)?;
        let tree = tree_lock.read();
        let mounted_set: HashSet<u64, ahash::RandomState> =
            mounted_page_ids.iter().copied().collect();
        let full_slice = if full_page_ids.is_empty() {
            mounted_page_ids
        } else {
            full_page_ids
        };
        let mut full_set: HashSet<u64, ahash::RandomState> = full_slice.iter().copied().collect();
        Self::expand_passthrough_bridges(&tree, &mounted_set, &mut full_set, tier);
        let mut internal_tier: HashMap<u64, u32, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        for &child_id in &full_set {
            let Some(child_node) = tree.nodes.get(&child_id) else {
                continue;
            };
            if !child_node.is_tier_active(tier) {
                continue;
            }
            if let Some(parent_id) = child_node.parent {
                if full_set.contains(&parent_id) {
                    *internal_tier.entry(parent_id).or_insert(0) += 1;
                }
            }
        }
        for &fine_id in &full_set {
            if let Some(node) = tree.nodes.get(&fine_id) {
                let internal = internal_tier.get(&fine_id).copied().unwrap_or(0);
                if node.tier_child_count(tier) > internal {
                    return None;
                }
            }
        }
        let any_last_copy = mounted_set.iter().any(|fine_id| {
            tree.nodes
                .get(fine_id)
                .is_some_and(|node| node.resident_tiers.len() <= 1 && node.has_tier(tier))
        });
        if !any_last_copy {
            return None;
        }
        let mut victims: Vec<(u64, Location)> = Vec::new();
        let mut visited: HashSet<u64, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut stack: Vec<(u64, bool)> = Vec::new();
        for &fine_id in &full_set {
            if let Some(node) = tree.nodes.get(&fine_id) {
                for &cid in &node.children {
                    if !full_set.contains(&cid) {
                        stack.push((cid, false));
                    }
                }
            }
        }
        while let Some((nid, expanded)) = stack.pop() {
            let Some(node) = tree.nodes.get(&nid) else {
                continue;
            };
            if !node.is_union_active() {
                continue;
            }
            if expanded {
                for loc in &node.resident_tiers {
                    if loc == tier {
                        return None;
                    }
                    victims.push((nid, loc.clone()));
                    if victims.len() > max_victims {
                        return None;
                    }
                }
            } else {
                if !visited.insert(nid) {
                    continue;
                }
                if visited.len() > PrefixTree::MAX_ANCESTOR_HOPS {
                    return None;
                }
                if node.has_tier(tier) || node.tier_child_count(tier) > 0 {
                    return None;
                }
                stack.push((nid, true));
                for &cid in &node.children {
                    stack.push((cid, false));
                }
            }
        }
        (!victims.is_empty()).then_some(victims)
    }

    /// Collect ALL active descendants outside `full_page_ids` across ALL
    /// resident tiers (both same-tier and cross-tier) in strict deepest-leaf-first
    /// post-order when evicting a macro block group across `evicted_tiers`.
    ///
    /// - `global_releasable`: fine pages not mounted by any surviving sibling
    ///   macro block; if all of a page's resident tiers are in `evicted_tiers`,
    ///   every descendant across all tiers is collected; otherwise only
    ///   descendants on `evicted_tiers` are collected.
    /// - `tier_only_releasable`: `(fine_id, tier)` pairs solo on `tier` while
    ///   shared with another macro block on a different tier; only descendants
    ///   active on `tier` are collected (upgrading to all tiers if a descendant
    ///   is last-copy on `tier` with external union children).
    ///
    /// Returns `Some(vec![])` when no external descendants exist, or `None` if
    /// the descendant subtree exceeds `max_victims` or `MAX_ANCESTOR_HOPS`.
    pub fn collect_all_tail_descendants_for_set(
        &self,
        namespace: &PrefixNamespace,
        full_page_ids: &[u64],
        evicted_tiers: &[Location],
        global_releasable: &[u64],
        tier_only_releasable: &[(u64, Location)],
        max_victims: usize,
    ) -> Option<Vec<(u64, Location)>> {
        if full_page_ids.is_empty() || max_victims == 0 {
            return Some(Vec::new());
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return Some(Vec::new());
        };
        let tree = tree_lock.read();
        let full_set: HashSet<u64, ahash::RandomState> = full_page_ids.iter().copied().collect();
        let evicted_set: HashSet<&Location, ahash::RandomState> = evicted_tiers.iter().collect();
        let mut stack: Vec<(u64, Option<Location>, bool)> = Vec::new();
        for &fine_id in global_releasable {
            let Some(node) = tree.nodes.get(&fine_id) else {
                continue;
            };
            let vanishes_globally = node.resident_tiers.iter().all(|loc| evicted_set.contains(loc));
            for &cid in &node.children {
                if full_set.contains(&cid) {
                    continue;
                }
                if vanishes_globally {
                    stack.push((cid, None, false));
                } else {
                    for loc in evicted_tiers {
                        if node.has_tier(loc) {
                            stack.push((cid, Some(loc.clone()), false));
                        }
                    }
                }
            }
        }
        for (fine_id, tier) in tier_only_releasable {
            let Some(node) = tree.nodes.get(fine_id) else {
                continue;
            };
            for &cid in &node.children {
                if !full_set.contains(&cid) {
                    stack.push((cid, Some(tier.clone()), false));
                }
            }
        }
        let mut victims: Vec<(u64, Location)> = Vec::new();
        let mut emitted: HashSet<(u64, Location), ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut visited_all: HashSet<u64, ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        let mut visited_tier: HashSet<(u64, Location), ahash::RandomState> =
            HashSet::with_hasher(ahash::RandomState::default());
        while let Some((nid, scope, expanded)) = stack.pop() {
            let Some(node) = tree.nodes.get(&nid) else {
                continue;
            };
            if !node.is_union_active() {
                continue;
            }
            if expanded {
                match scope {
                    None => {
                        for loc in &node.resident_tiers {
                            if emitted.insert((nid, loc.clone())) {
                                victims.push((nid, loc.clone()));
                                if victims.len() > max_victims {
                                    return None;
                                }
                            }
                        }
                    }
                    Some(loc) => {
                        if node.has_tier(&loc) && emitted.insert((nid, loc.clone())) {
                            victims.push((nid, loc));
                            if victims.len() > max_victims {
                                return None;
                            }
                        }
                    }
                }
                continue;
            }
            let eff_scope = match scope {
                None => None,
                Some(loc) => {
                    if !node.is_tier_active(&loc) {
                        continue;
                    }
                    if node.is_last_resident_tier(&loc) {
                        None
                    } else {
                        Some(loc)
                    }
                }
            };
            match &eff_scope {
                None => {
                    if !visited_all.insert(nid) {
                        continue;
                    }
                }
                Some(loc) => {
                    if visited_all.contains(&nid) || !visited_tier.insert((nid, loc.clone())) {
                        continue;
                    }
                }
            }
            if visited_all.len() + visited_tier.len() > PrefixTree::MAX_ANCESTOR_HOPS {
                return None;
            }
            stack.push((nid, eff_scope.clone(), true));
            for &cid in &node.children {
                if !full_set.contains(&cid) {
                    stack.push((cid, eff_scope.clone(), false));
                }
            }
        }
        Some(victims)
    }

    /// Starting from an eligible leaf `leaf_page_id`, peel up to `max_len` consecutive
    /// ancestors on `tier` that become leaves as soon as their single child in this
    /// exact same retirement batch is evicted.
    pub fn peel_tail_chain(
        &self,
        namespace: &PrefixNamespace,
        leaf_page_id: u64,
        tier: &Location,
        backed: bool,
        policy: TierEvictionPolicy,
        max_len: usize,
    ) -> Vec<u64> {
        if max_len == 0 {
            return Vec::new();
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return vec![leaf_page_id];
        };
        let tree = tree_lock.read();
        let Some(first) = tree.nodes.get(&leaf_page_id) else {
            return vec![leaf_page_id];
        };
        if !backed
            && (first.tier_child_count(tier) > 0
                || (first.is_last_resident_tier(tier) && first.union_children > 0))
        {
            return Vec::new();
        }
        if backed && policy == TierEvictionPolicy::PrefixTailOnly && first.tier_child_count(tier) > 0 {
            return Vec::new();
        }
        let mut chain = vec![leaf_page_id];
        let mut current = leaf_page_id;
        let mut steps = 0usize;
        while chain.len() < max_len {
            let Some(parent_id) = tree.nodes.get(&current).and_then(|node| node.parent) else {
                break;
            };
            let Some(parent_node) = tree.nodes.get(&parent_id) else {
                break;
            };
            steps += 1;
            if steps > PrefixTree::MAX_ANCESTOR_HOPS {
                break;
            }
            if parent_node.tier_child_count(tier) != 1 {
                break;
            }
            if !backed {
                let parent_last = parent_node.is_last_resident_tier(tier);
                if parent_last && parent_node.union_children > 1 {
                    break;
                }
                let child_has_other_tier = tree
                    .nodes
                    .get(&current)
                    .is_some_and(|child| child.resident_tiers.iter().any(|loc| loc != tier));
                if parent_last && child_has_other_tier && parent_node.union_children > 0 {
                    break;
                }
            }
            if parent_node.has_tier(tier) {
                chain.push(parent_id);
            }
            current = parent_id;
        }
        chain
    }

    fn subtree_has_backed_on_tier(tree: &PrefixTree, start_id: u64, tier: &Location) -> bool {
        const MAX_BACKED_SUBTREE_SCAN: usize = 512;
        let mut stack = vec![start_id];
        let mut visited = 0usize;
        while let Some(nid) = stack.pop() {
            visited += 1;
            if visited > MAX_BACKED_SUBTREE_SCAN {
                return true;
            }
            let Some(node) = tree.nodes.get(&nid) else {
                continue;
            };
            if !node.is_tier_active(tier) {
                continue;
            }
            if node.has_tier(tier) && !node.is_last_resident_tier(tier) {
                return true;
            }
            for &cid in &node.children {
                stack.push(cid);
            }
        }
        false
    }

    /// True when a backed page on `tier` has NO backed descendants on `tier` —
    /// any blocking descendants on `tier` are solely unbacked (`is_last_resident_tier`).
    /// Used only as a strictly `backed_only` fallback pass in `reclaim_wave` so
    /// foreground backed demotion is never paralyzed behind an unbacked suffix/decode
    /// tail page, while preserving strict tail-to-head order across backed pages and
    /// full global `L1 U CPU U SSD` prefix closure.
    pub fn can_evict_backed_under_unbacked_children(
        &self,
        namespace: &PrefixNamespace,
        page_id: u64,
        tier: &Location,
    ) -> bool {
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return true;
        };
        let tree = tree_lock.read();
        let Some(node) = tree.nodes.get(&page_id) else {
            return true;
        };
        if node.is_last_resident_tier(tier) {
            return false;
        }
        if node.tier_child_count(tier) == 0 {
            return true;
        }
        !node
            .children
            .iter()
            .any(|&cid| Self::subtree_has_backed_on_tier(&tree, cid, tier))
    }

    /// Starting from a backed page eligible under `can_evict_backed_under_unbacked_children`,
    /// peel up to `max_len` consecutive backed ancestors on `tier` in strict tail-to-head
    /// order, stopping at unbacked ancestors or branches with another backed child on `tier`.
    pub fn peel_backed_tail_chain_under_unbacked_children(
        &self,
        namespace: &PrefixNamespace,
        leaf_page_id: u64,
        tier: &Location,
        max_len: usize,
    ) -> Vec<u64> {
        if max_len == 0 {
            return Vec::new();
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return vec![leaf_page_id];
        };
        let tree = tree_lock.read();
        let Some(first) = tree.nodes.get(&leaf_page_id) else {
            return vec![leaf_page_id];
        };
        if first.is_last_resident_tier(tier)
            || first
                .children
                .iter()
                .any(|&cid| Self::subtree_has_backed_on_tier(&tree, cid, tier))
        {
            return Vec::new();
        }
        let mut chain = vec![leaf_page_id];
        let mut current = leaf_page_id;
        let mut steps = 0usize;
        while chain.len() < max_len {
            let Some(parent_id) = tree.nodes.get(&current).and_then(|node| node.parent) else {
                break;
            };
            let Some(parent_node) = tree.nodes.get(&parent_id) else {
                break;
            };
            steps += 1;
            if steps > PrefixTree::MAX_ANCESTOR_HOPS {
                break;
            }
            if parent_node.is_last_resident_tier(tier) {
                break;
            }
            let has_other_backed_branch = parent_node
                .children
                .iter()
                .any(|&cid| cid != current && Self::subtree_has_backed_on_tier(&tree, cid, tier));
            if has_other_backed_branch {
                break;
            }
            if parent_node.has_tier(tier) {
                chain.push(parent_id);
            }
            current = parent_id;
        }
        chain
    }

    /// Check whether a mounted macro block (`mounted_fine_ids` on `tier`, full global
    /// template `full_fine_ids`) has zero external live children outside the block.
    pub fn can_evict_macro_block(
        &self,
        namespace: &PrefixNamespace,
        mounted_fine_ids: &[u64],
        full_fine_ids: &[u64],
        tier: &Location,
        backed: bool,
        policy: TierEvictionPolicy,
    ) -> bool {
        if mounted_fine_ids.is_empty() {
            return true;
        }
        let Some(tree_lock) = self.tree_for_read(namespace) else {
            return true;
        };
        let tree = tree_lock.read();
        if backed && policy == TierEvictionPolicy::SparseBackedDemotion {
            return true;
        }
        let mounted_set: HashSet<u64, ahash::RandomState> =
            mounted_fine_ids.iter().copied().collect();
        let full_slice = if full_fine_ids.is_empty() {
            mounted_fine_ids
        } else {
            full_fine_ids
        };
        let mut full_set: HashSet<u64, ahash::RandomState> = full_slice.iter().copied().collect();
        Self::expand_passthrough_bridges(&tree, &mounted_set, &mut full_set, tier);
        let mut internal_tier: HashMap<u64, u32, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        for &child_id in &full_set {
            let Some(child_node) = tree.nodes.get(&child_id) else {
                continue;
            };
            if !child_node.is_tier_active(tier) {
                continue;
            };
            if let Some(parent_id) = child_node.parent {
                if full_set.contains(&parent_id) {
                    *internal_tier.entry(parent_id).or_insert(0) += 1;
                }
            }
        }
        for &fine_id in &full_set {
            if let Some(node) = tree.nodes.get(&fine_id) {
                let internal = internal_tier.get(&fine_id).copied().unwrap_or(0);
                if node.tier_child_count(tier) > internal {
                    return false;
                }
            }
        }
        if !backed {
            let mut internal_union: HashMap<u64, u32, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::default());
            for &child_id in &full_set {
                let Some(child_node) = tree.nodes.get(&child_id) else {
                    continue;
                };
                if !child_node.is_union_active() {
                    continue;
                }
                if let Some(parent_id) = child_node.parent {
                    if full_set.contains(&parent_id) {
                        *internal_union.entry(parent_id).or_insert(0) += 1;
                    }
                }
            }
            let any_last_copy = mounted_set.iter().any(|fine_id| {
                tree.nodes
                    .get(fine_id)
                    .is_some_and(|node| node.resident_tiers.len() <= 1 && node.has_tier(tier))
            });
            if any_last_copy {
                for &fine_id in &full_set {
                    let Some(node) = tree.nodes.get(&fine_id) else {
                        continue;
                    };
                    let internal = internal_union.get(&fine_id).copied().unwrap_or(0);
                    if node.union_children > internal {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// For striped topologies (e.g. DCP/KVP where `tier` holds every S-th page
    /// `P0, P2, P4, ...` while `PrefixTree` stores exact global edges
    /// `P0 -> P1 -> P2`), bridge any non-resident pass-through nodes strictly
    /// between members of `mounted_set` into `full_set` even if the global
    /// `K`-page block template was not separately cached on this tier.
    fn expand_passthrough_bridges(
        tree: &PrefixTree,
        mounted_set: &HashSet<u64, ahash::RandomState>,
        full_set: &mut HashSet<u64, ahash::RandomState>,
        tier: &Location,
    ) {
        const MAX_BRIDGE_HOPS: usize = 64;
        let mut bridges: Vec<u64> = Vec::new();
        for &member_id in mounted_set {
            let mut path: Vec<u64> = Vec::new();
            let mut cursor = tree.nodes.get(&member_id).and_then(|node| node.parent);
            let mut hops = 0usize;
            while let Some(pid) = cursor {
                if full_set.contains(&pid) {
                    bridges.extend(path.drain(..));
                    break;
                }
                let Some(pnode) = tree.nodes.get(&pid) else {
                    break;
                };
                // Never bridge across a node actually resident on `tier` outside this block.
                if pnode.has_tier(tier) {
                    break;
                }
                path.push(pid);
                hops += 1;
                if hops >= MAX_BRIDGE_HOPS {
                    break;
                }
                cursor = pnode.parent;
            }
        }
        for bridge_id in bridges {
            full_set.insert(bridge_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::StorageMedium;

    fn loc(pool: &str, storage: StorageMedium) -> Location {
        Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage,
        }
    }

    #[test]
    fn multi_tier_leaf_and_union_closure_prevent_head_eviction_and_support_hisparse() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let gpu = loc("gpu0", StorageMedium::Device { device: 0 });
        let host = loc("host0", StorageMedium::Host { numa: None, pinned: true });

        topo.register_sequence(&ns, &[10, 11, 12, 13]);
        topo.mark_resident_batch(&ns, &[10, 11, 12, 13], &gpu);
        topo.mark_resident_batch(&ns, &[10, 11, 12, 13], &host);

        // PrefixTailOnly: only leaf 13 can evict from GPU.
        assert!(!topo.can_evict_fine_page(&ns, 10, &gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 12, &gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_fine_page(&ns, 13, &gpu, true, TierEvictionPolicy::PrefixTailOnly));

        // Hi-Sparse (SparseBackedDemotion): backed interior page 11 CAN demote from GPU while Host holds [10..=13].
        assert!(topo.can_evict_fine_page(&ns, 11, &gpu, true, TierEvictionPolicy::SparseBackedDemotion));
        topo.mark_evicted_batch(&ns, &[11], &gpu);

        // Now 11 is ONLY on Host; unbacked deletion of 11 from Host MUST be blocked by union_children (12, 13 still live)!
        assert!(!topo.can_evict_fine_page(&ns, 11, &host, false, TierEvictionPolicy::SparseBackedDemotion));
        assert!(!topo.can_evict_fine_page(&ns, 11, &host, false, TierEvictionPolicy::PrefixTailOnly));

        assert_eq!(
            topo.peel_tail_chain(&ns, 13, &gpu, true, TierEvictionPolicy::PrefixTailOnly, 4),
            vec![13, 12, 10]
        );
    }

    #[test]
    fn macro_block_eviction_requires_child_macro_block_evicted_first() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let gpu = loc("gpu0", StorageMedium::Device { device: 0 });
        let host = loc("host0", StorageMedium::Host { numa: None, pinned: true });

        topo.register_sequence(&ns, &[1, 2, 3, 4, 5, 6, 7, 8]);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4, 5, 6, 7, 8], &gpu);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4, 5, 6, 7, 8], &host);

        // M0=[1..=4] has external child 5 (in M1=[5..=8]) on GPU -> blocked; M1 is leaf -> allowed!
        assert!(!topo.can_evict_macro_block(&ns, &[1, 2, 3, 4], &[1, 2, 3, 4], &gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_macro_block(&ns, &[5, 6, 7, 8], &[5, 6, 7, 8], &gpu, true, TierEvictionPolicy::PrefixTailOnly));

        // Evict M1 from GPU -> M0 becomes GPU leaf (can demote to Host because backed=true),
        // but M0 STILL cannot be unbacked-deleted from Host while M1 lives on Host!
        topo.mark_evicted_batch(&ns, &[5, 6, 7, 8], &gpu);
        assert!(topo.can_evict_macro_block(&ns, &[1, 2, 3, 4], &[1, 2, 3, 4], &gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_macro_block(&ns, &[1, 2, 3, 4], &[1, 2, 3, 4], &host, false, TierEvictionPolicy::PrefixTailOnly));

        // Once M1 is evicted from Host, M0 is now global leaf and can be evicted cleanly.
        topo.mark_evicted_batch(&ns, &[5, 6, 7, 8], &host);
        assert!(topo.can_evict_macro_block(&ns, &[1, 2, 3, 4], &[1, 2, 3, 4], &host, false, TierEvictionPolicy::PrefixTailOnly));
    }

    #[test]
    fn multinode_dcp2_remote_peer_pages_bridge_local_tail_eviction_cleanly() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let node_a_gpu = loc("node-a-dcp0", StorageMedium::Device { device: 0 });

        topo.register_sequence(&ns, &[10, 11, 12, 13, 14, 15, 16, 17]);
        topo.mark_resident_batch(&ns, &[10, 12, 14, 16], &node_a_gpu);

        assert!(!topo.can_evict_fine_page(&ns, 10, &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 12, &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 14, &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_fine_page(&ns, 16, &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));

        assert!(!topo.can_evict_macro_block(&ns, &[10, 12], &[10, 11, 12, 13], &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_macro_block(&ns, &[14, 16], &[14, 15, 16, 17], &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
        // Even without a global full_fine_ids template (passing only local even stripe
        // `[14, 16]`), pass-through bridging over odd peer page `15` must recognize
        // `[14, 16]` as a clean leaf while keeping `[10, 12]` blocked by child `14`!
        assert!(!topo.can_evict_macro_block(&ns, &[10, 12], &[10, 12], &node_a_gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_macro_block(&ns, &[14, 16], &[14, 16], &node_a_gpu, true, TierEvictionPolicy::PrefixTailOnly));

        topo.mark_evicted_batch(&ns, &[14, 16], &node_a_gpu);
        assert!(topo.can_evict_macro_block(&ns, &[10, 12], &[10, 12], &node_a_gpu, true, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_macro_block(&ns, &[10, 12], &[10, 11, 12, 13], &node_a_gpu, false, TierEvictionPolicy::PrefixTailOnly));
    }

    #[test]
    fn multi_dp_independent_replicas_never_deadlock_each_other() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let dp0 = loc("dp0_gpu", StorageMedium::Device { device: 0 });
        let dp1 = loc("dp1_gpu", StorageMedium::Device { device: 1 });

        topo.register_sequence(&ns, &[1, 2, 3, 4]);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4], &dp0);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4], &dp1);

        // dp0 evicts tail-to-head [4, 3, 2, 1] cleanly even while dp1 still holds [1, 2, 3, 4].
        for &pid in &[4, 3, 2, 1] {
            assert!(topo.can_evict_fine_page(&ns, pid, &dp0, false, TierEvictionPolicy::PrefixTailOnly));
            topo.mark_evicted_batch(&ns, &[pid], &dp0);
        }
        // dp1 still strictly enforces tail-to-head on its own copy.
        assert!(!topo.can_evict_fine_page(&ns, 1, &dp1, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 3, &dp1, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_fine_page(&ns, 4, &dp1, false, TierEvictionPolicy::PrefixTailOnly));
    }

    #[test]
    fn strided_hint_upgrades_cleanly_when_exact_global_sequence_arrives() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let dcp0 = loc("node-a-dcp0", StorageMedium::Device { device: 0 });
        let host = loc("node-a-host", StorageMedium::Host { numa: None, pinned: true });

        // Single-stripe local staging arrives before full sequence is observed.
        topo.register_strided_hint_sequence(&ns, &[10, 12, 14]);
        topo.mark_resident_batch(&ns, &[10, 12, 14], &dcp0);
        assert!(!topo.can_evict_fine_page(&ns, 10, &dcp0, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 12, &dcp0, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_fine_page(&ns, 14, &dcp0, false, TierEvictionPolicy::PrefixTailOnly));

        // Exact global sequence arrives and cleanly re-parents 12 -> 11 and 14 -> 13.
        topo.register_sequence(&ns, &[10, 11, 12, 13, 14]);
        topo.mark_resident_batch(&ns, &[10, 11, 12, 13, 14], &host);
        // Now 11 is NOT an orphaned leaf: 12..14 depend on 11 on both dcp0 and host!
        assert!(!topo.can_evict_fine_page(&ns, 11, &host, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(!topo.can_evict_fine_page(&ns, 12, &dcp0, false, TierEvictionPolicy::PrefixTailOnly));
        assert!(topo.can_evict_fine_page(&ns, 14, &dcp0, false, TierEvictionPolicy::PrefixTailOnly));
    }

    #[test]
    fn multinode_dp_master_collects_remote_sibling_dcp_tail_victims_in_postorder() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let node_a_dcp0 = Location {
            endpoint: "node-a:4000".into(),
            epoch: 1,
            pool: "gpu_dcp0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let node_b_dcp1 = Location {
            endpoint: "node-b:4000".into(),
            epoch: 2,
            pool: "gpu_dcp1".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let host = loc("node-a-host", StorageMedium::Host { numa: None, pinned: true });

        topo.register_sequence(&ns, &[10, 11, 12, 13, 14, 15, 16, 17]);
        topo.mark_resident_batch(&ns, &[10, 12, 14, 16], &node_a_dcp0);
        topo.mark_resident_batch(&ns, &[11, 13, 15, 17], &node_b_dcp1);

        // Node A cannot unilaterally delete unbacked P16 while Node B holds child P17.
        assert!(!topo.can_evict_fine_page(&ns, 16, &node_a_dcp0, false, TierEvictionPolicy::PrefixTailOnly));
        // DP Master discovers sibling victim (17, node_b_dcp1) to retire in lockstep first!
        let victims = topo
            .collect_sibling_tail_victims(&ns, 16, &node_a_dcp0, &[node_b_dcp1.clone()], 8)
            .expect("sibling victim");
        assert_eq!(victims, vec![(17, node_b_dcp1.clone())]);

        // After DP Master retires P17 on Node B, P16 on Node A becomes a clean unbacked leaf!
        topo.mark_evicted_batch(&ns, &[17], &node_b_dcp1);
        assert!(topo.can_evict_fine_page(&ns, 16, &node_a_dcp0, false, TierEvictionPolicy::PrefixTailOnly));
        topo.mark_evicted_batch(&ns, &[16], &node_a_dcp0);

        // If a non-sibling tier (Host) holds a descendant of P14 (e.g. P15 on Host),
        // sibling cascade MUST refuse so Host union closure is never violated!
        topo.mark_resident_batch(&ns, &[15], &host);
        assert!(topo
            .collect_sibling_tail_victims(&ns, 14, &node_a_dcp0, &[node_b_dcp1], 8)
            .is_none());
    }

    #[test]
    fn collect_union_tail_victims_resolves_inverted_hot_parent_cold_tail_in_postorder() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r1".into(), "s1".into());
        let gpu = loc("gpu0", StorageMedium::Device { device: 0 });
        let host = loc("host0", StorageMedium::Host { numa: None, pinned: true });

        // Macro block [1..=4] on GPU, tail [5, 6] offloaded+retired to Host (inverted hierarchy).
        topo.register_sequence(&ns, &[1, 2, 3, 4, 5, 6]);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4], &gpu);
        topo.mark_resident_batch(&ns, &[5, 6], &host);

        assert!(!topo.can_evict_macro_block(
            &ns,
            &[1, 2, 3, 4],
            &[1, 2, 3, 4],
            &gpu,
            false,
            TierEvictionPolicy::PrefixTailOnly,
        ));
        let victims = topo
            .collect_union_tail_victims_for_set(&ns, &[1, 2, 3, 4], &[1, 2, 3, 4], &gpu, 32)
            .expect("inverted cold tail victims");
        assert_eq!(victims, vec![(6, host.clone()), (5, host.clone())]);
        for (pid, loc) in victims {
            topo.mark_evicted_batch(&ns, &[pid], &loc);
        }
        assert!(topo.can_evict_macro_block(
            &ns,
            &[1, 2, 3, 4],
            &[1, 2, 3, 4],
            &gpu,
            false,
            TierEvictionPolicy::PrefixTailOnly,
        ));
    }

    #[test]
    fn backed_under_unbacked_tail_peels_backed_chain_without_breaking_backed_order() {
        let topo = PrefixTopology::default();
        let ns = PrefixNamespace::new("kv".into(), "r".into(), "s".into());
        let gpu = loc("gpu", StorageMedium::Device { device: 0 });
        let host = loc("host", StorageMedium::Host { numa: None, pinned: false });

        // Prompt A: [1, 2, 3] backed on gpu+host, unbacked suffix tail [4] on gpu only.
        // Shared branch Prompt B off [1]: [5] backed on gpu+host.
        topo.register_sequence(&ns, &[1, 2, 3, 4]);
        topo.register_sequence(&ns, &[1, 5]);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 4, 5], &gpu);
        topo.mark_resident_batch(&ns, &[1, 2, 3, 5], &host);

        // Strict PrefixTailOnly blocks 3 because unbacked 4 is on gpu.
        assert!(!topo.can_evict_fine_page(&ns, 3, &gpu, true, TierEvictionPolicy::PrefixTailOnly));
        // Under backed-under-unbacked fallback:
        // - 4 is unbacked -> false
        // - 3 has only unbacked child 4 -> true
        // - 2 has backed child 3 -> false (strict tail-to-head order preserved!)
        assert!(!topo.can_evict_backed_under_unbacked_children(&ns, 4, &gpu));
        assert!(topo.can_evict_backed_under_unbacked_children(&ns, 3, &gpu));
        assert!(!topo.can_evict_backed_under_unbacked_children(&ns, 2, &gpu));
        assert!(!topo.can_evict_backed_under_unbacked_children(&ns, 1, &gpu));
        // Peeling from 3 peels [3, 2] and stops before shared root 1 (which still has backed branch 5).
        assert_eq!(topo.peel_backed_tail_chain_under_unbacked_children(&ns, 3, &gpu, 8), vec![3, 2]);

        // Once 5 is evicted from gpu, peeling from 3 peels the entire backed chain [3, 2, 1].
        topo.mark_evicted_batch(&ns, &[5], &gpu);
        assert_eq!(topo.peel_backed_tail_chain_under_unbacked_children(&ns, 3, &gpu, 8), vec![3, 2, 1]);
    }
}
