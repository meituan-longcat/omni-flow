//! Metadata projection of selected pages into ordered consumer streams.
//! Matching a route grants no read capability; SessionResources still performs
//! all canonical resolution, capacity accounting and Ready acquisition.
use super::SequencePageTarget;
use crate::global_param::{replicas::ReplicaKey, sessions::PageRef};
use std::collections::HashMap;

impl SequencePageTarget {
    /// Preserve the caller's stream order and the selection order within each
    /// stream. Routes use exact ReplicaKey equality, not layout compatibility.
    /// Several streams may select the same component/target; each receives all
    /// matching occurrences, including repeated page IDs. Stream validation
    /// remains with the existing resources installer.
    pub(crate) fn group_streams<'a>(
        pages: &[Self],
        routes: impl IntoIterator<Item = (String, &'a str, &'a ReplicaKey)>,
    ) -> Vec<(String, Vec<PageRef>)> {
        let mut routes = routes.into_iter();
        let Some(first) = routes.next() else {
            return Vec::new();
        };
        let Some(second) = routes.next() else {
            // A single query needs no routing index. Count actual items rather
            // than relying on an iterator's lower bound, and leave the stream
            // name/error contract with the same resources installer.
            let (name, component, target) = first;
            let refs = pages
                .iter()
                .filter(|page| page.target == *target && page.page.component.as_ref() == component)
                .map(|page| PageRef {
                    page: page.page.clone(),
                    replica: page.target.clone(),
                })
                .collect();
            return vec![(name, refs)];
        };
        let routes = std::iter::once(first)
            .chain(std::iter::once(second))
            .chain(routes);
        let route_list: Vec<(String, &str, &ReplicaKey)> = routes.collect();
        let width = route_list.len();
        let per_stream = pages.len().div_ceil(width.max(1));
        let mut streams = Vec::with_capacity(width);
        let mut destinations: HashMap<(&str, &ReplicaKey), Vec<usize>, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(width, ahash::RandomState::default());
        for (name, component, target) in &route_list {
            let ordinal = streams.len();
            streams.push((name.clone(), Vec::with_capacity(per_stream)));
            destinations
                .entry((*component, *target))
                .or_default()
                .push(ordinal);
        }
        let unique_routes = destinations.len() == width;
        if unique_routes && pages.len() % width == 0 {
            let mut stride_ok = true;
            for (idx, selected) in pages.iter().enumerate() {
                let ordinal = idx % width;
                let (_, component, target) = route_list[ordinal];
                if selected.page.component.as_ref() == component && selected.target == *target {
                    streams[ordinal].1.push(PageRef {
                        page: selected.page.clone(),
                        replica: selected.target.clone(),
                    });
                } else {
                    stride_ok = false;
                    for (_, refs) in &mut streams {
                        refs.clear();
                    }
                    break;
                }
            }
            if stride_ok {
                return streams;
            }
        }
        // HashMap iteration never determines stream or page order.
        for selected in pages {
            if let Some(ordinals) =
                destinations.get(&(selected.page.component.as_ref(), &selected.target))
            {
                for &ordinal in ordinals {
                    streams[ordinal].1.push(PageRef {
                        page: selected.page.clone(),
                        replica: selected.target.clone(),
                    });
                }
            }
        }
        streams
    }
}

#[cfg(test)]
#[path = "page_streams_tests.rs"]
mod tests;
