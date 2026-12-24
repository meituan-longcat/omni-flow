//! Request-local source discovery descriptors. This ordered index is not a
//! replica directory: rows confer no Ready state or resource ownership. Physical
//! proofs remain in ReplicaStore/GlobalRequestRefs and the caller's lease owner.
use super::{metadata::redis::PublishedReplica, replicas::PageIdentity};

/// One identity index preserves discovery order and carries both per-target
/// context and source hints, avoiding independent position/source maps.
pub(crate) type DiscoveryRows<T = ()> = indexmap::IndexMap<PageIdentity, DiscoveryRow<T>>;

#[derive(Default)]
pub(crate) struct DiscoveryRow<T> {
    pub targets: T,
    pub sources: Vec<PublishedReplica>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    fn page(id:u64,component:usize)->PageIdentity {
        PageIdentity {parameter:"resource".into(),revision:"revision".into(),schema:"schema".into(),
            component:format!("component-{component}").into(),page_id:id}
    }
    fn source(page:&PageIdentity)->PublishedReplica {
        PublishedReplica {id:format!("source-{}",page.page_id).into(),provider:"provider".into(),epoch:"1".into(),
            layout:format!("layout-{}",page.page_id%2),generation:"1".into(),slot:page.page_id.to_string(),bytes:"64".into(),state:"ready".into()}
    }
    // Reproduce the replaced KV descriptor stages only. This deliberately does
    // not assert that an immutable hint is a Ready replica or owns any IO.
    fn original(input:&[PageIdentity])->Vec<(PageIdentity,Vec<PublishedReplica>)> {
        let mut identities=Vec::new();let mut positions=HashMap::new();
        for page in input {if !positions.contains_key(page) {positions.insert(page.clone(),identities.len());identities.push(page.clone());}}
        let mut local_rows=HashMap::new();
        for page in &identities {local_rows.insert(page.clone(),if page.page_id%3==0 {vec![]}else{vec![source(page)]});}
        let rows=identities.iter().map(|page|local_rows.remove(page).unwrap_or_default()).collect::<Vec<_>>();
        input.iter().map(|page|(page.clone(),rows[positions[page]].clone())).collect()
    }
    fn candidate(input:&[PageIdentity])->Vec<(PageIdentity,Vec<PublishedReplica>)> {
        let mut rows=DiscoveryRows::<()>::new();
        for page in input {rows.entry(page.clone()).or_default();}
        for (page,row) in &mut rows {row.sources=if page.page_id%3==0 {vec![]}else{vec![source(page)]};}
        input.iter().map(|page|(page.clone(),rows[page].sources.clone())).collect()
    }
    #[test]
    fn ordered_discovery_preserves_repeated_missing_and_layout_descriptors() {
        for width in [1,2,8,27] {for count in [1,7,33] {
            let input=(0..count).flat_map(|id|(0..width).map(move |component|page((id%11) as u64,component))).collect::<Vec<_>>();
            assert_eq!(candidate(&input),original(&input));
        }}
        let mut rows=DiscoveryRows::<Vec<usize>>::new();
        for (identity,target) in [(page(7,0),1),(page(2,1),2),(page(7,0),3)] {
            rows.entry(identity).or_default().targets.push(target);
        }
        assert_eq!(rows.keys().cloned().collect::<Vec<_>>(),vec![page(7,0),page(2,1)]);
        assert_eq!(rows[&page(7,0)].targets,vec![1,3]);
        assert!(rows[&page(2,1)].sources.is_empty());
    }
    #[test]
    fn discovery_preserves_local_duplicate_rows_and_remote_identity_merge() {
        let identity=page(7,0);let missing=page(8,1);let mut local=source(&identity);
        local.id="same-provider-slot".into();local.layout="local-layout".into();
        let mut conflicting=local.clone();conflicting.layout="changed-remote-layout".into();
        let mut alternate=local.clone();alternate.id="alternate-provider".into();alternate.layout="other-layout".into();
        let mut rows=DiscoveryRows::<Vec<&str>>::new();
        for (id,target) in [(identity.clone(),"layout-a"),(missing.clone(),"layout-b"),(identity.clone(),"layout-c"),(identity.clone(),"layout-a")] {
            rows.entry(id).or_default().targets.push(target);
        }
        // Repeated pinned local proofs preserve their order and multiplicity.
        rows.get_mut(&identity).unwrap().sources.extend([local.clone(),local.clone()]);
        let mut original=vec![local.clone(),local.clone()];
        for row in [conflicting,alternate.clone(),alternate.clone()] {
            if !original.iter().any(|existing|existing.id==row.id) {original.push(row.clone());}
            let sources=&mut rows.get_mut(&identity).unwrap().sources;
            if !sources.iter().any(|existing|existing.id==row.id) {sources.push(row);}
        }
        assert_eq!(rows[&identity].sources,original);
        assert_eq!(rows[&identity].sources,vec![local.clone(),local,alternate]);
        assert_eq!(rows[&identity].targets,vec!["layout-a","layout-c","layout-a"]);
        assert!(rows[&missing].sources.is_empty());
        assert_eq!(rows.keys().collect::<Vec<_>>(),vec![&identity,&missing]);
    }
    #[test]
    #[ignore="descriptor index construction/selection only; not IO, pin, lock or end-to-end evidence"]
    fn discovery_descriptor_index_local_cost() {
        let concurrency=std::env::var("DISCOVERY_INDEX_CONCURRENCY").ok().map(|s|s.parse::<usize>().unwrap()).unwrap_or(1);
        assert!([1,8,64].contains(&concurrency));
        for (width,count) in [(2,128),(8,32),(27,9)] {for round in 0..7 {
            let measure=|new:bool| {
                let ready=std::sync::Arc::new(std::sync::Barrier::new(concurrency+1));
                let start=std::sync::Arc::new(std::sync::Barrier::new(concurrency+1));
                let threads=(0..concurrency).map(|_| {let ready=ready.clone();let start=start.clone();std::thread::spawn(move|| {
                    let input=(0..count).flat_map(|id|(0..width).map(move|component|page((id%61) as u64,component))).collect::<Vec<_>>();
                    assert_eq!(candidate(&input),original(&input));ready.wait();start.wait();
                    let cpu=crate::util::thread_cpu_ns();
                    for _ in 0..64 {std::hint::black_box(if new {candidate(std::hint::black_box(&input))}else{original(std::hint::black_box(&input))});}
                    crate::util::thread_cpu_ns()-cpu
                })}).collect::<Vec<_>>();
                ready.wait();let began=std::time::Instant::now();start.wait();
                let cpu:u64=threads.into_iter().map(|thread|thread.join().unwrap()).sum();
                (began.elapsed().as_secs_f64()*1000./64.,cpu as f64/1e6/(64*concurrency) as f64)
            };
            let (old,new)=if round%2==0 {(measure(false),measure(true))}else{let new=measure(true);(measure(false),new)};
            eprintln!("discovery_index concurrency={concurrency} width={width} count={count} round={round} old_wall_ms={:.6} new_wall_ms={:.6} old_cpu_ms={:.6} new_cpu_ms={:.6}",old.0,new.0,old.1,new.1);
        }}
    }
}
