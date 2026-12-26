//! The canonical directory groups physical components under one logical page.
//! It owns no additional reference counts, phases, or allocation authorities.
use super::*;
use std::ops::Bound::{Excluded, Included, Unbounded};

type ParameterKey = (Arc<str>, Arc<str>, Arc<str>);
// Component cardinality is layout geometry, independent of model identity.
// Keep a sole canonical handle inline; additional components retain the same
// lexicographic tree used by bounded directory continuations.
#[derive(Default)]
enum Components {
    #[default] Empty,
    One(Arc<str>,PageHandle),
    Many(BTreeMap<Arc<str>,PageHandle>)}
impl Components {
    fn get(&self,key:&Arc<str>)->Option<&PageHandle> {match self {
        Self::Empty=>None,Self::One(name,handle)=>(name==key).then_some(handle),Self::Many(rows)=>rows.get(key)}}
    fn after<'a>(&'a self,after:Option<&'a Arc<str>>)->impl Iterator<Item=(&'a Arc<str>,&'a PageHandle)> {
        let one=match self {Self::One(name,handle)=>Some((name,handle)),_=>None};
        let many=match self {Self::Many(rows)=>Some(rows),_=>None};
        one.into_iter().filter(move |(name,_)|after.is_none_or(|last|*name>last))
            .chain(many.into_iter().flat_map(move |rows|rows.range::<Arc<str>,_>((after.map_or(Unbounded,Excluded),Unbounded))))
    }
    fn retain(&mut self,mut keep:impl FnMut(&Arc<str>,&PageHandle)->bool) {
        match self {
            Self::Empty=>(),
            Self::One(name,handle)=>{if !keep(name,handle) {*self=Self::Empty;}},
            Self::Many(rows)=>rows.retain(|name,handle|keep(name,handle))}
    }
    fn is_empty(&self)->bool {match self {Self::Empty=>true,Self::One(..)=>false,Self::Many(rows)=>rows.is_empty()}}
}
#[derive(Default)]
pub(super) struct PageDirectory {
    parameters: BTreeMap<ParameterKey, BTreeMap<u64, Components>>}
fn parameter(id: &PageIdentity) -> ParameterKey {
    (id.parameter.clone(), id.revision.clone(), id.schema.clone())
}
pub(super) fn page_shard(id: u64, count: usize) -> usize {
    // SplitMix64 avalanche mixer: uniform across power-of-two and prime shard counts
    // without SipHash per-page overhead.
    let mut x = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) as usize) % count
}
fn component(components:&mut Components,id:&PageIdentity,authority:&Arc<()>,events:&Option<Arc<crate::memory::CapacityEvents>>)->PageHandle {
    if let Some(handle)=components.get(&id.component) {return handle.clone();}
    let handle=Arc::new(PageCell {identity:id.clone(),state:Mutex::default(),authority:authority.clone(),protection_count:std::sync::atomic::AtomicU32::new(0),has_removing:std::sync::atomic::AtomicBool::new(false),events:events.clone(),revision:std::sync::OnceLock::new()});
    match components {
        Components::Empty=>*components=Components::One(id.component.clone(),handle.clone()),
        Components::One(..)=>{
            let Components::One(name,original)=std::mem::take(components) else {unreachable!()};
            *components=Components::Many(BTreeMap::from([(name,original),(id.component.clone(),handle.clone())]));
        },
        Components::Many(rows)=>{rows.insert(id.component.clone(),handle.clone());}}
    handle
}

impl PageDirectory {
    pub(super) fn get(&mut self, id: &PageIdentity, create: bool, authority: &Arc<()>, events: &Option<Arc<crate::memory::CapacityEvents>>) -> Result<PageHandle> {
        let key = parameter(id);
        if create {
            Ok(component(self.parameters.entry(key).or_default().entry(id.page_id).or_default(),id,authority,events))
        } else {
            self.parameters.get(&key).and_then(|pages| pages.get(&id.page_id))
                .and_then(|components| components.get(&id.component)).cloned()
                .ok_or_else(|| DataFlowError::NotFound("logical page".into()))
        }
    }
    /// Reuse the parent lookup for adjacent components of a logical page.
    /// The caller bounds each locked batch and restores original input order.
    fn create_batch(&mut self,rows:&[(usize,&PageIdentity)],output:&mut [Option<PageHandle>],authority:&Arc<()>,events:&Option<Arc<crate::memory::CapacityEvents>>) {
        for group in rows.chunk_by(|(_,a),(_,b)|
            a.page_id==b.page_id && a.parameter==b.parameter && a.revision==b.revision && a.schema==b.schema) {
            let id=group[0].1;
            let components=self.parameters.entry(parameter(id)).or_default().entry(id.page_id).or_default();
            for (position,id) in group {output[*position]=Some(component(components,id,authority,events));}
        }
    }
    /// Address lookup only: missing or invalid future inputs are not installed
    /// or validated ahead of the caller's ordered, fallible operation.
    fn find_batch(&self,rows:&[(usize,&PageIdentity)],output:&mut [Option<PageHandle>]) {
        for group in rows.chunk_by(|(_,a),(_,b)|
            a.page_id==b.page_id && a.parameter==b.parameter && a.revision==b.revision && a.schema==b.schema) {
            let id=group[0].1;
            if let Some(components)=self.parameters.get(&parameter(id)).and_then(|pages|pages.get(&id.page_id)) {
                for (position,id) in group {output[*position]=components.get(&id.component).cloned();}
            }
        }
    }
    /// Resolve all components of one logical page in a single directory lock
    /// and single `(parameter, revision, schema) -> page_id` lookup.
    pub(super) fn find_column(&self, templates: &[(PageIdentity, ReplicaKey)], page_id: u64) -> Option<Vec<PageHandle>> {
        let first = &templates.first()?.0;
        let key = parameter(first);
        let pages = self.parameters.get(&key)?;
        let components = pages.get(&page_id)?;
        let mut handles = Vec::with_capacity(templates.len());
        for (template, _) in templates {
            if template.parameter != first.parameter || template.revision != first.revision || template.schema != first.schema {
                let other_key = parameter(template);
                let handle = self.parameters.get(&other_key)
                    .and_then(|p| p.get(&page_id))
                    .and_then(|c| c.get(&template.component))?;
                handles.push(handle.clone());
            } else {
                handles.push(components.get(&template.component)?.clone());
            }
        }
        Some(handles)
    }
    /// Seek at every level. A bounded continuation never scans the prefix again.
    pub(super) fn after(&self, after: Option<&PageIndexKey>, limit: usize) -> Vec<(PageIndexKey, PageHandle)> {
        let start = after.map(|key| parameter(&key.0));
        let mut rows = Vec::new();
        if limit == 0 { return rows; }
        for (param, pages) in self.parameters.range((start.as_ref().map_or(Unbounded, Included), Unbounded)) {
            let cursor = after.filter(|_| start.as_ref() == Some(param));
            for (id, components) in pages.range((cursor.map_or(Unbounded, |key| Included(key.0.page_id)), Unbounded)) {
                let component = cursor.filter(|key| key.0.page_id == *id).map(|key| &key.0.component);
                for (name, handle) in components.after(component) {
                    rows.push((PageIndexKey(PageIdentity { parameter: param.0.clone(), revision: param.1.clone(),
                        schema: param.2.clone(), page_id: *id, component: name.clone() }), handle.clone()));
                    if rows.len() == limit { return rows; }
                }
            }
        }
        rows
    }
    pub(super) fn collect_empty(&mut self) -> usize {
        let mut removed = 0;
        self.parameters.retain(|_, pages| {
            pages.retain(|_, components| {
                components.retain(|_, handle| {
                    let keep = Arc::strong_count(handle) != 1 || !handle.lock().replicas.is_empty();
                    if !keep { removed += 1; }
                    keep
                });
                !components.is_empty()
            });
            !pages.is_empty()
        });
        removed
    }
}

impl ReplicaStore {
    /// Directory work only: no canonical page lock or slot reservation is held
    /// while a shard is locked. Returned original handles prevent directory ABA.
    pub(super) fn create_pages<'a>(&self,identities:impl ExactSizeIterator<Item=&'a PageIdentity>)->Result<Vec<PageHandle>> {
        let mut output=vec![None;identities.len()];
        let events=self.capacity_events();
        let mut shards=vec![Vec::new();self.pages.len()];
        for (position,id) in identities.enumerate() {
            id.validate()?;
            shards[page_shard(id.page_id,self.pages.len())].push((position,id));
        }
        for (directory,mut rows) in self.pages.iter().zip(shards) {
            // Component-major inputs share the same logical parents too. This
            // rearranges locators only; validation and returned order stay fixed.
            rows.sort_unstable_by_key(|(_,id)|id.page_id);
            for batch in rows.chunks(256) {
                directory.lock().create_batch(batch,&mut output,&self.authority,&events);
            }
        }
        Ok(output.into_iter().map(|handle|handle.expect("created page locator")).collect())
    }
    pub(super) fn find_existing_pages(&self,identities:&[PageIdentity])->Vec<Option<PageHandle>> {
        self.find_existing_page_refs(identities.iter())
    }
    pub(super) fn find_existing_page_refs<'a>(&self,identities:impl ExactSizeIterator<Item=&'a PageIdentity>)->Vec<Option<PageHandle>> {
        let len=identities.len();
        let mut output=vec![None;len];
        if len==0 {return output;}
        let mut shards=vec![Vec::new();self.pages.len()];
        for (position,id) in identities.enumerate() {
            shards[page_shard(id.page_id,self.pages.len())].push((position,id));
        }
        for (directory,mut rows) in self.pages.iter().zip(shards) {
            if rows.is_empty() {continue;}
            rows.sort_unstable_by_key(|(_,id)|id.page_id);
            for batch in rows.chunks(256) {directory.lock().find_batch(batch,&mut output);}
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn id(parameter: &str, page_id: u64, component: &str) -> PageIdentity {
        PageIdentity {parameter:parameter.into(),revision:"r".into(),schema:"s".into(),page_id,component:component.into()}
    }
    #[test]
    fn existing_batch_is_nonmutating_and_preserves_component_major_order() {
        for fields in [1,2,27] {
            let store=ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
            let mut ids=Vec::new();
            for field in 0..fields {for page in 0..80 {for namespace in ["a","b"] {
                let mut identity=id(namespace,page,&format!("field-{field}"));
                if page%2==0 {identity.revision="other".into();identity.schema="different".into();}
                ids.push(identity);
            }}}
            assert!(store.find_existing_pages(&ids).iter().all(Option::is_none));
            assert_eq!(store.collect_empty(),0);
            let original=store.create_pages(ids.iter()).unwrap();
            ids.reverse();ids.push(ids[0].clone());ids.push(id("",999,"invalid"));
            let found=store.find_existing_pages(&ids);
            for (identity,handle) in ids[..ids.len()-1].iter().zip(&found) {
                assert!(Arc::ptr_eq(handle.as_ref().unwrap(),&store.page(identity,false).unwrap()));
            }
            assert!(found.last().unwrap().is_none());
            assert_eq!(store.collect_empty(),0);
            drop(found);drop(original);assert_eq!(store.collect_empty(),160*fields);
        }
    }
    #[test]
    fn incremental_shard_collection_reclaims_all_empty_cells_across_wraps() {
        let store = ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
        let ids: Vec<_> = (0..128).map(|page| id("p", page, "c0")).collect();
        let handles = store.create_pages(ids.iter()).unwrap();
        drop(handles);
        let mut cursor = 0;
        let mut total_removed = 0;
        for _ in 0..32 {
            let (removed, next) = store.collect_empty_shards(cursor, 4);
            total_removed += removed;
            cursor = next;
            if cursor == 0 {
                break;
            }
        }
        assert_eq!(total_removed, ids.len());
        assert_eq!(store.collect_empty(), 0);
    }
    #[test]
    fn batched_creation_preserves_order_namespaces_and_original_handles() {
        let store=ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
        let mut ids=Vec::new();
        for parameter in ["a","b"] {for revision in ["r1","r2"] {for schema in ["s1","s2"] {
            for page in 0..40 {for component in ["a","b","c"] {
                let mut identity=id(parameter,page,component);identity.revision=revision.into();identity.schema=schema.into();ids.push(identity);
            }}
        }}}
        ids.reverse();ids.push(ids[5].clone());
        let handles=store.create_pages(ids.iter()).unwrap();
        for (identity,handle) in ids.iter().zip(&handles) {
            assert_eq!(&handle.identity,identity);
            assert!(Arc::ptr_eq(handle,&store.page(identity,false).unwrap()));
        }
        assert!(Arc::ptr_eq(&handles[5],handles.last().unwrap()));
        assert_eq!(store.collect_empty(),0);
        drop(handles);assert_eq!(store.collect_empty(),ids.len()-1);
        let bad=[id("valid",99,"a"),id("",99,"b")];
        assert!(store.create_pages(bad.iter()).is_err());
        assert!(store.page(&bad[0],false).is_err(),"invalid batch creates no directory entries");
    }
    #[test]
    fn concurrent_creation_and_collection_keep_one_original_locator() {
        let store=Arc::new(ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default())));
        let ids=Arc::new((0..64).flat_map(|page|(0..16).map(move |rank|id("p",page,&format!("field-{rank}")))).collect::<Vec<_>>());
        let start=Arc::new(std::sync::Barrier::new(9));
        let mut tasks=Vec::new();
        for worker in 0..8 {
            let store=store.clone();let ids=ids.clone();let start=start.clone();
            tasks.push(std::thread::spawn(move || {
                let mut input=ids.as_ref().clone();if worker%2==0 {input.reverse();}
                start.wait();let handles=store.create_pages(input.iter()).unwrap();
                for (identity,handle) in input.iter().zip(&handles) {assert!(Arc::ptr_eq(handle,&store.page(identity,false).unwrap()));}
                handles
            }));
        }
        start.wait();for _ in 0..64 {store.collect_empty();std::thread::yield_now();}
        let results=tasks.into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>();
        for handles in &results {for handle in handles {assert!(Arc::ptr_eq(handle,&store.page(&handle.identity,false).unwrap()));}}
        assert_eq!(store.collect_empty(),0);drop(results);assert_eq!(store.collect_empty(),ids.len());
    }
    #[test]
    fn logical_pages_group_components_but_preserve_distinct_physical_records() {
        let mut directory=PageDirectory::default();let authority=Arc::new(());
        let a=id("p",7,"a");let b=id("p",7,"b");
        let first=directory.get(&a,true,&authority,&None).unwrap();
        let second=directory.get(&b,true,&authority,&None).unwrap();
        assert!(!Arc::ptr_eq(&first,&second));
        assert!(Arc::ptr_eq(&first,&directory.get(&a,false,&authority,&None).unwrap()));
        assert_eq!(directory.parameters.len(),1);
        assert_eq!(directory.parameters.values().next().unwrap().len(),1);
        assert!(directory.get(&id("other",7,"a"),false,&authority,&None).is_err());
        assert_eq!(directory.collect_empty(),0,"live handles prevent removal");
        drop(first);assert_eq!(directory.collect_empty(),1);
        assert!(Arc::ptr_eq(&second,&directory.get(&b,false,&authority,&None).unwrap()));
        drop(second);assert_eq!(directory.collect_empty(),1);
        assert!(directory.parameters.is_empty());
    }
    #[test]
    fn bounded_cursor_crosses_components_pages_and_parameter_instances_without_skipping() {
        let mut directory=PageDirectory::default();let authority=Arc::new(());
        let mut expected=Vec::new();
        for parameter in ["a","b"] { for revision in ["r1","r2"] {
            for page in [0,1,256,u64::MAX] { for component in ["a","b","c"] {
                let mut identity=id(parameter,page,component);identity.revision=revision.into();
                directory.get(&identity,true,&authority,&None).unwrap();expected.push(PageIndexKey(identity));
            }}
        }}
        expected.sort();
        for limit in [1,2,5,256] {
            let mut actual=Vec::new();let mut after=None;
            loop {
                let rows=directory.after(after.as_ref(),limit);
                if rows.is_empty() {break;}
                assert!(rows.len()<=limit);after=rows.last().map(|row|row.0.clone());
                actual.extend(rows.into_iter().map(|row|row.0));
            }
            assert_eq!(actual,expected);
        }
        assert!(directory.after(None,0).is_empty());
    }
    #[test]
    fn existing_locator_reuses_frozen_policy_and_missing_reads_still_freeze() {
        let store=ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
        for recomputable in [false,true] {
            let name=if recomputable {"recomputable"} else {"durable"};let identity=id(name,1,"a");let original=store.page(&identity,true).unwrap();
            for _ in 0..8 {assert!(Arc::ptr_eq(&original,&store.page(&identity,false).unwrap()));}assert_eq!(store.collect_empty(),0);drop(original);assert_eq!(store.collect_empty(),1);
            assert!(matches!(store.page(&identity,false),Err(DataFlowError::NotFound(_))));let recreated=store.page(&identity,true).unwrap();assert_eq!(recreated.identity,identity);
            drop(recreated);assert_eq!(store.collect_empty(),1);
        }
        let unknown=id("unknown",7,"a");
        assert!(matches!(store.page(&unknown,false),Err(DataFlowError::NotFound(_))));
        let invalid=id("",7,"a");assert!(matches!(store.page(&invalid,false),Err(DataFlowError::Invalid(_))));
    }
    #[test]
    fn existing_locator_policy_readers_registration_and_collection_share_original_order() {
        let store=Arc::new(ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default())));let identity=id("p",1,"a");
        let original=store.page(&identity,true).unwrap();let start=std::sync::Barrier::new(9);
        std::thread::scope(|threads| {
            let mut tasks=Vec::new();
            for _ in 0..8 {let store=&store;let identity=&identity;let original=&original;let start=&start;
                tasks.push(threads.spawn(move || {start.wait();for _ in 0..256 {
                    assert!(Arc::ptr_eq(original,&store.page(identity,false).unwrap()));}}));}
            start.wait();for _ in 0..256 {assert_eq!(store.collect_empty(),0);std::thread::yield_now();}
            for task in tasks {task.join().unwrap();}
        });
        drop(original);assert_eq!(store.collect_empty(),1);
        // A completed unknown lookup linearizes default false before registration.
        let missing=id("missing",9,"a");let (tx,rx)=std::sync::mpsc::sync_channel(0);
        std::thread::scope(|threads| {
            threads.spawn(|| {assert!(matches!(store.page(&missing,false),Err(DataFlowError::NotFound(_))));tx.send(()).unwrap();});
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            });
    }
    #[test]
    #[ignore = "actual MM directory versus canonical Ready phase cost"]
    fn directory_ready_phase_local_cost() {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let store=ReplicaStore::new(transport.clone());let mut rows=Vec::new();
        for component in 0..27 {
            let component=format!("component-{component}");
            let key=ReplicaKey {layout:"layout".into(),location:Location {endpoint:"local".into(),epoch:1,pool:component.clone(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            transport.register_location(key.location.clone(),960,8).unwrap();
            for page_id in 0..960 {
                let identity=id("p",page_id,&component);
                drop(omni_native_runtime::task::block_on(store.initialize(&identity,&key,&[7;8])).unwrap());
                let handle=store.page(&identity,false).unwrap();rows.push((identity,key.clone(),handle));
            }
        }
        let concurrency=std::env::var("DIRECTORY_BENCH_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=128).contains(&concurrency));let iterations=if concurrency==1 {16} else {1};
        let modes=["policy","lookup","canonical_ready","full_ready"];
        for round in 0..7 {
            // Rotate order so no phase is always measured first or last.
            for offset in 0..modes.len() {
                let mode=modes[(offset+round)%modes.len()];let start=std::time::Instant::now();
                let barrier=std::sync::Barrier::new(concurrency);
                let (cpu,wall)=std::thread::scope(|threads| {
                    let mut tasks=Vec::new();
                    for _ in 0..concurrency {
                        let barrier=&barrier;let rows=&rows;let store=&store;
                        tasks.push(threads.spawn(move || {
                            barrier.wait();let start=std::time::Instant::now();let cpu=crate::util::thread_cpu_ns();let mut sum=0;
                            for _ in 0..iterations {for (identity,key,handle) in rows {
                                sum+=match mode {
                                    "lookup"=>{let handle=store.page(identity,false).unwrap();std::hint::black_box(handle);1},
                                    "canonical_ready"=>{
                                        let page=handle.lock();let entry=page.replicas.get(key).unwrap();
                                        assert_eq!(entry.phase(),ReplicaPhase::Ready);assert!(entry.publication_owner.is_none());
                                        std::hint::black_box(entry.allocation.as_ref().unwrap().bytes)
                                    },
                                    "full_ready"=>std::hint::black_box(store.ready_bytes(identity,key).unwrap()),
                                    _=>unreachable!()};
                            }}
                            assert_eq!(sum,rows.len()*iterations*if mode=="canonical_ready" || mode=="full_ready" {8} else {1});
                            ((crate::util::thread_cpu_ns()-cpu) as f64/1e6,start.elapsed().as_secs_f64()*1000.)
                        }));
                    }
                    tasks.into_iter().map(|task|task.join().unwrap()).fold((0.,0.),|(cpu,wall),(c,w)|(cpu+c,wall+w))
                });
                let operations=(concurrency*iterations) as f64;
                eprintln!("directory_ready_phase round={round} concurrency={concurrency} sources={} phase={mode} cpu_ms={:.6} task_wall_ms={:.6} amortized_wall_ms={:.6}",rows.len(),cpu/operations,wall/operations,start.elapsed().as_secs_f64()*1000./operations);
            }
        }
    }
}
