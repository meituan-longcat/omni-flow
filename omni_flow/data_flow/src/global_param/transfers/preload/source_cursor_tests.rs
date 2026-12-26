use super::*;
impl Mailbox {
    fn push_clone_reference(&self,notice:Notice) {
        if !self.subscription {return;}
        if matches!(&notice,Notice::Sequence(SequenceNotice {session,..}) if session!=&self.session) {return;}
        let mut state=self.state.lock();
        state.notified_at=Instant::now();
        if state.error.is_some() {return;}
        let version=match &notice {Notice::Sequence(SequenceNotice {parameter,version,..})=>Some((parameter.clone(),*version)),_=>None};
        if version.as_ref().is_some_and(|(parameter,version)|state.versions.get(parameter).is_some_and(|old|old>=version)) {return;}
        let mut cursors=state.cursors.clone();
        let (mut pages,mut sequence)=notice.pages(&mut cursors);
        let added=version.as_ref().filter(|(parameter,_)|!state.versions.contains_key(parameter));
        let version_bytes=state.versions.keys().map(|key|key.capacity()+128).sum::<usize>()
            +added.map_or(0,|(parameter,_)|parameter.capacity()+128);
        if cursors.len()>4096 || state.versions.len()+usize::from(added.is_some())>4096
            || cursors.keys().map(|key|key.capacity()+128).sum::<usize>()+version_bytes>self.max_bytes/8 {
            state.error=Some("preload stream cursor metadata budget".into());return;
        }
        pages.retain(|p|p.revision.as_ref()==self.target.revision.as_str() && self.target.parameters.iter().any(|name|name.as_str()==p.parameter.as_ref()));
        sequence.retain(|(_,_,p)|p.revision.as_ref()==self.target.revision.as_str() && self.target.parameters.iter().any(|name|name.as_str()==p.parameter.as_ref()));
        if matches!(&notice,Notice::Batch(_)) {
            if let Err(error)=check_producer_proofs(std::slice::from_ref(&notice)) {state.error=Some(error.to_string());return;}
            pages.sort_unstable();pages.dedup();
            // A batch is one immutable command, including empty contributions.
            // Charge retained proofs, not just selected/deduplicated pages.
            let bytes=notice.producers().map(|proof|128+proof.rows.iter().map(|(page,_,_)|page_bytes(page).saturating_mul(16)).sum::<usize>()).sum::<usize>();
            let pending_bytes=state.pending.as_ref().map_or(0,|queued|queued.bytes)+state.batches.iter().map(|queued|queued.bytes).sum::<usize>();
            if state.batches.len()>=1024 || pending_bytes.saturating_add(bytes)>self.max_bytes {
                state.error=Some("preload publication batch metadata budget".into());return;
            }
            state.batches.push_back(Queued {pages,sequence:Default::default(),proofs:vec![notice],bytes});
            return;
        }
        if pages.is_empty() && sequence.is_empty() && version.is_none() {return;}
        pages.sort_unstable();
        pages.dedup();
        let batch_bytes=state.batches.iter().map(|queued|queued.bytes).sum::<usize>();
        let queued=state.pending.get_or_insert_with(||Queued {pages:vec![],sequence:Default::default(),proofs:vec![],bytes:0});
        if version.is_some() {
            // Replace only not-yet-sent stream positions. A superseded tail
            // must not be dispatched later after its staged source retires.
            queued.sequence.retain(|(stream,index),_|cursors.get(stream).is_some_and(|(count,_)|index<count));
            for (stream,index,page) in sequence {queued.sequence.insert((stream,index),page);}
        }
        queued.pages.extend(pages);
        // Repeated publication/prefix notices may describe the same page.
        // Keep one desired descriptor while retaining every producer proof
        // below until the receiver acknowledges actual readiness.
        queued.pages.sort_unstable();
        queued.pages.dedup();
        let bytes=queued.pages.iter().chain(queued.sequence.values()).map(page_bytes).sum::<usize>().saturating_mul(16);
        // The original job's pending payload, not an unbounded publication
        // queue. Overflow is an explicit failed intent; it cannot lose a page.
        if bytes.saturating_add(batch_bytes)>self.max_bytes {
            state.error=Some(format!("preload source pending metadata budget: estimated={bytes} limit={} pages={} sequence={}",
                self.max_bytes,queued.pages.len(),queued.sequence.len()));return;
        }
        queued.bytes=bytes;
        // Native producers retain the actual canonical source leases. A sequence
        // receipt carries immutable metadata, not a physical lease; retaining
        // its full manifest per increment would defeat bounded continuation.
        // The receiver independently acquires exact published source leases.
        if matches!(notice,Notice::Produced(_)) {queued.proofs.push(notice);}
        state.cursors=cursors;if let Some((parameter,version))=version {state.versions.insert(parameter,version);}
    }
}
fn mailbox(count:usize,max_bytes:usize)->Mailbox {
    let mut cursors=std::collections::BTreeMap::new();
    for i in 0..count {let mut key=String::with_capacity(256);key.push_str(&format!("stream-{i}"));cursors.insert(key,(17,16));}
    Mailbox {subscription:true,target:PreloadTarget {placement:Default::default(),direction:Default::default(),role:"reader".into(),endpoint:"local".into(),parameters:vec!["kv".into()],revision:"v1".into()},
        session:"s".into(),max_bytes,state:Mutex::new(MailboxState {notified_at:Instant::now(),batches:Default::default(),pending:None,flight_active:false,error:None,cursors,versions:Default::default(),compact_prefixes:Vec::new()})}
}
fn prefix()->Notice {Notice::Prefix(Arc::new(vec![PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:7}]))}
fn assert_same(a:&Mailbox,b:&Mailbox) {
    let a=a.state.lock();let b=b.state.lock();
    assert_eq!(a.error,b.error);assert_eq!(a.cursors,b.cursors);assert_eq!(a.versions,b.versions);
    assert_eq!(a.batches.len(),b.batches.len());
    assert_eq!(a.pending.as_ref().map(|q|(&q.pages,&q.sequence,q.bytes,q.proofs.len())),b.pending.as_ref().map(|q|(&q.pages,&q.sequence,q.bytes,q.proofs.len())));
}
#[test]
fn nonsequence_cursor_projection_preserves_budget_and_pending() {
    for count in [0,64,1024,4096,4097] {
        let cursor_bytes=(0..count).map(|i|format!("stream-{i}").len()+128).sum::<usize>();
        for budget in [0,cursor_bytes.saturating_mul(8),cursor_bytes.saturating_mul(8).saturating_sub(1),1<<24] {
            let old=mailbox(count,budget);let new=mailbox(count,budget);
            for _ in 0..3 {old.push_clone_reference(prefix());new.push(prefix());assert_same(&old,&new);}
            // Empty and foreign-page notifications must still run cursor budget checks.
            old.push_clone_reference(Notice::Prefix(Arc::new(vec![])));new.push(Notice::Prefix(Arc::new(vec![])));assert_same(&old,&new);
        }
    }
}
#[test]
#[ignore="original mailbox push CPU A/B; no network IO or lock-wait claim"]
fn nonsequence_cursor_clone_local_cost() {
    use std::hint::black_box;
    fn cpu_ns()->u128 {
        let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
        assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
        t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128
    }
    for count in [0,64,1024,4096] {
        let old=mailbox(count,1<<24);let new=mailbox(count,1<<24);let notice=prefix();
        for round in 0..6 {for candidate in if round%2==0 {[false,true]}else{[true,false]} {
            let target=if candidate {&new}else{&old};let started=Instant::now();let cpu=cpu_ns();
            for _ in 0..1000 {
                let notice=black_box(&notice).clone();
                if candidate {black_box(target).push(notice);}else{black_box(target).push_clone_reference(notice);}
            }
            println!("preload_cursor count={count} round={round} candidate={candidate} wall_ns={} cpu_ns={}",started.elapsed().as_nanos()/1000,(cpu_ns()-cpu)/1000);
            assert!(target.state.lock().error.is_none());
        }assert_same(&old,&new);}
    }
}
    fn notice(version:u64,ids:&[u64])->Notice {
        struct Pages(Vec<PageIdentity>);
        impl crate::global_param::metadata::subscriptions::PageStream for Pages {
            fn len(&self)->usize {self.0.len()}
            fn page(&self,index:usize)->&PageIdentity {&self.0[index]}
        }
        impl crate::global_param::metadata::subscriptions::PageSequence for Pages {
            fn visit(&self,visitor:&mut dyn FnMut(&str,&str,&dyn crate::global_param::metadata::subscriptions::PageStream)) {visitor("data","stream",self);}
        }
        let pages=ids.iter().map(|id|PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s".into(),component:"k".into(),page_id:*id}).collect();
        Notice::Sequence(SequenceNotice {parameter:"sequence".into(),session:"s".into(),version,data:Arc::new(Pages(pages))})
    }
#[test]
fn cursor_projection_interleaves_sequences_without_changing_commit() {
    for budget in [1024,1<<24] {
        let old=mailbox(64,budget);let new=mailbox(64,budget);
        for event in [notice(1,&[0,1,2]),prefix(),notice(2,&[0,1,3]),notice(1,&[99]),prefix(),notice(3,&[0]),notice(4,&[])] {
            old.push_clone_reference(event.clone());new.push(event);assert_same(&old,&new);
        }
    }
}
