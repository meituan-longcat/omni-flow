//! Sealed producer dependencies over the existing job table. Producer nodes
//! cover future submissions; validate the combined graph atomically on admission.
//! No extra executor, result cache, polling timer or hardware-fence implication.
use super::*;

#[derive(Clone,Copy,Eq,PartialEq,Ord,PartialOrd)]
enum Node {Job(u64),Producer(usize)}

pub(in crate::global_param::transfers) fn validate(state:&State,owner:OwnerToken,request:u64,
    producer:Option<ProducerBatch>,work:&[Pending])->Result<()> {
    let record=state.owners[&owner.id].requests.get(&request);
    let Some(record)=record.filter(|r|r.producers.is_some()) else {
        debug_assert!(work.iter().all(|p|p.frontier.is_empty()));return Ok(());
    };
    for item in work {
        for token in &item.frontier {
            if token.owner!=owner || token.request!=request {
                return Err(DataFlowError::Stale("publication frontier request".into()));
            }
            registry(record,*token)?;
        }
    }
    // Normal chunk-only submissions retain the cheap backward-edge path.
    if work.iter().all(|p|p.frontier.is_empty()) && record.operations.values().all(|entry|
        state.jobs[&entry.job].pending.as_ref().is_none_or(|p|p.frontier.is_empty())) {return Ok(());}
    // At most 256 job + 64 producer nodes per request. Include ordinary copy
    // edges too: a later producer may depend on a copy that waits for its consumer.
    let mut graph:BTreeMap<Node,Vec<Node>>=BTreeMap::new();
    let edges=|pending:&Pending|pending.after.iter().copied().map(Node::Job)
        .chain(pending.frontier.iter().map(|p|Node::Producer(p.index()))).collect();
    for entry in record.operations.values() {
        if let Some(pending)=&state.jobs[&entry.job].pending {
            graph.insert(Node::Job(entry.job),edges(pending));
        }
    }
    for (index,item) in work.iter().enumerate() {
        let job=state.next.checked_add(index as u64).ok_or_else(||DataFlowError::Exhausted("job sequence".into()))?;
        graph.insert(Node::Job(job),edges(item));
    }
    for (index,lane) in record.producers.as_ref().unwrap().lanes.iter().enumerate() {
        let mut jobs:Vec<_>=lane.operations.iter().map(|op|Node::Job(record.operations[op].job)).collect();
        if producer.is_some_and(|p|p.token.index()==index) {
            jobs.extend((0..work.len()).map(|offset|Node::Job(state.next+offset as u64)));
        }
        graph.insert(Node::Producer(index),jobs);
    }
    let mut visiting=BTreeSet::new();let mut done=BTreeSet::new();
    for &node in graph.keys() {
        if !visit(node,&graph,&mut visiting,&mut done) {
            return Err(DataFlowError::Invalid("publication dependency cycle".into()));
        }
    }
    Ok(())
}

fn visit(node:Node,graph:&BTreeMap<Node,Vec<Node>>,visiting:&mut BTreeSet<Node>,done:&mut BTreeSet<Node>)->bool {
    if done.contains(&node) {return true;}
    if !visiting.insert(node) {return false;}
    if let Some(edges)=graph.get(&node) {
        for &next in edges {if !visit(next,graph,visiting,done) {return false;}}
    }
    visiting.remove(&node);done.insert(node);true
}

/// Failure is visible even before seal. Empty producers become ready only at
/// explicit seal(0). Original jobs remain retained until the request drains.
pub(in crate::global_param::transfers) fn dependency_jobs(state:&State,frontier:&[ProducerToken])->Vec<u64> {
    frontier.iter().flat_map(|token| {
        let record=&state.owners[&token.owner.id].requests[&token.request];
        record.producers.as_ref().unwrap().lanes[token.index()].operations.iter().map(|operation|record.operations[operation].job)
    }).collect()
}

pub(in crate::global_param::transfers) fn resolve(state:&State,frontier:&[ProducerToken])->(bool,Option<u64>) {
    let mut ready=true;
    for token in frontier {
        let record=&state.owners[&token.owner.id].requests[&token.request];
        let lane=&record.producers.as_ref().unwrap().lanes[token.index()];
        ready &= lane.sealed;
        for operation in &lane.operations {
            let job=record.operations[operation].job;
            match state.jobs[&job].progress() {
                Progress::Committed=>{},
                Progress::Failed|Progress::Cancelled|Progress::Quarantined=>return (false,Some(job)),
                _=>ready=false}
        }
    }
    (ready,None)
}
