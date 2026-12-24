//! Immutable, bounded-fanout logical sequence index. Nodes are values owned by
//! session versions, not a second allocator, registry or physical page lease.
//! Append/truncate copy only the changed path. Encoded object identities remain
//! independent of request/producer and physical placement.
use crate::types::{DataFlowError,Result};
use serde::{Serialize,Deserialize};
use std::{sync::Arc,collections::BTreeMap};

const LEAF: usize = 128;
const FANOUT: usize = 32;
const MAX_LEVEL: u8 = 8;

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct ObjectRef {pub digest:String,pub count:u64,pub level:u8}
#[derive(Serialize,Deserialize)]
#[serde(tag="kind",deny_unknown_fields)]
enum Wire<T> {Leaf {values:Vec<T>},Branch {children:Vec<ObjectRef>}}
struct Node<T> {reference:ObjectRef,bytes:Arc<[u8]>,body:Body<T>}
enum Body<T> {Leaf(Vec<T>),Branch(Vec<Arc<Node<T>>>) }
/// A prepared object belongs to its caller's existing publication job. The
/// storage adapter must hold prepared objects until the head outcome is known.
#[derive(Clone)]
pub struct Object {pub reference:ObjectRef,pub bytes:Arc<[u8]>}
pub struct SequenceIndex<T> {root:Option<Arc<Node<T>>>}
impl<T> Clone for SequenceIndex<T> {fn clone(&self)->Self {Self {root:self.root.clone()}}}
impl<T> Default for SequenceIndex<T> {fn default()->Self {Self {root:None}}}
impl<T:Clone+Serialize> SequenceIndex<T> {
    pub fn len(&self)->u64 {self.root.as_ref().map_or(0,|r|r.reference.count)}
    pub fn is_empty(&self)->bool {self.root.is_none()}
    pub fn root(&self)->Option<&ObjectRef> {self.root.as_ref().map(|r|&r.reference)}
    fn node(body:Body<T>)->Result<Arc<Node<T>>> {
        let (count,level,bytes)=match &body {
            Body::Leaf(values)=>{
                if values.is_empty() || values.len()>LEAF {return Err(DataFlowError::Invalid("sequence leaf bounds".into()));}
                (values.len() as u64,0,serde_json::to_vec(&Wire::Leaf {values:values.clone()})?)
            },
            Body::Branch(children)=>{
                if children.is_empty() || children.len()>FANOUT {return Err(DataFlowError::Invalid("sequence branch bounds".into()));}
                let level=children[0].reference.level.checked_add(1).filter(|l|*l<=MAX_LEVEL).ok_or_else(||DataFlowError::Exhausted("sequence index depth".into()))?;
                if children.iter().any(|c|c.reference.level.checked_add(1)!=Some(level)) {return Err(DataFlowError::Invalid("sequence child level".into()));}
                let count=children.iter().try_fold(0u64,|n,c|n.checked_add(c.reference.count)).ok_or_else(||DataFlowError::Exhausted("sequence length".into()))?;
                let wire:Wire<T>=Wire::Branch {children:children.iter().map(|c|c.reference.clone()).collect()};
                (count,level,serde_json::to_vec(&wire)?)
            }};
        let mut hash=blake3::Hasher::new();hash.update(b"omni/session-index/v1\0");hash.update(&bytes);
        Ok(Arc::new(Node {reference:ObjectRef {digest:hash.finalize().to_hex().to_string(),count,level},bytes:bytes.into(),body}))
    }
    fn capacity(level:u8)->u64 {(LEAF as u64)*(FANOUT as u64).pow(level as u32)}
    fn singleton(level:u8,values:Vec<T>)->Result<Arc<Node<T>>> {
        if level==0 {Self::node(Body::Leaf(values))} else {Self::node(Body::Branch(vec![Self::singleton(level-1,values)?]))}
    }
    // A batch ends at a leaf boundary, so only one child path changes. Encode
    // that path once instead of constructing an unobservable version per row.
    fn append_node(node:&Arc<Node<T>>,batch:Vec<T>)->Result<Arc<Node<T>>> {
        match &node.body {
            Body::Leaf(values)=>{let mut values=values.clone();values.extend(batch);Self::node(Body::Leaf(values))},
            Body::Branch(children)=>{
                let mut children=children.clone();let last=children.last_mut().unwrap();
                if last.reference.count<Self::capacity(last.reference.level) {*last=Self::append_node(last,batch)?;}
                else {children.push(Self::singleton(node.reference.level-1,batch)?);}
                Self::node(Body::Branch(children))
            }}
    }
    /// Atomic to observers: an encoding/limit failure leaves the original root.
    pub fn append(&mut self,values:impl IntoIterator<Item=T>)->Result<()> {
        let mut root=self.root.clone();
        // Fuse preserves for-loop termination even for a non-fused iterator.
        let mut values=values.into_iter().fuse();
        loop {
            let available=LEAF-root.as_ref().map_or(0,|r|r.reference.count as usize%LEAF);
            let batch=values.by_ref().take(available).collect::<Vec<_>>();
            if batch.is_empty() {break;}
            root=Some(match root {
                None=>Self::singleton(0,batch)?,
                Some(node) if node.reference.count==Self::capacity(node.reference.level)=>{
                    if node.reference.level==MAX_LEVEL {return Err(DataFlowError::Exhausted("sequence index capacity".into()));}
                    let next=Self::singleton(node.reference.level,batch)?;Self::node(Body::Branch(vec![node,next]))?
                },
                Some(node)=>Self::append_node(&node,batch)?});
        }
        self.root=root;Ok(())
    }
    fn prefix(node:&Arc<Node<T>>,count:u64)->Result<Arc<Node<T>>> {
        if count==node.reference.count {return Ok(node.clone());}
        match &node.body {
            Body::Leaf(values)=>Self::node(Body::Leaf(values[..count as usize].to_vec())),
            Body::Branch(children)=>{
                let mut remaining=count;let mut out=Vec::new();
                for child in children {
                    if remaining==0 {break;}
                    let take=remaining.min(child.reference.count);out.push(Self::prefix(child,take)?);remaining-=take;
                }
                Self::node(Body::Branch(out))
            }}
    }
    pub fn truncate(&mut self,count:u64)->Result<()> {
        if count>self.len() {return Err(DataFlowError::Invalid("sequence truncate past end".into()));}
        let mut root=if count==0 {None}else{Some(Self::prefix(self.root.as_ref().unwrap(),count)?)};
        while let Some(node)=&root {match &node.body {Body::Branch(children) if children.len()==1=>root=Some(children[0].clone()),_=>break}}
        self.root=root;Ok(())
    }
    pub fn splice(&mut self,start:u64,values:impl IntoIterator<Item=T>)->Result<()> {
        let mut candidate=self.clone();candidate.truncate(start)?;candidate.append(values)?;*self=candidate;Ok(())
    }
    pub fn get(&self,index:u64)->Option<&T> {
        fn find<T>(node:&Node<T>,mut index:u64)->Option<&T> {
            match &node.body {Body::Leaf(values)=>values.get(index as usize),Body::Branch(children)=>{
                for child in children {if index<child.reference.count {return find(child,index);} index-=child.reference.count;}None
            }}
        }
        self.root.as_ref().and_then(|root|find(root,index))
    }
    /// Compare bounded sibling sets by immutable digest; unchanged subtrees
    /// are never visited. Returned objects are in child-before-parent order.
    pub fn objects_since(&self,prior:&Self)->Vec<Object> {
        fn visit<T>(node:&Arc<Node<T>>,old:Option<&Arc<Node<T>>>,out:&mut Vec<Object>) {
            if old.is_some_and(|old|old.reference==node.reference) {return;}
            let mut old=old;
            while old.is_some_and(|old|old.reference.level>node.reference.level) {
                old=match &old.unwrap().body {Body::Branch(c)=>c.first(),_=>None};
            }
            if old.is_some_and(|old|old.reference==node.reference) {return;}
            if let Body::Branch(children)=&node.body {
                for (i,child) in children.iter().enumerate() {
                    let peer=match old {Some(old) if old.reference.level<node.reference.level && i==0=>Some(old),Some(old)=>match &old.body {Body::Branch(c) if old.reference.level==node.reference.level=>c.get(i),_=>None},None=>None};
                    visit(child,peer,out);
                }
            }
            out.push(Object {reference:node.reference.clone(),bytes:node.bytes.clone()});
        }
        let mut out=vec![];if let Some(root)=&self.root {visit(root,prior.root.as_ref(),&mut out);}out
    }
}

impl<T:Clone+Serialize+serde::de::DeserializeOwned> SequenceIndex<T> {
    pub fn child_references(bytes:&[u8])->Result<Vec<ObjectRef>> {
        match serde_json::from_slice::<Wire<T>>(bytes)? {
            Wire::Leaf {values} if !values.is_empty() && values.len()<=LEAF=>Ok(vec![]),
            Wire::Branch {children} if !children.is_empty() && children.len()<=FANOUT=>Ok(children),
            _=>Err(DataFlowError::Invalid("sequence object bounds".into()))}
    }
    /// Storage adapters supply exact immutable objects; digest, shape, counts,
    /// levels and canonical encoding are checked before accepting a root.
    pub fn restore(root:Option<ObjectRef>,objects:&BTreeMap<String,Vec<u8>>)->Result<Self> {
        fn load<T:Clone+Serialize+serde::de::DeserializeOwned>(r:&ObjectRef,objects:&BTreeMap<String,Vec<u8>>)->Result<Arc<Node<T>>> {
            if r.level>MAX_LEVEL || r.count==0 || r.count>SequenceIndex::<T>::capacity(r.level) {return Err(DataFlowError::Invalid("sequence object bounds".into()));}
            let bytes=objects.get(&r.digest).ok_or_else(||DataFlowError::NotFound("sequence object".into()))?;
            let mut hash=blake3::Hasher::new();
            hash.update(b"omni/session-index/v1\0");hash.update(bytes);
            if hash.finalize().to_hex().as_str()!=r.digest {
                return Err(DataFlowError::Invalid("sequence object digest".into()));
            }
            let wire:Wire<T>=serde_json::from_slice(bytes)?;
            let body=match wire {
                Wire::Leaf {values} if r.level==0=>Body::Leaf(values),
                Wire::Branch {children} if r.level>0 && !children.is_empty() && children.len()<=FANOUT=>{
                    if children.iter().any(|c|c.level.checked_add(1)!=Some(r.level) || c.count==0) || children.iter().take(children.len()-1).any(|c|c.count!=SequenceIndex::<T>::capacity(c.level)) {
                        return Err(DataFlowError::Invalid("sequence object child coverage".into()));
                    }
                    Body::Branch(children.iter().map(|c|load(c,objects)).collect::<Result<_>>()?)
                },
                _=>return Err(DataFlowError::Invalid("sequence object shape".into()))};
            let node=SequenceIndex::<T>::node(body)?;
            if node.reference!=*r || node.bytes.as_ref()!=bytes.as_slice() {return Err(DataFlowError::Invalid("sequence object digest/count".into()));}
            Ok(node)
        }
        Ok(Self {root:root.as_ref().map(|r|load(r,objects)).transpose()?})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn append_splice_truncate_restore_preserve_old_versions() {
        let mut index=SequenceIndex::default();index.append(0u64..5000).unwrap();let old=index.clone();
        index.splice(4100,[9000,9001]).unwrap();assert_eq!(old.len(),5000);assert_eq!(old.get(4100),Some(&4100));
        assert_eq!(index.len(),4102);assert_eq!(index.get(4100),Some(&9000));
        let objects=index.objects_since(&SequenceIndex::default()).into_iter().map(|o|(o.reference.digest,o.bytes.to_vec())).collect();
        let restored=SequenceIndex::<u64>::restore(index.root().cloned(),&objects).unwrap();
        for i in 0..index.len() {assert_eq!(index.get(i),restored.get(i));}
        index.truncate(128).unwrap();index.append([128,129]).unwrap();assert_eq!(index.get(129),Some(&129));
        let before=index.root().cloned();assert!(index.splice(200,[8]).is_err());assert_eq!(index.root(),before.as_ref());
    }
    #[test]
    fn large_prefix_append_writes_only_changed_path_and_noop_writes_nothing() {
        let mut index=SequenceIndex::default();index.append(0u64..16384).unwrap();let old=index.clone();
        assert!(index.objects_since(&old).is_empty());index.append([16384]).unwrap();
        let changed=index.objects_since(&old);assert_eq!(changed.len(),3);
        assert!(changed.iter().map(|o|o.bytes.len()).sum::<usize>()<16000);
        let mut objects=old.objects_since(&SequenceIndex::default()).into_iter().map(|o|(o.reference.digest,o.bytes.to_vec())).collect::<BTreeMap<_,_>>();
        for object in changed {objects.insert(object.reference.digest,object.bytes.to_vec());}
        let restored=SequenceIndex::<u64>::restore(index.root().cloned(),&objects).unwrap();assert_eq!(restored.get(16384),Some(&16384));
    }
    #[test]
    fn deltas_restore_across_growth_and_shrink_boundaries() {
        let mut index=SequenceIndex::default();
        let mut objects=BTreeMap::new();
        for length in [1u64,127,128,129,4095,4096,4097,8193,4096,129,128,1,0,4097] {
            let previous=index.clone();
            if length<index.len() {index.truncate(length).unwrap();}
            else {index.append(index.len()..length).unwrap();}
            for object in index.objects_since(&previous) {
                objects.insert(object.reference.digest,object.bytes.to_vec());
            }
            let restored=SequenceIndex::<u64>::restore(index.root().cloned(),&objects).unwrap();
            assert_eq!(restored.len(),length);
            for i in 0..length {assert_eq!(restored.get(i),Some(&i));}
            assert_eq!(restored.get(length),None);
            assert!(restored.objects_since(&index).is_empty());
        }
    }
    #[test]
    fn invalid_child_levels_return_errors_without_overflow() {
        let raw=serde_json::to_vec(&Wire::<u64>::Branch {children:vec![ObjectRef {
            digest:"invalid".into(),count:1,level:u8::MAX}]}).unwrap();
        let mut hash=blake3::Hasher::new();hash.update(b"omni/session-index/v1\0");hash.update(&raw);
        let digest=hash.finalize().to_hex().to_string();
        let root=ObjectRef {digest:digest.clone(),count:1,level:1};
        let objects=BTreeMap::from([(digest,raw)]);
        assert!(SequenceIndex::<u64>::restore(Some(root),&objects).is_err());
    }
    #[test]
    fn corrupt_missing_and_mismatched_objects_reject() {
        let mut index=SequenceIndex::default();index.append([1u64,2,3]).unwrap();
        let root=index.root().unwrap().clone();let mut objects=index.objects_since(&SequenceIndex::default()).into_iter().map(|o|(o.reference.digest,o.bytes.to_vec())).collect::<BTreeMap<_,_>>();
        assert!(SequenceIndex::<u64>::restore(Some(root.clone()),&BTreeMap::new()).is_err());
        objects.insert(root.digest.clone(),br#"{"kind":"Leaf","values":[1,2,4]}"#.to_vec());assert!(SequenceIndex::<u64>::restore(Some(root),&objects).is_err());
    }
}

#[cfg(test)]
impl<T:Clone+Serialize> SequenceIndex<T> {
    fn singleton_one(level:u8,value:T)->Result<Arc<Node<T>>> {
        if level==0 {Self::node(Body::Leaf(vec![value]))} else {Self::node(Body::Branch(vec![Self::singleton_one(level-1,value)?]))}
    }
    fn append_node_one(node:&Arc<Node<T>>,value:T)->Result<Arc<Node<T>>> {
        match &node.body {
            Body::Leaf(values)=>{let mut values=values.clone();values.push(value);Self::node(Body::Leaf(values))},
            Body::Branch(children)=>{
                let mut children=children.clone();let last=children.last_mut().unwrap();
                if last.reference.count<Self::capacity(last.reference.level) {*last=Self::append_node_one(last,value)?;}
                else {children.push(Self::singleton_one(node.reference.level-1,value)?);}
                Self::node(Body::Branch(children))
            }}
    }
    /// Atomic to observers: an encoding/limit failure leaves the original root.
    pub(crate) fn append_one_at_a_time(&mut self,values:impl IntoIterator<Item=T>)->Result<()> {
        let mut root=self.root.clone();
        for value in values {
            root=Some(match root {
                None=>Self::singleton_one(0,value)?,
                Some(node) if node.reference.count==Self::capacity(node.reference.level)=>{
                    if node.reference.level==MAX_LEVEL {return Err(DataFlowError::Exhausted("sequence index capacity".into()));}
                    let next=Self::singleton_one(node.reference.level,value)?;Self::node(Body::Branch(vec![node,next]))?
                },
                Some(node)=>Self::append_node_one(&node,value)?});
        }
        self.root=root;Ok(())
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    fn equal(a:&SequenceIndex<u64>,b:&SequenceIndex<u64>) {
        assert_eq!(a.root(),b.root());
        let objects=|s:&SequenceIndex<u64>|s.objects_since(&SequenceIndex::default()).into_iter()
            .map(|o|(o.reference.digest,o.bytes)).collect::<BTreeMap<_,_>>();
        assert_eq!(objects(a),objects(b));
    }
    #[test]
    fn bulk_and_incremental_append_have_identical_canonical_objects() {
        for start in [0u64,1,127,128,129,4095,4096,4097] {
            let mut base=SequenceIndex::default();base.append_one_at_a_time(0..start).unwrap();
            for count in [0,1,2,7,127,128,129,257,4097] {
                let mut actual=base.clone();let mut reference=base.clone();
                actual.append(start..start+count).unwrap();
                reference.append_one_at_a_time(start..start+count).unwrap();equal(&actual,&reference);
                assert_eq!(base.len(),start);
            }
        }
    }
    #[test]
    fn partial_leaf_after_splice_and_truncate_preserves_prior_version() {
        let mut a=SequenceIndex::default();a.append(0u64..8200).unwrap();let original=a.clone();
        let mut b=a.clone();
        for end in [8193,4097,4095,129,127,1,0] {
            a.truncate(end).unwrap();b.truncate(end).unwrap();
            a.append(end..end+333).unwrap();b.append_one_at_a_time(end..end+333).unwrap();equal(&a,&b);
        }
        assert_eq!(original.len(),8200);assert_eq!(original.get(8199),Some(&8199));
    }
    #[derive(Clone)]
    struct Reject(u64);
    impl Serialize for Reject {
        fn serialize<S:serde::Serializer>(&self,s:S)->std::result::Result<S::Ok,S::Error> {
            if self.0==300 {Err(serde::ser::Error::custom("injected encoding failure"))} else {s.serialize_u64(self.0)}
        }
    }
    #[test]
    fn later_batch_failure_does_not_publish_earlier_batches() {
        let mut index=SequenceIndex::default();index.append((0..129).map(Reject)).unwrap();
        let original=index.root().cloned();assert!(index.append((129..512).map(Reject)).is_err());
        assert_eq!(index.root().cloned(),original);assert_eq!(index.len(),129);
    }
    #[test]
    fn non_fused_iterator_stops_at_first_none() {
        let mut n=0;let values=std::iter::from_fn(move || {n+=1;if n==2 {None} else {Some(n)}});
        let mut index=SequenceIndex::default();index.append(values).unwrap();assert_eq!(index.len(),1);
    }
    #[test]
    #[ignore="explicit alternating shared index batch benchmark"]
    fn benchmark_batch_append() {
        use std::{hint::black_box,time::Instant};
        for count in [1u64,8,64,128,8192] {for round in 0..6 {
            let mut ns=[0u128;2];
            for variant in [round%2,1-round%2] {
                let start=Instant::now();
                for _ in 0..40 {
                    let mut index=SequenceIndex::default();
                    if variant==0 {index.append_one_at_a_time(0..count).unwrap();}else{index.append(0..count).unwrap();}
                    black_box(index);
                }
                ns[variant]=start.elapsed().as_nanos();
            }
            println!("index_batch count={count} round={round} scalar_ns={} batch_ns={}",ns[0],ns[1]);
        }}
    }
}
