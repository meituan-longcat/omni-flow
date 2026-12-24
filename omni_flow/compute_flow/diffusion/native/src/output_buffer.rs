//! Bounded output ownership. Delivered frames remain charged until ACK/expiry.
//! This owner never releases MM grants: displaced payloads return to the caller
//! for its existing physical-fence-aware release path.
use std::collections::{HashMap, HashSet, VecDeque};
pub type Request = (String, String, String);
#[derive(Clone)]
pub struct Frame<T> {
    pub request: Request, pub id: String, pub sequence: u64, pub kind: String,
    pub output: String, pub chunk: Option<u64>, pub bytes: usize,
    pub expires: Option<u64>, pub handles: HashSet<String>, pub payload: T,
}
/// Logical progress of one operation's output batch. Physical output ownership
/// remains in the original producer ledger / Buffer, including under pressure.
pub struct Batch<T> { frames: Vec<Frame<T>>, next: usize, start: u64 }
impl<T> Batch<T> {
    pub fn new(request: &Request, start: u64, frames: Vec<Frame<T>>) -> Result<Self, &'static str> {
        start.checked_add(frames.len() as u64).ok_or("output sequence overflow")?;
        for (offset, frame) in frames.iter().enumerate() {
            if &frame.request != request || frame.sequence != start + offset as u64 {
                return Err("adapter output frames violate request/sequence ownership");
            }
        }
        Ok(Self {frames,next:0,start})
    }
    pub fn next(&self) -> Option<&Frame<T>> { self.frames.get(self.next) }
    pub fn accept(&mut self) -> Result<(), &'static str> {
        if self.next == self.frames.len() {return Err("output batch is complete");}
        self.next += 1; Ok(())
    }
    pub fn sequence(&self) -> u64 {self.start + self.next as u64}
    pub fn frames(&self) -> impl Iterator<Item=&Frame<T>> {self.frames.iter()}
}
pub struct Buffer<T> {
    request: Request, max_frames: usize, max_bytes: usize, coalesce: bool,
    queued: VecDeque<String>, frames: HashMap<String, Frame<T>>, delivered: HashSet<String>,
    bytes: usize, last_sequence: Option<u64>, last_commit: Option<u64>,
    committed: HashSet<u64>, decoded: HashSet<u64>, final_enqueued: bool, seen: HashSet<String>,
}
impl<T: Clone> Buffer<T> {
    pub fn new(request: Request, max_frames: usize, max_bytes: usize, coalesce: bool) -> Result<Self, &'static str> {
        if max_frames == 0 || max_bytes == 0 { return Err("output capacities must be positive"); }
        Ok(Self {request,max_frames,max_bytes,coalesce,queued:VecDeque::new(),frames:HashMap::new(),
            delivered:HashSet::new(),bytes:0,last_sequence:None,last_commit:None,committed:HashSet::new(),
            decoded:HashSet::new(),final_enqueued:false,seen:HashSet::new()})
    }
    pub fn frames(&self) -> impl Iterator<Item=&Frame<T>> { self.frames.values() }
    pub fn retained_frames(&self) -> usize { self.frames.len() }
    pub fn retained_bytes(&self) -> usize { self.bytes }
    pub fn backpressured(&self) -> bool { self.frames.len() >= self.max_frames || self.bytes >= self.max_bytes }
    fn fits(&self, frame: &Frame<T>, replacing: Option<&Frame<T>>) -> bool {
        let count=self.frames.len() - usize::from(replacing.is_some());
        let bytes=self.bytes - replacing.map_or(0, |old|old.bytes);
        count < self.max_frames && frame.bytes <= self.max_bytes.saturating_sub(bytes)
    }
    pub fn publish(&mut self, frame: &Frame<T>) -> Result<(&'static str, Vec<Frame<T>>), &'static str> {
        if !["preview","chunk_committed","chunk_decoded","result_ready","trajectory","final"].contains(&frame.kind.as_str()) {
            return Err("invalid output frame kind");
        }
        if frame.request != self.request { return Err("frame belongs to another request"); }
        if self.last_sequence.is_some_and(|last|frame.sequence<=last) { return Err("frame sequence must be strictly increasing"); }
        if self.final_enqueued { return Err("data cannot be published after final frame"); }
        if frame.kind=="chunk_committed" {
            let chunk=frame.chunk.ok_or("chunk frame requires chunk_index")?;
            if self.last_commit.is_some_and(|last|chunk<=last) {return Err("committed chunk indexes must be strictly increasing");}
        }
        if frame.kind=="chunk_decoded" {
            let chunk=frame.chunk.ok_or("chunk frame requires chunk_index")?;
            if !self.committed.contains(&chunk) {return Err("decoded chunk requires an earlier committed chunk");}
            if self.decoded.contains(&chunk) {return Err("chunk can only be decoded once");}
        }
        if !self.seen.is_disjoint(&frame.handles) {return Err("output handle identity was already published by this stream");}
        if self.frames.contains_key(&frame.id) {return Err("output frame identity is already retained");}
        if self.fits(frame,None) {self.enqueue(frame.clone()); return Ok(("enqueued",vec![]));}
        if frame.kind!="preview" || !self.coalesce {return Ok(("backpressured",vec![]));}
        let replacement=self.queued.iter().rev().filter_map(|id|self.frames.get(id))
            .find(|old|old.kind=="preview" && old.output==frame.output && old.chunk==frame.chunk);
        let replacement=match replacement {
            Some(old) if self.fits(frame,Some(old)) => old.id.clone(),
            _=>{self.seen.extend(frame.handles.iter().cloned());return Ok(("dropped",vec![frame.clone()]));}
        };
        let old=self.remove(&replacement).expect("queued frame is retained");
        self.enqueue(frame.clone()); Ok(("coalesced",vec![old]))
    }
    fn enqueue(&mut self, frame: Frame<T>) {
        self.bytes+=frame.bytes; self.seen.extend(frame.handles.iter().cloned());
        self.last_sequence=Some(frame.sequence);
        if frame.kind=="chunk_committed" {self.last_commit=frame.chunk;self.committed.insert(frame.chunk.unwrap());}
        if frame.kind=="chunk_decoded" {self.decoded.insert(frame.chunk.unwrap());}
        self.final_enqueued|=frame.kind=="final";
        self.queued.push_back(frame.id.clone());self.frames.insert(frame.id.clone(),frame);
    }
    pub fn pop(&mut self) -> Option<T> {
        let id=self.queued.pop_front()?; self.delivered.insert(id.clone());
        Some(self.frames.get(&id).expect("queued frame is retained").payload.clone())
    }
    /// Transfer a queued frame to the numerical projector. This does not prove
    /// graph delivery or physical release; the recipient owns the payload.
    pub fn take_for_projection(&mut self) -> Option<Frame<T>> {
        let id=self.queued.pop_front()?;
        self.remove(&id)
    }
    pub fn acknowledge(&mut self,id:&str)->Result<Frame<T>, &'static str> {
        if !self.delivered.contains(id) {return Err("only a delivered frame can be acknowledged");}
        Ok(self.remove(id).expect("delivered frame is retained"))
    }
    fn remove(&mut self,id:&str)->Option<Frame<T>> {
        let frame=self.frames.remove(id)?;self.bytes-=frame.bytes;
        self.delivered.remove(id);self.queued.retain(|entry|entry!=id);Some(frame)
    }
    pub fn expire(&mut self,now:u64)->Vec<Frame<T>> {
        let ids:Vec<_>=self.frames.values().filter(|frame|frame.expires.is_some_and(|end|end<=now)).map(|frame|frame.id.clone()).collect();
        let mut frames:Vec<_>=ids.iter().filter_map(|id|self.remove(id)).collect();frames.sort_by_key(|frame|frame.sequence);frames
    }
    pub fn disconnect(&mut self)->Vec<Frame<T>> {
        let mut frames:Vec<_>=self.frames.drain().map(|(_,frame)|frame).collect();
        self.bytes=0;self.queued.clear();self.delivered.clear();frames.sort_by_key(|frame|frame.sequence);frames
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    fn frame(sequence:u64)->Frame<()> {
        Frame {request:("s".into(),"g".into(),"0".into()),id:format!("frame-{sequence}"),
            sequence,kind:"result_ready".into(),output:"out".into(),chunk:None,bytes:8,
            expires:None,handles:HashSet::from([format!("handle-{sequence}")]),payload:()}
    }
    #[test]
    fn batch_retains_progress_until_original_buffer_accepts() {
        let request=frame(0).request;
        let mut buffer=Buffer::new(request.clone(),1,8,false).unwrap();
        let mut batch=Batch::new(&request,0,vec![frame(0),frame(1)]).unwrap();
        assert_eq!(buffer.publish(batch.next().unwrap()).unwrap().0,"enqueued");
        batch.accept().unwrap();
        assert_eq!(buffer.publish(batch.next().unwrap()).unwrap().0,"backpressured");
        assert_eq!(batch.sequence(),1);
        buffer.pop().unwrap();buffer.acknowledge("frame-0").unwrap();
        assert_eq!(buffer.publish(batch.next().unwrap()).unwrap().0,"enqueued");
        batch.accept().unwrap();
        assert!(batch.next().is_none());assert_eq!(batch.sequence(),2);
        assert!(batch.accept().is_err());
    }
    #[test]
    fn batch_rejects_noncontiguous_foreign_and_overflowing_sequences() {
        let request=frame(0).request;
        assert!(Batch::new(&request,0,vec![frame(1)]).is_err());
        assert!(Batch::new(&request,u64::MAX,vec![frame(u64::MAX)]).is_err());
        let mut foreign=frame(0);foreign.request.2="1".into();
        assert!(Batch::new(&request,0,vec![foreign]).is_err());
    }
}
