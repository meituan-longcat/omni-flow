//! Logical abort metadata and cleanup eligibility. Actual IO fences remain
//! owned by the original invocation/resource owner, never inferred here.
use std::collections::BTreeSet;
#[derive(Clone)]
pub struct Request { pub reason:String, pub observed:u64, pub detail:String }
#[derive(Clone)]
pub struct Collective { pub signature:String, pub participants:Vec<u64>, pub acknowledged:BTreeSet<u64> }
impl Collective { pub fn converged(&self)->bool {self.acknowledged.len()==self.participants.len()} }
pub struct State {
    pub deadline:Option<u64>, pub request:Option<Request>, pub unsafe_sections:BTreeSet<String>, pub collective:Option<Collective>,
}
impl State {
    pub fn new(deadline:Option<u64>)->Self {Self {deadline,request:None,unsafe_sections:BTreeSet::new(),collective:None}}
    pub fn request(&mut self,request:Request)->bool {
        if self.request.is_some() {return false;} self.request=Some(request);true
    }
    pub fn check_deadline(&mut self,now:u64)->bool {
        if self.deadline.is_none_or(|end|now<end) {return false;}
        self.request(Request {reason:"deadline".into(),observed:now,detail:"request deadline expired".into()})
    }
    pub fn enter(&mut self,id:String)->Result<(),String> {
        if id.is_empty() {return Err("unsafe section ID must be non-empty".into());}
        if !self.unsafe_sections.insert(id.clone()) {return Err(format!("unsafe section already active: {id}"));}Ok(())
    }
    pub fn leave(&mut self,id:&str)->Result<(),String> {
        if !self.unsafe_sections.remove(id) {return Err(format!("unsafe section is not active: {id}"));}Ok(())
    }
    pub fn begin(&mut self,signature:String,participants:Vec<u64>)->Result<(),String> {
        if signature.is_empty() {return Err("collective signature must be non-empty".into());}
        if participants.is_empty() || participants.iter().collect::<BTreeSet<_>>().len()!=participants.len() {
            return Err("collective participants must be non-empty and unique".into());
        }
        if self.collective.is_some() {return Err("another collective is already active".into());}
        self.collective=Some(Collective {signature,participants,acknowledged:BTreeSet::new()});Ok(())
    }
    fn active(&mut self,signature:&str)->Result<&mut Collective,String> {
        self.collective.as_mut().filter(|value|value.signature==signature)
            .ok_or_else(||"collective signature does not match active tick".into())
    }
    pub fn acknowledge(&mut self,signature:&str,rank:u64)->Result<bool,String> {
        let value=self.active(signature)?;
        if !value.participants.contains(&rank) {return Err(format!("rank {rank} is not in the active collective"));}
        value.acknowledged.insert(rank);Ok(value.converged())
    }
    pub fn end(&mut self,signature:&str)->Result<(),String> {
        if !self.active(signature)?.converged() {return Err("collective cannot end before all ranks converge".into());}
        self.collective=None;Ok(())
    }
    pub fn can_cleanup(&self)->bool {
        self.request.is_some() && self.unsafe_sections.is_empty() && self.collective.as_ref().is_none_or(Collective::converged)
    }
}
