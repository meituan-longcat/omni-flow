//! Interpreter control state, distinct from MM ownership and IO completion.
//! A transaction here tracks declared effects; it does not commit MM pages.
use std::collections::{HashMap,HashSet};
#[derive(Clone)]
pub struct Trace<T> {pub sequence:u64,pub kind:String,pub region:Option<String>,pub operation:Option<String>,pub details:T}
struct Transaction {write_observed:bool}
struct MapValues<T> {source:Vec<T>,outputs:Vec<(String,Vec<T>)>,collected:usize}
pub struct Execution<T> {
    abort_requested:bool, terminal:Option<String>, error:Option<String>,
    transaction:Option<Transaction>, trace:Vec<Trace<T>>, next_sequence:u64, closed:bool,
    maps:HashMap<String,MapValues<T>>,
}
impl<T> Default for Execution<T> {
    fn default()->Self {Self {abort_requested:false,terminal:None,error:None,transaction:None,trace:vec![],next_sequence:0,closed:false,maps:HashMap::new()}}
}
impl<T:Clone> Execution<T> {
    pub fn abort_requested(&self)->bool {self.abort_requested}
    pub fn terminal(&self)->Option<&str> {self.terminal.as_deref()}
    pub fn error(&self)->Option<&str> {self.error.as_deref()}
    pub fn traces(&self)->&[Trace<T>] {&self.trace}
    pub fn request_abort(&mut self) {if self.terminal.is_none() {self.abort_requested=true;}}
    pub fn system_operation(&mut self,kind:&str,operation:&str,details:&T)->Result<Option<String>,String> {
        self.check()?;
        if kind.starts_with("system.abort.") && self.abort_requested {
            self.rollback();self.mark_terminal("aborted",None)?;
            self.append_trace("request.aborted".into(),None,Some(operation.into()),details)?;
            return Ok(Some("aborted".into()));
        }
        match kind {
            "system.transaction.begin"=>self.begin_transaction(operation)?,
            "system.transaction.commit"=>self.commit()?,
            "system.transaction.cleanup"|"system.cleanup"=>self.rollback(),
            "system.terminal"=>{self.mark_terminal("completed",None)?;return Ok(Some("completed".into()));},
            _=>{},
        }
        Ok(None)
    }
    pub fn begin_transaction(&mut self,name:&str)->Result<(),String> {
        self.check()?;
        if self.transaction.is_some() {return Err("nested runtime transactions are not supported".into());}
        if name.is_empty() {return Err("transaction name must be non-empty".into());}
        self.transaction=Some(Transaction {write_observed:false});Ok(())
    }
    pub fn note_write(&mut self)->Result<(),String> {
        self.check()?;
        self.transaction.as_mut().ok_or("cache/history write has no active transaction")?.write_observed=true;Ok(())
    }
    pub fn commit(&mut self)->Result<(),String> {
        self.check()?;
        if !self.transaction.as_ref().ok_or("commit has no active transaction")?.write_observed {
            return Err("transaction commit has no observed write".into());
        }
        self.transaction=None;Ok(())
    }
    pub fn rollback(&mut self) {self.transaction=None;}
    pub fn transaction_depth(&self)->usize {usize::from(self.transaction.is_some())}
    pub fn mark_terminal(&mut self,disposition:&str,error:Option<String>)->Result<(),String> {
        self.check()?;
        if self.terminal.is_some() {return Err("request already has a terminal disposition".into());}
        if !matches!(disposition,"completed"|"aborted"|"failed") {return Err("invalid terminal disposition".into());}
        if disposition=="failed" && error.as_ref().is_none_or(String::is_empty) {return Err("failed terminal requires an error".into());}
        if disposition!="failed" && error.is_some() {return Err("only failed terminal may carry an error".into());}
        self.terminal=Some(disposition.into());self.error=error;Ok(())
    }
    pub fn append_trace(&mut self,kind:String,region:Option<String>,operation:Option<String>,details:&T)->Result<u64,String> {
        self.check()?;
        if kind.is_empty() {return Err("trace kind must be non-empty".into());}
        let sequence=self.next_sequence;let next=sequence.checked_add(1).ok_or("trace sequence overflow")?;
        self.trace.push(Trace {sequence,kind,region,operation,details:details.clone()});self.next_sequence=next;Ok(sequence)
    }
    fn check(&self)->Result<(),String> {if self.closed {Err("execution projection is closed".into())}else{Ok(())}}
    pub fn clear_projection(&mut self)->Vec<Trace<T>> {self.closed=true;std::mem::take(&mut self.trace)}
    pub fn begin_map(&mut self,key:String,source:&[T],outputs:Vec<String>)->Result<(),String> {
        self.check()?;
        if self.maps.contains_key(&key) {return Err("map activation already exists".into());}
        if outputs.iter().collect::<HashSet<_>>().len()!=outputs.len() {return Err("map outputs contain duplicate names".into());}
        self.maps.insert(key,MapValues {source:source.to_vec(),outputs:outputs.into_iter().map(|name|(name,vec![])).collect(),collected:0});Ok(())
    }
    pub fn map_item(&self,key:&str,index:usize)->Result<&T,String> {
        self.maps.get(key).ok_or("map activation is missing")?.source.get(index).ok_or_else(||"map source index outside activation".into())
    }
    pub fn collect_map(&mut self,key:&str,index:usize,values:&[(String,T)])->Result<(),String> {
        self.check()?;
        let map=self.maps.get_mut(key).ok_or("map activation is missing")?;
        if index!=map.collected || index>=map.source.len() {return Err("map collection lost iteration CAS".into());}
        if values.len()!=map.outputs.len() || values.iter().map(|(name,_)|name).collect::<HashSet<_>>().len()!=values.len()
            || map.outputs.iter().any(|(name,_)|!values.iter().any(|(other,_)|other==name)) {
            return Err("map collection output coverage mismatch".into());
        }
        for (name,rows) in &mut map.outputs {rows.push(values.iter().find(|(other,_)|other==name).unwrap().1.clone());}
        map.collected+=1;Ok(())
    }
    pub fn map_outputs(&self,key:&str)->Result<&[(String,Vec<T>)],String> {
        let map=self.maps.get(key).ok_or("map activation is missing")?;
        if map.collected!=map.source.len() {return Err("map outputs are not complete".into());}
        Ok(&map.outputs)
    }
    pub fn remove_map(&mut self,key:&str)->Result<Vec<T>,String> {
        let map=self.maps.remove(key).ok_or("map activation is missing")?;
        Ok(map.source.into_iter().chain(map.outputs.into_iter().flat_map(|(_,rows)|rows)).collect())
    }
    pub fn map_values(&self)->impl Iterator<Item=&T> {
        self.maps.values().flat_map(|map|map.source.iter().chain(map.outputs.iter().flat_map(|(_,rows)|rows)))
    }
    pub fn take_map_values(&mut self)->Vec<T> {
        self.maps.drain().flat_map(|(_,map)|map.source.into_iter().chain(map.outputs.into_iter().flat_map(|(_,rows)|rows))).collect()
    }
}

/// Named numerical streams share one atomic reservation-commit boundary.
/// Reserving does not consume counters; failed/retried work sees the same values.
#[derive(Default)]
pub struct Counters {values:std::collections::BTreeMap<String,u64>}
impl Counters {
    fn validate_name(name:&str)->Result<(),String> {
        if name.is_empty() || name.chars().count()>160 {return Err("RNG stream must be a non-empty bounded string".into());}Ok(())
    }
    pub fn new(values:std::collections::BTreeMap<String,u64>)->Result<Self,String> {
        for name in values.keys() {Self::validate_name(name)?;}Ok(Self {values})
    }
    pub fn counter(&self,name:&str)->Result<u64,String> {Self::validate_name(name)?;Ok(self.values.get(name).copied().unwrap_or(0))}
    pub fn snapshot(&self)->std::collections::BTreeMap<String,u64> {self.values.clone()}
    pub fn commit(&mut self,reservations:Vec<(String,u64,u64)>)->Result<(),String> {
        let mut staged=std::collections::BTreeMap::new();
        for (name,start,count) in reservations {
            if staged.contains_key(&name) {return Err("an RNG commit may reserve each stream only once".into());}
            if self.counter(&name)?!=start {return Err(format!("stale RNG reservation for stream {name:?}"));}
            staged.insert(name,start.checked_add(count).ok_or("RNG counter overflow")?);
        }
        self.values.extend(staged);Ok(())
    }
}
