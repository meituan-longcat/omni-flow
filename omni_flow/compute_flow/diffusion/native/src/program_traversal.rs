//! Immutable structured-region traversal. Dynamic region data is supplied by
//! its compute adapter; static stack progression never calls Python.
use std::collections::{HashMap,HashSet};
use crate::program_cursor::{Cursor,Frame};
#[derive(Clone)]
pub struct Region {pub id:String,pub kind:String,pub children:Vec<String>,pub maximum:Option<u64>}
pub struct Traversal {regions:HashMap<String,Region>}
pub enum Boundary {Operation(String),Dynamic(Frame),End}
impl Traversal {
    pub fn new(regions:Vec<Region>)->Result<Self,String> {
        let mut index=HashMap::new();
        for region in regions {
            if region.id.is_empty() {return Err("program target must be non-empty".into());}
            if !["operation","sequence","parallel","join","conditional","map","loop","transaction"].contains(&region.kind.as_str()) {
                return Err(format!("unsupported region kind: {}",region.kind));
            }
            if (region.kind=="operation" && !region.children.is_empty())
                || (matches!(region.kind.as_str(),"map"|"loop"|"transaction") && region.children.len()!=1)
                || (region.kind=="join" && region.children.is_empty()) {
                return Err(format!("invalid child declaration for {}",region.id));
            }
            if matches!(region.kind.as_str(),"map"|"loop") && region.maximum.is_none() {
                return Err("dynamic iteration region requires a declared bound".into());
            }
            let id=region.id.clone();if index.insert(id.clone(),region).is_some() {return Err(format!("duplicate program target: {id}"));}
        }
        for region in index.values() {for child in &region.children {
            if !index.contains_key(child) {return Err(format!("unknown program child: {child}"));}
        }}
        let mut done=HashSet::new();
        for root in index.keys() {
            let mut active=HashSet::new();let mut stack=vec![(root.clone(),false)];
            while let Some((id,exit))=stack.pop() {
                if exit {active.remove(&id);done.insert(id);continue;}
                if done.contains(&id) {continue;}
                if !active.insert(id.clone()) {return Err("program region cycle".into());}
                stack.push((id.clone(),true));
                for child in &index[&id].children {stack.push((child.clone(),false));}
            }
        }
        Ok(Self {regions:index})
    }
    /// Compile subtree artifact names once, from immutable declared outputs.
    /// Iteration/map cleanup reads this index without walking the Python graph.
    pub fn produced_names(&self,own:HashMap<String,Vec<String>>)->Result<HashMap<String,Vec<String>>,String> {
        if own.keys().any(|id|!self.regions.contains_key(id)) {
            return Err("output declaration references unknown program target".into());
        }
        let mut result:HashMap<String,Vec<String>>=HashMap::new();
        for root in self.regions.keys() {
            let mut stack=vec![(root.clone(),false)];
            while let Some((id,exit))=stack.pop() {
                if result.contains_key(&id) {continue;}
                if !exit {
                    stack.push((id.clone(),true));
                    for child in &self.regions[&id].children {
                        if !result.contains_key(child) {stack.push((child.clone(),false));}
                    }
                    continue;
                }
                let mut names=std::collections::BTreeSet::new();
                names.extend(own.get(&id).into_iter().flatten().cloned());
                for child in &self.regions[&id].children {names.extend(result[child].iter().cloned());}
                result.insert(id,names.into_iter().collect());
            }
        }
        Ok(result)
    }
    pub fn loop_coordinates(&self,frames:&[Frame])->Vec<(String,u64)> {
        frames.iter().filter(|frame|self.regions.get(&frame.target).is_some_and(|region|region.kind=="loop"))
            .map(|frame|(frame.target.clone(),frame.iteration)).collect()
    }
    pub fn advance<T:Clone>(&self,cursor:&mut Cursor<T>)->Result<Boundary,String> {
        while let Some(frame)=cursor.frames.last().cloned() {
            let region=self.regions.get(&frame.target).ok_or_else(||format!("cursor references unknown target {}",frame.target))?;
            match region.kind.as_str() {
                "operation"=>{cursor.pop()?;return Ok(Boundary::Operation(region.id.clone()));},
                "sequence"|"parallel"=>{
                    if frame.index>=region.children.len() as u64 {cursor.pop()?;}
                    else {
                        let child=region.children[frame.index as usize].clone();
                        let mut next=frame;next.index+=1;cursor.replace_top(next)?;cursor.push(child)?;
                    }
                },
                "join"=>{
                    let count=region.children.len()-1;
                    if frame.phase=="enter" {let mut next=frame;next.phase="branches".into();next.index=0;cursor.replace_top(next)?;}
                    else if frame.phase=="branches" {
                        if frame.index<count as u64 {
                            let child=region.children[frame.index as usize].clone();
                            let mut next=frame;next.index+=1;cursor.replace_top(next)?;cursor.push(child)?;
                        }else{
                            let mut next=frame;next.phase="join".into();cursor.replace_top(next)?;
                            cursor.push(region.children[count].clone())?;
                        }
                    }else{cursor.pop()?;}
                },
                "transaction"=>{
                    if frame.phase=="enter" {let mut next=frame;next.phase="body".into();cursor.replace_top(next)?;cursor.push(region.children[0].clone())?;}
                    else{cursor.pop()?;}
                },
                "conditional"|"map"|"loop"=>return Ok(Boundary::Dynamic(frame)),
                _=>unreachable!("validated region kind"),
            }
        }
        Ok(Boundary::End)
    }
}

impl Traversal {
    pub fn validate_limit(&self,frame:&Frame,limit:u64)->Result<(),String> {
        let region=self.regions.get(&frame.target).ok_or("unknown dynamic region")?;
        let maximum=region.maximum.ok_or("region has no iteration bound")?;
        if limit>maximum {
            return Err(format!("{} {} exceeds {}={maximum}",region.kind,region.id,
                if region.kind=="map" {"max_items"}else{"max_iterations"}));
        }
        Ok(())
    }
    pub fn dynamic_action(&self,frame:&Frame)->Result<&'static str,String> {
        let region=self.regions.get(&frame.target).ok_or("unknown dynamic region")?;
        match (region.kind.as_str(),frame.phase.as_str()) {
            ("conditional","enter")=>Ok("select"),
            ("conditional","body")=>Ok("leave"),
            ("map","enter")=>Ok("map_initialize"),
            ("map","prepare")=>Ok(if frame.index>=frame.limit {"map_finish"}else{"map_item"}),
            ("map","collect")=>Ok("map_collect"),
            ("loop","enter")=>Ok("loop_initialize"),
            ("loop","prepare")=>Ok("loop_item"),
            ("loop","collect")=>Ok(if frame.iteration.checked_add(1).ok_or("loop index overflow")?<frame.limit {"loop_next"}else{"loop_finish"}),
            _=>Err("invalid dynamic region phase".into()),
        }
    }
    /// Commit only the original dynamic boundary after its data adapter has
    /// completed. This CAS prevents a stale adapter from advancing a new frame.
    pub fn complete_dynamic<T:Clone>(&self,cursor:&mut Cursor<T>,expected:&Frame,
        limit:Option<u64>,selection:Option<(String,String)>)->Result<(),String> {
        if cursor.frames.last()!=Some(expected) {return Err("dynamic region completion lost cursor CAS".into());}
        let action=self.dynamic_action(expected)?;
        let region=&self.regions[&expected.target];
        let mut next=expected.clone();
        if matches!(action,"map_initialize"|"loop_initialize") {
            self.validate_limit(expected,limit.ok_or("dynamic initialization requires length")?)?;
        }
        match action {
            "select"=>{
                let (target,label)=selection.ok_or("conditional completion requires selection")?;
                if !region.children.contains(&target) {return Err("conditional selected an undeclared child".into());}
                next.phase="body".into();next.selected=Some(label);cursor.replace_top(next)?;cursor.push(target)?;
            },
            "map_initialize"=>{next.phase="prepare".into();next.index=0;next.limit=limit.ok_or("map initialization requires length")?;cursor.replace_top(next)?;},
            "loop_initialize"=>{
                let count=limit.ok_or("loop initialization requires length")?;
                if count==0 {cursor.pop()?;}else{next.phase="prepare".into();next.iteration=0;next.limit=count;cursor.replace_top(next)?;}
            },
            "map_item"|"loop_item"=>{next.phase="collect".into();cursor.replace_top(next)?;cursor.push(region.children[0].clone())?;},
            "map_collect"=>{next.phase="prepare".into();next.index=next.index.checked_add(1).ok_or("map index overflow")?;cursor.replace_top(next)?;},
            "loop_next"=>{next.phase="prepare".into();next.iteration=next.iteration.checked_add(1).ok_or("loop index overflow")?;cursor.replace_top(next)?;},
            "map_finish"|"loop_finish"|"leave"=>{cursor.pop()?;},
            _=>unreachable!("validated dynamic action"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;
    #[test]
    fn subtree_outputs_include_nested_results_and_deduplicate_shared_children() {
        let region=|id:&str,kind:&str,children:Vec<&str>,maximum|Region {
            id:id.into(),kind:kind.into(),children:children.into_iter().map(str::to_owned).collect(),maximum};
        let traversal=Traversal::new(vec![
            region("root","sequence",vec!["map","branch"],None),
            region("map","map",vec!["leaf"],Some(8)),
            region("branch","conditional",vec!["leaf","empty"],None),
            region("leaf","operation",vec![],None),
            region("empty","operation",vec![],None),
        ]).unwrap();
        let outputs=traversal.produced_names(HashMap::from([
            ("map".into(),vec!["collection".into()]),
            ("leaf".into(),vec!["z".into(),"a".into(),"z".into()]),
        ])).unwrap();
        assert_eq!(outputs["root"],vec!["a","collection","z"]);
        assert_eq!(outputs["map"],vec!["a","collection","z"]);
        assert_eq!(outputs["branch"],vec!["a","z"]);
        assert!(outputs["empty"].is_empty());
        assert!(traversal.produced_names(HashMap::from([("absent".into(),vec![])])).is_err());
    }
}
