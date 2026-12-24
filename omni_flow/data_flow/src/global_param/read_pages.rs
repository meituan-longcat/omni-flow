//! Immutable ordered read identities. Compression carries no Ready state,
//! physical lease, reference charge, allocation or publication authority.
use super::replicas::PageIdentity;
use std::sync::Arc;

/// Ordered immutable IDs whose checked construction proves uniqueness only;
/// this descriptor grants no physical read or resource ownership.
pub(crate) struct UniquePageIds(Vec<u64>);
impl UniquePageIds {
    pub(crate) fn checked(ids:Vec<u64>)->crate::types::Result<Self> {
        let mut seen=std::collections::HashSet::new();
        if ids.iter().any(|id|!seen.insert(*id)) {
            return Err(crate::types::DataFlowError::Invalid("duplicate prefix page identity".into()));
        }
        Ok(Self(ids))
    }
    pub(crate) fn as_slice(&self)->&[u64] {&self.0}
}

#[derive(Clone,Debug)]
enum Representation {
    Uniform {template:PageIdentity,ids:Arc<[u64]>},
    Expanded(Vec<PageIdentity>),
}
#[derive(Clone,Debug)]
pub struct ReadPages {representation:Representation}
impl ReadPages {
    pub fn uniform(mut template:PageIdentity,ids:Arc<[u64]>)->Self {
        template.page_id=0;Self {representation:Representation::Uniform {template,ids}}
    }
    pub fn len(&self)->usize {match &self.representation {
        Representation::Uniform {ids,..}=>ids.len(),Representation::Expanded(rows)=>rows.len(),
    }}
    pub fn is_empty(&self)->bool {self.len()==0}
    pub(crate) fn uniform_parts(&self)->Option<(&PageIdentity,&Arc<[u64]>)> {match &self.representation {
        Representation::Uniform {template,ids} if !ids.is_empty()=>Some((template,ids)),_=>None,
    }}
    pub(crate) fn uniform_template(&self)->Option<&PageIdentity> {match &self.representation {
        Representation::Uniform {template,..}=>Some(template),
        Representation::Expanded(rows)=>rows.first(),
    }}
    /// Borrow only an already expanded representation. This cannot allocate or
    /// silently convert a uniform selection on ordinary iteration/indexing.
    pub(crate) fn expanded_rows(&self)->Option<&[PageIdentity]> {match &self.representation {
        Representation::Expanded(rows)=>Some(rows),_=>None,
    }}
    pub(crate) fn page_ids(&self)->PageIds<'_> {PageIds {pages:self,index:0}}
    pub(crate) fn position(&self,page:&PageIdentity)->Option<usize> {match &self.representation {
        Representation::Uniform {template,ids}=> {
            (template.parameter==page.parameter && template.revision==page.revision
                && template.schema==page.schema && template.component==page.component)
                .then(||ids.iter().position(|id|*id==page.page_id)).flatten()
        },
        Representation::Expanded(rows)=>rows.iter().position(|candidate|candidate==page),
    }}
    /// One temporary template per uniform branch, not four Arc clones per row.
    /// A callback cannot retain a reference to a following identity's ID.
    pub(crate) fn visit<E>(&self,mut visit:impl FnMut(&PageIdentity)->Result<(),E>)->Result<(),E> {
        self.visit_until(|page|visit(page).map(|()|true)).map(|_|())
    }
    pub(crate) fn visit_until<E>(&self,mut visit:impl FnMut(&PageIdentity)->Result<bool,E>)->Result<bool,E> {
        match &self.representation {
            Representation::Uniform {template,ids}=> {
                if ids.is_empty() {return Ok(true);}
                let mut page=template.clone();
                for id in ids.iter() {page.page_id=*id;if !visit(&page)? {return Ok(false);}}
            },
            Representation::Expanded(rows)=>for page in rows {if !visit(page)? {return Ok(false);}},
        }
        Ok(true)
    }
    fn identity_parts(&self,index:usize)->(&PageIdentity,u64) {match &self.representation {
        Representation::Uniform {template,ids}=>(template,ids[index]),
        Representation::Expanded(rows)=>(&rows[index],rows[index].page_id),
    }}
    #[cfg(test)]
    pub(crate) fn is_materialized(&self)->bool {matches!(&self.representation,Representation::Expanded(_))}
    /// Explicit old-representation oracle/fixture boundary. Production compact
    /// consumers do not have a lazy cache or an implicit expansion interface.
    #[cfg(test)]
    pub(crate) fn expand(&self)->Vec<PageIdentity> {
        let mut rows=Vec::with_capacity(self.len());
        self.visit::<std::convert::Infallible>(|page|{rows.push(page.clone());Ok(())}).unwrap();rows
    }
    #[cfg(test)]
    pub(crate) fn as_slice(&self)->&[PageIdentity] {
        self.expanded_rows().expect("uniform identities require explicit expand")
    }
    #[cfg(test)]
    pub(crate) fn expanded_mut(&mut self)->&mut Vec<PageIdentity> {
        if matches!(&self.representation,Representation::Uniform {..}) {
            self.representation=Representation::Expanded(self.expand());
        }
        match &mut self.representation {Representation::Expanded(rows)=>rows,_=>unreachable!()}
    }
}
pub(crate) struct PageIds<'a> {pages:&'a ReadPages,index:usize}
impl Iterator for PageIds<'_> {
    type Item=u64;
    fn next(&mut self)->Option<u64> {
        if self.index==self.pages.len(){return None;}
        let id=self.pages.identity_parts(self.index).1;self.index+=1;Some(id)
    }
    fn size_hint(&self)->(usize,Option<usize>) {let remaining=self.pages.len()-self.index;(remaining,Some(remaining))}
}
impl ExactSizeIterator for PageIds<'_> {}
impl Default for ReadPages {fn default()->Self {Vec::new().into()}}
impl From<Vec<PageIdentity>> for ReadPages {
    fn from(pages:Vec<PageIdentity>)->Self {Self {representation:Representation::Expanded(pages)}}
}
impl FromIterator<PageIdentity> for ReadPages {
    fn from_iter<T:IntoIterator<Item=PageIdentity>>(pages:T)->Self {Vec::from_iter(pages).into()}
}
impl PartialEq for ReadPages {
    fn eq(&self,other:&Self)->bool {
        if self.len()!=other.len(){return false;}
        if self.is_empty(){return true;}
        if let (Some((left,left_ids)),Some((right,right_ids)))=(self.uniform_parts(),other.uniform_parts()) {
            return left==right && left_ids==right_ids;
        }
        (0..self.len()).all(|index| {
            let (left,left_id)=self.identity_parts(index);let (right,right_id)=other.identity_parts(index);
            left_id==right_id && left.parameter==right.parameter && left.revision==right.revision
                && left.schema==right.schema && left.component==right.component
        })
    }
}
impl Eq for ReadPages {}

#[cfg(test)]
mod tests {
    use super::*;
    fn template()->PageIdentity {PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:99}}
    #[test]
    fn unique_ids_preserve_order_and_reject_repeated_values() {
        assert_eq!(UniquePageIds::checked(vec![u64::MAX,0,7]).unwrap().as_slice(),&[u64::MAX,0,7]);
        assert!(UniquePageIds::checked(vec![7,0,7]).is_err());
        assert!(UniquePageIds::checked(Vec::new()).unwrap().as_slice().is_empty());
    }
    #[test]
    fn compact_visit_preserves_order_duplicates_and_clone_without_expansion() {
        let ids:Arc<[u64]>=vec![7,2,7,0].into();let pages=ReadPages::uniform(template(),ids.clone());
        let mut expected=Vec::new();pages.visit::<std::convert::Infallible>(|page|{expected.push(page.clone());Ok(())}).unwrap();
        assert_eq!(pages.page_ids().collect::<Vec<_>>(),[7,2,7,0]);
        assert_eq!(pages,ReadPages::from(expected));assert!(!pages.is_materialized());
        let cloned=pages.clone();assert!(Arc::ptr_eq(cloned.uniform_parts().unwrap().1,&ids));assert!(!cloned.is_materialized());
    }
    #[test]
    fn explicit_mutation_invalidates_compact_metadata_and_keeps_semantic_equality() {
        let mut pages=ReadPages::uniform(template(),vec![3,3].into());
        pages.expanded_mut()[0].schema="changed".into();pages.expanded_mut().push(template());
        assert!(pages.uniform_parts().is_none());assert_eq!(pages.page_ids().collect::<Vec<_>>(),[3,3,99]);
        assert_eq!(pages.as_slice()[0].schema.as_ref(),"changed");
    }
    #[test]
    fn compact_visit_stops_at_first_error_or_declined_row_and_position_uses_full_namespace() {
        let pages=ReadPages::uniform(template(),vec![7,2,7,0].into());let mut visited=Vec::new();
        assert!(!pages.visit_until::<()>(|page|{visited.push(page.page_id);Ok(page.page_id!=2)}).unwrap());
        assert_eq!(visited,[7,2]);visited.clear();
        assert_eq!(pages.visit(|page|{visited.push(page.page_id);if page.page_id==2 {Err("first-error")}else{Ok(())}}),Err("first-error"));
        assert_eq!(visited,[7,2]);let mut page=template();page.page_id=7;assert_eq!(pages.position(&page),Some(0));
        page.schema="other".into();assert_eq!(pages.position(&page),None);assert!(!pages.is_materialized());
    }
    #[test]
    fn empty_selections_equal_independently_of_unused_template_namespace() {
        let pages=ReadPages::uniform(template(),Arc::from([]));
        assert_eq!(pages,ReadPages::default());assert!(pages.uniform_parts().is_none());
        assert!(!pages.is_materialized());
    }
}
