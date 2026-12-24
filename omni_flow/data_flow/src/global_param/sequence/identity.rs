//! Logical sequence identity is independent of physical history storage.
//! These rows authorize content matching only, never a page read or publication.
use super::content::{ContentPageChain,derive_page_ids,derive_lookahead_page_ids};
use crate::core::contract::ContractError;

/// Immutable scalar projection shared by checkpoints and their summaries.
/// This owns derived values only, never physical page leases. Truncating a
/// projection cannot mutate an older snapshot or enlarge its valid range.
#[derive(Debug)]
struct IdentityData {
    rows:Vec<i128>,
    // Derived content only, bounded to one geometry for this immutable value.
    pages:std::sync::OnceLock<(usize,usize,std::sync::Arc<Vec<u64>>)>,
}
#[derive(Clone,Debug)]
pub struct IdentityRows { values:std::sync::Arc<IdentityData> }
impl Eq for IdentityRows {}
impl IdentityRows {
    /// Full-input page identities are independent of request/session/replica.
    /// A different geometry computes normally and cannot replace the cached one.
    pub fn full_page_ids(&self,page_size:usize,lookahead:usize)->Result<std::sync::Arc<Vec<u64>>,ContractError> {
        if let Some((size,ahead,pages))=self.values.pages.get() {
            if (*size,*ahead)==(page_size,lookahead) {return Ok(pages.clone());}
        }
        let pages=std::sync::Arc::new(derive_lookahead_page_ids(self,page_size,None,lookahead,self.len())?);
        let _=self.values.pages.set((page_size,lookahead,pages.clone()));
        Ok(pages)
    }
    pub fn prefix(&self,end:usize)->Result<Self,ContractError> {
        if end>self.len() {return Err(ContractError("identity projection exceeds rows"));}
        // Do not retain an arbitrarily large discarded suffix after truncation.
        // Full snapshots share storage; a shorter snapshot owns only its prefix.
        Ok(if end==self.len() {self.clone()} else {self[..end].to_vec().into()})
    }
    pub fn truncate(&mut self,end:usize) {if end<self.len() {*self=self[..end].to_vec().into();}}
}
impl std::ops::Deref for IdentityRows {
    type Target=[i128];
    fn deref(&self)->&[i128] {&self.values.rows}
}
impl AsRef<[i128]> for IdentityRows {
    fn as_ref(&self)->&[i128] {self}
}
impl<T:AsRef<[i128]> + ?Sized> PartialEq<T> for IdentityRows {
    fn eq(&self,other:&T)->bool {self[..]==*other.as_ref()}
}
impl From<Vec<i128>> for IdentityRows {
    fn from(values:Vec<i128>)->Self {Self {values:std::sync::Arc::new(IdentityData {rows:values,pages:std::sync::OnceLock::new()})}}
}
impl FromIterator<i128> for IdentityRows {
    fn from_iter<I:IntoIterator<Item=i128>>(values:I)->Self {values.into_iter().collect::<Vec<_>>().into()}
}
impl serde::Serialize for IdentityRows {
    fn serialize<S:serde::Serializer>(&self,s:S)->Result<S::Ok,S::Error> {
        crate::types::packed_i128::serialize(self,s)
    }
}
impl<'de> serde::Deserialize<'de> for IdentityRows {
    fn deserialize<D:serde::Deserializer<'de>>(d:D)->Result<Self,D::Error> {
        crate::types::packed_i128::deserialize(d).map(Into::into)
    }
}

/// Minimal direct input required for matching, independent of payload storage.
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputIdentity {pub start:usize,pub input_ids:IdentityRows,pub hash_ids:IdentityRows}
impl InputIdentity {
    pub fn project(&self,prior:&SequenceIdentity,max_rows:usize)->Result<SequenceIdentity,ContractError> {
        if self.start.checked_add(self.input_ids.len()).is_none_or(|n|n>max_rows)
            || self.input_ids.len()!=self.hash_ids.len() {return Err(ContractError("input identity row bound"));}
        prior.replace_suffix(self.start,&self.input_ids,&self.hash_ids)
    }
}

#[derive(Clone,Debug)]
pub struct SequenceIdentity {
    input_ids:IdentityRows,
    hash_ids:IdentityRows,
    content:ContentPageChain,
}
impl SequenceIdentity {
    pub fn input_ids(&self)->&[i128] {&self.input_ids}
    pub fn input_rows(&self)->&IdentityRows {&self.input_ids}
    pub fn hash_rows(&self)->&IdentityRows {&self.hash_ids}
    pub fn hash_ids(&self)->&[i128] {&self.hash_ids}
    pub fn len(&self)->usize {self.input_ids.len()}
    pub fn is_empty(&self)->bool {self.input_ids.is_empty()}

    /// `preserved` is proven by immutable storage identity, or by a retained
    /// logical prefix. Only the suffix is compared and rehashed. The caller
    /// keeps ownership of the corresponding physical data separately.
    pub fn from_rows(page_size:usize,input_ids:Vec<i128>,hash_ids:Vec<i128>,
        prior:Option<&Self>,preserved:usize)->Result<Self,ContractError> {
        Self::from_shared_rows(page_size,input_ids.into(),hash_ids.into(),prior,preserved)
    }
    pub fn from_shared_rows(page_size:usize,input_ids:IdentityRows,hash_ids:IdentityRows,
        prior:Option<&Self>,preserved:usize)->Result<Self,ContractError> {
        if page_size==0 || input_ids.len()!=hash_ids.len() {
            return Err(ContractError("sequence identity row geometry"));
        }
        if preserved>hash_ids.len() || prior.is_none_or(|p|preserved>p.len()) && preserved!=0
            || prior.is_some_and(|p|p.content.page_size()!=page_size) {
            return Err(ContractError("sequence identity prefix geometry"));
        }
        let mut content=match prior {
            Some(p)=> {
                let common=preserved+hash_ids[preserved..].iter().zip(&p.hash_ids[preserved..])
                    .take_while(|(a,b)|a==b).count();
                if common==p.len() {p.content.clone()}
                else {p.content.prefix_complete(common/page_size)?}
            },
            None=>ContentPageChain::new(page_size,None)?,
        };
        content.append(&hash_ids[content.row_count()..])?;
        Ok(Self {input_ids,hash_ids,content})
    }

    /// Project directly supplied rows onto the immutable prefix. This does not
    /// declare any backing page ready, nor acquire a data reader.
    pub fn replace_suffix(&self,start:usize,input_ids:&[i128],hash_ids:&[i128])->Result<Self,ContractError> {
        if start>self.len() || input_ids.len()!=hash_ids.len() {
            return Err(ContractError("sequence identity suffix geometry"));
        }
        let mut ids=self.input_ids[..start].to_vec();ids.extend_from_slice(input_ids);
        let mut hashes=self.hash_ids[..start].to_vec();hashes.extend_from_slice(hash_ids);
        Self::from_rows(self.content.page_size(),ids,hashes,Some(self),start)
    }

    pub fn content_prefix(&self,end:usize)->Result<Vec<u64>,ContractError> {
        if end>self.len() {return Err(ContractError("content boundary exceeds sequence"));}
        if end==self.len() {return Ok(self.content.page_ids().to_vec());}
        let size=self.content.page_size();let full=end/size;
        let mut ids=self.content.complete_page_ids()[..full].to_vec();
        if end%size!=0 {
            ids.extend(derive_page_ids(&self.hash_ids[full*size..end],size,ids.last().copied())?);
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_suffix_and_physical_rows_have_identical_content() {
        for size in [1,3,16] {for total in 0..40 {
            let ids=(0..total).map(|n|n as i128).collect::<Vec<_>>();
            let hashes=ids.iter().map(|n|n+1000).collect::<Vec<_>>();
            let old=SequenceIdentity::from_rows(size,ids.clone(),hashes.clone(),None,0).unwrap();
            for start in 0..=total {for count in [0,1,5,19] {
                let new_ids=(0..count).map(|n|n as i128+2000).collect::<Vec<_>>();
                let new_hashes=new_ids.iter().map(|n|n+3000).collect::<Vec<_>>();
                let projected=old.replace_suffix(start,&new_ids,&new_hashes).unwrap();
                let expected=[&hashes[..start],new_hashes.as_slice()].concat();
                for end in 0..=expected.len() {
                    assert_eq!(projected.content_prefix(end).unwrap(),derive_page_ids(&expected[..end],size,None).unwrap());
                }
                assert_eq!(projected.input_ids(),[&ids[..start],new_ids.as_slice()].concat());
                assert_eq!(old.hash_ids(),hashes);
            }}
        }}
    }
    #[test]
    fn model_tokens_are_not_content_hash_rows() {
        let a=SequenceIdentity::from_rows(4,vec![1,2],vec![10,20],None,0).unwrap();
        let b=a.replace_suffix(0,&[100,200],&[10,20]).unwrap();
        assert_ne!(a.input_ids(),b.input_ids());
        assert_eq!(a.content_prefix(2).unwrap(),b.content_prefix(2).unwrap());
        let c=a.replace_suffix(1,&[2],&[21]).unwrap();
        assert_ne!(a.content_prefix(2).unwrap(),c.content_prefix(2).unwrap());
    }
    #[test]
    fn invalid_geometry_does_not_change_the_prefix() {
        let old=SequenceIdentity::from_rows(4,vec![1,2],vec![10,20],None,0).unwrap();
        assert!(old.replace_suffix(3,&[],&[]).is_err());
        assert!(old.replace_suffix(1,&[2],&[]).is_err());
        assert!(old.content_prefix(3).is_err());
        assert!(SequenceIdentity::from_rows(0,vec![],vec![],None,0).is_err());
        assert!(SequenceIdentity::from_rows(2,vec![1],vec![1],Some(&old),0).is_err());
        assert!(SequenceIdentity::from_rows(4,vec![1],vec![1],Some(&old),2).is_err());
        assert_eq!(old.input_ids(),[1,2]);
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    #[test]
    fn input_identity_projects_numeric_rows_and_validates_wire_once() {
        let rows:IdentityRows=vec![i128::MIN,0,i128::MAX].into();
        let input=InputIdentity {start:1,input_ids:rows.clone(),hash_ids:rows.clone()};
        let cloned=input.clone();
        assert!(std::sync::Arc::ptr_eq(&input.input_ids.values,&cloned.input_ids.values));
        assert!(std::sync::Arc::ptr_eq(&input.input_ids.values,&input.hash_ids.values));
        let prior=SequenceIdentity::from_rows(2,vec![7,8],vec![70,80],None,0).unwrap();
        let wire=serde_json::to_string(&input).unwrap();
        let restored:InputIdentity=serde_json::from_str(&wire).unwrap();
        let projected=restored.project(&prior,4).unwrap();
        assert_eq!(projected.input_ids(),&[7,i128::MIN,0,i128::MAX]);
        assert_eq!(projected.hash_ids(),&[70,i128::MIN,0,i128::MAX]);
        assert_eq!(prior.input_ids(),&[7,8]);
        assert_eq!(projected.content_prefix(4).unwrap(),derive_page_ids(projected.hash_ids(),2,None).unwrap());
        assert!(restored.project(&prior,3).is_err());
        let mismatched=InputIdentity {start:0,input_ids:rows,hash_ids:vec![1].into()};
        assert!(mismatched.project(&prior,4).is_err());
        for value in [serde_json::json!("not-an-integer"),serde_json::json!("170141183460469231731687303715884105728"),serde_json::json!(1)] {
            let malformed=serde_json::json!({"start":0,"input_ids":[value],"hash_ids":["1"]});
            assert!(serde_json::from_value::<InputIdentity>(malformed).is_err());
        }
    }
    #[test]
    fn immutable_prefix_survives_source_drop_and_independent_truncation() {
        let source:IdentityRows=vec![i128::MIN,0,i128::MAX,7].into();
        let mut prefix=source.prefix(3).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&source.values,&prefix.values));
        assert!(std::sync::Arc::ptr_eq(&source.values,&source.prefix(4).unwrap().values));
        assert_eq!(prefix.values.rows.len(),3);
        let other=prefix.clone();
        prefix.truncate(1);
        prefix.truncate(4); // Cannot expose rows beyond the projection.
        assert_eq!(&*prefix,&[i128::MIN]);
        assert!(prefix.prefix(2).is_err());
        assert_eq!(&*source,&[i128::MIN,0,i128::MAX,7]);
        drop(source);
        assert_eq!(&*other,&[i128::MIN,0,i128::MAX]);
        let wire=serde_json::to_string(&other).unwrap();
        let restored:IdentityRows=serde_json::from_str(&wire).unwrap();
        assert_eq!(&*other,&*restored);
        assert_eq!(serde_json::from_value::<IdentityRows>(serde_json::to_value(&prefix).unwrap()).unwrap(),prefix);
        assert!(serde_json::from_str::<IdentityRows>("[1]").is_err());
    }
    #[test]
    fn projected_identity_replacement_keeps_earlier_summary_unchanged() {
        let original=SequenceIdentity::from_rows(3,vec![1,2,3,4],vec![11,12,13,14],None,0).unwrap();
        let input=original.input_rows().prefix(3).unwrap();
        let hashes=original.hash_rows().clone();
        let next=original.replace_suffix(2,&[90,91],&[900,901]).unwrap();
        assert_eq!(&*input,&[1,2,3]);
        assert_eq!(&*hashes,&[11,12,13,14]);
        assert_eq!(next.hash_ids(),&[11,12,900,901]);
        assert_eq!(next.content_prefix(3).unwrap(),derive_page_ids(&[11,12,900],3,None).unwrap());
    }
    #[test]
    #[ignore="explicit immutable identity projection allocation benchmark"]
    fn identity_projection_local_cost() {
        for rows in [64,16384,131072] {
            let identity=SequenceIdentity::from_rows(64,(0..rows).map(|n|n as i128).collect(),
                (0..rows).map(|n|n as i128*7919).collect(),None,0).unwrap();
            for round in 0..6 {
                for shared in if round%2==0 {[false,true]}else{[true,false]} {
                    let start=std::time::Instant::now();
                    for _ in 0..100 {
                        if shared {
                            std::hint::black_box((identity.input_rows().prefix(rows).unwrap(),identity.hash_rows().prefix(rows).unwrap()));
                        } else {
                            std::hint::black_box((identity.input_ids().to_vec(),identity.hash_ids().to_vec()));
                        }
                    }
                    eprintln!("identity_projection rows={rows} round={round} shared={shared} elapsed_us={:.3} copied_bytes={}",
                        start.elapsed().as_secs_f64()*1e6,if shared {0}else{rows*32*100});
                }
            }
        }
    }
    #[test]
    fn full_page_identity_cache_preserves_geometry_and_snapshot_boundaries() {
        let rows:IdentityRows=vec![i128::MIN,1,2,3,4,i128::MAX].into();
        assert!(rows.full_page_ids(0,0).is_err());
        let pages=rows.full_page_ids(2,0).unwrap();
        assert_eq!(*pages,derive_lookahead_page_ids(&rows,2,None,0,rows.len()).unwrap());
        let shared=rows.clone();
        assert!(std::sync::Arc::ptr_eq(&pages,&shared.full_page_ids(2,0).unwrap()));
        for (size,ahead) in [(3,0),(2,1),(1,2)] {
            assert_eq!(*rows.full_page_ids(size,ahead).unwrap(),
                derive_lookahead_page_ids(&rows,size,None,ahead,rows.len()).unwrap());
        }
        let shorter=rows.prefix(3).unwrap();
        assert_eq!(*shorter.full_page_ids(2,0).unwrap(),
            derive_lookahead_page_ids(&rows[..3],2,None,0,3).unwrap());
        assert!(!std::sync::Arc::ptr_eq(&pages,&shorter.full_page_ids(2,0).unwrap()));
        let decoded:IdentityRows=serde_json::from_value(serde_json::to_value(&rows).unwrap()).unwrap();
        assert_eq!(decoded,rows);
        assert_eq!(*decoded.full_page_ids(2,0).unwrap(),*pages);
        std::thread::scope(|threads| {
            for _ in 0..8 {let shared=&shared;let pages=&pages;threads.spawn(move || {
                assert!(std::sync::Arc::ptr_eq(pages,&shared.full_page_ids(2,0).unwrap()));
            });}
        });
    }

}
