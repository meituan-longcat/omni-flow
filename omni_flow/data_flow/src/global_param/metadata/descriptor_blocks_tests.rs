use super::*;
use std::{hint::black_box,time::Instant};
fn rows(count:usize,groups:usize,width:usize)->Vec<Arc<JointDescriptor>> {
    (0..count).map(|i|Arc::new(JointDescriptor {
        page:PageIdentity {parameter:"parameter:shared".into(),revision:"r1".into(),schema:"s1".into(),component:format!("component:{}",i%groups).into(),page_id:u64::MAX-i as u64},
        row:PublishedReplica {id:format!("{}{:08x}","a".repeat(width),i%groups).into(),provider:"127.0.0.1:12345".into(),epoch:u64::MAX.to_string(),layout:format!("layout:{}",i%groups),
            generation:(1+i%groups).to_string(),slot:i.to_string(),bytes:"32".into(),state:"ready".into()},
    })).collect()
}
#[test]
#[ignore="explicit alternating descriptor block benchmark, not a model CI gate"]
fn benchmark_descriptor_block_layout() {
    for count in [1,128] {for groups in [1,4,128] {if groups>count {continue;}
        for width in [16,308] {
            let mut input=rows(count,groups,width);
            let raw=encode(&input).unwrap();assert_eq!(decode(&raw).unwrap(),input);
            let iterations=if count==1 {4000}else{400};
            let start=Instant::now();
            for i in 0..iterations {
                Arc::make_mut(&mut input[0]).page.page_id=i as u64;
                black_box(encode(black_box(&input)).unwrap());
            }
            let encode_ns=start.elapsed().as_nanos() as f64/iterations as f64;
            let start=Instant::now();for _ in 0..iterations {black_box(decode(black_box(&raw)).unwrap());}
            eprintln!("DF_BLOCK_CODEC {}",serde_json::json!({"count":count,"groups":groups,"width":width,"bytes":raw.len(),"encode_ns":encode_ns,"decode_ns":start.elapsed().as_nanos() as f64/iterations as f64}));
        }
    }}
}

#[test]
fn header_layout_roundtrips_all_fields_unicode_and_unsigned_ids() {
    for count in [0,1,2,7,64,128] {for groups in [1,4,128] {
        let input=rows(count,groups,308);
        let raw=encode(&input).unwrap();assert_eq!(decode(&raw).unwrap(),input);
        assert_eq!(encode(&input).unwrap(),raw,"first occurrence ordering is deterministic");
    }}
    let mut input=rows(128,1,308);
    // Vary each shared field independently, including noncontiguous reuses.
    for (index,d) in input.iter_mut().enumerate() {
        let d=Arc::make_mut(d);let value=format!("unicode/水/\"\\\n{index}");
        match index%12 {
            0=>d.page.parameter=value.into(),1=>d.page.revision=value.into(),2=>d.page.schema=value.into(),3=>d.page.component=value.into(),
            4=>d.row.id=value.into(),5=>d.row.provider=value,6=>d.row.epoch=value,7=>d.row.layout=value,
            8=>d.row.generation=value,9=>d.row.bytes=value,10=>d.row.state=value,_=>d.row.slot=value,
        }
    }
    // The codec preserves strings exactly; the real lease validator remains
    // responsible for valid numbers/readiness, including malformed evidence.
    input.push(input[0].clone());input.remove(1);
    let encoded=encode(&input).unwrap();assert_eq!(decode(&encoded).unwrap(),input);
    let mut boundaries=rows(2,1,16);
    Arc::make_mut(&mut boundaries[0]).row.slot="00001".into();
    Arc::make_mut(&mut boundaries[1]).row.slot=u64::MAX.to_string();
    assert_eq!(decode(&encode(&boundaries).unwrap()).unwrap(),boundaries);
}
#[test]
fn shared_page_identity_does_not_merge_replica_or_slot_ownership() {
    let input=rows(128,1,308);let encoded=encode(&input).unwrap();
    let value:serde_json::Value=serde_json::from_str(&encoded).unwrap();
    assert_eq!(value["headers"].as_array().unwrap().len(),1);
    let decoded=decode(&encoded).unwrap();
    assert!(Arc::ptr_eq(&decoded[0].page.parameter,&decoded[127].page.parameter));
    assert!(Arc::ptr_eq(&decoded[0].row.id,&decoded[127].row.id));
    for (a,b) in input.iter().zip(&decoded) {assert_eq!(a,b);}
    assert!(encoded.len()<serde_json::to_string(&input).unwrap().len()/4);
    let mut decoded=decoded;
    Arc::make_mut(&mut decoded[0]).row.slot="different".into();
    Arc::make_mut(&mut decoded[0]).row.id="different-id".into();
    assert_eq!(decoded[1].row.id,input[1].row.id);
    assert_eq!(decoded[1].row.slot,"1");assert_eq!(input[0].row.slot,"0");
}
#[test]
fn malformed_block_bounds_types_and_references_fail_closed() {
    use serde_json::{json,Value};
    let raw=encode(&rows(1,1,16)).unwrap();let base:Value=serde_json::from_str(&raw).unwrap();
    for bad in [json!(-1),json!(0.5),json!(1),json!(u64::MAX),Value::Null] {
        let mut v=base.clone();v["rows"][0][0]=bad;assert!(decode(&v.to_string()).is_err());
    }
    for bad in [json!(-1),json!(0.5),Value::Null,json!("1")] {
        let mut v=base.clone();v["rows"][0][1]=bad;assert!(decode(&v.to_string()).is_err());
    }
    let mut v=base.clone();v["rows"][0][2]=json!(1);assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["rows"][0].as_array_mut().unwrap().push(Value::Null);assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["headers"][0].as_array_mut().unwrap().pop();assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["headers"][0].as_array_mut().unwrap().push(Value::Null);assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["headers"]=json!(vec![v["headers"][0].clone();129]);assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["rows"]=json!(vec![v["rows"][0].clone();129]);assert!(decode(&v.to_string()).is_err());
    let mut v=base.clone();v["version"]=json!(1);assert!(decode(&v.to_string()).is_err());
    let mut v=base;v["unexpected"]=json!(true);assert!(decode(&v.to_string()).is_err());
    assert!(encode(&rows(129,1,16)).is_err());
    assert!(decode(r#"{"version":1,"symbols":[],"rows":[]}"#).is_err(),"old format has no compatibility decoder");
}

#[test]
fn distinct_headers_still_share_long_resource_strings() {
    let mut input=rows(128,128,308);
    for d in &mut input {let d=Arc::make_mut(d);
        d.page.parameter="long-resource-水".repeat(64).into();
        d.page.revision="long-revision-水".repeat(64).into();
        d.page.schema="long-schema-水".repeat(64).into();
    }
    let encoded=encode(&input).unwrap();assert_eq!(decode(&encoded).unwrap(),input);
    let value:serde_json::Value=serde_json::from_str(&encoded).unwrap();
    assert_eq!(value["headers"].as_array().unwrap().len(),128);
    assert_eq!(value["symbols"].as_array().unwrap().len(),4,"three long resource identities plus the repeated u64 epoch");
    assert!(encoded.len()<serde_json::to_string(&input).unwrap().len()/4);
    for invalid in [serde_json::json!(-1),serde_json::json!(0.5),serde_json::json!(4),serde_json::json!(u64::MAX),serde_json::Value::Null] {
        let mut v=value.clone();v["headers"][0][0]=invalid;assert!(decode(&v.to_string()).is_err());
    }
    let mut v=value;v["symbols"]=serde_json::json!(vec!["x";128*11+1]);assert!(decode(&v.to_string()).is_err());
}
