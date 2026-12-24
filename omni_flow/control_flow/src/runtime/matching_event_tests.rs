use super::*;
mod frozen { include!("frozen_matching_oracle.rs"); }
#[test]
fn exact_event_projection_matches_frozen_direct_fields_order_values_and_fallbacks() {
    for required in [vec!["x"],vec!["a","x"],vec!["absent","x"],vec![]] {
        let mut p=plan(CountThreshold::Static(1),&required);p.kind=GroupKind::Direct;
        for raw in [json!({"x":null}),json!({"x":[1]}),json!({"x":[[1]]}),json!({"x":[]}),
            json!({"x":{"input_ids":[1,2,3]}}),json!({"x":1,"a":2}),json!({"x":1,"extra":{"source":"not-selected"}}),json!({})] {
            let e=event(0,raw);let expected=frozen::DirectGroup::new(&p).unwrap().accept(&e);
            let actual=DirectGroup::new(&p).unwrap().accept(&e);
            assert_eq!(actual,expected);
            assert_eq!(serde_json::to_vec(&actual).unwrap(),serde_json::to_vec(&expected).unwrap());
            if let RuntimeAction::Activation(action)=actual {
                let ActivationPayload::SharedMapping(fields)=&action.payload else {panic!("shared mapping")};
                let exact=e.payload.len()==p.required_fields.len() && p.required_fields.iter().all(|k|e.payload.contains_key(k));
                for name in &p.required_fields {
                    assert_eq!(std::ptr::eq(fields.get(name).unwrap(),&e.payload[name]),exact);
                }
                assert_eq!(action.contributing_events,vec![e.clone()]);
                assert_eq!(action.payload.flat().keys().cloned().collect::<Vec<_>>(),p.required_fields.iter().cloned().collect::<Vec<_>>());
            }
        }
    }
}
#[test]
fn original_event_arc_complete_set_is_required_and_mutation_detaches() {
    let mut e=event(0,json!({"x":{"input_ids":[1,2,3]},"a":7}));
    assert!(SharedMapping::from_complete_event(&e.payload,["x"]).is_none());
    assert!(SharedMapping::from_complete_event(&e.payload,["x","missing"]).is_none());
    let shared=SharedMapping::from_complete_event(&e.payload,["x","a"]).unwrap();
    // Required iteration order, rather than original event order, is the matcher oracle.
    assert_eq!(shared.iter().map(|(k,_)|k).collect::<Vec<_>>(),vec!["x","a"]);
    assert!(std::ptr::eq(shared.get("x").unwrap(),&e.payload["x"]));
    e.payload["x"]["input_ids"][0]=999.into();
    assert_eq!(shared.get("x").unwrap()["input_ids"][0],1);
    let mut private=shared.materialize();private["x"]["input_ids"][0]=(-1).into();
    assert_eq!(shared.get("x").unwrap()["input_ids"][0],1);
}
#[test]
fn two_direct_events_stay_distinct_and_alias_config_match_owned_projection() {
    let mut p=plan(CountThreshold::Static(1),&["a","x"]);p.kind=GroupKind::Direct;
    let first=event(0,json!({"x":[1],"a":7}));let second=event(1,json!({"x":[2],"a":8}));
    let mut ids=vec![];
    for e in [&first,&second] {
        let actual=DirectGroup::new(&p).unwrap().accept(e);
        assert_eq!(actual,frozen::DirectGroup::new(&p).unwrap().accept(e));
        let RuntimeAction::Activation(action)=actual else {panic!("activation")};
        ids.push(action.activation_id.clone());assert_eq!(action.contributing_events.len(),1);
        let ActivationPayload::SharedMapping(shared)=action.payload else {panic!("shared")};
        assert!(std::ptr::eq(shared.get("x").unwrap(),&e.payload["x"]));
        // Preserve original matcher→engine alias collision/first-field-position
        // and input-over-config precedence, while borrowing the source leaves.
        let names=IndexMap::from([("a".to_owned(),"x".to_owned())]);
        let defaults=json!({"x":999,"extra":true}).as_object().unwrap().clone();
        let mut expected:Fields=frozen::matched(e,&p.required_fields).into_iter()
            .map(|(k,v)|(names.get(&k).cloned().unwrap_or(k),v)).collect();
        for (k,v) in defaults.clone() {expected.entry(k).or_insert(v);}
        let projected=shared.renamed(&names).with_defaults(defaults);
        assert_eq!(serde_json::to_vec(&projected).unwrap(),serde_json::to_vec(&expected).unwrap());
    }
    assert_ne!(ids[0],ids[1]);
    let duplicate_order=SharedMapping::from_complete_event(&first.payload,["x","a","x"]).unwrap();
    let oracle=frozen::matched(&first,["x","a","x"]);
    assert_eq!(serde_json::to_vec(&duplicate_order).unwrap(),serde_json::to_vec(&oracle).unwrap());
}
