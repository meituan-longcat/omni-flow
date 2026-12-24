//! One persisted descriptor layout shared by all Redis script consumers.
use std::sync::OnceLock;
fn compose(body:&str)->String {
    // Static expansion shares the read contract without a per-page Lua call.
    const ROWS:&str="-- __DIRECTORY_ROWS__";
    let body=if body.contains(ROWS) {
        assert_eq!(body.matches(ROWS).count(),1,"directory row template coverage");
        body.replacen(ROWS,include_str!("directory_query_rows.lua"),1)
    } else {body.to_owned()};
    format!("{}\n{body}",include_str!("descriptor_codec.lua"))
}
macro_rules! script {
    ($name:ident,$file:literal)=>{
        pub(super) fn $name()->&'static str {
            static SOURCE:OnceLock<String>=OnceLock::new();
            SOURCE.get_or_init(||compose(include_str!($file)))
        }
    };
}
script!(strict,"strict.lua");
script!(directory,"directory.lua");
script!(query,"directory_query.lua");
script!(query_legacy,"directory_query_legacy.lua");
script!(group_directory,"group_directory.lua");
script!(group_query,"group_directory_query.lua");
script!(group_cleanup,"group_cleanup.lua");

#[cfg(test)]
mod tests {
    use crate::global_param::metadata::redis::PublishedReplica;
    #[test]
    fn stored_fields_roundtrip_full_u64_and_escaped_text_without_duplicate_id() {
        let row=PublishedReplica {id:"ab".repeat(200).into(),provider:"endpoint\"\\水".into(),epoch:u64::MAX.to_string(),
            layout:"layout\\\"水".into(),generation:u64::MAX.to_string(),bytes:u64::MAX.to_string(),state:"ready".into(),slot:u32::MAX.to_string()};
        let stored=row.encode_stored().unwrap();
        let fields:Vec<String>=serde_json::from_str(&stored).unwrap();assert_eq!(fields.len(),7);
        assert!(!stored.contains(&*row.id));assert_eq!(PublishedReplica::decode_stored(&*row.id,&stored).unwrap(),row);
        assert!(stored.len()<serde_json::to_string(&row).unwrap().len());
        for bad in ["[]","[1,2,3,4,5,6,7]","{}",r#"["p","1","k","1","8","ready"]"#,r#"["p","1","k","1","8","ready","0","extra"]"#] {
            assert!(PublishedReplica::decode_stored(&*row.id,bad).is_err());
        }
        for (index,bad) in [(1,"01"),(1,"18446744073709551616"),(3,"0"),(4,"0"),(6,"4294967296")] {
            let mut invalid=fields.clone();invalid[index]=bad.into();
            assert!(PublishedReplica::decode_stored(&*row.id,&serde_json::to_string(&invalid).unwrap()).is_err());
        }
        assert!(PublishedReplica::decode_stored_pairs(vec![row.id.to_string()]).is_err());
        assert_eq!(PublishedReplica::decode_stored_pairs(vec![row.id.to_string(),stored]).unwrap(),vec![row.clone()]);
        let mut writing=row.clone();writing.state="writing".into();
        assert_eq!(PublishedReplica::decode_stored(&*writing.id,&writing.encode_stored().unwrap()).unwrap(),writing);
    }

    #[test]
    fn canonical_replica_key_uses_compact_value_without_repeating_provider_epoch_layout() {
        use crate::global_param::replicas::{Location, ReplicaKey, StorageMedium};
        let key = ReplicaKey {
            location: Location {
                endpoint: "10.245.160.30:41234".into(),
                epoch: 1765352000123456,
                pool: "m-0d8d1d9f9b18f0e1fa59b438".into(),
                storage: StorageMedium::Device { device: 0 },
            },
            layout: "ml-7f2c9a8b7d6e5f4a".into(),
        };
        let row = PublishedReplica {
            id: PublishedReplica::id_for(&key).unwrap(),
            provider: key.location.endpoint.clone(),
            epoch: key.location.epoch.to_string(),
            layout: key.layout.clone(),
            generation: "1".into(),
            slot: "512".into(),
            bytes: "147456".into(),
            state: "ready".into(),
        };
        let compact = row.encode_stored().unwrap();
        assert_eq!(compact, r#"["1","147456","512"]"#);
        assert!(compact.len() <= 24, "compact stored value should be <= 24B, got {}B: {compact}", compact.len());
        assert!(!compact.contains(&row.provider));
        assert!(!compact.contains(&row.layout));
        assert!(!compact.contains("ready"));
        assert_eq!(PublishedReplica::decode_stored(&*row.id, &compact).unwrap(), row);
        let mut staged = row.clone();
        staged.state = "writing".into();
        let compact_staged = staged.encode_stored().unwrap();
        assert_eq!(compact_staged, r#"["1","147456","writing","512"]"#);
        assert_eq!(PublishedReplica::decode_stored(&*staged.id, &compact_staged).unwrap(), staged);
    }
}
