//! Integration-test peer: starts with ONE Sentinel seed, learns peers, and
//! reconnects after the seed machine (Redis plus Sentinel) is removed.
use omni_redis_connection::Connector;
use std::{path::PathBuf, time::Duration};
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let connector = Connector::new(&std::fs::read_to_string(&args[1])?)?;
    let mut connection = Some(connector.connect(Duration::from_secs(3)).await?);
    let mut generation = connector.generation();
    let value: String = redis::cmd("GET")
        .arg("shared-key")
        .query_async(connection.as_mut().unwrap())
        .await?;
    assert_eq!(value, "value");
    tokio::time::sleep(Duration::from_secs(4)).await;
    std::fs::write(PathBuf::from(&args[2]), "ready")?;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
    while tokio::time::Instant::now() < deadline {
        let current = connector.generation();
        if current != generation {
            connection = None;
            generation = current;
        }
        if connection.is_none() {
            match connector.connect(Duration::from_secs(3)).await {
                Ok(c) => connection = Some(c),
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            }
        }
        let result: redis::RedisResult<Option<String>> = redis::cmd("GET")
            .arg("after-failover")
            .query_async(connection.as_mut().unwrap())
            .await;
        match result {
            Ok(Some(value)) if value == "ok" => {
                let info: String = redis::cmd("INFO")
                    .arg("replication")
                    .query_async(connection.as_mut().unwrap())
                    .await?;
                assert!(info.contains("role:master"));
                println!(
                    "learned-seed failover passed, generation={}",
                    connector.generation()
                );
                return Ok(());
            }
            Err(_) => {
                connection = None;
                connector.invalidate();
            }
            _ => {}
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err("Sentinel recovery deadline exceeded".into())
}
