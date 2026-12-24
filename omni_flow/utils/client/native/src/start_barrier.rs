//! Optional local multi-process benchmark barrier, outside measurement windows.
//! All synchronization, deadlines and signal handling stay on the native owner.
use crate::Error;
use serde::Deserialize;
use std::{path::PathBuf, time::Duration};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Barrier {
    pub directory: PathBuf,
    pub participants: usize,
    pub ordinal: usize,
    pub timeout_s: f64,
}
impl Barrier {
    pub fn validate(&self) -> Result<(), Error> {
        if self.participants == 0
            || self.ordinal >= self.participants
            || !self.timeout_s.is_finite()
            || self.timeout_s <= 0.0
        {
            return Err("invalid native batch start barrier".into());
        }
        Ok(())
    }
    pub async fn wait(
        &self,
        phase: &str,
        stop: &tokio::sync::watch::Receiver<bool>,
    ) -> Result<(), Error> {
        let mut cancellation = stop.clone();
        let work = async {
            let ready = self
                .directory
                .join(format!("{phase}.{}.ready", self.ordinal));
            let file = tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(ready)
                .await?;
            drop(file);
            let release = self.directory.join(format!("{phase}.start"));
            loop {
                if self.ordinal == 0 {
                    let mut ready = true;
                    for ordinal in 0..self.participants {
                        ready &= tokio::fs::try_exists(
                            self.directory.join(format!("{phase}.{ordinal}.ready")),
                        )
                        .await?;
                    }
                    if ready {
                        let when = crate::now() + 10_000_000;
                        let temporary = self.directory.join(format!("{phase}.tmp"));
                        tokio::fs::write(&temporary, when.to_string()).await?;
                        tokio::fs::rename(temporary, &release).await?;
                        break;
                    }
                } else if tokio::fs::try_exists(&release).await? {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            let when: u64 = tokio::fs::read_to_string(release).await?.parse()?;
            tokio::time::sleep(Duration::from_nanos(when.saturating_sub(crate::now()))).await;
            Ok::<_, Error>(())
        };
        tokio::select! {
            result = tokio::time::timeout(Duration::from_secs_f64(self.timeout_s),work) => result.map_err(|_| -> Error {"native batch start barrier timed out".into()})?,
            _ = cancellation.wait_for(|v|*v) => Err("native batch start barrier interrupted".into()),
        }
    }
}
