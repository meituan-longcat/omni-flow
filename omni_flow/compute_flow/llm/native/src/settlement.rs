//! Final publication and writer settlement on original resource owners.
//! Retry progress is retained across observer failure; it is not a cursor or
//! allocation authority. A failed confirmation never permits writer release.
use omni_native_runtime::io::StateMutex;
use std::future::Future;

pub trait Settlement: Send + Sync {
    type Confirmation: Clone + Send;
    type Error: Send;
    fn confirm(&self) -> impl Future<Output = Result<Self::Confirmation, Self::Error>> + Send;
    fn release(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
    fn finish_writers(&self) -> impl Future<Output = Result<(), Self::Error>> + Send;
}
struct Progress<T> {
    confirmed: Option<T>,
    released: bool,
    finished: bool,
}
pub struct Completion<S: Settlement> {
    original: S,
    progress: StateMutex<Progress<S::Confirmation>>,
}
impl<S: Settlement> Completion<S> {
    pub fn new(original: S) -> Self {
        Self { original, progress: StateMutex::new(Progress {
            confirmed: None, released: false, finished: false,
        }) }
    }
    pub async fn finish(&self) -> Result<S::Confirmation, S::Error> {
        let mut state = self.progress.lock_async().await;
        if state.confirmed.is_none() {
            state.confirmed = Some(self.original.confirm().await?);
        }
        if !state.released {
            self.original.release().await?;
            state.released = true;
        }
        if !state.finished {
            self.original.finish_writers().await?;
            state.finished = true;
        }
        Ok(state.confirmed.as_ref().expect("confirmed above").clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    struct Probe { calls: Arc<Mutex<Vec<&'static str>>>, failure: Mutex<Option<&'static str>> }
    impl Probe {
        fn call(&self, stage: &'static str) -> Result<(), ()> {
            self.calls.lock().unwrap().push(stage);
            let mut failure = self.failure.lock().unwrap();
            if *failure == Some(stage) { *failure = None; Err(()) } else { Ok(()) }
        }
    }
    impl Settlement for Probe {
        type Confirmation = usize;
        type Error = ();
        async fn confirm(&self) -> Result<usize, ()> { self.call("confirm")?; Ok(17) }
        async fn release(&self) -> Result<(), ()> { self.call("release") }
        async fn finish_writers(&self) -> Result<(), ()> { self.call("writers") }
    }
    #[test]
    fn retry_preserves_original_confirmation_and_release() {
        omni_native_runtime::task::block_on(async {
            for (failure, expected) in [
                ("confirm", vec!["confirm", "confirm", "release", "writers"]),
                ("release", vec!["confirm", "release", "release", "writers"]),
                ("writers", vec!["confirm", "release", "writers", "writers"]),
            ] {
                let calls = Arc::new(Mutex::new(Vec::new()));
                let completion = Completion::new(Probe { calls: calls.clone(), failure: Mutex::new(Some(failure)) });
                assert!(completion.finish().await.is_err());
                assert_eq!(completion.finish().await.unwrap(), 17);
                assert_eq!(completion.finish().await.unwrap(), 17);
                assert_eq!(*calls.lock().unwrap(), expected);
            }
        });
    }
}
