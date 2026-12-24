//! Exactly-once terminal state, independent of data-queue capacity and MM ownership.
//! The owner serializes transitions. Clearing a consumer projection never reopens
//! the terminal boundary and does not claim that physical resources were drained.
#[derive(Debug, PartialEq, Eq)]
pub enum Error { WrongRequest, AlreadyPublished }

pub struct Terminal<K, T> {
    request: K,
    published: bool,
    value: Option<T>,
}
impl<K: PartialEq, T> Terminal<K, T> {
    pub fn new(request: K) -> Self {
        Self { request, published: false, value: None }
    }
    pub fn value(&self) -> Option<&T> { self.value.as_ref() }
    pub fn matches_request(&self, request: &K) -> bool { &self.request == request }
    pub fn publish(&mut self, request: &K, value: T) -> Result<(), (Error, T)> {
        if request != &self.request { return Err((Error::WrongRequest, value)); }
        if self.published { return Err((Error::AlreadyPublished, value)); }
        self.published = true;
        self.value = Some(value);
        Ok(())
    }
    /// Detach a consumer projection for cycle collection, preserving finality.
    pub fn clear_projection(&mut self) -> Option<T> { self.value.take() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    #[test]
    fn wrong_generation_does_not_consume_terminal() {
        let mut state = Terminal::new(("request", 2));
        assert_eq!(state.publish(&("request", 1), 7), Err((Error::WrongRequest, 7)));
        assert_eq!(state.value(), None);
        state.publish(&("request", 2), 8).unwrap();
        assert_eq!(state.clear_projection(), Some(8));
        assert_eq!(state.publish(&("request", 2), 9), Err((Error::AlreadyPublished, 9)));
    }
    #[test]
    fn concurrent_publish_has_one_winner_and_keeps_its_payload() {
        let state = Arc::new(Mutex::new(Terminal::new("request")));
        let barrier = Arc::new(Barrier::new(16));
        let workers: Vec<_> = (0..16).map(|value| {
            let state = state.clone(); let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                state.lock().unwrap().publish(&"request", value).map(|()| value)
            })
        }).collect();
        let winners: Vec<_> = workers.into_iter().filter_map(|worker| worker.join().unwrap().ok()).collect();
        assert_eq!(winners.len(), 1);
        assert_eq!(state.lock().unwrap().value(), winners.first());
    }
}
