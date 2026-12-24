//! Bounded preference for resumed work, shared by native and business workers.
//! Classification follows execution history, never request/interface identity.
use std::collections::VecDeque;
pub struct FairQueue<T> {fresh:VecDeque<T>,resumed:VecDeque<T>,streak:usize}
impl<T> Default for FairQueue<T> {fn default()->Self {Self {fresh:VecDeque::new(),resumed:VecDeque::new(),streak:0}}}
impl<T> FairQueue<T> {
    #[cfg(test)]
    pub(crate) fn lane_lengths(&self)->(usize,usize) {(self.fresh.len(),self.resumed.len())}
    pub fn is_empty(&self)->bool {self.fresh.is_empty() && self.resumed.is_empty()}
    pub fn push(&mut self,value:T,resumed:bool) {if resumed {self.resumed.push_back(value)}else{self.fresh.push_back(value)}}
    pub fn pop(&mut self)->Option<T> {self.pop_matching(|_|true)}
    /// Cooperative workers must not execute jobs depending on their active
    /// request. Ineligible jobs retain their position and do not consume quota.
    pub fn pop_matching(&mut self,mut eligible:impl FnMut(&T)->bool)->Option<T> {
        const LIMIT: usize = crate::limits::FAIR_QUEUE_RESUMED_STREAK_LIMIT;
        let prefer_resumed=self.streak<LIMIT || self.fresh.is_empty();
        let lanes=if prefer_resumed {[true,false]}else{[false,true]};
        for resumed in lanes {
            let queue=if resumed {&mut self.resumed}else{&mut self.fresh};
            if let Some(index)=queue.iter().position(&mut eligible) {
                self.streak=if resumed {(self.streak+1).min(LIMIT)}else{0};
                return queue.remove(index);
            }
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resumed_work_precedes_backlog_without_starving_new_work() {
        let mut q=FairQueue::default();
        for n in 0..10 {q.push(n,false);q.push(100+n,true);}
        assert_eq!((0..5).map(|_|q.pop().unwrap()).collect::<Vec<_>>(),[100,101,102,103,0]);
        assert_eq!(q.pop_matching(|n|*n<100),Some(1));
        assert_eq!(q.pop(),Some(104));
    }
}
