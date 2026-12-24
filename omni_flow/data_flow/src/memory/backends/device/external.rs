//! Framework-source staging uses the same bounded DMA lanes and quarantine
//! rules as MM copies. It does not register a second tensor/resource authority.
use super::*;
use crate::memory::{CapacityEvents,external_tensor::{TensorReadPlan,HostSink}};
use std::{collections::HashMap,sync::{Arc,Mutex},task::Poll,time::Duration};
struct Reader {pool:Arc<WavePool>,events:Arc<CapacityEvents>,context:Arc<Context>}
impl Reader {
    fn shared(ordinal:u32)->Result<Arc<Self>> {
        let kind = runtime::active_device_kind();
        static READERS:omni_native_runtime::process::ProcessOnce<Mutex<HashMap<(crate::memory::DeviceKind,u32),Arc<Reader>>>>=omni_native_runtime::process::ProcessOnce::new();
        let readers=READERS.get_or_init(Default::default).map_err(|e|DataFlowError::Invalid(e.into()))?;
        let mut readers=readers.lock().map_err(|_|DataFlowError::Quarantined("external reader cache poisoned".into()))?;
        if let Some(reader)=readers.get(&(kind,ordinal)) {return Ok(reader.clone());}
        let context=Context::shared_for_kind(kind,ordinal)?;let events=Arc::new(CapacityEvents::default());
        let pool=WavePool::new(context.clone(),super::DEVICE_WAVE_LANES,crate::memory::pool::STAGING_BYTES)?;pool.set_events(events.clone());
        let reader=Arc::new(Self {pool,events,context});readers.insert((kind,ordinal),reader.clone());Ok(reader)
    }
}
pub(in crate::memory) struct ExternalDeviceRead {reader:Arc<Reader>,producer:Option<ProducerEvent>,producer_joined:bool,joined:bool}
impl ExternalDeviceRead {
    pub unsafe fn new(ordinal:u32,stream:u64)->Result<Self> {
        let reader=Reader::shared(ordinal)?;let mut producer=ProducerEvent::new(reader.context.clone())?;
        producer.record(stream as usize as Handle)?;
        Ok(Self {reader,producer:Some(producer),producer_joined:false,joined:true})
    }
    // The caller supplies a physically ready immutable read grant, not a
    // guessed/default producer stream. DMA still uses the same owned waves.
    pub unsafe fn ready(ordinal:u32)->Result<Self> {
        Ok(Self {reader:Reader::shared(ordinal)?,producer:None,producer_joined:true,joined:true})
    }
    pub fn ordinal(&self)->u32 {self.reader.context.ordinal}
    pub fn set_batch_joined(&mut self,joined:bool) {self.joined=joined;}
    pub fn physical_joined(&self)->bool {self.producer_joined && self.joined}
    pub async fn join_source(&mut self)->Result<()> {
        if self.producer_joined {return Ok(());}
        if let Some(producer)=&mut self.producer {loop {match producer.poll() {
            Poll::Ready(result)=>{result?;break;},
            Poll::Pending=>omni_native_runtime::io::sleep(Duration::from_micros(100)).await?,
        }}}
        self.producer_joined=true;Ok(())
    }
    pub async unsafe fn copy_to_host(&mut self,plan:&TensorReadPlan,sink:&mut HostSink<'_>)->Result<()> {
        self.join_source().await?;
        let mut ranges=plan.ranges().peekable();
        while ranges.peek().is_some() {
            let bytes=plan.bytes().min(crate::memory::pool::STAGING_BYTES);
            let mut wave=loop {
                let observed=self.reader.events.observe();
                match self.reader.pool.checkout(bytes) {
                    Ok(wave)=>break wave,
                    Err(DataFlowError::DeviceCapacity(_))=>self.reader.events.wait_changed_async(observed).await,
                    Err(error)=>return Err(error),
                }
            };
            let mut copies=Vec::new();let mut destinations=Vec::new();let mut used=0;
            while let Some(&(_,_,size))=ranges.peek() {
                if used+size>bytes || copies.len()>=4096 {break;}
                let (source,target,size)=ranges.next().unwrap();
                copies.push(Copy::Download {source,staging:used,bytes:size});
                destinations.push((target,used,size));used+=size;
            }
            // An accepted read owns the source until this exact DMA completes.
            self.joined=false;
            let completion=wave.execute_async(&copies).await;
            self.joined=!wave.pending;
            completion?;
            let staging=wave.staging();
            for (target,start,size) in destinations {sink.write(target,&staging[start..start+size])?;}
        }
        self.joined=true;Ok(())
    }
}

impl ExternalDeviceRead {
    pub async unsafe fn copy_from_host(
        &mut self,
        plan: &TensorReadPlan,
        source: &[u8],
    ) -> Result<()> {
        if !self.joined {
            return Err(DataFlowError::Quarantined("previous external restore DMA is not joined".into()));
        }
        self.join_source().await?;
        let mut ranges = plan.ranges().peekable();
        while ranges.peek().is_some() {
            let bytes = plan.bytes().min(crate::memory::pool::STAGING_BYTES);
            let mut wave = loop {
                let observed = self.reader.events.observe();
                match self.reader.pool.checkout(bytes) {
                    Ok(wave) => break wave,
                    Err(DataFlowError::DeviceCapacity(_)) => {
                        self.reader.events.wait_changed_async(observed).await
                    }
                    Err(error) => return Err(error),
                }
            };
            let mut copies = Vec::new();
            let mut used = 0;
            while let Some(&(_, _, size)) = ranges.peek() {
                if used + size > bytes || copies.len() >= 4096 {
                    break;
                }
                let (target, offset, size) = ranges.next().unwrap();
                wave.staging()[used..used + size].copy_from_slice(&source[offset..offset + size]);
                copies.push(Copy::Upload {
                    target,
                    staging: used,
                    bytes: size,
                });
                used += size;
            }
            self.joined = false;
            let completion = wave.execute_async(&copies).await;
            self.joined = !wave.pending;
            completion?;
        }
        Ok(())
    }
    /// Coalesce multiple Host->Device uploads targeting the same GPU into
    /// shared bounded staging waves pipelined across concurrent lanes,
    /// overlapping host staging memcpy with GPU H2D DMA.
    pub async unsafe fn copy_from_host_batch(
        ordinal: u32,
        items: &[(u64, usize, usize)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let reader = Reader::shared(ordinal)?;
        if items.len() <= 4096
            && items.iter().all(|&(_, src_addr, take)| {
                crate::memory::host_mapping::ensure_host_range_pinned(ordinal, src_addr, take)
            })
        {
            let trace = std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref() == Ok("1");
            let began = trace.then(std::time::Instant::now);
            let mut wave = loop {
                let observed = reader.events.observe();
                match reader.pool.checkout(0) {
                    Ok(wave) => break wave,
                    Err(DataFlowError::DeviceCapacity(_)) => {
                        reader.events.wait_changed_async(observed).await
                    }
                    Err(error) => return Err(error),
                }
            };
            let direct_copies: Vec<Copy> = items
                .iter()
                .map(|&(target, host, bytes)| Copy::DirectUpload { target, host, bytes })
                .collect();
            let res = wave.execute_async(&direct_copies).await;
            if let Some(started) = began {
                let total_bytes: usize = items.iter().map(|&(_, _, b)| b).sum();
                eprintln!(
                    "[detail.external_upload.direct] pid={} ordinal={} copies={} bytes={} ok={} total_us={}",
                    std::process::id(),
                    ordinal,
                    items.len(),
                    total_bytes,
                    res.is_ok(),
                    started.elapsed().as_micros(),
                );
            }
            return res;
        }
        let mut chunks: Vec<(usize, Vec<(u64, usize, usize)>)> = Vec::new();
        let mut cursor = 0usize;
        let mut item_offset = 0usize;
        while cursor < items.len() {
            let mut chunk = Vec::new();
            let mut used = 0usize;
            while cursor < items.len() && chunk.len() < 4096 && used < crate::memory::pool::STAGING_BYTES {
                let (target, src_addr, total) = items[cursor];
                let rem = total - item_offset;
                let take = rem.min(crate::memory::pool::STAGING_BYTES - used);
                chunk.push((target + item_offset as u64, src_addr + item_offset, take));
                used += take;
                item_offset += take;
                if item_offset == total {
                    cursor += 1;
                    item_offset = 0;
                }
            }
            chunks.push((used, chunk));
        }
        let reader_ref = &reader;
        let executing = chunks.into_iter().map(|(wave_bytes, chunk)| async move {
            let mut wave = loop {
                let observed = reader_ref.events.observe();
                match reader_ref.pool.checkout(wave_bytes) {
                    Ok(wave) => break wave,
                    Err(DataFlowError::DeviceCapacity(_)) => {
                        reader_ref.events.wait_changed_async(observed).await
                    }
                    Err(error) => return Err(error),
                }
            };
            let mut copies = Vec::with_capacity(chunk.len());
            let mut used = 0usize;
            let staging = wave.staging();
            for (target, src_addr, take) in chunk {
                let src_slice = std::slice::from_raw_parts(src_addr as *const u8, take);
                staging[used..used + take].copy_from_slice(src_slice);
                copies.push(Copy::Upload {
                    target,
                    staging: used,
                    bytes: take,
                });
                used += take;
            }
            wave.execute_async(&copies).await
        });
        let results = omni_native_runtime::task::collect_bounded(
            executing,
            std::num::NonZeroUsize::new(4).unwrap(),
        )
        .await;
        for result in results {
            result?;
        }
        Ok(())
    }
}
