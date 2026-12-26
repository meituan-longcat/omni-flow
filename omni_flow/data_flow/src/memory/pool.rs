use super::{backend::{Backing, ByteStorage}, backends::{file::{FileStorage, PackedFileView, PackedFileVolume}, host::{Host, RegisteredHost}},
    io::IoGuard, Allocation, Completion, FileDurability, Location, StorageMedium};
use crate::{core::memory::{Access, SlotArena, SlotKey, SlotPin},
    transfer_engine::NativeEngine,
    types::{DataFlowError, Result}};
use parking_lot::RwLock;
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::Path, sync::Arc};

const MAX_SLOTS: usize = 8192;
/// Maximum `(source, target)` replica pairs in one physical `copy_replicas_async`
/// call so distinct pinned slots (`<= 2 * pairs`) stay within `MAX_SLOTS`.
pub(crate) const MAX_PIN_SLOTS: usize = MAX_SLOTS;
pub(crate) const MAX_COPY_BATCH_PAIRS: usize = MAX_SLOTS / 2;
const MAX_RESERVATION_SLOTS: usize = 65536;
const MAX_GROUP_RESERVATION_SLOTS: usize = 1_048_576;
pub(in crate::memory) const STAGING_BYTES: usize = 4 * 1024 * 1024;

/// Runtime-configurable per-wave pinned staging capacity for Device <-> File/Host
/// transfers. Defaults to 8 MiB in production (4 MiB in unit tests), bounded to
/// `[4 MiB, 64 MiB]` and rounded to 4 KiB for `O_DIRECT` compatibility.
pub(in crate::memory) fn device_staging_bytes() -> usize {
    #[cfg(test)]
    {
        STAGING_BYTES
    }
    #[cfg(not(test))]
    {
        static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *BYTES.get_or_init(|| {
            let default_bytes = 8 * 1024 * 1024usize;
            let parsed = std::env::var("OMNI_FLOW_DEVICE_STAGING_BYTES")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default_bytes);
            let clamped = parsed.clamp(4 * 1024 * 1024, 64 * 1024 * 1024);
            (clamped + 4095) & !4095
        })
    }
}

mod allocation_group;
#[cfg(test)]
mod delegated;
#[cfg(test)]
pub(crate) use delegated::{CopyBackingRange,CopyMemberBatch};
#[cfg(test)]
pub use delegated::RemoteCopyLease;
mod device_io;
mod mapping;
mod retention;
pub use retention::AllocationRetention;
mod layout;
pub use layout::{LayoutPage, LayoutSpan, PackedLayoutPage};
pub use mapping::{PoolMapping,PoolDescriptor,PoolGrant};

/// Physical lifetime contains no allocator, slot state or free inventory.
/// Mappings retain this backing independently from logical allocation rights.
struct PhysicalBacking { pool_name:String,bytes:usize,slots:usize,storage:Box<dyn Backing>,gate:parking_lot::Mutex<()> }
enum SlotAuthority {
    Local(SlotArena),
    MasterLocal {arena:SlotArena,binding:super::CopyBackingBinding},
    CopyOnly(super::CopyBackingBinding),
    MasterRemote {arena:SlotArena,binding:super::CopyBackingBinding},
}
impl SlotAuthority {
    fn local(&self)->Option<&SlotArena> {match self {
        Self::Local(arena)|Self::MasterLocal {arena,..}|Self::MasterRemote {arena,..}=>Some(arena),Self::CopyOnly(_)=>None,
    }}
    fn binding(&self)->Option<&super::CopyBackingBinding> {match self {
        Self::Local(_)=>None,Self::CopyOnly(binding)|Self::MasterLocal {binding,..}|Self::MasterRemote {binding,..}=>Some(binding),
    }}
    fn matches(&self,registration:&SlotRegistration)->bool {match (self,registration) {
        (Self::Local(_),SlotRegistration::Local)=>true,
        (Self::CopyOnly(a),SlotRegistration::CopyOnly(b))|
        (Self::MasterLocal {binding:a,..},SlotRegistration::MasterLocal(b))|
        (Self::MasterRemote {binding:a,..},SlotRegistration::MasterRemote(b))=>a==b,
        _=>false,
    }}
    fn remote(&self)->bool {matches!(self,Self::MasterRemote {..})}
}
/// Startup intent is validated/replayed before allocating any slot table.
enum SlotRegistration {Local,MasterLocal(super::CopyBackingBinding),CopyOnly(super::CopyBackingBinding),MasterRemote(super::CopyBackingBinding)}
impl SlotRegistration {
    fn binding(&self)->Option<&super::CopyBackingBinding> {match self {
        Self::Local=>None,Self::CopyOnly(binding)|Self::MasterLocal(binding)|Self::MasterRemote(binding)=>Some(binding),
    }}
}
/// Geometry-only entry for a remote pool. No host allocation, file, device,
/// pointer, registration or byte IO exists in the master's process.
struct RemoteSlots;
impl Backing for RemoteSlots {}
struct Pool { members:std::sync::OnceLock<Arc<[Location]>>, load:parking_lot::Mutex<super::load::LoadFilter>,
    authority:SlotAuthority,physical:Arc<PhysicalBacking>,retiring:bool }
impl Pool {
    fn arena(&self)->Result<&SlotArena> {
        self.authority.local().ok_or_else(||DataFlowError::Invalid("copy-only backing has no local slot authority".into()))
    }
}
enum PinAuthority { Allocated(SlotPin), #[cfg(test)] Delegated }
enum PinPurpose { LocalIo, #[cfg(test)] RemoteCopy }
struct PinGroup { physical: Arc<PhysicalBacking>, pin: PinAuthority }
#[derive(Clone,Copy)]
enum PinExtent { Allocated(SlotKey), #[cfg(test)] Delegated(usize) }
impl PinExtent {
    fn bytes(self)->usize {
        match self {
            Self::Allocated(key)=>key.bytes(),
            #[cfg(test)]
            Self::Delegated(bytes)=>bytes,
        }
    }
}

/// No raw pointer or byte slice can escape a storage lease. The common layer
/// alone checks capabilities/access/bounds; byte backends cannot allocate/free.
pub(crate) struct StoragePin { group: Arc<PinGroup>, key: PinExtent, slot: usize, byte_offset: Option<usize>, access: Access }
impl StoragePin {
    #[inline]
    pub(super) fn device_address(&self, device: &super::backends::device::Device, offset: usize) -> u64 {
        if let Some(base_off) = self.byte_offset {
            device.address_at_byte(base_off, offset)
        } else {
            device.address(self.slot, offset)
        }
    }
    #[inline]
    pub(super) fn byte_offset(&self) -> usize {
        self.byte_offset.unwrap_or_else(|| self.slot * self.group.physical.bytes)
    }
    #[inline]
    pub(super) fn backing_id(&self) -> usize {
        Arc::as_ptr(&self.group.physical) as usize
    }
    pub(super) async fn content_digest(&self) -> Result<[u8; 32]> {
        self.content_digest_range(0, self.key.bytes()).await
    }
    pub(super) async fn content_digest_range(&self, start: usize, size: usize) -> Result<[u8; 32]> {
        self.check(start, size)?;
        if let Some(device) = self.group.physical.storage.device_io() {
            return device_io::content_digest_range(self, device, start, size).await;
        }
        let mut digest = blake3::Hasher::new();
        let mut scratch = vec![0; size.min(STAGING_BYTES)];
        for offset in (0..size).step_by(STAGING_BYTES) {
            let chunk = &mut scratch[..(size - offset).min(STAGING_BYTES)];
            self.read_range_async(start + offset, chunk).await?;
            digest.update(chunk);
        }
        Ok(*digest.finalize().as_bytes())
    }

    /// Another declared participant of the same joined producer. This retains
    /// the original exclusive SlotPin; it does not acquire a second writer.
    pub(super) fn retain_for_joined_producer(&self)->Self {
        Self {group:self.group.clone(),key:self.key,slot:self.slot,byte_offset:self.byte_offset,access:self.access}
    }
    pub(super) fn retain_completed_read(&self)->Self {
        Self {group:self.group.clone(),key:self.key,slot:self.slot,byte_offset:self.byte_offset,access:Access::Read}
    }
    pub(super) fn host_view(&self)->Result<super::HostView> {
        self.check(0,0)?;
        let base=self.group.physical.storage.host_address().ok_or_else(||DataFlowError::Invalid("Host mapped backing required".into()))?;
        Ok(super::HostView {address:base+self.byte_offset(),bytes:self.key.bytes()})
    }
    pub(super) fn host_export(&self)->Result<(std::fs::File,usize,usize,String)> {
        self.check(0,0)?;
        let file=self.group.physical.storage.host_file().ok_or_else(||DataFlowError::Invalid("Host mapped backing required".into()))?;
        let total = self.group.physical.storage.total_bytes().unwrap_or(self.group.physical.slots*self.group.physical.bytes);
        Ok((file.try_clone()?,self.byte_offset(),total,self.group.physical.pool_name.clone()))
    }
    pub(super) fn ipc_view(&self) -> Result<super::backends::device::ipc::IpcView> {
        self.check(0, 0)?;
        let device = self.group.physical.storage.device_io().ok_or_else(||DataFlowError::Invalid("IPC requires Device".into()))?;
        let mut view = if let Some(base_off) = self.byte_offset {
            device.ipc_view_at_byte(base_off, self.key.bytes())?
        } else {
            device.ipc_view(self.slot)?
        };
        view.bytes=self.key.bytes();Ok(view)
    }
    pub(super) fn registered_host(&self) -> Result<crate::transfer_engine::NativeBuffer> {
        if self.group.physical.storage.host_address().is_none() {return Err(DataFlowError::Invalid("registered Host route required".into()));}
        self.registered_remote()
    }
    pub(super) fn registered_remote(&self) -> Result<crate::transfer_engine::NativeBuffer> {
        self.check(0, 0)?;
        let range = if let Some(base_off) = self.byte_offset {
            self.group.physical.storage.registered_range_at(base_off, self.key.bytes())
        } else {
            self.group.physical.storage.registered_range(self.slot, self.key.bytes())
        };
        range
            .ok_or_else(|| DataFlowError::Invalid("registered remote route required".into()))
    }
    fn byte_storage(&self) -> Result<&dyn ByteStorage> {
        self.group.physical.storage.byte_io()
            .ok_or_else(|| DataFlowError::Invalid("backing requires a typed execution route, not synchronous byte IO".into()))
    }
    fn check(&self, offset: usize, len: usize) -> Result<()> {
        match (&self.group.pin,self.key) {
            (PinAuthority::Allocated(pin),PinExtent::Allocated(key))=>pin.validate(key)?,
            #[cfg(test)]
            (PinAuthority::Delegated,PinExtent::Delegated(_))=>{},
            #[cfg(test)]
            _=>return Err(DataFlowError::Invalid("physical pin authority mismatch".into())),
        }
        if !self.group.physical.storage.healthy() {
            return Err(DataFlowError::Quarantined("storage backend".into()));
        }
        if offset.checked_add(len).is_none_or(|end| end > self.key.bytes()) {
            return Err(DataFlowError::Invalid("storage range overflow".into()));
        }
        Ok(())
    }
    pub fn read_range(&self, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.check(offset, bytes.len())?;
        if let Some(base_off) = self.byte_offset {
            return self.byte_storage()?.read_at_byte(base_off + offset, bytes);
        }
        let unit=self.group.physical.bytes;let mut done=0;
        while done<bytes.len() {let at=offset+done;let len=(unit-at%unit).min(bytes.len()-done);
            self.byte_storage()?.read(self.slot+at/unit,at%unit,&mut bytes[done..done+len])?;done+=len;
        }Ok(())
    }
    pub fn write_range(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        if self.access != Access::Write { return Err(DataFlowError::Invalid("read-only storage pin".into())); }
        self.check(offset, bytes.len())?;
        if let Some(base_off) = self.byte_offset {
            return self.byte_storage()?.write_at_byte(base_off + offset, bytes);
        }
        let unit=self.group.physical.bytes;let mut done=0;
        while done<bytes.len() {let at=offset+done;let len=(unit-at%unit).min(bytes.len()-done);
            self.byte_storage()?.write(self.slot+at/unit,at%unit,&bytes[done..done+len])?;done+=len;
        }Ok(())
    }
    pub fn flush(&self) -> Result<()> {
        self.check(0, 0)?;
        self.byte_storage()?.flush()
    }
    async fn read_range_async(&self,offset:usize,bytes:&mut [u8])->Result<()> {
        self.check(offset,bytes.len())?;
        if !self.byte_storage()?.blocking_io() {return self.read_range(offset,bytes);}
        let pin=self.retain_for_joined_producer();let mut owned=vec![0;bytes.len()];
        let result=omni_native_runtime::io::submit_blocking(move || {
            pin.read_range(offset,&mut owned).map(|()|owned)
        })?.await.ok_or_else(||DataFlowError::Quarantined("native file read completion lost".into()))??;
        bytes.copy_from_slice(&result);Ok(())
    }
    async fn write_range_async(&self,offset:usize,bytes:&[u8])->Result<()> {
        self.check(offset,bytes.len())?;
        if self.access!=Access::Write {return Err(DataFlowError::Invalid("read-only storage pin".into()));}
        if !self.byte_storage()?.blocking_io() {return self.write_range(offset,bytes);}
        let pin=self.retain_for_joined_producer();let owned=bytes.to_vec();
        omni_native_runtime::io::submit_blocking(move ||pin.write_range(offset,&owned))?.await
            .ok_or_else(||DataFlowError::Quarantined("native file write completion lost".into()))?
    }
    async fn flush_async(&self)->Result<()> {
        if !self.byte_storage()?.blocking_io() {return self.flush();}
        let pin=self.retain_for_joined_producer();
        omni_native_runtime::io::submit_blocking(move ||pin.flush())?.await
            .ok_or_else(||DataFlowError::Quarantined("native file durability completion lost".into()))?
    }
    pub(super) fn quarantine(&self) {
        match &self.group.pin {
            PinAuthority::Allocated(pin) => pin.quarantine(),
            #[cfg(test)]
            PinAuthority::Delegated => {}
        }
        // A member owns no slot state. Unknown IO retains its backing through
        // IoGuard; the master must retain the original slot until real drain.
    }
    pub(super) fn read_only(&self)->bool {self.access==Access::Read}
}

pub(crate) struct MemoryPools {
    endpoint: String,
    epoch: u64,
    // None reserves the identity during setup. All backing work runs unlocked.
    pools: RwLock<HashMap<Location, Option<Arc<Pool>>>>,
    events: Arc<super::CapacityEvents>,
    generation_floor:std::sync::atomic::AtomicU64,
    cuda_pin_ordinal: std::sync::atomic::AtomicU32,
}
impl Default for MemoryPools {
    fn default() -> Self { Self::new("local".into(), 1).unwrap() }
}

struct Registration<'a> { pools: &'a MemoryPools, location: Location, committed: bool }
impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if !self.committed { self.pools.pools.write().remove(&self.location); }
    }
}

impl MemoryPools {
    pub fn load(&self, location:&Location, window:std::time::Duration)->Result<super::PoolLoad> {
        let pool=self.pool(location)?;
        let mut filter=pool.load.lock();
        let usage=super::PoolUsage {capacity:pool.arena()?.usable_capacity(),available:pool.arena()?.available(),page_bytes:pool.physical.bytes};
        Ok(filter.sample(usage,window,std::time::Instant::now()))
    }
    pub fn usage(&self,location:&Location)->Result<super::PoolUsage> {
        let pool=self.pool(location)?;
        Ok(super::PoolUsage {capacity:pool.arena()?.usable_capacity(),available:pool.arena()?.available(),page_bytes:pool.physical.bytes})
    }
    pub fn new(endpoint: String, epoch: u64) -> Result<Self> {
        if endpoint.is_empty() || epoch == 0 {
            return Err(DataFlowError::Invalid("endpoint and nonzero epoch are required".into()));
        }
        Ok(Self {
            endpoint,
            epoch,
            pools: RwLock::new(HashMap::new()),
            events: Arc::default(),
            generation_floor: std::sync::atomic::AtomicU64::new(0),
            cuda_pin_ordinal: std::sync::atomic::AtomicU32::new(u32::MAX),
        })
    }
    pub fn capacity_events(&self) -> Arc<super::CapacityEvents> { self.events.clone() }
    pub(in crate::memory) fn register(&self, location: Location, slots: usize, bytes: usize,
        create: impl FnOnce() -> Result<Box<dyn Backing>>) -> Result<()> {
        self.register_backing(location,slots,bytes,SlotRegistration::Local,create)
    }
    fn register_backing(&self,location:Location,slots:usize,bytes:usize,registration:SlotRegistration,
        create:impl FnOnce()->Result<Box<dyn Backing>>)->Result<()> {
        if slots==0 || slots>u32::MAX as usize || bytes==0 || slots.checked_mul(bytes).is_none() {
            return Err(DataFlowError::Invalid("physical backing geometry".into()));
        }
        if location.endpoint.is_empty() || location.epoch==0 || location.pool.is_empty() {
            return Err(DataFlowError::Invalid("pool endpoint/epoch/identity mismatch".into()));
        }
        if matches!(registration,SlotRegistration::MasterRemote(_)) {
            let binding=registration.binding().expect("remote authority binding");
            if location.endpoint==self.endpoint || binding.master_endpoint!=self.endpoint || binding.master_epoch!=self.epoch {
                return Err(DataFlowError::Invalid("remote slots require this MM as master and another member endpoint".into()));
            }
        } else if location.endpoint!=self.endpoint || location.epoch!=self.epoch {
            return Err(DataFlowError::Invalid("pool endpoint/epoch/identity mismatch".into()));
        }
        if let Some(binding)=registration.binding() {
            binding.validate()?;
            if matches!(registration,SlotRegistration::MasterLocal(_)) &&
                (binding.master_endpoint!=self.endpoint || binding.master_epoch!=self.epoch) {
                return Err(DataFlowError::Invalid("local master backing requires this MM as master".into()));
            }
        }
        let owns_slots=!matches!(registration,SlotRegistration::CopyOnly(_));
        let authority;
        {
            let mut pools = self.pools.write();
            if let Some(existing)=pools.get(&location) {
                return match existing {
                    Some(pool) if pool.retiring=>Err(DataFlowError::Quarantined("pool retirement is unconfirmed".into())),
                    Some(pool) if pool.physical.slots==slots && pool.physical.bytes==bytes && pool.authority.matches(&registration) => Ok(()),
                    Some(_)=>Err(DataFlowError::Invalid("registered pool geometry differs".into())),
                    None=>Err(DataFlowError::Busy("pool registration is initializing".into())),
                };
            }
            authority=match registration {
                SlotRegistration::Local=>SlotAuthority::Local(self.new_arena(slots,bytes)?),
                SlotRegistration::MasterLocal(binding)=>SlotAuthority::MasterLocal {arena:self.new_arena(slots,bytes)?,binding},
                SlotRegistration::CopyOnly(binding)=>SlotAuthority::CopyOnly(binding),
                SlotRegistration::MasterRemote(binding)=>SlotAuthority::MasterRemote {arena:self.new_arena(slots,bytes)?,binding},
            };
            pools.insert(location.clone(), None);
        }
        let mut registration = Registration { pools: self, location: location.clone(), committed: false };
        let backing = create()?;
        let mut pre_pin_host_backings: Vec<Arc<PhysicalBacking>> = Vec::new();
        let pre_pin_ordinal: Option<u32> = if let Some(device) = backing.device_io() {
            let ordinal = device.ordinal();
            if self.cuda_pin_ordinal.compare_exchange(
                u32::MAX,
                ordinal,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ).is_ok() {
                let pools = self.pools.read();
                for existing in pools.values().flatten() {
                    if !existing.retiring && existing.physical.storage.host_address().is_some() {
                        pre_pin_host_backings.push(existing.physical.clone());
                    }
                }
                Some(ordinal)
            } else {
                None
            }
        } else if backing.host_address().is_some() {
            let known = self.cuda_pin_ordinal.load(std::sync::atomic::Ordering::Acquire);
            (known != u32::MAX).then_some(known)
        } else {
            None
        };
        if backing.host_address().is_some() {
            if let Some(ordinal) = pre_pin_ordinal {
                let _ = backing.cuda_pinned_host_address(ordinal);
            }
        }
        let pool = Arc::new(Pool { members:std::sync::OnceLock::new(), load:Default::default(), authority, physical:Arc::new(PhysicalBacking {pool_name:location.pool.clone(),bytes,slots,storage:backing,gate:parking_lot::Mutex::new(())}),retiring:false });
        // Publish the notification identity before exposing allocatable slots.
        if owns_slots {self.events.registered(location.clone(),slots,bytes);}
        self.pools.write().insert(location, Some(pool));
        registration.committed = true;
        if let Some(ordinal) = pre_pin_ordinal {
            for host_physical in pre_pin_host_backings {
                let _ = host_physical.storage.cuda_pinned_host_address(ordinal);
            }
        }
        Ok(())
    }
    fn new_arena(&self,slots:usize,bytes:usize)->Result<SlotArena> {
        Ok(SlotArena::with_generation_floor(slots,bytes,MAX_RESERVATION_SLOTS,
            self.generation_floor.load(std::sync::atomic::Ordering::Acquire))?)
    }
    /// Master-local allocation authority for remote physical capacity. The
    /// member's copy-only registration is separate and must be confirmed before
    /// activation. This installs no remote IO permission or readiness vote.
    pub fn register_remote_slots(&self,location:Location,slots:usize,bytes:usize,binding:super::CopyBackingBinding)->Result<()> {
        self.register_backing(location,slots,bytes,SlotRegistration::MasterRemote(binding),||Ok(Box::new(RemoteSlots)))
    }
    /// Register physical capacity for a master-owned slot domain. This does
    /// not grant IO access and never creates an arena or capacity-wait tickets.
    /// Copy authorization must retain this backing through the real IO fence.
    pub fn register_copy_backing(&self,location:Location,slots:usize,bytes:usize,
        config:super::PhysicalPoolConfig,binding:super::CopyBackingBinding,engine:Option<&NativeEngine>)->Result<()> {
        self.register_managed_backing(location,slots,bytes,config,SlotRegistration::CopyOnly(binding),engine)
    }
    pub fn register_master_backing(&self,location:Location,slots:usize,bytes:usize,
        config:super::PhysicalPoolConfig,binding:super::CopyBackingBinding,engine:Option<&NativeEngine>)->Result<()> {
        self.register_managed_backing(location,slots,bytes,config,SlotRegistration::MasterLocal(binding),engine)
    }
    fn register_managed_backing(&self,location:Location,slots:usize,bytes:usize,
        config:super::PhysicalPoolConfig,registration:SlotRegistration,engine:Option<&NativeEngine>)->Result<()> {
        use super::PhysicalPoolConfig;
        match (&config,&location.storage) {
            (PhysicalPoolConfig::Host,StorageMedium::Host {pinned:false,..})=>(),
            (PhysicalPoolConfig::Device {..},StorageMedium::Device {..})=>(),
            (PhysicalPoolConfig::File {..},StorageMedium::File {volume}) if !volume.is_empty()=>(),
            _=>return Err(DataFlowError::Invalid("managed backing requires matching fixed physical storage".into())),
        }
        let storage=location.storage.clone();
        self.register_backing(location,slots,bytes,registration,||match config {
            PhysicalPoolConfig::Host=>{
                let numa = match storage { StorageMedium::Host { numa, .. } => numa, _ => None };
                match engine {
                    Some(engine)=>Ok(Box::new(RegisteredHost::new_with_numa(engine,slots,bytes,numa)?) as Box<dyn Backing>),
                    None=>Ok(Box::new(Host::try_new(slots,bytes)?) as Box<dyn Backing>),
                }
            },
            PhysicalPoolConfig::Device { kind }=>{
                let StorageMedium::Device {device}=storage else {unreachable!()};
                let mut backing=super::backends::device::Device::new_with_kind(kind,device,slots,bytes)?;
                backing.set_events(self.events.clone());
                match engine {
                    Some(engine)=>super::backends::device::RegisteredDevice::backing(backing,engine,slots,bytes),
                    None=>Ok(Box::new(backing) as Box<dyn Backing>),
                }
            },
            PhysicalPoolConfig::File {directory,durability}=>Ok(Box::new(FileStorage::temporary(&directory,slots,bytes,durability)?) as Box<dyn Backing>),
            PhysicalPoolConfig::DeviceOnDemand { .. }=>unreachable!("fixed storage validated"),
        })
    }
    fn check_host(location: &Location) -> Result<()> {
        if !matches!(location.storage, StorageMedium::Host { pinned: false, .. }) {
            return Err(DataFlowError::Invalid("unsupported Host pool configuration".into()));
        }
        Ok(())
    }
    pub fn register_host(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        Self::check_host(&location)?;
        self.register(location, slots, bytes, || Ok(Box::new(Host::try_new(slots, bytes)?)))
    }
    pub fn register_device(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.register_device_with_kind(location, slots, bytes, super::DeviceKind::Cuda)
    }
    pub fn register_device_with_kind(&self, location: Location, slots: usize, bytes: usize, kind: super::DeviceKind) -> Result<()> {
        let StorageMedium::Device { device } = location.storage else {
            return Err(DataFlowError::Invalid("Device pool configuration required".into()));
        };
        self.register(location, slots, bytes, || {
            let mut backing = super::backends::device::Device::new_with_kind(kind, device, slots, bytes)?;
            backing.set_events(self.events.clone());
            Ok(Box::new(backing))
        })
    }
    pub fn register_device_on_demand(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.register_device_on_demand_with_kind(location, slots, bytes, super::DeviceKind::Cuda)
    }
    pub fn register_device_on_demand_with_kind(&self, location: Location, slots: usize, bytes: usize, kind: super::DeviceKind) -> Result<()> {
        let StorageMedium::Device { device }=location.storage else {
            return Err(DataFlowError::Invalid("Device pool configuration required".into()));
        };
        self.register(location, slots, bytes, || {
            let mut backing=super::backends::device::Device::on_demand_with_kind(kind, device, bytes)?;
            backing.set_events(self.events.clone());
            Ok(Box::new(backing))
        })
    }
    pub fn register_registered_host(&self, location: Location, slots: usize, bytes: usize, engine: &NativeEngine) -> Result<()> {
        Self::check_host(&location)?;
        let numa = match location.storage { StorageMedium::Host { numa, .. } => numa, _ => None };
        self.register(location, slots, bytes, || Ok(Box::new(RegisteredHost::new_with_numa(engine, slots, bytes, numa)?)))
    }
    pub fn register_device_remote(&self,location:Location,slots:usize,bytes:usize,engine:&NativeEngine)->Result<()> {
        self.register_device_remote_with_kind(location, slots, bytes, engine, super::DeviceKind::Cuda)
    }
    pub fn register_device_remote_with_kind(&self,location:Location,slots:usize,bytes:usize,engine:&NativeEngine,kind:super::DeviceKind)->Result<()> {
        let StorageMedium::Device {device}=location.storage else {return Err(DataFlowError::Invalid("Device pool configuration required".into()));};
        self.register(location,slots,bytes,|| {
            let mut backing=super::backends::device::Device::new_with_kind(kind,device,slots,bytes)?;
            backing.set_events(self.events.clone());
            super::backends::device::RegisteredDevice::backing(backing,engine,slots,bytes)
        })
    }
    pub fn remote_direct(&self,location:&Location)->Result<bool> {
        let pool=self.pool(location)?;
        Ok(pool.physical.storage.registered_range(0,1).is_some())
    }
    pub fn register_file(&self, location: Location, path: &Path, slots: usize, bytes: usize, durability: FileDurability) -> Result<()> {
        if !matches!(&location.storage, StorageMedium::File { volume } if !volume.is_empty()) {
            return Err(DataFlowError::Invalid("invalid File pool configuration".into()));
        }
        self.register(location, slots, bytes, || Ok(Box::new(FileStorage::new(path, slots, bytes, durability)?)))
    }
    pub fn register_temporary_file(&self, location: Location, directory: &Path, slots: usize, bytes: usize, durability: FileDurability) -> Result<()> {
        if !matches!(&location.storage, StorageMedium::File { volume } if !volume.is_empty()) {
            return Err(DataFlowError::Invalid("invalid File pool configuration".into()));
        }
        self.register(location, slots, bytes, || Ok(Box::new(FileStorage::temporary(directory, slots, bytes, durability)?)))
    }
    pub(crate) fn register_packed_file_pool(
        &self,
        location: Location,
        slots: usize,
        bytes: usize,
        volume: Arc<PackedFileVolume>,
        comp_offset: usize,
    ) -> Result<()> {
        if !matches!(&location.storage, StorageMedium::File { volume } if !volume.is_empty()) {
            return Err(DataFlowError::Invalid("invalid File pool configuration".into()));
        }
        self.register(location, slots, bytes, || {
            Ok(Box::new(PackedFileView::new(volume, comp_offset, bytes)?))
        })
    }
    fn pool(&self, location: &Location) -> Result<Arc<Pool>> {
        let pool = self.pools.read().get(location).cloned()
            .ok_or_else(|| DataFlowError::NotFound("physical storage pool".into()))?
            .ok_or_else(|| DataFlowError::Busy("pool initializing".into()))?;
        if pool.retiring || !pool.physical.storage.healthy() { return Err(DataFlowError::Quarantined("storage backend".into())); }
        Ok(pool)
    }
    /// Explicit cold-path teardown. Arc ownership includes mappings, actual
    /// producer/reader pins and quarantined exposures, independently of slots.
    pub fn retire(&self,location:&Location)->Result<()> {
        let pool={let mut pools=self.pools.write();
            let Some(entry)=pools.get_mut(location) else {return Ok(());};
            let pool=entry.as_ref().ok_or_else(||DataFlowError::Busy("pool registration/retirement in progress".into()))?;
            if Arc::strong_count(pool)!=1 || Arc::strong_count(&pool.physical)!=1 || pool.authority.local().is_some_and(|arena|arena.available()!=arena.usable_capacity()) {
                return Err(DataFlowError::Busy("pool still has allocations, mappings or IO owners".into()));
            }
            entry.take().unwrap()
        };
        let mut pool=Arc::try_unwrap(pool).unwrap_or_else(|_|unreachable!("exclusive pool retirement"));
        pool.retiring=true;
        // No metadata lock crosses native unregister/free.
        if let Err(error)=Arc::get_mut(&mut pool.physical).expect("exclusive backing retirement").storage.retire() {self.pools.write().insert(location.clone(),Some(Arc::new(pool)));return Err(error);}
        let owns_slots=pool.authority.local().is_some();
        if let Some(arena)=pool.authority.local() {self.generation_floor.fetch_max(arena.generation_floor(),std::sync::atomic::Ordering::AcqRel);}
        drop(pool);
        if owns_slots {self.events.retired(location);}
        self.pools.write().remove(location);
        Ok(())
    }
    pub fn allocate_batch(&self, location: &Location, bytes: usize, count: usize) -> Result<Vec<Allocation>> {
        let pool = self.pool(location)?;
        let keys=pool.arena()?.reserve_batch(count, bytes)?;self.events.allocated();
        Allocation::from_slots(location,pool.arena()?,keys)
    }
    pub fn allocate_buffers(&self,location:&Location,requests:&[(usize,usize)])->Result<Vec<Allocation>> {
        let pool=self.pool(location)?;
        let base_alignment=if pool.physical.storage.device_io().is_some() {256} else {4096};
        if requests.iter().any(|(_,alignment)|*alignment>base_alignment) {return Err(DataFlowError::Invalid("buffer alignment exceeds backing guarantee".into()));}
        // CPU mmap and CUDA backing are each one contiguous region. File runs
        // also use the same authority; byte routes split at backing units.
        let arena=pool.arena()?;
        let keys=arena.reserve_buffers(requests).map_err(|error| {
            if error==crate::core::memory::ArenaError::Capacity {
                let (free_bytes,largest_run_bytes)=arena.free_buffer_capacity();
                DataFlowError::Capacity(format!("buffer pool {location:?}: requested_bytes={:?}, capacity_bytes={}, free_bytes_snapshot={free_bytes}, largest_run_bytes_snapshot={largest_run_bytes}",
                    requests.iter().map(|(bytes,_)|*bytes).collect::<Vec<_>>(),pool.physical.slots*pool.physical.bytes))
            } else {error.into()}
        })?;self.events.allocated();
        Allocation::from_slots(location,arena,keys)
    }
    pub fn allocate_requests(&self, location: &Location, bytes: usize, counts: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> {
        let results=self.pool(location)?.arena()?.reserve_requests(counts, bytes)?;
        if results.iter().any(|r|r.is_ok()) {self.events.allocated();}
        let pool=self.pool(location)?;let arena=pool.arena()?;
        Ok(results.into_iter().map(|result|result.map_err(DataFlowError::from)
            .and_then(|keys|Allocation::from_slots(location,arena,keys))).collect())
    }
    pub fn free_batch(&self, allocations: &[Allocation]) -> Result<()> {
        let first = allocations.first().ok_or_else(|| DataFlowError::Invalid("empty allocation batch".into()))?;
        if allocations.len() > MAX_RESERVATION_SLOTS || allocations.iter().any(|a| a.location != first.location) {
            return Err(DataFlowError::Invalid("free batch must address one pool and at most 65536 slots".into()));
        }
        let keys = allocations.iter().map(Allocation::slot_key).collect::<Result<Vec<_>>>()?;
        let pool=self.pool(&first.location)?;
        let device=pool.physical.storage.device_io().filter(|d|d.is_on_demand());
        let _physical=device.map(|_|pool.physical.gate.lock());
        let release=pool.arena()?.begin_free_batch(&keys)?;
        if let Some(device)=device {device.release_segments(&keys)?;}
        release.complete();
        self.events.freed(&first.location);
        Ok(())
    }
    pub fn pin(&self, allocation: &Allocation, access: Access) -> Result<StoragePin> {
        Ok(self.pin_many(&[(allocation.clone(), access)])?.remove(0))
    }
    pub fn prepare_device_write(&self, allocations: &[Allocation]) -> Result<super::DeviceWrite> {
        self.prepare_device_access(allocations,Access::Write)
    }
    pub fn prepare_host_write(&self,allocations:&[Allocation])->Result<super::HostWrite> {
        self.prepare_host_access(allocations,Access::Write)
    }
    pub fn prepare_host_read(&self,allocations:&[Allocation])->Result<super::HostRead> {
        self.prepare_host_access(allocations,Access::Read).map(super::HostRead::new)
    }
    fn prepare_host_access(&self,allocations:&[Allocation],access:Access)->Result<super::HostWrite> {
        let pins=self.pin_many(&allocations.iter().cloned().map(|a|(a,access)).collect::<Vec<_>>())?;
        let views=pins.iter().map(StoragePin::host_view).collect::<Result<Vec<_>>>()?;
        Ok(super::HostWrite::new(pins,views,access==Access::Read))
    }
    pub fn prepare_device_read(&self, allocations:&[Allocation])->Result<super::DeviceRead> {
        self.prepare_device_access(allocations,Access::Read).map(super::DeviceRead::new)
    }
    fn prepare_device_access(&self,allocations:&[Allocation],access:Access)->Result<super::DeviceWrite> {
        let pins = self.pin_many(&allocations.iter().cloned().map(|a| (a, access)).collect::<Vec<_>>())?;
        let mut views = Vec::with_capacity(pins.len());
        for pin in &pins {
            pin.check(0, 0)?;
            let device = pin.group.physical.storage.device_io()
                .ok_or_else(|| DataFlowError::Invalid("producer requires Device backing".into()))?;
            if views.first().is_some_and(|v: &super::DeviceWriteView| v.device != device.ordinal()) {
                return Err(DataFlowError::Invalid("producer batch spans devices".into()));
            }
            views.push(super::DeviceWriteView { address: pin.device_address(device, 0), bytes: pin.key.bytes(), device: device.ordinal() });
        }
        let event = pins[0].group.physical.storage.device_io().unwrap().producer_event()?;
        Ok(super::DeviceWrite::new(pins, event, views))
    }
    pub(super) fn pin_many(&self, requests: &[(Allocation, Access)]) -> Result<Vec<StoragePin>> {
        self.pin_many_for(requests,PinPurpose::LocalIo)
    }
    fn pin_many_for(&self,requests:&[(Allocation,Access)],purpose:PinPurpose)->Result<Vec<StoragePin>> {
        if requests.is_empty() || requests.len() > MAX_SLOTS * 2 {
            return Err(DataFlowError::Invalid("invalid pin batch size".into()));
        }
        let mut location_ids: ahash::AHashMap<&Location, usize> = ahash::AHashMap::new();
        let mut group_locs: Vec<&Location> = Vec::new();
        let mut groups: Vec<ahash::AHashMap<SlotKey, Access>> = Vec::new();
        let mut count = 0;
        // All identities and intra-batch hazards are checked before any pin/IO.
        for (allocation, access) in requests {
            let key = allocation.slot_key()?;
            let loc_idx = match location_ids.get(&allocation.location) {
                Some(&idx) => idx,
                None => {
                    let idx = group_locs.len();
                    location_ids.insert(&allocation.location, idx);
                    group_locs.push(&allocation.location);
                    groups.push(ahash::AHashMap::new());
                    idx
                }
            };
            let group = &mut groups[loc_idx];
            if let Some(previous) = group.get(&key) {
                if *previous != Access::Read || *access != Access::Read {
                    return Err(DataFlowError::Invalid("overlapping batch writes or read/write alias".into()));
                }
            } else { group.insert(key, *access); count += 1; }
        }
        if count > MAX_SLOTS { return Err(DataFlowError::Invalid("pin batch exceeds distinct slot limit".into())); }
        // Lock pools in deterministic ascending Location order to avoid lock-order inversion.
        let mut order: Vec<usize> = (0..group_locs.len()).collect();
        order.sort_by(|&a, &b| group_locs[a].cmp(group_locs[b]));
        let mut pinned: ahash::AHashMap<(usize, SlotKey), (Arc<PinGroup>, Option<usize>)> = ahash::AHashMap::with_capacity(count);
        for loc_idx in order {
            let location = group_locs[loc_idx];
            let pool = self.pool(location)?;
            match purpose {
                PinPurpose::LocalIo if pool.authority.remote()=>return Err(DataFlowError::Invalid("remote slots have no local physical IO authority".into())),
                #[cfg(test)]
                PinPurpose::RemoteCopy if !matches!(&pool.authority,SlotAuthority::MasterRemote {..}|SlotAuthority::MasterLocal {..})=>
                    return Err(DataFlowError::Invalid("remote copy pin requires original master slot authority".into())),
                _=>{},
            }
            let mut keys: Vec<_> = groups[loc_idx].drain().collect();
            keys.sort_unstable_by_key(|(k, _)| *k);
            let device=pool.physical.storage.device_io().filter(|d|d.is_on_demand());
            let _physical=device.map(|_|pool.physical.gate.lock());
            let pin = pool.arena()?.pin_batch(&keys)?;
            if let Some(device)=device {device.ensure_segments(&keys.iter().map(|(k,_)|*k).collect::<Vec<_>>())?;}
            drop(_physical);
            // Admission stays atomic for this pool, but lifetime follows the
            // exact allocation. A completed subview of one field must not keep
            // a sibling allocation pinned after its last backing owner drops.
            for (key,pin) in pin.into_allocations() {
                pinned.insert((loc_idx, key), (Arc::new(PinGroup { physical:pool.physical.clone(), pin:PinAuthority::Allocated(pin) }), None));
            }
        }
        // A later pool failure above drops every earlier pin before returning.
        Ok(requests.iter().map(|(allocation, access)| {
            let key = allocation.slot_key().unwrap();
            let loc_idx = location_ids[&allocation.location];
            let (group, byte_offset) = &pinned[&(loc_idx, key)];
            StoragePin {
                group: group.clone(), key: PinExtent::Allocated(key),
                slot: allocation.slot as usize, byte_offset: *byte_offset, access: *access,
            }
        }).collect())
    }
    pub fn write(&self, allocation: &Allocation, bytes: &[u8]) -> Completion {
        if bytes.len() != allocation.bytes { return Completion::FailedSafe("physical write size mismatch".into()); }
        let pin = match self.pin(allocation, Access::Write) {
            Ok(pin) => pin, Err(error) => return failed(error),
        };
        let io = IoGuard::new(vec![pin]);
        let pin = &io.pins()[0];
        let result = if pin.group.physical.storage.device_io().is_some() {
            device_io::write(pin, bytes)
        } else { pin.write_range(0, bytes).and_then(|_| pin.flush()) };
        io.finish(completion(result))
    }
    /// Attempt only an explicitly nonblocking backing capability. Device
    /// copies and unsupported/cold file reads return None, never synchronous IO.
    pub fn try_read(&self, allocation: &Allocation) -> Result<Option<Vec<u8>>> {
        let io=IoGuard::new(vec![self.pin(allocation,Access::Read)?]);
        let mut bytes=Vec::new();
        let result=(|| -> Result<bool> {
            let pin=&io.pins()[0];pin.check(0,allocation.bytes)?;
            let Some(backing)=pin.group.physical.storage.byte_io() else {return Ok(false);};
            bytes.resize(allocation.bytes,0);
            if let Some(base_off) = pin.byte_offset {
                return backing.try_read_at_byte(base_off, &mut bytes);
            }
            let unit=pin.group.physical.bytes;let mut done=0;
            while done<bytes.len() {
                let len=unit.min(bytes.len()-done);
                if !backing.try_read(pin.slot+done/unit,0,&mut bytes[done..done+len])? {return Ok(false);}
                done+=len;
            }
            Ok(true)
        })();
        // Every try_read return guarantees no outstanding backend access.
        io.finish(Completion::Complete);
        result.map(|ready|ready.then_some(bytes))
    }
    pub fn read(&self, allocation: &Allocation) -> Result<Vec<u8>> {
        let io = IoGuard::new(vec![self.pin(allocation, Access::Read)?]);
        let mut bytes = vec![0; allocation.bytes];
        let pin = &io.pins()[0];
        let result = if pin.group.physical.storage.device_io().is_some() {
            device_io::read(pin, &mut bytes)
        } else { pin.read_range(0, &mut bytes) };
        io.finish(match &result {
            Ok(()) => Completion::Complete,
            Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason.clone()),
            Err(error) => Completion::FailedSafe(error.to_string()),
        });
        result.map(|_| bytes)
    }
    fn prepare_write(&self,writes:&[(Allocation,Vec<u8>)])->Result<Vec<StoragePin>> {
        if writes.is_empty() || writes.len() > MAX_SLOTS || writes.iter().any(|(a,b)| a.bytes != b.len()) {
            return Err(DataFlowError::Invalid("physical write batch bounds or size mismatch".into()));
        }
        self.pin_many(&writes.iter().map(|(a,_)| (a.clone(),Access::Write)).collect::<Vec<_>>())
    }
    pub(crate) async fn write_batch_async(&self,writes:&[(Allocation,Vec<u8>)])->Completion {
        let pins=match self.prepare_write(writes) {Ok(pins)=>pins,Err(error)=>return failed(error)};
        let io=IoGuard::new(pins);
        let result=async {
            for pin in io.pins() {pin.check(0,0)?;if pin.group.physical.storage.device_io().is_none() {pin.byte_storage()?;}}
            device_io::write_batch_async(io.pins(),writes).await?;
            let mut flushed=BTreeSet::new();
            for (pin,(_,bytes)) in io.pins().iter().zip(writes) {
                if pin.group.physical.storage.device_io().is_none() {
                    for (index,wave) in bytes.chunks(STAGING_BYTES).enumerate() {pin.write_range_async(index*STAGING_BYTES,wave).await?;}
                    flushed.insert(Arc::as_ptr(&pin.group.physical) as usize);
                }
            }
            for pin in io.pins() {if flushed.remove(&(Arc::as_ptr(&pin.group.physical) as usize)) {pin.flush_async().await?;}}
            Ok(())
        }.await;
        io.finish(completion(result))
    }
    /// Zero-copy read of arbitrary allocations (Device GPU/NPU, Host, or File)
    /// directly into a caller-owned host buffer `(host_base, host_len)` at
    /// per-allocation offsets. When `host_device_registered` is true, GPU/NPU
    /// Device allocations run batched direct D2H DMA straight into the buffer.
    pub(crate) async unsafe fn read_allocations_to_host_buf_async(
        &self,
        sources: &[(Allocation, usize, usize)],
        host_base: usize,
        host_len: usize,
        host_device_registered: bool,
    ) -> Completion {
        if sources.is_empty() || sources.len() > MAX_SLOTS {
            return failed(DataFlowError::Invalid("direct host read batch bounds".into()));
        }
        let requests: Vec<(Allocation, Access)> = sources
            .iter()
            .map(|(alloc, _, _)| (alloc.clone(), Access::Read))
            .collect();
        let pins = match self.pin_many(&requests) {
            Ok(pins) => pins,
            Err(err) => return failed(err),
        };
        let spans: Vec<(usize, usize)> = sources.iter().map(|&(_, off, len)| (off, len)).collect();
        let io = IoGuard::new(pins);
        let result = device_io::read_pins_to_host_buf_async(
            io.pins(),
            &spans,
            host_base,
            host_len,
            host_device_registered,
        )
        .await;
        io.finish(completion(result))
    }

    /// Zero-copy write from a caller-owned host buffer `(host_base, host_len)`
    /// directly into target allocations (Device GPU/NPU, Host, or File). When
    /// `host_device_registered` is true, GPU/NPU Device targets run batched
    /// direct H2D DMA straight from the buffer.
    pub(crate) async unsafe fn write_host_buf_to_allocations_async(
        &self,
        targets: &[(Allocation, usize, usize)],
        host_base: usize,
        host_len: usize,
        host_device_registered: bool,
    ) -> Completion {
        if targets.is_empty() || targets.len() > MAX_SLOTS {
            return failed(DataFlowError::Invalid("direct host write batch bounds".into()));
        }
        let requests: Vec<(Allocation, Access)> = targets
            .iter()
            .map(|(alloc, _, _)| (alloc.clone(), Access::Write))
            .collect();
        let pins = match self.pin_many(&requests) {
            Ok(pins) => pins,
            Err(err) => return failed(err),
        };
        let spans: Vec<(usize, usize)> = targets.iter().map(|&(_, off, len)| (off, len)).collect();
        let io = IoGuard::new(pins);
        let result = device_io::write_host_buf_to_pins_async(
            io.pins(),
            &spans,
            host_base,
            host_len,
            host_device_registered,
        )
        .await;
        io.finish(completion(result))
    }

    #[cfg(test)]
    pub fn write_batch(&self, writes: &[(Allocation, Vec<u8>)]) -> Completion {
        omni_native_runtime::task::block_on(self.write_batch_async(writes))
    }
    fn prepare_copy_bounded(&self,copies:&[(Allocation,Allocation,usize)])->Result<(Vec<StoragePin>,Vec<device_io::CopyRoute>)> {
        if copies.is_empty() || copies.len() > MAX_SLOTS {
            return Err(DataFlowError::Invalid("invalid copy batch size".into()));
        }
        let mut requests = Vec::with_capacity(copies.len() * 2);
        let mut routes = Vec::with_capacity(copies.len());
        for (source, target, copy_bytes) in copies {
            if *copy_bytes > source.bytes || *copy_bytes > target.bytes {
                return Err(DataFlowError::Invalid("copy byte bound exceeds page size".into()));
            }
            let index = requests.len();
            requests.push((source.clone(), Access::Read));
            let target_index = if source == target { None } else {
                requests.push((target.clone(), Access::Write)); Some(index + 1)
            };
            routes.push((index, 0, target_index, 0, *copy_bytes));
        }
        Ok((self.pin_many(&requests)?, routes))
    }
    pub(crate) async fn copy_batch_bounded_async(&self,copies:&[(Allocation,Allocation,usize)])->Completion {
        let (pins,routes)=match self.prepare_copy_bounded(copies) {Ok(value)=>value,Err(error)=>return failed(error)};
        let io=IoGuard::new(pins);
        let result=device_io::copy_async(io.pins(),&routes).await;
        io.finish(completion(result))
    }
    fn prepare_copy_sliced(&self, copies: &[(Allocation, usize, Allocation, usize, usize)]) -> Result<(Vec<StoragePin>, Vec<device_io::CopyRoute>)> {
        if copies.is_empty() || copies.len() > MAX_SLOTS {
            return Err(DataFlowError::Invalid("invalid sliced copy batch size".into()));
        }
        let mut requests = Vec::with_capacity(copies.len() * 2);
        let mut read_index: HashMap<(Location, u32, u64), usize> = HashMap::new();
        let mut routes = Vec::with_capacity(copies.len());
        for (source, source_offset, target, target_offset, copy_bytes) in copies {
            if source_offset.checked_add(*copy_bytes).is_none_or(|end| end > source.bytes)
                || target_offset.checked_add(*copy_bytes).is_none_or(|end| end > target.bytes)
            {
                return Err(DataFlowError::Invalid("sliced copy byte bound exceeds allocation size".into()));
            }
            if source == target && source_offset != target_offset {
                return Err(DataFlowError::Invalid("sliced copy target aliases source at different offset".into()));
            }
            if source == target {
                let index = requests.len();
                requests.push((source.clone(), Access::Read));
                routes.push((index, *source_offset, None, *target_offset, *copy_bytes));
            } else {
                let key = (source.location.clone(), source.slot, source.generation);
                let src_idx = match read_index.get(&key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = requests.len();
                        requests.push((source.clone(), Access::Read));
                        read_index.insert(key, idx);
                        idx
                    }
                };
                let dst_idx = requests.len();
                requests.push((target.clone(), Access::Write));
                routes.push((src_idx, *source_offset, Some(dst_idx), *target_offset, *copy_bytes));
            }
        }
        Ok((self.pin_many(&requests)?, routes))
    }
    pub(crate) async fn copy_batch_sliced_async(&self, copies: &[(Allocation, usize, Allocation, usize, usize)]) -> Completion {
        let (pins, routes) = match self.prepare_copy_sliced(copies) { Ok(value) => value, Err(error) => return failed(error) };
        let io = IoGuard::new(pins);
        let result = device_io::copy_async(io.pins(), &routes).await;
        io.finish(completion(result))
    }
    fn prepare_copy_to_packed(&self, target: &Allocation, copies: &[(Allocation, usize, usize)]) -> Result<(Vec<StoragePin>, Vec<device_io::CopyRoute>)> {
        if copies.is_empty() || copies.len() >= MAX_SLOTS {
            return Err(DataFlowError::Invalid("invalid packed copy batch size".into()));
        }
        let mut ranges = Vec::with_capacity(copies.len());
        let mut requests = Vec::with_capacity(copies.len() + 1);
        requests.push((target.clone(), Access::Write));
        let mut routes = Vec::with_capacity(copies.len());
        for (source, target_offset, copy_bytes) in copies {
            if source == target {
                return Err(DataFlowError::Invalid("packed copy target aliases source".into()));
            }
            if *copy_bytes > source.bytes
                || target_offset.checked_add(*copy_bytes).is_none_or(|end| end > target.bytes)
            {
                return Err(DataFlowError::Invalid("packed copy byte bound exceeds allocation size".into()));
            }
            ranges.push((*target_offset, *target_offset + *copy_bytes));
            let src_idx = requests.len();
            requests.push((source.clone(), Access::Read));
            routes.push((src_idx, 0, Some(0), *target_offset, *copy_bytes));
        }
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(DataFlowError::Invalid("packed copy target slices overlap".into()));
            }
        }
        Ok((self.pin_many(&requests)?, routes))
    }
    pub(crate) async fn copy_batch_to_packed_async(&self, target: &Allocation, copies: &[(Allocation, usize, usize)]) -> Completion {
        let (pins, routes) = match self.prepare_copy_to_packed(target, copies) { Ok(value) => value, Err(error) => return failed(error) };
        let io = IoGuard::new(pins);
        let result = device_io::copy_async(io.pins(), &routes).await;
        io.finish(completion(result))
    }
    pub(crate) async fn copy_batch_async(&self,copies:&[(Allocation,Allocation)])->Completion {
        let bounded: Vec<_> = copies.iter().map(|(s, t)| (s.clone(), t.clone(), s.bytes)).collect();
        self.copy_batch_bounded_async(&bounded).await
    }
    pub fn reopen_exclusive_writable(&self, allocation: &Allocation) -> Result<Allocation> {
        let key = allocation.slot_key()?;
        let pool = self.pool(&allocation.location)?;
        let reopened = pool.arena()?.reopen_exclusive_writable(key)?;
        Ok(Allocation::from_slots(&allocation.location, pool.arena()?, vec![reopened])?.remove(0))
    }
    #[cfg(test)]
    pub fn copy_batch(&self, copies: &[(Allocation, Allocation)]) -> Completion {
        omni_native_runtime::task::block_on(self.copy_batch_async(copies))
    }
}

fn failed(error: DataFlowError) -> Completion { Completion::FailedSafe(error.to_string()) }
fn completion(result: Result<()>) -> Completion {
    match result { Ok(()) => Completion::Complete,
        Err(DataFlowError::Quarantined(reason)) => Completion::Unknown(reason),
        Err(DataFlowError::DeviceCapacity(ticket)) => Completion::Unavailable(ticket), Err(error) => failed(error) }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
#[cfg(test)]
mod device_tests;
#[cfg(test)]
mod producer_tests;
