//! Textures whose memory is shared with other APIs or processes.
//!
//! A shared texture is allocated by wgpu, so its memory is fully validated.
//! Its contents may be changed by other users of the memory, so wgpu only
//! lets it be used between [`Texture::begin_shared_access`] and
//! [`Texture::end_shared_access`]. Outside of an access, the texture is
//! released to the other users (a queue family ownership transfer on Vulkan,
//! the `COMMON` state on DX12).
//!
//! Accesses are ordered with the other users through [`SharedFence`]s, and,
//! for DMA-bufs, through the implicit synchronization of the kernel.
//!
//! Supported on Metal (`IOSurface`, `MTLSharedEvent`), on DX12 (shared heap
//! and fence, as NT handles), and on Vulkan (`IOSurface` and `MTLSharedEvent`
//! through `VK_EXT_metal_objects` on Apple platforms, opaque file descriptors
//! or Win32 handles elsewhere, and DMA-bufs on Linux and Android).

use alloc::sync::Arc;
use core::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering},
};

use thiserror::Error;
use wgt::error::{ErrorType, WebGpuError};

use crate::{
    device::{queue::Queue, resource::Device, DeviceError},
    lock::{rank, Mutex},
    resource::{
        CreateTextureError, DestroyedResourceError, Labeled, ParentDevice, ResourceErrorIdent,
        Texture, TextureDescriptor,
    },
};

/// The formats a shared texture can have.
///
/// DMA-bufs support the formats that have a `DRM_FORMAT_*` code: all but
/// `R32Float`.
pub const SHARED_TEXTURE_FORMATS: &[wgt::TextureFormat] = &[
    wgt::TextureFormat::Bgra8Unorm,
    wgt::TextureFormat::Rgba8Unorm,
    wgt::TextureFormat::R8Unorm,
    wgt::TextureFormat::Rgba16Float,
    wgt::TextureFormat::R32Float,
];

/// The kind of memory a shared texture is created with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SharedMemory<'a> {
    /// The native kind of the backend: an `IOSurface` on Apple platforms, a
    /// shared heap on DX12, an opaque file descriptor or Win32 handle on Vulkan.
    #[default]
    Native,
    /// A DMA-buf (Vulkan on Linux and Android), with one of the DRM format
    /// `modifiers`, or any modifier the driver supports if it is empty.
    /// Pass the modifiers the other users can import.
    DmaBuf { modifiers: &'a [u64] },
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum SharedTextureError {
    #[error("Shared textures are not supported by this device")]
    Unsupported,
    #[error("This device cannot create shared textures with this kind of memory")]
    UnsupportedMemory,
    #[error(
        "Shared textures must be 2D, with one mip level, one layer, one sample and no view formats"
    )]
    InvalidDescriptor,
    #[error(
        "Textures of format {0:?} with these usages cannot be shared with this kind of memory"
    )]
    UnsupportedFormat(wgt::TextureFormat),
    #[error("The native handle could not be exported")]
    ExportFailed,
    #[error("{0} is not a shared texture")]
    NotShared(ResourceErrorIdent),
    #[error("{0} is already being accessed")]
    AlreadyAccessed(ResourceErrorIdent),
    #[error("{0} is shared and is not being accessed")]
    NotAccessed(ResourceErrorIdent),
    #[error(transparent)]
    CreateTexture(#[from] CreateTextureError),
    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),
    #[error(transparent)]
    Device(#[from] DeviceError),
}

impl WebGpuError for SharedTextureError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::CreateTexture(e) => e.webgpu_error_type(),
            Self::Device(e) => e.webgpu_error_type(),
            _ => ErrorType::Validation,
        }
    }
}

/// One memory plane of a DMA-buf.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaBufPlane {
    pub offset: u64,
    pub stride: u64,
}

/// What importers of a DMA-buf need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaBufHandle {
    /// A new file descriptor, owned by the caller.
    pub fd: i32,
    /// The `DRM_FORMAT_*` four character code.
    pub fourcc: u32,
    /// The DRM format modifier.
    pub modifier: u64,
    /// The memory planes, of which the first `plane_count` are used.
    pub planes: [DmaBufPlane; 4],
    pub plane_count: u32,
}

/// Native handle of a shared texture's memory.
///
/// `IoSurface` is borrowed from the texture. The other variants are new
/// handles that the caller owns and must close.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SharedTextureHandle {
    /// An `IOSurfaceRef` (Metal, and Vulkan on Apple platforms).
    IoSurface(NonNull<c_void>),
    /// An NT handle to an `ID3D12Resource` (DX12).
    D3D12Resource(NonNull<c_void>),
    /// A `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` file descriptor, and
    /// the size of the dedicated allocation (Vulkan).
    VulkanOpaqueFd { fd: i32, size: u64 },
    /// A `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` NT handle, and the
    /// size of the dedicated allocation (Vulkan).
    VulkanOpaqueWin32 { handle: NonNull<c_void>, size: u64 },
    /// A DMA-buf (Vulkan on Linux and Android).
    DmaBuf(DmaBufHandle),
}

/// Native handle of a [`SharedFence`].
///
/// `MtlSharedEvent` is borrowed from the fence. The other variants are new
/// handles that the caller owns and must close.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SharedFenceHandle {
    /// An `id<MTLSharedEvent>` (Metal, and Vulkan on Apple platforms).
    MtlSharedEvent(NonNull<c_void>),
    /// An NT handle to an `ID3D12Fence` (DX12).
    D3D12Fence(NonNull<c_void>),
    /// A timeline semaphore `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`
    /// file descriptor (Vulkan).
    VulkanOpaqueFd(i32),
    /// A timeline semaphore `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT`
    /// NT handle (Vulkan).
    VulkanOpaqueWin32(NonNull<c_void>),
}

#[cfg(dma_buf)]
type SyncFileSlot = hal::vulkan::SyncFileSlot;
#[cfg(not(dma_buf))]
type SyncFileSlot = ();

#[derive(Debug)]
pub(crate) struct SharedTextureState {
    accessing: AtomicBool,
    /// The fence value the current access must wait for.
    wait: Mutex<Option<(RawSharedFence, u64)>>,
    #[cfg(dma_buf)]
    dma_buf: Option<hal::vulkan::DmaBuf>,
}

/// A fence of the backend that created it.
#[derive(Clone, Debug)]
enum RawSharedFence {
    #[cfg(metal)]
    Metal(hal::metal::SharedEvent),
    #[cfg(vulkan)]
    Vulkan(Arc<hal::vulkan::SharedSemaphore>),
    #[cfg(dx12)]
    Dx12(Arc<hal::dx12::SharedFence>),
}

#[cfg(any(metal, vulkan, dx12))]
fn hal_queue<Q: 'static>(queue: &Queue) -> Result<&Q, SharedTextureError> {
    queue
        .raw()
        .as_any()
        .downcast_ref()
        .ok_or(SharedTextureError::Unsupported)
}

impl RawSharedFence {
    fn completed_value(&self) -> u64 {
        match *self {
            #[cfg(metal)]
            Self::Metal(ref raw) => raw.signaled_value(),
            #[cfg(vulkan)]
            Self::Vulkan(ref raw) => raw.signaled_value().unwrap_or(0),
            #[cfg(dx12)]
            Self::Dx12(ref raw) => raw.signaled_value(),
        }
    }

    /// Makes the next submission on `queue` wait until the fence reaches `value`.
    fn stage_wait(&self, queue: &Queue, value: u64) -> Result<(), SharedTextureError> {
        let _ = (queue, value);
        match *self {
            #[cfg(metal)]
            Self::Metal(ref raw) => {
                hal_queue::<hal::metal::Queue>(queue)?.add_wait_event(raw.retained(), value);
                Ok(())
            }
            #[cfg(vulkan)]
            Self::Vulkan(ref raw) => {
                raw.stage_wait(hal_queue(queue)?, value);
                Ok(())
            }
            #[cfg(dx12)]
            Self::Dx12(ref raw) => {
                raw.stage_wait(hal_queue(queue)?, value);
                Ok(())
            }
        }
    }

    /// Makes the next submission on `queue` signal `value` once it completes.
    fn stage_signal(&self, queue: &Queue, value: u64) -> Result<(), SharedTextureError> {
        let _ = (queue, value);
        match *self {
            #[cfg(metal)]
            Self::Metal(ref raw) => {
                hal_queue::<hal::metal::Queue>(queue)?.add_signal_event(raw.retained(), value);
                Ok(())
            }
            #[cfg(vulkan)]
            Self::Vulkan(ref raw) => {
                raw.stage_signal(hal_queue(queue)?, value);
                Ok(())
            }
            #[cfg(dx12)]
            Self::Dx12(ref raw) => {
                raw.stage_signal(hal_queue(queue)?, value);
                Ok(())
            }
        }
    }
}

/// A timeline shared with other APIs, used to order accesses to shared textures.
#[derive(Debug)]
pub struct SharedFence {
    device: Arc<Device>,
    raw: RawSharedFence,
}

impl SharedFence {
    /// The last value signaled on this fence.
    pub fn completed_value(&self) -> u64 {
        self.raw.completed_value()
    }

    /// See [`SharedFenceHandle`] for the ownership of the handle.
    pub fn native_handle(&self) -> Result<SharedFenceHandle, SharedTextureError> {
        let _ = &self.device;
        match self.raw {
            #[cfg(metal)]
            RawSharedFence::Metal(ref raw) => Ok(SharedFenceHandle::MtlSharedEvent(raw.as_ptr())),
            #[cfg(vulkan)]
            RawSharedFence::Vulkan(ref raw) => {
                use hal::vulkan::SharedSemaphoreHandle as H;
                match raw.export().map_err(|_| SharedTextureError::ExportFailed)? {
                    #[cfg(target_vendor = "apple")]
                    H::MtlSharedEvent(event) => Ok(SharedFenceHandle::MtlSharedEvent(event)),
                    #[cfg(all(unix, not(target_vendor = "apple")))]
                    H::OpaqueFd(fd) => Ok(SharedFenceHandle::VulkanOpaqueFd(fd)),
                    #[cfg(windows)]
                    H::OpaqueWin32(handle) => NonNull::new(handle as *mut c_void)
                        .map(SharedFenceHandle::VulkanOpaqueWin32)
                        .ok_or(SharedTextureError::ExportFailed),
                }
            }
            #[cfg(dx12)]
            RawSharedFence::Dx12(ref raw) => {
                let device = self
                    .device
                    .raw()
                    .as_any()
                    .downcast_ref::<hal::dx12::Device>()
                    .ok_or(SharedTextureError::Unsupported)?;
                let handle = device
                    .export_fence_handle(raw)
                    .map_err(|_| SharedTextureError::ExportFailed)?;
                NonNull::new(handle.0)
                    .map(SharedFenceHandle::D3D12Fence)
                    .ok_or(SharedTextureError::ExportFailed)
            }
        }
    }
}

impl Device {
    /// Whether this device can create shared textures.
    pub fn supports_shared_textures(&self) -> bool {
        let raw_device = self.raw().as_any();
        let _ = raw_device;
        #[cfg(metal)]
        if raw_device.is::<hal::metal::Device>() {
            return true;
        }
        #[cfg(vulkan)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::vulkan::Device>() {
            return raw_device.supports_shared_memory();
        }
        #[cfg(dx12)]
        if raw_device.is::<hal::dx12::Device>() {
            return true;
        }
        false
    }

    /// Whether this device can create shared fences.
    pub fn supports_shared_fences(&self) -> bool {
        let raw_device = self.raw().as_any();
        let _ = raw_device;
        #[cfg(metal)]
        if raw_device.is::<hal::metal::Device>() {
            return true;
        }
        #[cfg(vulkan)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::vulkan::Device>() {
            return raw_device.supports_shared_semaphores();
        }
        #[cfg(dx12)]
        if raw_device.is::<hal::dx12::Device>() {
            return true;
        }
        false
    }

    pub fn create_shared_texture(
        self: &Arc<Self>,
        desc: &TextureDescriptor,
        memory: SharedMemory,
    ) -> Result<Arc<Texture>, SharedTextureError> {
        use crate::LabelHelpers as _;

        self.check_is_valid()?;
        if !self.supports_shared_textures() {
            return Err(SharedTextureError::Unsupported);
        }
        if desc.dimension != wgt::TextureDimension::D2
            || desc.size.depth_or_array_layers != 1
            || desc.mip_level_count != 1
            || desc.sample_count != 1
            || !desc.view_formats.is_empty()
        {
            return Err(SharedTextureError::InvalidDescriptor);
        }
        if !SHARED_TEXTURE_FORMATS.contains(&desc.format) {
            return Err(SharedTextureError::UnsupportedFormat(desc.format));
        }
        let (format_features, _) = self.validate_texture_descriptor_inner(desc)?;

        let hal_desc = hal::TextureDescriptor {
            label: desc.label.to_hal(self.instance_flags),
            size: desc.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: desc.dimension,
            format: desc.format,
            usage: crate::conv::map_texture_usage_for_texture(desc, &format_features),
            memory_flags: hal::MemoryFlags::empty(),
            view_formats: alloc::vec::Vec::new(),
            texture_binding_view_dimension: self.resolve_texture_binding_view_dimension(desc),
        };
        let (raw, state) = self.create_shared_hal_texture(&hal_desc, memory)?;
        let texture = self.create_texture_from_hal_inner(
            raw,
            desc,
            wgt::TextureUses::UNINITIALIZED,
            true,
            Some(state),
        )?;
        // Shared textures start released, so that the other users can use
        // them first.
        let queue = self.get_queue().ok_or(DeviceError::Lost)?;
        queue.release_shared_texture(&texture, || Ok(()))?;
        Ok(texture)
    }

    fn create_shared_hal_texture(
        self: &Arc<Self>,
        hal_desc: &hal::TextureDescriptor,
        memory: SharedMemory,
    ) -> Result<(alloc::boxed::Box<dyn hal::DynTexture>, SharedTextureState), SharedTextureError>
    {
        let raw_device = self.raw().as_any();
        let _ = (raw_device, hal_desc);
        let state = || SharedTextureState {
            accessing: AtomicBool::new(false),
            wait: Mutex::new(rank::TEXTURE_SHARED_WAIT, None),
            #[cfg(dma_buf)]
            dma_buf: None,
        };

        #[cfg(metal)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::metal::Device>() {
            if memory != SharedMemory::Native {
                return Err(SharedTextureError::UnsupportedMemory);
            }
            // Command buffers must be gated per submission before any of them
            // can use the texture, see `prepare_shared_use`.
            let queue = self.get_queue().ok_or(DeviceError::Lost)?;
            hal_queue::<hal::metal::Queue>(&queue)?
                .enable_strict_event_sync()
                .map_err(|e| self.handle_hal_error(e))?;
            let raw = unsafe { raw_device.create_shared_texture(hal_desc) }
                .map_err(|e| self.handle_hal_error_with_nonfatal_oom(e))?;
            return Ok((alloc::boxed::Box::new(raw), state()));
        }

        #[cfg(vulkan)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::vulkan::Device>() {
            use hal::vulkan::SharedMemoryKind as Kind;
            let kind = match memory {
                SharedMemory::Native => Kind::Native,
                #[cfg(dma_buf)]
                SharedMemory::DmaBuf { modifiers } => Kind::DmaBuf { modifiers },
                #[cfg(not(dma_buf))]
                SharedMemory::DmaBuf { .. } => return Err(SharedTextureError::UnsupportedMemory),
            };
            if !raw_device.supports_shared_texture(hal_desc, kind) {
                return Err(SharedTextureError::UnsupportedFormat(hal_desc.format));
            }
            let (raw, dma_buf) = unsafe { raw_device.create_shared_texture(hal_desc, kind) }
                .map_err(|e| self.handle_hal_error_with_nonfatal_oom(e))?;
            #[cfg_attr(not(dma_buf), allow(unused_mut))]
            let mut state = state();
            #[cfg(dma_buf)]
            {
                state.dma_buf = dma_buf;
            }
            #[cfg(not(dma_buf))]
            let _ = dma_buf;
            return Ok((alloc::boxed::Box::new(raw), state));
        }

        #[cfg(dx12)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::dx12::Device>() {
            if memory != SharedMemory::Native {
                return Err(SharedTextureError::UnsupportedMemory);
            }
            let raw = unsafe { raw_device.create_shared_texture(hal_desc) }
                .map_err(|e| self.handle_hal_error_with_nonfatal_oom(e))?;
            return Ok((alloc::boxed::Box::new(raw), state()));
        }

        let _ = (memory, state);
        Err(SharedTextureError::Unsupported)
    }

    pub fn create_shared_fence(self: &Arc<Self>) -> Result<Arc<SharedFence>, SharedTextureError> {
        self.check_is_valid()?;
        if !self.supports_shared_fences() {
            return Err(SharedTextureError::Unsupported);
        }
        let raw_device = self.raw().as_any();
        let _ = raw_device;

        #[cfg(metal)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::metal::Device>() {
            let raw = raw_device
                .create_shared_event()
                .map_err(|e| self.handle_hal_error(e))?;
            return Ok(self.wrap_shared_fence(RawSharedFence::Metal(raw)));
        }

        #[cfg(vulkan)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::vulkan::Device>() {
            let raw = unsafe { raw_device.create_shared_semaphore() }
                .map_err(|e| self.handle_hal_error(e))?;
            return Ok(self.wrap_shared_fence(RawSharedFence::Vulkan(Arc::new(raw))));
        }

        #[cfg(dx12)]
        if let Some(raw_device) = raw_device.downcast_ref::<hal::dx12::Device>() {
            let raw = raw_device
                .create_shared_fence()
                .map_err(|e| self.handle_hal_error(e))?;
            return Ok(self.wrap_shared_fence(RawSharedFence::Dx12(Arc::new(raw))));
        }

        Err(SharedTextureError::Unsupported)
    }

    #[cfg(any(metal, vulkan, dx12))]
    fn wrap_shared_fence(self: &Arc<Self>, raw: RawSharedFence) -> Arc<SharedFence> {
        Arc::new(SharedFence {
            device: self.clone(),
            raw,
        })
    }

    /// Blocks until submission `index` has completed.
    #[cfg(dma_buf)]
    fn wait_for_shared_submission(&self, index: crate::SubmissionIndex) -> Result<(), DeviceError> {
        unsafe { self.raw().wait(self.fence.as_ref(), index, None) }
            .map(|_| ())
            .map_err(|e| self.handle_hal_error(e))
    }
}

impl Texture {
    fn shared_state(&self) -> Result<&SharedTextureState, SharedTextureError> {
        self.shared_access
            .as_ref()
            .ok_or_else(|| SharedTextureError::NotShared(self.error_ident()))
    }

    /// See [`SharedTextureHandle`] for the ownership of the handle.
    pub fn shared_native_handle(&self) -> Result<SharedTextureHandle, SharedTextureError> {
        use crate::resource::RawResourceAccess as _;

        let state = self.shared_state()?;
        let _ = state;

        #[cfg(dma_buf)]
        if let Some(dma_buf) = &state.dma_buf {
            let layout = dma_buf.layout();
            let mut planes = [DmaBufPlane::default(); 4];
            for (plane, raw) in planes.iter_mut().zip(&layout.planes) {
                *plane = DmaBufPlane {
                    offset: raw.offset,
                    stride: raw.stride,
                };
            }
            return Ok(SharedTextureHandle::DmaBuf(DmaBufHandle {
                fd: dma_buf.export().ok_or(SharedTextureError::ExportFailed)?,
                fourcc: layout.fourcc,
                modifier: layout.modifier,
                planes,
                plane_count: layout.planes.len() as u32,
            }));
        }

        let guard = self.device.snatchable_lock.read();
        let raw = self.try_raw(&guard)?.as_any();
        let raw_device = self.device.raw().as_any();
        let _ = (raw, raw_device);

        #[cfg(metal)]
        if let Some(surface) = raw
            .downcast_ref::<hal::metal::Texture>()
            .and_then(|raw| raw.io_surface())
        {
            return Ok(SharedTextureHandle::IoSurface(surface));
        }

        #[cfg(vulkan)]
        if let (Some(raw), Some(raw_device)) = (
            raw.downcast_ref::<hal::vulkan::Texture>(),
            raw_device.downcast_ref::<hal::vulkan::Device>(),
        ) {
            use hal::vulkan::SharedMemoryHandle as H;
            return match raw_device
                .export_shared_texture(raw)
                .map_err(|_| SharedTextureError::ExportFailed)?
            {
                #[cfg(target_vendor = "apple")]
                H::IoSurface(surface) => Ok(SharedTextureHandle::IoSurface(surface)),
                #[cfg(all(unix, not(target_vendor = "apple")))]
                H::OpaqueFd { fd, size } => Ok(SharedTextureHandle::VulkanOpaqueFd { fd, size }),
                #[cfg(windows)]
                H::OpaqueWin32 { handle, size } => NonNull::new(handle as *mut c_void)
                    .map(|handle| SharedTextureHandle::VulkanOpaqueWin32 { handle, size })
                    .ok_or(SharedTextureError::ExportFailed),
            };
        }

        #[cfg(dx12)]
        if let (Some(raw), Some(raw_device)) = (
            raw.downcast_ref::<hal::dx12::Texture>(),
            raw_device.downcast_ref::<hal::dx12::Device>(),
        ) {
            let handle = raw_device
                .export_texture_handle(raw)
                .map_err(|_| SharedTextureError::ExportFailed)?;
            return NonNull::new(handle.0)
                .map(SharedTextureHandle::D3D12Resource)
                .ok_or(SharedTextureError::ExportFailed);
        }

        Err(SharedTextureError::Unsupported)
    }

    /// Checks that the texture may be used now, and stages on `queue` the wait
    /// of the current access, for the submission that uses the texture.
    ///
    /// Must be called while holding the lock that orders that submission.
    pub(crate) fn prepare_shared_use(&self, queue: &Queue) -> Result<(), SharedTextureError> {
        let Some(state) = &self.shared_access else {
            return Ok(());
        };
        let wait = state.wait.lock();
        if !state.accessing.load(Ordering::Acquire) {
            return Err(SharedTextureError::NotAccessed(self.error_ident()));
        }
        if let Some((fence, value)) = wait.as_ref() {
            fence.stage_wait(queue, *value)?;
        }
        Ok(())
    }

    /// Starts using the texture. Submissions that use it wait on the GPU until
    /// `wait` is reached, and, for DMA-bufs, until the other users of the
    /// memory are done with their conflicting accesses.
    pub fn begin_shared_access(
        &self,
        wait: Option<(&SharedFence, u64)>,
    ) -> Result<(), SharedTextureError> {
        let state = self.shared_state()?;
        if let Some((fence, _)) = wait {
            self.same_device(&fence.device)?;
        }
        let mut slot = state.wait.lock();
        if state.accessing.load(Ordering::Acquire) {
            return Err(SharedTextureError::AlreadyAccessed(self.error_ident()));
        }
        #[cfg(dma_buf)]
        if let Some(dma_buf) = &state.dma_buf {
            self.wait_dma_buf(dma_buf)?;
        }
        *slot = wait.map(|wait| (wait.0.raw.clone(), wait.1));
        state.accessing.store(true, Ordering::Release);
        Ok(())
    }

    /// Orders the next submissions after the conflicting accesses of the other
    /// users of `dma_buf`, on the GPU if the kernel and the driver support sync
    /// files, on the CPU otherwise.
    #[cfg(dma_buf)]
    fn wait_dma_buf(&self, dma_buf: &hal::vulkan::DmaBuf) -> Result<(), SharedTextureError> {
        let raw_device = self
            .device
            .raw()
            .as_any()
            .downcast_ref::<hal::vulkan::Device>()
            .ok_or(SharedTextureError::Unsupported)?;
        if raw_device.supports_sync_files() {
            if let Some(sync_file) = dma_buf.export_sync_file() {
                let queue = self.device.get_queue().ok_or(DeviceError::Lost)?;
                // Vulkan submissions run in order, so the submissions that
                // use the texture run after the one that waits.
                return hal_queue::<hal::vulkan::Queue>(&queue)?
                    .wait_sync_file(sync_file)
                    .map_err(|e| self.device.handle_hal_error(e).into());
            }
        }
        dma_buf.wait_idle();
        Ok(())
    }

    /// Stops using the texture, and releases it to the other users of the
    /// memory. `signal` is reached once every submission that used the texture
    /// has completed. For DMA-bufs, the other users also wait for them through
    /// the kernel.
    pub fn end_shared_access(
        self: &Arc<Self>,
        queue: &Arc<Queue>,
        signal: Option<(&SharedFence, u64)>,
    ) -> Result<(), SharedTextureError> {
        let state = self.shared_state()?;
        self.same_device_as(queue.as_ref())?;
        if let Some((fence, _)) = signal {
            self.same_device(&fence.device)?;
        }
        {
            let mut slot = state.wait.lock();
            if !state.accessing.swap(false, Ordering::AcqRel) {
                return Err(SharedTextureError::NotAccessed(self.error_ident()));
            }
            *slot = None;
        }

        // Submissions are executed in order, so this one releases and signals
        // after every submission that used the texture, including its pending
        // writes.
        let (sync_file, index) = queue.release_shared_texture(self, || {
            if let Some((fence, value)) = signal {
                fence.raw.stage_signal(queue, value)?;
            }
            #[cfg(dma_buf)]
            if state.dma_buf.is_some() {
                let raw_device = self
                    .device
                    .raw()
                    .as_any()
                    .downcast_ref::<hal::vulkan::Device>()
                    .ok_or(SharedTextureError::Unsupported)?;
                if raw_device.supports_sync_files() {
                    return hal_queue::<hal::vulkan::Queue>(queue)?
                        .signal_sync_file()
                        .map(Some)
                        .map_err(|e| self.device.handle_hal_error(e).into());
                }
            }
            Ok(None::<SyncFileSlot>)
        })?;

        #[cfg(dma_buf)]
        if let Some(dma_buf) = &state.dma_buf {
            let attached = sync_file
                .as_ref()
                .and_then(|slot| slot.take())
                .is_some_and(|sync_file| dma_buf.import_sync_file(sync_file));
            if !attached {
                self.device.wait_for_shared_submission(index)?;
            }
        }
        let _ = (sync_file, index);
        Ok(())
    }
}
