//! Textures whose memory is shared with other APIs or processes.
//!
//! wgpu allocates the memory and exports it. The texture can only be used
//! between [`Texture::begin_shared_access`] and [`Texture::end_shared_access`],
//! and is released to the other users of the memory outside of an access.

use alloc::sync::Arc;
use core::{ffi::c_void, ptr::NonNull};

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

/// The formats a shared texture can have. DMA-bufs support all but `R32Float`.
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
    /// An `IOSurface` on Apple platforms, a shared heap on DX12, an opaque
    /// file descriptor or Win32 handle on Vulkan.
    #[default]
    Native,
    /// A DMA-buf (Vulkan on Linux and Android) with one of the DRM format
    /// `modifiers` the other users can import, or any if it is empty.
    DmaBuf { modifiers: &'a [u64] },
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum SharedTextureError {
    #[error("Shared textures are not supported by this device")]
    Unsupported,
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
/// `IoSurface` is borrowed from the texture. The caller owns the other handles.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SharedTextureHandle {
    /// An `IOSurfaceRef` (Metal, and Vulkan on Apple platforms).
    IoSurface(NonNull<c_void>),
    /// An NT handle to an `ID3D12Resource` (DX12).
    D3D12Resource(NonNull<c_void>),
    /// An `OPAQUE_FD` file descriptor and the size of its allocation (Vulkan).
    VulkanOpaqueFd { fd: i32, size: u64 },
    /// An `OPAQUE_WIN32` NT handle and the size of its allocation (Vulkan).
    VulkanOpaqueWin32 { handle: NonNull<c_void>, size: u64 },
    /// A DMA-buf (Vulkan on Linux and Android).
    DmaBuf(DmaBufHandle),
}

/// Native handle of a [`SharedFence`].
///
/// `MtlSharedEvent` is borrowed from the fence. The caller owns the other handles.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SharedFenceHandle {
    /// An `id<MTLSharedEvent>` (Metal, and Vulkan on Apple platforms).
    MtlSharedEvent(NonNull<c_void>),
    /// An NT handle to an `ID3D12Fence` (DX12).
    D3D12Fence(NonNull<c_void>),
    /// An `OPAQUE_FD` file descriptor to a timeline semaphore (Vulkan).
    VulkanOpaqueFd(i32),
    /// An `OPAQUE_WIN32` NT handle to a timeline semaphore (Vulkan).
    VulkanOpaqueWin32(NonNull<c_void>),
}

/// The fence value the submissions of an access wait for.
type SharedWait = Option<(RawSharedFence, u64)>;

#[derive(Debug)]
pub(crate) struct SharedTextureState {
    /// `Some` during an access.
    access: Mutex<Option<SharedWait>>,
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

fn hal_queue<Q: 'static>(queue: &Queue) -> Result<&Q, SharedTextureError> {
    let raw = queue.raw().as_any().downcast_ref();
    raw.ok_or(SharedTextureError::Unsupported)
}

fn hal_device<D: 'static>(device: &Device) -> Result<&D, SharedTextureError> {
    let raw = device.raw().as_any().downcast_ref();
    raw.ok_or(SharedTextureError::Unsupported)
}

#[cfg(any(vulkan, dx12))]
fn handle(raw: *mut c_void) -> Result<NonNull<c_void>, SharedTextureError> {
    NonNull::new(raw).ok_or(SharedTextureError::ExportFailed)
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
        match *self {
            #[cfg(metal)]
            Self::Metal(ref raw) => raw.stage_wait(hal_queue(queue)?, value),
            #[cfg(vulkan)]
            Self::Vulkan(ref raw) => raw.stage_wait(hal_queue(queue)?, value),
            #[cfg(dx12)]
            Self::Dx12(ref raw) => raw.stage_wait(hal_queue(queue)?, value),
        }
        Ok(())
    }

    /// Makes the next submission on `queue` signal `value` once it completes.
    fn stage_signal(&self, queue: &Queue, value: u64) -> Result<(), SharedTextureError> {
        match *self {
            #[cfg(metal)]
            Self::Metal(ref raw) => raw.stage_signal(hal_queue(queue)?, value),
            #[cfg(vulkan)]
            Self::Vulkan(ref raw) => raw.stage_signal(hal_queue(queue)?, value),
            #[cfg(dx12)]
            Self::Dx12(ref raw) => raw.stage_signal(hal_queue(queue)?, value),
        }
        Ok(())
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
        match self.raw {
            #[cfg(metal)]
            RawSharedFence::Metal(ref raw) => Ok(SharedFenceHandle::MtlSharedEvent(raw.as_ptr())),
            #[cfg(vulkan)]
            RawSharedFence::Vulkan(ref raw) => {
                use hal::vulkan::SharedSemaphoreHandle as H;
                Ok(
                    match raw.export().map_err(|_| SharedTextureError::ExportFailed)? {
                        H::MtlSharedEvent(event) => SharedFenceHandle::MtlSharedEvent(event),
                        H::OpaqueFd(fd) => SharedFenceHandle::VulkanOpaqueFd(fd),
                        H::OpaqueWin32(raw) => {
                            SharedFenceHandle::VulkanOpaqueWin32(handle(raw as _)?)
                        }
                    },
                )
            }
            #[cfg(dx12)]
            RawSharedFence::Dx12(ref raw) => hal_device::<hal::dx12::Device>(&self.device)?
                .export_fence_handle(raw)
                .map_err(|_| SharedTextureError::ExportFailed)
                .and_then(|raw| handle(raw.0))
                .map(SharedFenceHandle::D3D12Fence),
        }
    }
}

impl Device {
    /// Whether this device can create shared textures.
    pub fn supports_shared_textures(&self) -> bool {
        #[cfg(vulkan)]
        if let Ok(raw) = hal_device::<hal::vulkan::Device>(self) {
            return raw.supports_shared_memory();
        }
        self.shares_natively()
    }

    /// Whether this device can create shared fences.
    pub fn supports_shared_fences(&self) -> bool {
        #[cfg(vulkan)]
        if let Ok(raw) = hal_device::<hal::vulkan::Device>(self) {
            return raw.supports_shared_semaphores();
        }
        self.shares_natively()
    }

    /// Whether the backend always supports sharing.
    fn shares_natively(&self) -> bool {
        #[cfg(metal)]
        if hal_device::<hal::metal::Device>(self).is_ok() {
            return true;
        }
        #[cfg(dx12)]
        if hal_device::<hal::dx12::Device>(self).is_ok() {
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
        let raw = self.create_shared_hal_texture(&hal_desc, memory)?;
        let state = SharedTextureState {
            access: Mutex::new(rank::TEXTURE_SHARED_ACCESS, None),
        };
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
        queue.release_shared_texture(&texture, |_| Ok(()))?;
        Ok(texture)
    }

    fn create_shared_hal_texture(
        &self,
        desc: &hal::TextureDescriptor,
        memory: SharedMemory,
    ) -> Result<alloc::boxed::Box<dyn hal::DynTexture>, SharedTextureError> {
        let unsupported = SharedTextureError::UnsupportedFormat(desc.format);
        let oom = |e: hal::DeviceError| self.handle_hal_error_with_nonfatal_oom(e);

        #[cfg(vulkan)]
        if let Ok(raw_device) = hal_device::<hal::vulkan::Device>(self) {
            use hal::vulkan::SharedMemoryKind as Kind;
            let kind = match memory {
                SharedMemory::Native => Kind::Native,
                SharedMemory::DmaBuf { modifiers } => Kind::DmaBuf { modifiers },
            };
            let raw = unsafe { raw_device.create_shared_texture(desc, kind) }.map_err(oom)?;
            return Ok(alloc::boxed::Box::new(raw.ok_or(unsupported)?));
        }

        if memory != SharedMemory::Native {
            return Err(unsupported);
        }

        #[cfg(metal)]
        if let Ok(raw_device) = hal_device::<hal::metal::Device>(self) {
            // Command buffers must be gated per submission before any of them
            // can use the texture, see `prepare_shared_use`.
            let queue = self.get_queue().ok_or(DeviceError::Lost)?;
            hal_queue::<hal::metal::Queue>(&queue)?.enable_strict_event_sync();
            let raw = unsafe { raw_device.create_shared_texture(desc) }.map_err(oom)?;
            return Ok(alloc::boxed::Box::new(raw));
        }

        #[cfg(dx12)]
        if let Ok(raw_device) = hal_device::<hal::dx12::Device>(self) {
            let raw = unsafe { raw_device.create_shared_texture(desc) }.map_err(oom)?;
            return Ok(alloc::boxed::Box::new(raw));
        }

        Err(SharedTextureError::Unsupported)
    }

    pub fn create_shared_fence(self: &Arc<Self>) -> Result<Arc<SharedFence>, SharedTextureError> {
        self.check_is_valid()?;
        if !self.supports_shared_fences() {
            return Err(SharedTextureError::Unsupported);
        }
        let raw = self.create_raw_shared_fence()?;
        Ok(Arc::new(SharedFence {
            device: self.clone(),
            raw,
        }))
    }

    fn create_raw_shared_fence(&self) -> Result<RawSharedFence, SharedTextureError> {
        let error = |e: hal::DeviceError| self.handle_hal_error(e);

        #[cfg(metal)]
        if let Ok(raw_device) = hal_device::<hal::metal::Device>(self) {
            let raw = raw_device.create_shared_event().map_err(error)?;
            return Ok(RawSharedFence::Metal(raw));
        }

        #[cfg(vulkan)]
        if let Ok(raw_device) = hal_device::<hal::vulkan::Device>(self) {
            let raw = unsafe { raw_device.create_shared_semaphore() }.map_err(error)?;
            return Ok(RawSharedFence::Vulkan(Arc::new(raw)));
        }

        #[cfg(dx12)]
        if let Ok(raw_device) = hal_device::<hal::dx12::Device>(self) {
            let raw = raw_device.create_shared_fence().map_err(error)?;
            return Ok(RawSharedFence::Dx12(Arc::new(raw)));
        }

        Err(SharedTextureError::Unsupported)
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

        self.shared_state()?;
        let guard = self.device.snatchable_lock.read();
        let raw = self.try_raw(&guard)?.as_any();

        #[cfg(metal)]
        if let Some(raw) = raw.downcast_ref::<hal::metal::Texture>() {
            let surface = raw.io_surface().ok_or(SharedTextureError::ExportFailed)?;
            return Ok(SharedTextureHandle::IoSurface(surface));
        }

        #[cfg(vulkan)]
        if let Some(raw) = raw.downcast_ref::<hal::vulkan::Texture>() {
            use hal::vulkan::SharedMemoryHandle as H;
            let raw_device = hal_device::<hal::vulkan::Device>(&self.device)?;
            return Ok(
                match raw_device
                    .export_shared_texture(raw)
                    .map_err(|_| SharedTextureError::ExportFailed)?
                {
                    H::IoSurface(surface) => SharedTextureHandle::IoSurface(surface),
                    H::OpaqueFd { fd, size } => SharedTextureHandle::VulkanOpaqueFd { fd, size },
                    H::OpaqueWin32 { handle: raw, size } => {
                        let handle = handle(raw as _)?;
                        SharedTextureHandle::VulkanOpaqueWin32 { handle, size }
                    }
                    H::DmaBuf {
                        fd,
                        fourcc,
                        modifier,
                        planes: raw_planes,
                    } => {
                        let mut planes = [DmaBufPlane::default(); 4];
                        for (plane, raw) in planes.iter_mut().zip(&raw_planes) {
                            *plane = DmaBufPlane {
                                offset: raw.offset,
                                stride: raw.stride,
                            };
                        }
                        SharedTextureHandle::DmaBuf(DmaBufHandle {
                            fd,
                            fourcc,
                            modifier,
                            planes,
                            plane_count: raw_planes.len() as u32,
                        })
                    }
                },
            );
        }

        #[cfg(dx12)]
        if let Some(raw) = raw.downcast_ref::<hal::dx12::Texture>() {
            return hal_device::<hal::dx12::Device>(&self.device)?
                .export_texture_handle(raw)
                .map_err(|_| SharedTextureError::ExportFailed)
                .and_then(|raw| handle(raw.0))
                .map(SharedTextureHandle::D3D12Resource);
        }

        Err(SharedTextureError::Unsupported)
    }

    /// Checks that the texture may be used now, and stages the wait of the
    /// current access on `queue`.
    ///
    /// Must be called while holding the lock that orders the submission that
    /// uses the texture.
    pub(crate) fn prepare_shared_use(&self, queue: &Queue) -> Result<(), SharedTextureError> {
        let Some(state) = &self.shared_access else {
            return Ok(());
        };
        match *state.access.lock() {
            None => Err(SharedTextureError::NotAccessed(self.error_ident())),
            Some(None) => Ok(()),
            Some(Some((ref fence, value))) => fence.stage_wait(queue, value),
        }
    }

    /// Starts using the texture. Submissions that use it wait on the GPU until
    /// `wait` is reached, and, for DMA-bufs, until the other users of the
    /// memory are done with their conflicting accesses.
    #[cfg_attr(not(vulkan), allow(unused_variables))]
    pub fn begin_shared_access(
        &self,
        wait: Option<(&SharedFence, u64)>,
    ) -> Result<(), SharedTextureError> {
        use crate::resource::RawResourceAccess as _;

        let state = self.shared_state()?;
        if let Some((fence, _)) = wait {
            self.same_device(&fence.device)?;
        }
        let guard = self.device.snatchable_lock.read();
        let raw = self.try_raw(&guard)?.as_any();
        let mut access = state.access.lock();
        if access.is_some() {
            return Err(SharedTextureError::AlreadyAccessed(self.error_ident()));
        }
        #[cfg(vulkan)]
        if let Some(raw) = raw.downcast_ref::<hal::vulkan::Texture>() {
            let queue = self.device.get_queue().ok_or(DeviceError::Lost)?;
            hal_queue::<hal::vulkan::Queue>(&queue)?
                .acquire_shared_texture(raw)
                .map_err(|e| self.device.handle_hal_error(e))?;
        }
        *access = Some(wait.map(|(fence, value)| (fence.raw.clone(), value)));
        Ok(())
    }

    /// Stops using the texture, and releases it to the other users of the
    /// memory. `signal` is reached once every submission that used the texture
    /// has completed.
    #[cfg_attr(not(vulkan), allow(unused_variables))]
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
        if state.access.lock().take().is_none() {
            return Err(SharedTextureError::NotAccessed(self.error_ident()));
        }

        // Submissions are executed in order, so this one releases and signals
        // after every submission that used the texture, including its pending
        // writes.
        #[cfg(vulkan)]
        let mut release = None;
        let index = queue.release_shared_texture(self, |raw| {
            if let Some((fence, value)) = signal {
                fence.raw.stage_signal(queue, value)?;
            }
            #[cfg(vulkan)]
            if let Some(raw) = raw.as_any().downcast_ref::<hal::vulkan::Texture>() {
                release = hal_queue::<hal::vulkan::Queue>(queue)?
                    .stage_shared_release(raw)
                    .map_err(|e| self.device.handle_hal_error(e))?;
            }
            Ok(())
        })?;

        #[cfg(vulkan)]
        let needs_wait = {
            use crate::resource::RawResourceAccess as _;
            let guard = self.device.snatchable_lock.read();
            let raw = self.try_raw(&guard)?.as_any();
            match raw.downcast_ref::<hal::vulkan::Texture>() {
                Some(raw) => {
                    hal_queue::<hal::vulkan::Queue>(queue)?.finish_shared_release(raw, release)
                }
                None => false,
            }
        };
        #[cfg(not(vulkan))]
        let needs_wait = false;
        if needs_wait {
            // The other users of the memory cannot wait for the GPU.
            unsafe {
                self.device
                    .raw()
                    .wait(self.device.fence.as_ref(), index, None)
            }
            .map_err(|e| self.device.handle_hal_error(e))?;
        }
        Ok(())
    }
}
