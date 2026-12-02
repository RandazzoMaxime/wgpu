//! Shared textures and semaphores.
//!
//! On Apple platforms, the memory is an `IOSurface` and the semaphores are
//! `MTLSharedEvent`s, through `VK_EXT_metal_objects`. Elsewhere, the memory is
//! exported as an opaque file descriptor or Win32 handle, or as a DMA-buf, and
//! the semaphores as opaque handles. DMA-bufs are also synchronized implicitly
//! through the kernel, with sync files.

use alloc::{sync::Arc, vec::Vec};
#[cfg(target_vendor = "apple")]
use core::{ffi::c_void, ptr::NonNull};

use ash::vk;

use super::{map_host_device_oom_and_lost_err, map_host_device_oom_err, ExtensionFn};

#[cfg(all(unix, not(target_vendor = "apple")))]
const MEMORY_HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
#[cfg(all(unix, not(target_vendor = "apple")))]
const SEMAPHORE_HANDLE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
#[cfg(windows)]
const MEMORY_HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
#[cfg(windows)]
const SEMAPHORE_HANDLE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;

/// The kind of memory to create a shared texture with.
#[derive(Clone, Copy, Debug)]
pub enum SharedMemoryKind<'a> {
    /// The native kind of the platform: an `IOSurface` on Apple platforms, an
    /// opaque file descriptor or Win32 handle elsewhere.
    Native,
    /// A DMA-buf with one of `modifiers`, or any modifier the driver supports
    /// if `modifiers` is empty.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    DmaBuf { modifiers: &'a [u64] },
    #[doc(hidden)]
    _Lifetime(core::marker::PhantomData<&'a ()>),
}

/// A native handle to the memory of a shared texture.
#[derive(Debug)]
pub enum SharedMemoryHandle {
    /// An `IOSurfaceRef`, valid while the texture is alive.
    #[cfg(target_vendor = "apple")]
    IoSurface(NonNull<c_void>),
    /// A new file descriptor owned by the caller, and the size of the allocation.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    OpaqueFd { fd: i32, size: u64 },
    /// A new NT handle owned by the caller, and the size of the allocation.
    #[cfg(windows)]
    OpaqueWin32 { handle: vk::HANDLE, size: u64 },
}

/// A native handle to a shared semaphore.
#[derive(Debug)]
pub enum SharedSemaphoreHandle {
    /// An `id<MTLSharedEvent>`, valid while the semaphore is alive.
    #[cfg(target_vendor = "apple")]
    MtlSharedEvent(NonNull<c_void>),
    /// A new file descriptor owned by the caller.
    #[cfg(all(unix, not(target_vendor = "apple")))]
    OpaqueFd(i32),
    /// A new NT handle owned by the caller.
    #[cfg(windows)]
    OpaqueWin32(vk::HANDLE),
}

/// Semaphores created for one submission, destroyed once it has completed.
#[derive(Debug, Default)]
pub(super) struct OwnedSemaphores {
    staged: Vec<vk::Semaphore>,
    retired: Vec<(vk::Semaphore, crate::FenceValue)>,
    #[cfg(all(unix, not(target_vendor = "apple")))]
    exports: Vec<(vk::Semaphore, SyncFileSlot)>,
}

impl OwnedSemaphores {
    pub(super) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    pub(super) unsafe fn destroy_completed(
        &mut self,
        device: &ash::Device,
        latest: crate::FenceValue,
    ) {
        self.retired.retain(|&(semaphore, value)| {
            let done = value <= latest;
            if done {
                unsafe { device.destroy_semaphore(semaphore, None) };
            }
            !done
        });
    }

    /// Called after the submission that consumed the staged semaphores.
    pub(super) fn submitted(&mut self, device: &super::DeviceShared, value: crate::FenceValue) {
        #[cfg(all(unix, not(target_vendor = "apple")))]
        for (semaphore, slot) in self.exports.drain(..) {
            slot.fill(device, semaphore);
        }
        #[cfg(not(all(unix, not(target_vendor = "apple"))))]
        let _ = device;
        self.retired
            .extend(self.staged.drain(..).map(|semaphore| (semaphore, value)));
    }

    pub(super) unsafe fn destroy_all(&mut self, device: &ash::Device) {
        for semaphore in self
            .staged
            .drain(..)
            .chain(self.retired.drain(..).map(|(semaphore, _)| semaphore))
        {
            unsafe { device.destroy_semaphore(semaphore, None) };
        }
    }
}

/// A timeline semaphore that can be shared with other APIs or processes.
pub struct SharedSemaphore {
    raw: vk::Semaphore,
    #[cfg(target_vendor = "apple")]
    event: NonNull<c_void>,
    device: Arc<super::DeviceShared>,
}

impl core::fmt::Debug for SharedSemaphore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedSemaphore")
            .field("raw", &self.raw)
            .finish()
    }
}

unsafe impl Send for SharedSemaphore {}
unsafe impl Sync for SharedSemaphore {}

impl SharedSemaphore {
    pub fn raw(&self) -> vk::Semaphore {
        self.raw
    }

    /// Makes the next submission on `queue` wait until the semaphore reaches `value`.
    pub fn stage_wait(&self, queue: &super::Queue, value: u64) {
        queue.add_wait_semaphore(self.raw, Some(value), vk::PipelineStageFlags::ALL_COMMANDS);
    }

    /// Makes the next submission on `queue` signal `value` once it completes.
    pub fn stage_signal(&self, queue: &super::Queue, value: u64) {
        queue.add_signal_semaphore(self.raw, Some(value));
    }

    pub fn signaled_value(&self) -> Result<u64, crate::DeviceError> {
        let device = &self.device.raw;
        unsafe {
            match self.device.extension_fns.timeline_semaphore.as_ref() {
                Some(ExtensionFn::Extension(ext)) => ext.get_semaphore_counter_value(self.raw),
                _ => device.get_semaphore_counter_value(self.raw),
            }
        }
        .map_err(map_host_device_oom_and_lost_err)
    }

    /// Exports the semaphore.
    pub fn export(&self) -> Result<SharedSemaphoreHandle, crate::DeviceError> {
        #[cfg(target_vendor = "apple")]
        return Ok(SharedSemaphoreHandle::MtlSharedEvent(self.event));

        #[cfg(all(unix, not(target_vendor = "apple")))]
        {
            let fns = self.device.extension_fns.external_semaphore_fd.as_ref();
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(self.raw)
                .handle_type(SEMAPHORE_HANDLE);
            let fd = unsafe {
                fns.ok_or(crate::DeviceError::Unexpected)?
                    .get_semaphore_fd(&info)
            }
            .map_err(map_host_device_oom_err)?;
            return Ok(SharedSemaphoreHandle::OpaqueFd(fd));
        }

        #[cfg(windows)]
        {
            let fns = self.device.extension_fns.external_semaphore_win32.as_ref();
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(self.raw)
                .handle_type(SEMAPHORE_HANDLE);
            let handle = unsafe {
                fns.ok_or(crate::DeviceError::Unexpected)?
                    .get_semaphore_win32_handle(&info)
            }
            .map_err(map_host_device_oom_err)?;
            return Ok(SharedSemaphoreHandle::OpaqueWin32(handle));
        }

        #[allow(unreachable_code)]
        Err(crate::DeviceError::Unexpected)
    }
}

impl Drop for SharedSemaphore {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_semaphore(self.raw, None) };
    }
}

impl super::Device {
    /// Whether [`Self::create_shared_texture`] can export memory at all.
    pub fn supports_shared_memory(&self) -> bool {
        let fns = &self.shared.extension_fns;
        #[cfg(target_vendor = "apple")]
        return fns.metal_objects.is_some();
        #[cfg(all(unix, not(target_vendor = "apple")))]
        return fns.external_memory_fd.is_some();
        #[cfg(windows)]
        return fns.external_memory_win32.is_some();
        #[allow(unreachable_code)]
        {
            let _ = fns;
            false
        }
    }

    /// Whether [`Self::create_shared_semaphore`] is supported.
    pub fn supports_shared_semaphores(&self) -> bool {
        if !self.shared.private_caps.timeline_semaphores {
            return false;
        }
        let fns = &self.shared.extension_fns;

        #[cfg(target_vendor = "apple")]
        return fns.metal_objects.is_some();

        #[cfg(any(all(unix, not(target_vendor = "apple")), windows))]
        {
            #[cfg(unix)]
            let loaded = fns.external_semaphore_fd.is_some();
            #[cfg(windows)]
            let loaded = fns.external_semaphore_win32.is_some();
            let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            return loaded
                && self
                    .semaphore_features(SEMAPHORE_HANDLE, Some(&mut type_info))
                    .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
        }

        #[allow(unreachable_code)]
        {
            let _ = fns;
            false
        }
    }

    #[cfg(any(all(unix, not(target_vendor = "apple")), windows))]
    fn semaphore_features(
        &self,
        handle: vk::ExternalSemaphoreHandleTypeFlags,
        type_info: Option<&mut vk::SemaphoreTypeCreateInfo>,
    ) -> vk::ExternalSemaphoreFeatureFlags {
        let mut info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(handle);
        if let Some(type_info) = type_info {
            info = info.push_next(type_info);
        }
        let mut props = vk::ExternalSemaphoreProperties::default();
        unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_external_semaphore_properties(
                    self.shared.physical_device,
                    &info,
                    &mut props,
                )
        };
        props.external_semaphore_features
    }

    /// Whether [`Self::create_shared_texture`] supports `desc` and `kind`.
    pub fn supports_shared_texture(
        &self,
        desc: &crate::TextureDescriptor,
        kind: SharedMemoryKind,
    ) -> bool {
        match kind {
            SharedMemoryKind::Native => {}
            #[cfg(all(unix, not(target_vendor = "apple")))]
            SharedMemoryKind::DmaBuf { modifiers } => {
                return !self.dma_buf_modifiers(desc, modifiers).is_empty();
            }
            SharedMemoryKind::_Lifetime(_) => return false,
        }

        #[cfg(target_vendor = "apple")]
        return self.shared.extension_fns.metal_objects.is_some()
            && crate::auxil::io_surface::shared_texture_format(desc.format).is_some();

        #[cfg(any(all(unix, not(target_vendor = "apple")), windows))]
        {
            let fns = &self.shared.extension_fns;
            #[cfg(unix)]
            let loaded = fns.external_memory_fd.is_some();
            #[cfg(windows)]
            let loaded = fns.external_memory_win32.is_some();
            return loaded
                && self.image_exportable(desc, MEMORY_HANDLE, vk::ImageTiling::OPTIMAL, None);
        }

        #[allow(unreachable_code)]
        {
            let _ = desc;
            false
        }
    }

    #[cfg(any(all(unix, not(target_vendor = "apple")), windows))]
    fn image_exportable(
        &self,
        desc: &crate::TextureDescriptor,
        handle: vk::ExternalMemoryHandleTypeFlags,
        tiling: vk::ImageTiling,
        modifier: Option<u64>,
    ) -> bool {
        let mut external_info =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier.unwrap_or(0))
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(self.shared.private_caps.map_texture_format(desc.format))
            .ty(vk::ImageType::TYPE_2D)
            .tiling(tiling)
            .usage(super::conv::map_texture_usage(desc.usage))
            .push_next(&mut external_info);
        if modifier.is_some() {
            info = info.push_next(&mut modifier_info);
        }
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
        let supported = unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_image_format_properties2(
                    self.shared.physical_device,
                    &info,
                    &mut props,
                )
        }
        .is_ok();
        let extent = props.image_format_properties.max_extent;
        supported
            && desc.size.width <= extent.width
            && desc.size.height <= extent.height
            && external_props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
    }

    #[cfg(target_vendor = "apple")]
    fn export_metal_objects(&self, info: &mut vk::ExportMetalObjectsInfoEXT) {
        let fns = self.shared.extension_fns.metal_objects.as_ref().unwrap();
        unsafe { (fns.fp().export_metal_objects_ext)(fns.device(), info) };
    }

    /// Creates a 2D texture whose memory can be shared.
    ///
    /// The texture starts released to the other users of the memory: its
    /// first transition from `TextureUses::PRESENT` acquires it.
    ///
    /// # Safety
    ///
    /// - [`Self::supports_shared_texture`] must be `true` for `desc` and `kind`.
    /// - `desc` must describe a 2D texture with one mip level, one layer, one
    ///   sample and no view formats.
    pub unsafe fn create_shared_texture(
        &self,
        desc: &crate::TextureDescriptor,
        kind: SharedMemoryKind,
    ) -> Result<(super::Texture, Option<DmaBuf>), crate::DeviceError> {
        #[cfg(all(unix, not(target_vendor = "apple")))]
        if let SharedMemoryKind::DmaBuf { modifiers } = kind {
            return unsafe { self.create_dma_buf_texture(desc, modifiers) }
                .map(|(texture, dma_buf)| (texture, Some(dma_buf)));
        }
        let _ = kind;

        #[cfg(target_vendor = "apple")]
        let surface =
            crate::auxil::io_surface::create(desc.format, desc.size.width, desc.size.height)?;
        #[cfg(target_vendor = "apple")]
        let mut external = vk::ImportMetalIOSurfaceInfoEXT::default()
            .io_surface(NonNull::from(&*surface).cast().as_ptr());
        #[cfg(not(target_vendor = "apple"))]
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(MEMORY_HANDLE);

        let info = image_info(self, desc, vk::ImageTiling::OPTIMAL).push_next(&mut external);
        let raw = unsafe { self.shared.raw.create_image(&info, None) }
            .map_err(map_host_device_oom_err)?;

        #[cfg(target_vendor = "apple")]
        let memory = unsafe { self.allocate_dedicated(raw, None) };
        #[cfg(not(target_vendor = "apple"))]
        let memory = unsafe { self.allocate_dedicated(raw, Some(MEMORY_HANDLE)) };
        let memory = memory.inspect_err(|_| unsafe { self.shared.raw.destroy_image(raw, None) })?;

        let mut texture = unsafe {
            self.texture_from_raw(raw, desc, None, super::TextureMemory::Dedicated(memory))
        };
        texture.present_transition = super::PresentTransition::ReleaseToExternal;
        Ok((texture, None))
    }

    #[cfg_attr(target_vendor = "apple", allow(unused_variables))]
    unsafe fn allocate_dedicated(
        &self,
        image: vk::Image,
        export: Option<vk::ExternalMemoryHandleTypeFlags>,
    ) -> Result<vk::DeviceMemory, crate::DeviceError> {
        let requirements = unsafe { self.shared.raw.get_image_memory_requirements(image) };
        let type_index = self
            .find_memory_type_index(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                self.find_memory_type_index(
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .ok_or(crate::DeviceError::Unexpected)?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut export_info =
            vk::ExportMemoryAllocateInfo::default().handle_types(export.unwrap_or_default());
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index as u32)
            .push_next(&mut dedicated);
        if export.is_some() {
            alloc = alloc.push_next(&mut export_info);
        }
        let memory = unsafe { self.shared.raw.allocate_memory(&alloc, None) }
            .map_err(map_host_device_oom_err)?;
        if let Err(e) = unsafe { self.shared.raw.bind_image_memory(image, memory, 0) } {
            unsafe { self.shared.raw.free_memory(memory, None) };
            return Err(map_host_device_oom_err(e));
        }
        Ok(memory)
    }

    /// Exports the memory of a texture created by [`Self::create_shared_texture`]
    /// with [`SharedMemoryKind::Native`].
    pub fn export_shared_texture(
        &self,
        texture: &super::Texture,
    ) -> Result<SharedMemoryHandle, crate::DeviceError> {
        #[cfg(target_vendor = "apple")]
        {
            let mut surface = vk::ExportMetalIOSurfaceInfoEXT::default().image(texture.raw);
            let mut info = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut surface);
            self.export_metal_objects(&mut info);
            return NonNull::new(surface.io_surface.cast())
                .map(SharedMemoryHandle::IoSurface)
                .ok_or(crate::DeviceError::Unexpected);
        }

        #[cfg(any(all(unix, not(target_vendor = "apple")), windows))]
        {
            let super::TextureMemory::Dedicated(memory) = texture.memory else {
                return Err(crate::DeviceError::Unexpected);
            };
            let size = unsafe { self.shared.raw.get_image_memory_requirements(texture.raw) }.size;
            let fns = &self.shared.extension_fns;

            #[cfg(unix)]
            {
                let info = vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(MEMORY_HANDLE);
                let fd = unsafe {
                    fns.external_memory_fd
                        .as_ref()
                        .ok_or(crate::DeviceError::Unexpected)?
                        .get_memory_fd(&info)
                }
                .map_err(map_host_device_oom_err)?;
                return Ok(SharedMemoryHandle::OpaqueFd { fd, size });
            }

            #[cfg(windows)]
            {
                let info = vk::MemoryGetWin32HandleInfoKHR::default()
                    .memory(memory)
                    .handle_type(MEMORY_HANDLE);
                let handle = unsafe {
                    fns.external_memory_win32
                        .as_ref()
                        .ok_or(crate::DeviceError::Unexpected)?
                        .get_memory_win32_handle(&info)
                }
                .map_err(map_host_device_oom_err)?;
                return Ok(SharedMemoryHandle::OpaqueWin32 { handle, size });
            }
        }

        #[allow(unreachable_code)]
        {
            let _ = texture;
            Err(crate::DeviceError::Unexpected)
        }
    }

    /// Creates a timeline semaphore that can be shared.
    ///
    /// # Safety
    ///
    /// [`Self::supports_shared_semaphores`] must be `true`.
    pub unsafe fn create_shared_semaphore(&self) -> Result<SharedSemaphore, crate::DeviceError> {
        #[cfg(target_vendor = "apple")]
        let mut export = vk::ExportMetalObjectCreateInfoEXT::default()
            .export_object_type(vk::ExportMetalObjectTypeFlagsEXT::METAL_SHARED_EVENT);
        #[cfg(not(target_vendor = "apple"))]
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE_HANDLE);
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default()
            .push_next(&mut type_info)
            .push_next(&mut export);
        let raw = unsafe { self.shared.raw.create_semaphore(&info, None) }
            .map_err(map_host_device_oom_err)?;

        #[cfg(target_vendor = "apple")]
        let event = {
            let mut event = vk::ExportMetalSharedEventInfoEXT::default().semaphore(raw);
            let mut export_info = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut event);
            self.export_metal_objects(&mut export_info);
            let Some(event) = NonNull::new(event.mtl_shared_event) else {
                unsafe { self.shared.raw.destroy_semaphore(raw, None) };
                return Err(crate::DeviceError::Unexpected);
            };
            event
        };

        Ok(SharedSemaphore {
            raw,
            #[cfg(target_vendor = "apple")]
            event,
            device: Arc::clone(&self.shared),
        })
    }
}

fn image_info<'a>(
    device: &super::Device,
    desc: &crate::TextureDescriptor,
    tiling: vk::ImageTiling,
) -> vk::ImageCreateInfo<'a> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(device.shared.private_caps.map_texture_format(desc.format))
        .extent(vk::Extent3D {
            width: desc.size.width,
            height: desc.size.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(tiling)
        .usage(super::conv::map_texture_usage(desc.usage))
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
}

#[cfg(all(unix, not(target_vendor = "apple")))]
pub use dma_buf::{DmaBuf, DmaBufLayout, DmaBufPlane, SyncFileSlot};
/// DMA-bufs only exist on Linux and similar platforms.
#[cfg(not(all(unix, not(target_vendor = "apple"))))]
pub type DmaBuf = core::convert::Infallible;

#[cfg(all(unix, not(target_vendor = "apple")))]
mod dma_buf {
    use alloc::{sync::Arc, vec::Vec};
    use std::os::fd::{AsRawFd as _, BorrowedFd, FromRawFd as _, IntoRawFd as _, OwnedFd};

    use arrayvec::ArrayVec;
    use ash::{ext, vk};
    use wgpu_sync::Mutex;

    use super::super::map_host_device_oom_err;

    const DMA_BUF_SYNC_READ: u32 = 1;
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOWR('b', 2, struct dma_buf_export_sync_file)
    const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::Ioctl = 0xC008_6202u32 as _;
    // _IOW('b', 3, struct dma_buf_import_sync_file)
    const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::Ioctl = 0x4008_6203u32 as _;

    #[repr(C)]
    struct SyncFileArg {
        flags: u32,
        fd: i32,
    }

    fn sync_flags(writes: bool) -> u32 {
        if writes {
            DMA_BUF_SYNC_WRITE
        } else {
            DMA_BUF_SYNC_READ
        }
    }

    /// One memory plane of a DMA-buf.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DmaBufPlane {
        pub offset: u64,
        pub stride: u64,
    }

    /// The layout of a DMA-buf, as importers of DMA-bufs need it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DmaBufLayout {
        /// The `DRM_FORMAT_*` four character code.
        pub fourcc: u32,
        pub modifier: u64,
        pub planes: ArrayVec<DmaBufPlane, 4>,
    }

    /// The DMA-buf backing a shared texture.
    #[derive(Debug)]
    pub struct DmaBuf {
        fd: OwnedFd,
        layout: DmaBufLayout,
        writes: bool,
    }

    impl DmaBuf {
        pub fn fd(&self) -> BorrowedFd<'_> {
            use std::os::fd::AsFd as _;
            self.fd.as_fd()
        }

        pub fn layout(&self) -> &DmaBufLayout {
            &self.layout
        }

        /// Returns a new file descriptor to the DMA-buf, owned by the caller.
        pub fn export(&self) -> Option<i32> {
            self.fd.try_clone().ok().map(|fd| fd.into_raw_fd())
        }

        /// Returns a sync file that signals once the other users of the
        /// DMA-buf are done with the accesses that conflict with ours, or
        /// `None` if the kernel does not support it.
        pub fn export_sync_file(&self) -> Option<OwnedFd> {
            let mut arg = SyncFileArg {
                flags: sync_flags(self.writes),
                fd: -1,
            };
            let ret = unsafe {
                libc::ioctl(
                    self.fd.as_raw_fd(),
                    DMA_BUF_IOCTL_EXPORT_SYNC_FILE,
                    &mut arg,
                )
            };
            (ret == 0).then(|| unsafe { OwnedFd::from_raw_fd(arg.fd) })
        }

        /// Makes the other users of the DMA-buf wait for `sync_file` before
        /// their conflicting accesses. Returns `false` if the kernel does not
        /// support it.
        pub fn import_sync_file(&self, sync_file: OwnedFd) -> bool {
            let mut arg = SyncFileArg {
                flags: sync_flags(self.writes),
                fd: sync_file.as_raw_fd(),
            };
            let ret = unsafe {
                libc::ioctl(
                    self.fd.as_raw_fd(),
                    DMA_BUF_IOCTL_IMPORT_SYNC_FILE,
                    &mut arg,
                )
            };
            ret == 0
        }

        /// Blocks until the other users of the DMA-buf are done with the
        /// accesses that conflict with ours.
        pub fn wait_idle(&self) {
            let mut pollfd = libc::pollfd {
                fd: self.fd.as_raw_fd(),
                events: if self.writes {
                    libc::POLLOUT
                } else {
                    libc::POLLIN
                },
                revents: 0,
            };
            while unsafe { libc::poll(&mut pollfd, 1, -1) } < 0 {
                if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break;
                }
            }
        }
    }

    /// A sync file exported by a submission, available once it is submitted.
    #[derive(Clone, Debug, Default)]
    pub struct SyncFileSlot(Arc<Mutex<Option<OwnedFd>>>);

    impl SyncFileSlot {
        pub(in super::super) fn fill(
            &self,
            device: &super::super::DeviceShared,
            semaphore: vk::Semaphore,
        ) {
            let Some(fns) = device.extension_fns.external_semaphore_fd.as_ref() else {
                return;
            };
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            if let Ok(fd) = unsafe { fns.get_semaphore_fd(&info) } {
                // A sync file of -1 is already signaled.
                if fd >= 0 {
                    *self.0.lock() = Some(unsafe { OwnedFd::from_raw_fd(fd) });
                }
            }
        }

        pub fn take(&self) -> Option<OwnedFd> {
            self.0.lock().take()
        }
    }

    /// Returns the `DRM_FORMAT_*` code of `format`, if it has one.
    pub(super) fn fourcc(format: wgt::TextureFormat) -> Option<u32> {
        use wgt::TextureFormat as Tf;
        let code = |c: &[u8; 4]| u32::from_le_bytes(*c);
        Some(match format {
            Tf::Bgra8Unorm => code(b"AR24"),
            Tf::Rgba8Unorm => code(b"AB24"),
            Tf::R8Unorm => code(b"R8  "),
            Tf::Rgba16Float => code(b"AB4H"),
            _ => return None,
        })
    }

    impl super::super::Device {
        fn drm_fns(&self) -> Option<&ext::image_drm_format_modifier::Device> {
            let shared = &self.shared;
            (shared
                .enabled_extensions
                .contains(&ext::external_memory_dma_buf::NAME)
                && shared.extension_fns.external_memory_fd.is_some())
            .then_some(())?;
            shared.extension_fns.image_drm_format_modifier.as_ref()
        }

        /// Whether DMA-bufs can be synchronized on the GPU through sync files.
        pub fn supports_sync_files(&self) -> bool {
            let sync_fd = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;
            self.shared.extension_fns.external_semaphore_fd.is_some()
                && self.semaphore_features(sync_fd, None).contains(
                    vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                        | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE,
                )
        }

        /// The modifiers of `requested` (or all of them if it is empty) that
        /// can back a shared texture described by `desc`, with their memory
        /// plane counts.
        pub(super) fn dma_buf_modifiers(
            &self,
            desc: &crate::TextureDescriptor,
            requested: &[u64],
        ) -> Vec<(u64, u32)> {
            if self.drm_fns().is_none() || fourcc(desc.format).is_none() {
                return Vec::new();
            }
            let format = self.shared.private_caps.map_texture_format(desc.format);
            let instance = &self.shared.instance.raw;
            let phd = self.shared.physical_device;

            let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
            let mut props = vk::FormatProperties2::default().push_next(&mut list);
            unsafe { instance.get_physical_device_format_properties2(phd, format, &mut props) };
            let mut modifiers = vec![
                vk::DrmFormatModifierPropertiesEXT::default();
                list.drm_format_modifier_count as usize
            ];
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
                .drm_format_modifier_properties(&mut modifiers);
            let mut props = vk::FormatProperties2::default().push_next(&mut list);
            unsafe { instance.get_physical_device_format_properties2(phd, format, &mut props) };

            modifiers
                .iter()
                .filter(|m| requested.is_empty() || requested.contains(&m.drm_format_modifier))
                .filter(|m| {
                    self.image_exportable(
                        desc,
                        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                        vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
                        Some(m.drm_format_modifier),
                    )
                })
                .map(|m| (m.drm_format_modifier, m.drm_format_modifier_plane_count))
                .collect()
        }

        pub(super) unsafe fn create_dma_buf_texture(
            &self,
            desc: &crate::TextureDescriptor,
            requested: &[u64],
        ) -> Result<(super::super::Texture, DmaBuf), crate::DeviceError> {
            let candidates = self.dma_buf_modifiers(desc, requested);
            let drm_fns = self.drm_fns().ok_or(crate::DeviceError::Unexpected)?;
            let fourcc = fourcc(desc.format).ok_or(crate::DeviceError::Unexpected)?;
            let modifiers: Vec<u64> = candidates.iter().map(|&(m, _)| m).collect();
            if modifiers.is_empty() {
                return Err(crate::DeviceError::Unexpected);
            }

            let mut external = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let mut modifier_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
                .drm_format_modifiers(&modifiers);
            let info = super::image_info(self, desc, vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .push_next(&mut external)
                .push_next(&mut modifier_list);
            let raw = unsafe { self.shared.raw.create_image(&info, None) }
                .map_err(map_host_device_oom_err)?;
            let destroy_image = || unsafe { self.shared.raw.destroy_image(raw, None) };

            let memory = unsafe {
                self.allocate_dedicated(raw, Some(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT))
            }
            .inspect_err(|_| destroy_image())?;
            let free = || unsafe {
                self.shared.raw.free_memory(memory, None);
                destroy_image();
            };

            let mut modifier_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
            if let Err(e) = unsafe {
                drm_fns.get_image_drm_format_modifier_properties(raw, &mut modifier_props)
            } {
                free();
                return Err(map_host_device_oom_err(e));
            }
            let modifier = modifier_props.drm_format_modifier;
            let plane_count = candidates
                .iter()
                .find(|&&(m, _)| m == modifier)
                .map_or(1, |&(_, count)| count)
                .clamp(1, 4);
            let aspects = [
                vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
            ];
            let planes = aspects[..plane_count as usize]
                .iter()
                .map(|&aspect_mask| {
                    let layout = unsafe {
                        self.shared.raw.get_image_subresource_layout(
                            raw,
                            vk::ImageSubresource {
                                aspect_mask,
                                mip_level: 0,
                                array_layer: 0,
                            },
                        )
                    };
                    DmaBufPlane {
                        offset: layout.offset,
                        stride: layout.row_pitch,
                    }
                })
                .collect();

            let fns = self
                .shared
                .extension_fns
                .external_memory_fd
                .as_ref()
                .unwrap();
            let fd_info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let fd = match unsafe { fns.get_memory_fd(&fd_info) } {
                Ok(fd) => unsafe { OwnedFd::from_raw_fd(fd) },
                Err(e) => {
                    free();
                    return Err(map_host_device_oom_err(e));
                }
            };

            let mut texture = unsafe {
                self.texture_from_raw(
                    raw,
                    desc,
                    None,
                    super::super::TextureMemory::Dedicated(memory),
                )
            };
            texture.present_transition = if self
                .shared
                .enabled_extensions
                .contains(&ext::queue_family_foreign::NAME)
            {
                super::super::PresentTransition::ReleaseToForeign
            } else {
                super::super::PresentTransition::ReleaseToExternal
            };
            let dma_buf = DmaBuf {
                fd,
                layout: DmaBufLayout {
                    fourcc,
                    modifier,
                    planes,
                },
                writes: desc
                    .usage
                    .intersects(wgt::TextureUses::all() - wgt::TextureUses::INCLUSIVE),
            };
            Ok((texture, dma_buf))
        }
    }

    impl super::super::Queue {
        /// Makes the next submission wait for `sync_file`.
        pub fn wait_sync_file(&self, sync_file: OwnedFd) -> Result<(), crate::DeviceError> {
            let device = &self.device;
            let fns = device
                .extension_fns
                .external_semaphore_fd
                .as_ref()
                .ok_or(crate::DeviceError::Unexpected)?;
            let semaphore = unsafe {
                device
                    .raw
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .map_err(map_host_device_oom_err)?;
            let raw_fd = sync_file.into_raw_fd();
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                .fd(raw_fd);
            if let Err(e) = unsafe { fns.import_semaphore_fd(&info) } {
                drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                unsafe { device.raw.destroy_semaphore(semaphore, None) };
                return Err(map_host_device_oom_err(e));
            }
            self.add_wait_semaphore(semaphore, None, vk::PipelineStageFlags::ALL_COMMANDS);
            self.owned_semaphores.lock().staged.push(semaphore);
            Ok(())
        }

        /// Makes the next submission signal a sync file, available in the
        /// returned slot once it is submitted.
        pub fn signal_sync_file(&self) -> Result<SyncFileSlot, crate::DeviceError> {
            let mut export = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
            let semaphore = unsafe { self.device.raw.create_semaphore(&info, None) }
                .map_err(map_host_device_oom_err)?;
            self.add_signal_semaphore(semaphore, None);
            let slot = SyncFileSlot::default();
            let mut owned = self.owned_semaphores.lock();
            owned.staged.push(semaphore);
            owned.exports.push((semaphore, slot.clone()));
            Ok(slot)
        }
    }
}
