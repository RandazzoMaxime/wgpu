//! Shared textures and semaphores: `IOSurface` and `MTLSharedEvent` on Apple
//! platforms, opaque handles or DMA-bufs elsewhere.

use alloc::{sync::Arc, vec::Vec};
use core::{ffi::c_void, ptr::NonNull};

use arrayvec::ArrayVec;
use ash::vk;

use super::map_host_device_oom_err;

/// The kind of memory to create a shared texture with.
#[derive(Clone, Copy, Debug)]
pub enum SharedMemoryKind<'a> {
    /// An `IOSurface` on Apple platforms, an opaque file descriptor or Win32
    /// handle elsewhere.
    Native,
    /// A DMA-buf with one of `modifiers`, or any supported one if it is empty.
    DmaBuf { modifiers: &'a [u64] },
}

/// One memory plane of a DMA-buf.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaBufPlane {
    pub offset: u64,
    pub stride: u64,
}

/// A native handle to the memory of a shared texture.
///
/// `IoSurface` is valid while the texture is alive. The other handles are new
/// and owned by the caller.
#[derive(Debug)]
pub enum SharedMemoryHandle {
    IoSurface(NonNull<c_void>),
    OpaqueFd {
        fd: i32,
        size: u64,
    },
    OpaqueWin32 {
        handle: vk::HANDLE,
        size: u64,
    },
    DmaBuf {
        fd: i32,
        /// The `DRM_FORMAT_*` four character code.
        fourcc: u32,
        modifier: u64,
        planes: ArrayVec<DmaBufPlane, 4>,
    },
}

/// A native handle to a shared semaphore.
///
/// `MtlSharedEvent` is valid while the semaphore is alive. The other handles
/// are new and owned by the caller.
#[derive(Debug)]
pub enum SharedSemaphoreHandle {
    MtlSharedEvent(NonNull<c_void>),
    OpaqueFd(i32),
    OpaqueWin32(vk::HANDLE),
}

/// Semaphores created for one submission, destroyed once it has completed.
#[derive(Debug, Default)]
pub(super) struct OwnedSemaphores {
    staged: Vec<vk::Semaphore>,
    retired: Vec<(vk::Semaphore, crate::FenceValue)>,
}

impl OwnedSemaphores {
    /// Called after the submission that consumed the staged semaphores.
    pub(super) fn submitted(&mut self, value: crate::FenceValue) {
        self.retired
            .extend(self.staged.drain(..).map(|semaphore| (semaphore, value)));
    }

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
    device: Arc<super::DeviceShared>,
}

impl core::fmt::Debug for SharedSemaphore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedSemaphore")
            .field("raw", &self.raw)
            .finish()
    }
}

impl SharedSemaphore {
    /// Makes the next submission on `queue` wait until the semaphore reaches `value`.
    pub fn stage_wait(&self, queue: &super::Queue, value: u64) {
        queue.add_wait_semaphore(self.raw, Some(value), vk::PipelineStageFlags::ALL_COMMANDS);
    }

    /// Makes the next submission on `queue` signal `value` once it completes.
    pub fn stage_signal(&self, queue: &super::Queue, value: u64) {
        queue.add_signal_semaphore(self.raw, Some(value));
    }

    pub fn signaled_value(&self) -> Result<u64, crate::DeviceError> {
        unsafe {
            super::timeline_semaphore_value(
                &self.device.raw,
                self.device.extension_fns.timeline_semaphore.as_ref(),
                self.raw,
            )
        }
    }

    pub fn export(&self) -> Result<SharedSemaphoreHandle, crate::DeviceError> {
        platform::export_semaphore(&self.device, self.raw)
    }
}

impl Drop for SharedSemaphore {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_semaphore(self.raw, None) };
    }
}

impl super::Device {
    /// Whether [`Self::create_shared_texture`] can share memory at all.
    pub fn supports_shared_memory(&self) -> bool {
        platform::memory_loaded(&self.shared.extension_fns)
    }

    /// Whether [`Self::create_shared_semaphore`] is supported.
    pub fn supports_shared_semaphores(&self) -> bool {
        self.shared.private_caps.timeline_semaphores && platform::supports_semaphores(self)
    }

    /// Creates a 2D texture whose memory can be shared, or returns `None` if
    /// the driver cannot share such a texture.
    ///
    /// The texture starts released to the other users of the memory: its
    /// first transition from `TextureUses::PRESENT` acquires it.
    ///
    /// # Safety
    ///
    /// `desc` must describe a 2D texture with one mip level, one layer, one
    /// sample and no view formats.
    pub unsafe fn create_shared_texture(
        &self,
        desc: &crate::TextureDescriptor,
        kind: SharedMemoryKind,
    ) -> Result<Option<super::Texture>, crate::DeviceError> {
        match kind {
            SharedMemoryKind::DmaBuf { modifiers } => unsafe {
                self.create_dma_buf_texture(desc, modifiers)
            },
            SharedMemoryKind::Native if !platform::supports_texture(self, desc) => Ok(None),
            SharedMemoryKind::Native => {
                let info = image_info(self, desc, vk::ImageTiling::OPTIMAL);
                let (raw, memory) = unsafe { platform::create_image(self, desc, info) }?;
                let mut texture = unsafe {
                    self.texture_from_raw(raw, desc, None, super::TextureMemory::Dedicated(memory))
                };
                texture.present_transition = super::PresentTransition::ReleaseToExternal;
                Ok(Some(texture))
            }
        }
    }

    /// Creates the image, and binds it to a new dedicated allocation that can
    /// be exported as `export`.
    unsafe fn create_image_with_memory(
        &self,
        info: &vk::ImageCreateInfo,
        export: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory), crate::DeviceError> {
        let device = &self.shared.raw;
        let image = unsafe { device.create_image(info, None) }.map_err(map_host_device_oom_err)?;
        let allocate = || {
            let requirements = unsafe { device.get_image_memory_requirements(image) };
            let type_index = [
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ]
            .into_iter()
            .find_map(|flags| self.find_memory_type_index(requirements.memory_type_bits, flags))
            .ok_or(crate::DeviceError::Unexpected)?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(export);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(type_index as u32)
                .push_next(&mut dedicated);
            if !export.is_empty() {
                alloc = alloc.push_next(&mut export_info);
            }
            let memory =
                unsafe { device.allocate_memory(&alloc, None) }.map_err(map_host_device_oom_err)?;
            unsafe { device.bind_image_memory(image, memory, 0) }
                .map_err(map_host_device_oom_err)
                .inspect_err(|_| unsafe { device.free_memory(memory, None) })?;
            Ok(memory)
        };
        match allocate() {
            Ok(memory) => Ok((image, memory)),
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                Err(e)
            }
        }
    }

    /// Exports the memory of a texture created by [`Self::create_shared_texture`].
    pub fn export_shared_texture(
        &self,
        texture: &super::Texture,
    ) -> Result<SharedMemoryHandle, crate::DeviceError> {
        #[cfg(all(unix, not(target_vendor = "apple")))]
        if let Some(dma_buf) = &texture.dma_buf {
            return dma_buf.export();
        }
        platform::export_memory(self, texture)
    }

    /// Creates a timeline semaphore that can be shared.
    ///
    /// # Safety
    ///
    /// [`Self::supports_shared_semaphores`] must be `true`.
    pub unsafe fn create_shared_semaphore(&self) -> Result<SharedSemaphore, crate::DeviceError> {
        let mut export = platform::semaphore_export_info();
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default()
            .push_next(&mut type_info)
            .push_next(&mut export);
        let raw = unsafe { self.shared.raw.create_semaphore(&info, None) }
            .map_err(map_host_device_oom_err)?;
        Ok(SharedSemaphore {
            raw,
            device: Arc::clone(&self.shared),
        })
    }
}

#[cfg(not(target_vendor = "apple"))]
impl super::Device {
    fn image_format_info<'a>(
        &self,
        desc: &crate::TextureDescriptor,
        tiling: vk::ImageTiling,
    ) -> vk::PhysicalDeviceImageFormatInfo2<'a> {
        vk::PhysicalDeviceImageFormatInfo2::default()
            .format(self.shared.private_caps.map_texture_format(desc.format))
            .ty(vk::ImageType::TYPE_2D)
            .tiling(tiling)
            .usage(super::conv::map_texture_usage(desc.usage))
    }

    /// Whether an image described by `info` and `desc` can be exported.
    fn image_exportable(
        &self,
        info: &vk::PhysicalDeviceImageFormatInfo2,
        desc: &crate::TextureDescriptor,
    ) -> bool {
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
        let supported = unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_image_format_properties2(
                    self.shared.physical_device,
                    info,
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

    fn semaphore_features(
        &self,
        info: &vk::PhysicalDeviceExternalSemaphoreInfo,
    ) -> vk::ExternalSemaphoreFeatureFlags {
        let mut props = vk::ExternalSemaphoreProperties::default();
        unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_external_semaphore_properties(
                    self.shared.physical_device,
                    info,
                    &mut props,
                )
        };
        props.external_semaphore_features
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

#[cfg(target_vendor = "apple")]
mod platform {
    use core::ptr::NonNull;

    use ash::vk;

    use super::{SharedMemoryHandle, SharedSemaphoreHandle};
    use crate::{
        auxil::io_surface,
        vulkan::{Device, DeviceExtensionFunctions, DeviceShared, Texture},
        DeviceError,
    };

    pub fn memory_loaded(fns: &DeviceExtensionFunctions) -> bool {
        fns.metal_objects.is_some()
    }

    pub fn supports_semaphores(device: &Device) -> bool {
        memory_loaded(&device.shared.extension_fns)
    }

    pub fn supports_texture(device: &Device, desc: &crate::TextureDescriptor) -> bool {
        memory_loaded(&device.shared.extension_fns)
            && io_surface::pixel_format(desc.format).is_some()
    }

    pub unsafe fn create_image(
        device: &Device,
        desc: &crate::TextureDescriptor,
        info: vk::ImageCreateInfo,
    ) -> Result<(vk::Image, vk::DeviceMemory), DeviceError> {
        let surface = io_surface::create(desc.format, desc.size.width, desc.size.height)?;
        let mut import = vk::ImportMetalIOSurfaceInfoEXT::default()
            .io_surface(NonNull::from(&*surface).cast().as_ptr());
        let info = info.push_next(&mut import);
        unsafe {
            device.create_image_with_memory(&info, vk::ExternalMemoryHandleTypeFlags::empty())
        }
    }

    fn export_metal_objects(
        device: &DeviceShared,
        info: &mut vk::ExportMetalObjectsInfoEXT,
    ) -> Result<(), DeviceError> {
        let fns = device.extension_fns.metal_objects.as_ref();
        let fns = fns.ok_or(DeviceError::Unexpected)?;
        unsafe { (fns.fp().export_metal_objects_ext)(fns.device(), info) };
        Ok(())
    }

    pub fn export_memory(
        device: &Device,
        texture: &Texture,
    ) -> Result<SharedMemoryHandle, DeviceError> {
        let mut surface = vk::ExportMetalIOSurfaceInfoEXT::default().image(texture.raw);
        let mut info = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut surface);
        export_metal_objects(&device.shared, &mut info)?;
        NonNull::new(surface.io_surface.cast())
            .map(SharedMemoryHandle::IoSurface)
            .ok_or(DeviceError::Unexpected)
    }

    pub fn semaphore_export_info<'a>() -> vk::ExportMetalObjectCreateInfoEXT<'a> {
        vk::ExportMetalObjectCreateInfoEXT::default()
            .export_object_type(vk::ExportMetalObjectTypeFlagsEXT::METAL_SHARED_EVENT)
    }

    pub fn export_semaphore(
        device: &DeviceShared,
        semaphore: vk::Semaphore,
    ) -> Result<SharedSemaphoreHandle, DeviceError> {
        let mut event = vk::ExportMetalSharedEventInfoEXT::default().semaphore(semaphore);
        let mut info = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut event);
        export_metal_objects(device, &mut info)?;
        NonNull::new(event.mtl_shared_event)
            .map(SharedSemaphoreHandle::MtlSharedEvent)
            .ok_or(DeviceError::Unexpected)
    }
}

#[cfg(not(target_vendor = "apple"))]
mod platform {
    use ash::vk;

    use super::{SharedMemoryHandle, SharedSemaphoreHandle};
    use crate::{
        vulkan::{Device, DeviceExtensionFunctions, DeviceShared, Texture, TextureMemory},
        DeviceError,
    };

    #[cfg(unix)]
    mod handle {
        use ash::vk;

        use super::{DeviceError, DeviceExtensionFunctions, SharedMemoryHandle};
        use crate::vulkan::{map_host_device_oom_err, SharedSemaphoreHandle};

        pub const MEMORY: vk::ExternalMemoryHandleTypeFlags =
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        pub const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
            vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

        pub fn memory_loaded(fns: &DeviceExtensionFunctions) -> bool {
            fns.external_memory_fd.is_some()
        }

        pub fn semaphore_loaded(fns: &DeviceExtensionFunctions) -> bool {
            fns.external_semaphore_fd.is_some()
        }

        pub fn export_memory(
            fns: &DeviceExtensionFunctions,
            memory: vk::DeviceMemory,
            size: u64,
        ) -> Result<SharedMemoryHandle, DeviceError> {
            let fns = fns.external_memory_fd.as_ref();
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(MEMORY);
            unsafe { fns.ok_or(DeviceError::Unexpected)?.get_memory_fd(&info) }
                .map(|fd| SharedMemoryHandle::OpaqueFd { fd, size })
                .map_err(map_host_device_oom_err)
        }

        pub fn export_semaphore(
            fns: &DeviceExtensionFunctions,
            semaphore: vk::Semaphore,
        ) -> Result<SharedSemaphoreHandle, DeviceError> {
            let fns = fns.external_semaphore_fd.as_ref();
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE);
            unsafe { fns.ok_or(DeviceError::Unexpected)?.get_semaphore_fd(&info) }
                .map(SharedSemaphoreHandle::OpaqueFd)
                .map_err(map_host_device_oom_err)
        }
    }

    #[cfg(windows)]
    mod handle {
        use ash::vk;

        use super::{DeviceError, DeviceExtensionFunctions, SharedMemoryHandle};
        use crate::vulkan::{map_host_device_oom_err, SharedSemaphoreHandle};

        pub const MEMORY: vk::ExternalMemoryHandleTypeFlags =
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
        pub const SEMAPHORE: vk::ExternalSemaphoreHandleTypeFlags =
            vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;

        pub fn memory_loaded(fns: &DeviceExtensionFunctions) -> bool {
            fns.external_memory_win32.is_some()
        }

        pub fn semaphore_loaded(fns: &DeviceExtensionFunctions) -> bool {
            fns.external_semaphore_win32.is_some()
        }

        pub fn export_memory(
            fns: &DeviceExtensionFunctions,
            memory: vk::DeviceMemory,
            size: u64,
        ) -> Result<SharedMemoryHandle, DeviceError> {
            let fns = fns.external_memory_win32.as_ref();
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(MEMORY);
            unsafe {
                fns.ok_or(DeviceError::Unexpected)?
                    .get_memory_win32_handle(&info)
            }
            .map(|handle| SharedMemoryHandle::OpaqueWin32 { handle, size })
            .map_err(map_host_device_oom_err)
        }

        pub fn export_semaphore(
            fns: &DeviceExtensionFunctions,
            semaphore: vk::Semaphore,
        ) -> Result<SharedSemaphoreHandle, DeviceError> {
            let fns = fns.external_semaphore_win32.as_ref();
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE);
            unsafe {
                fns.ok_or(DeviceError::Unexpected)?
                    .get_semaphore_win32_handle(&info)
            }
            .map(SharedSemaphoreHandle::OpaqueWin32)
            .map_err(map_host_device_oom_err)
        }
    }

    pub use handle::memory_loaded;

    pub fn supports_semaphores(device: &Device) -> bool {
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(handle::SEMAPHORE)
            .push_next(&mut type_info);
        handle::semaphore_loaded(&device.shared.extension_fns)
            && device
                .semaphore_features(&info)
                .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
    }

    pub fn supports_texture(device: &Device, desc: &crate::TextureDescriptor) -> bool {
        let mut external =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle::MEMORY);
        let info = device
            .image_format_info(desc, vk::ImageTiling::OPTIMAL)
            .push_next(&mut external);
        memory_loaded(&device.shared.extension_fns) && device.image_exportable(&info, desc)
    }

    pub unsafe fn create_image(
        device: &Device,
        _desc: &crate::TextureDescriptor,
        info: vk::ImageCreateInfo,
    ) -> Result<(vk::Image, vk::DeviceMemory), DeviceError> {
        let mut external =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(handle::MEMORY);
        let info = info.push_next(&mut external);
        unsafe { device.create_image_with_memory(&info, handle::MEMORY) }
    }

    pub fn export_memory(
        device: &Device,
        texture: &Texture,
    ) -> Result<SharedMemoryHandle, DeviceError> {
        let TextureMemory::Dedicated(memory) = texture.memory else {
            return Err(DeviceError::Unexpected);
        };
        let size = unsafe { device.shared.raw.get_image_memory_requirements(texture.raw) }.size;
        handle::export_memory(&device.shared.extension_fns, memory, size)
    }

    pub fn semaphore_export_info<'a>() -> vk::ExportSemaphoreCreateInfo<'a> {
        vk::ExportSemaphoreCreateInfo::default().handle_types(handle::SEMAPHORE)
    }

    pub fn export_semaphore(
        device: &DeviceShared,
        semaphore: vk::Semaphore,
    ) -> Result<SharedSemaphoreHandle, DeviceError> {
        handle::export_semaphore(&device.extension_fns, semaphore)
    }
}

#[cfg(all(unix, not(target_vendor = "apple")))]
pub(super) use dma_buf::DmaBuf;

/// DMA-bufs, and their implicit synchronization through sync files.
#[cfg(all(unix, not(target_vendor = "apple")))]
mod dma_buf {
    use alloc::vec::Vec;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, IntoRawFd as _, OwnedFd};

    use arrayvec::ArrayVec;
    use ash::{ext, vk};

    use super::{DmaBufPlane, SharedMemoryHandle};
    use crate::{
        vulkan::{map_host_device_oom_err, Device, PresentTransition, Queue, Texture},
        DeviceError,
    };

    const DMA_BUF_SYNC_READ: u32 = 1;
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOWR('b', 2, struct dma_buf_export_sync_file)
    const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::Ioctl = 0xC008_6202u32 as _;
    // _IOW('b', 3, struct dma_buf_import_sync_file)
    const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::Ioctl = 0x4008_6203u32 as _;

    const HANDLE: vk::ExternalMemoryHandleTypeFlags =
        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    const SYNC_FD: vk::ExternalSemaphoreHandleTypeFlags =
        vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;

    #[repr(C)]
    struct SyncFileArg {
        flags: u32,
        fd: i32,
    }

    /// The DMA-buf backing a shared texture.
    #[derive(Debug)]
    pub struct DmaBuf {
        fd: OwnedFd,
        fourcc: u32,
        modifier: u64,
        planes: ArrayVec<DmaBufPlane, 4>,
        /// Whether wgpu writes to the texture.
        writes: bool,
        /// Whether accesses are ordered on the GPU, through sync files.
        sync_files: bool,
    }

    impl DmaBuf {
        pub(super) fn export(&self) -> Result<SharedMemoryHandle, DeviceError> {
            let fd = self.fd.try_clone().map_err(|_| DeviceError::OutOfMemory)?;
            Ok(SharedMemoryHandle::DmaBuf {
                fd: fd.into_raw_fd(),
                fourcc: self.fourcc,
                modifier: self.modifier,
                planes: self.planes.clone(),
            })
        }

        fn sync_file_ioctl(&self, request: libc::Ioctl, fd: i32) -> Option<i32> {
            let mut arg = SyncFileArg {
                flags: if self.writes {
                    DMA_BUF_SYNC_WRITE
                } else {
                    DMA_BUF_SYNC_READ
                },
                fd,
            };
            let ret = unsafe { libc::ioctl(self.fd.as_raw_fd(), request, &mut arg) };
            (ret == 0).then_some(arg.fd)
        }

        /// A sync file that signals once the other users are done with the
        /// accesses that conflict with ours.
        fn export_sync_file(&self) -> Option<OwnedFd> {
            self.sync_file_ioctl(DMA_BUF_IOCTL_EXPORT_SYNC_FILE, -1)
                .map(|fd| unsafe { OwnedFd::from_raw_fd(fd) })
        }

        /// Makes the other users wait for `sync_file` before their conflicting
        /// accesses.
        fn import_sync_file(&self, sync_file: &OwnedFd) -> bool {
            self.sync_file_ioctl(DMA_BUF_IOCTL_IMPORT_SYNC_FILE, sync_file.as_raw_fd())
                .is_some()
        }

        /// Blocks until the other users are done with the accesses that
        /// conflict with ours.
        fn wait_idle(&self) {
            let mut pollfd = libc::pollfd {
                fd: self.fd.as_raw_fd(),
                events: if self.writes {
                    libc::POLLOUT
                } else {
                    libc::POLLIN
                },
                revents: 0,
            };
            while unsafe { libc::poll(&mut pollfd, 1, -1) } < 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
            {}
        }
    }

    /// Returns the `DRM_FORMAT_*` code of `format`, if it has one.
    fn fourcc(format: wgt::TextureFormat) -> Option<u32> {
        use wgt::TextureFormat as Tf;
        let code = match format {
            Tf::Bgra8Unorm => b"AR24",
            Tf::Rgba8Unorm => b"AB24",
            Tf::R8Unorm => b"R8  ",
            Tf::Rgba16Float => b"AB4H",
            _ => return None,
        };
        Some(u32::from_le_bytes(*code))
    }

    impl Device {
        /// The modifiers of `requested` (or all of them if it is empty) that
        /// can back a shared texture, with their memory plane counts.
        fn dma_buf_modifiers(
            &self,
            desc: &crate::TextureDescriptor,
            requested: &[u64],
        ) -> Vec<(u64, u32)> {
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

            modifiers.retain(|m| {
                let modifier = m.drm_format_modifier;
                let mut external =
                    vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(HANDLE);
                let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
                    .drm_format_modifier(modifier)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let info = self
                    .image_format_info(desc, vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .push_next(&mut external)
                    .push_next(&mut modifier_info);
                (requested.is_empty() || requested.contains(&modifier))
                    && self.image_exportable(&info, desc)
            });
            modifiers
                .iter()
                .map(|m| (m.drm_format_modifier, m.drm_format_modifier_plane_count))
                .collect()
        }

        /// Whether DMA-bufs can be synchronized on the GPU through sync files.
        fn supports_sync_files(&self) -> bool {
            let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SYNC_FD);
            self.shared.extension_fns.external_semaphore_fd.is_some()
                && self.semaphore_features(&info).contains(
                    vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                        | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE,
                )
        }

        pub(super) unsafe fn create_dma_buf_texture(
            &self,
            desc: &crate::TextureDescriptor,
            requested: &[u64],
        ) -> Result<Option<Texture>, DeviceError> {
            let shared = &self.shared;
            let (Some(drm_fns), Some(memory_fns), Some(fourcc), true) = (
                shared.extension_fns.image_drm_format_modifier.as_ref(),
                shared.extension_fns.external_memory_fd.as_ref(),
                fourcc(desc.format),
                shared
                    .enabled_extensions
                    .contains(&ext::external_memory_dma_buf::NAME),
            ) else {
                return Ok(None);
            };
            let candidates = self.dma_buf_modifiers(desc, requested);
            if candidates.is_empty() {
                return Ok(None);
            }
            let modifiers: Vec<u64> = candidates.iter().map(|&(modifier, _)| modifier).collect();

            let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE);
            let mut modifier_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
                .drm_format_modifiers(&modifiers);
            let info = super::image_info(self, desc, vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .push_next(&mut external)
                .push_next(&mut modifier_list);
            let (raw, memory) = unsafe { self.create_image_with_memory(&info, HANDLE) }?;

            let describe = || {
                let mut props = vk::ImageDrmFormatModifierPropertiesEXT::default();
                unsafe { drm_fns.get_image_drm_format_modifier_properties(raw, &mut props) }?;
                let fd_info = vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(HANDLE);
                let fd = unsafe { memory_fns.get_memory_fd(&fd_info) }?;
                Ok((props.drm_format_modifier, unsafe {
                    OwnedFd::from_raw_fd(fd)
                }))
            };
            let (modifier, fd) = describe().map_err(|e| {
                unsafe {
                    shared.raw.free_memory(memory, None);
                    shared.raw.destroy_image(raw, None);
                }
                map_host_device_oom_err(e)
            })?;

            let plane_count = candidates
                .iter()
                .find(|&&(candidate, _)| candidate == modifier)
                .map_or(1, |&(_, count)| count as usize);
            let planes = [
                vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
            ]
            .into_iter()
            .take(plane_count)
            .map(|aspect_mask| {
                let subresource = vk::ImageSubresource::default().aspect_mask(aspect_mask);
                let layout = unsafe { shared.raw.get_image_subresource_layout(raw, subresource) };
                DmaBufPlane {
                    offset: layout.offset,
                    stride: layout.row_pitch,
                }
            })
            .collect();

            let mut dma_buf = DmaBuf {
                fd,
                fourcc,
                modifier,
                planes,
                writes: desc
                    .usage
                    .intersects(wgt::TextureUses::all() - wgt::TextureUses::INCLUSIVE),
                sync_files: false,
            };
            // Kernels before 6.0 cannot export or import sync files.
            dma_buf.sync_files = self.supports_sync_files() && dma_buf.export_sync_file().is_some();

            let mut texture = unsafe {
                self.texture_from_raw(
                    raw,
                    desc,
                    None,
                    crate::vulkan::TextureMemory::Dedicated(memory),
                )
            };
            texture.present_transition = if shared
                .enabled_extensions
                .contains(&ext::queue_family_foreign::NAME)
            {
                PresentTransition::ReleaseToForeign
            } else {
                PresentTransition::ReleaseToExternal
            };
            texture.dma_buf = Some(dma_buf);
            Ok(Some(texture))
        }
    }

    impl Queue {
        /// Orders the next submissions after the conflicting accesses of the
        /// other users of `texture`: on the GPU with sync files, by blocking
        /// otherwise.
        pub fn acquire_shared_texture(&self, texture: &Texture) -> Result<(), DeviceError> {
            let Some(dma_buf) = &texture.dma_buf else {
                return Ok(());
            };
            let Some(sync_file) = dma_buf
                .sync_files
                .then(|| dma_buf.export_sync_file())
                .flatten()
            else {
                dma_buf.wait_idle();
                return Ok(());
            };
            let device = &self.device;
            let fns = device.extension_fns.external_semaphore_fd.as_ref();
            let fns = fns.ok_or(DeviceError::Unexpected)?;
            let semaphore = device.new_binary_semaphore("shared texture acquire")?;
            let raw_fd = sync_file.into_raw_fd();
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(SYNC_FD)
                .fd(raw_fd);
            if let Err(e) = unsafe { fns.import_semaphore_fd(&info) } {
                drop(unsafe { OwnedFd::from_raw_fd(raw_fd) });
                unsafe { device.raw.destroy_semaphore(semaphore, None) };
                return Err(map_host_device_oom_err(e));
            }
            // Submissions run in order, so the ones that use the texture run
            // after the next one.
            self.add_wait_semaphore(semaphore, None, vk::PipelineStageFlags::ALL_COMMANDS);
            self.owned_semaphores.lock().staged.push(semaphore);
            Ok(())
        }

        /// Makes the next submission release `texture` to its other users.
        /// Pass the result to [`Self::finish_shared_release`] once it is submitted.
        pub fn stage_shared_release(
            &self,
            texture: &Texture,
        ) -> Result<Option<vk::Semaphore>, DeviceError> {
            if !texture.dma_buf.as_ref().is_some_and(|d| d.sync_files) {
                return Ok(None);
            }
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SYNC_FD);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
            let semaphore = unsafe { self.device.raw.create_semaphore(&info, None) }
                .map_err(map_host_device_oom_err)?;
            self.add_signal_semaphore(semaphore, None);
            self.owned_semaphores.lock().staged.push(semaphore);
            Ok(Some(semaphore))
        }

        /// Returns whether the caller must wait for the submission that
        /// releases `texture` before its other users may use it.
        pub fn finish_shared_release(
            &self,
            texture: &Texture,
            release: Option<vk::Semaphore>,
        ) -> bool {
            let Some(dma_buf) = &texture.dma_buf else {
                return false;
            };
            let fns = self.device.extension_fns.external_semaphore_fd.as_ref();
            let (Some(semaphore), Some(fns)) = (release, fns) else {
                return true;
            };
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SYNC_FD);
            match unsafe { fns.get_semaphore_fd(&info) } {
                // The submission has already completed.
                Ok(-1) => false,
                Ok(fd) => !dma_buf.import_sync_file(&unsafe { OwnedFd::from_raw_fd(fd) }),
                Err(_) => true,
            }
        }
    }
}

#[cfg(not(all(unix, not(target_vendor = "apple"))))]
mod dma_buf {
    use crate::{
        vulkan::{Device, Queue, Texture},
        DeviceError,
    };

    impl Device {
        pub(super) unsafe fn create_dma_buf_texture(
            &self,
            _desc: &crate::TextureDescriptor,
            _requested: &[u64],
        ) -> Result<Option<Texture>, DeviceError> {
            Ok(None)
        }
    }

    impl Queue {
        /// Only DMA-bufs need it.
        pub fn acquire_shared_texture(&self, _texture: &Texture) -> Result<(), DeviceError> {
            Ok(())
        }

        /// Only DMA-bufs need it.
        pub fn stage_shared_release(
            &self,
            _texture: &Texture,
        ) -> Result<Option<ash::vk::Semaphore>, DeviceError> {
            Ok(None)
        }

        /// Only DMA-bufs need it.
        pub fn finish_shared_release(
            &self,
            _texture: &Texture,
            _release: Option<ash::vk::Semaphore>,
        ) -> bool {
            false
        }
    }
}
