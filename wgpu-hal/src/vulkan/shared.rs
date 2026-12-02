//! Shared textures and semaphores: `IOSurface` and `MTLSharedEvent` on Apple
//! platforms, opaque handles elsewhere.

use alloc::sync::Arc;
use core::{ffi::c_void, ptr::NonNull};

use ash::vk;

use super::map_host_device_oom_err;

/// A native handle to the memory of a shared texture.
///
/// `IoSurface` is valid while the texture is alive. The other handles are new
/// and owned by the caller.
#[derive(Debug)]
pub enum SharedMemoryHandle {
    IoSurface(NonNull<c_void>),
    OpaqueFd { fd: i32, size: u64 },
    OpaqueWin32 { handle: vk::HANDLE, size: u64 },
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
    ) -> Result<Option<super::Texture>, crate::DeviceError> {
        if !platform::supports_texture(self, desc) {
            return Ok(None);
        }
        let info = image_info(self, desc, vk::ImageTiling::OPTIMAL);
        let (raw, memory) = unsafe { platform::create_image(self, desc, info) }?;
        let mut texture = unsafe {
            self.texture_from_raw(raw, desc, None, super::TextureMemory::Dedicated(memory))
        };
        texture.present_transition = super::PresentTransition::ReleaseToExternal;
        Ok(Some(texture))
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
