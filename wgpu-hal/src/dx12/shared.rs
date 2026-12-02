//! Shared textures and fences, exported as NT handles.

use windows::{
    core::{Interface as _, PCWSTR},
    Win32::{
        Foundation,
        Graphics::{Direct3D12, Dxgi},
    },
};

use super::suballocation::{Allocation, AllocationType};
use crate::auxil::{self, dxgi::result::HResult as _};

/// A fence that can be shared with other APIs or processes.
#[derive(Debug)]
pub struct SharedFence {
    raw: Direct3D12::ID3D12Fence,
}

unsafe impl Send for SharedFence {}
unsafe impl Sync for SharedFence {}

impl SharedFence {
    pub fn raw(&self) -> &Direct3D12::ID3D12Fence {
        &self.raw
    }

    pub fn signaled_value(&self) -> u64 {
        unsafe { self.raw.GetCompletedValue() }
    }

    /// Makes the next submission on `queue` wait until the fence reaches `value`.
    pub fn stage_wait(&self, queue: &super::Queue, value: u64) {
        queue.add_wait_fence(self.raw.clone(), value);
    }

    /// Makes the next submission on `queue` signal `value` once it completes.
    pub fn stage_signal(&self, queue: &super::Queue, value: u64) {
        queue.add_signal_fence(self.raw.clone(), value);
    }
}

impl super::Device {
    /// Creates a 2D texture on a shared heap.
    ///
    /// # Safety
    ///
    /// `desc` must describe a 2D texture with one mip level, one layer, one
    /// sample and no view formats.
    pub unsafe fn create_shared_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, crate::DeviceError> {
        let raw_desc = Direct3D12::D3D12_RESOURCE_DESC {
            Dimension: Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: desc.size.width as u64,
            Height: desc.size.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: auxil::dxgi::conv::map_texture_format_for_resource(
                desc.format,
                desc.usage,
                false,
                self.shared
                    .private_caps
                    .casting_fully_typed_format_supported,
            ),
            SampleDesc: Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: Direct3D12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: super::conv::map_texture_usage_to_resource_flags(desc.usage),
        };
        let heap_properties = Direct3D12::D3D12_HEAP_PROPERTIES {
            Type: Direct3D12::D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: Direct3D12::D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: Direct3D12::D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };
        let mut resource: Option<Direct3D12::ID3D12Resource> = None;
        unsafe {
            self.raw.CreateCommittedResource(
                &heap_properties,
                Direct3D12::D3D12_HEAP_FLAG_SHARED,
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .into_device_result("Shared texture creation")?;
        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;

        Ok(super::Texture {
            resource,
            format: desc.format,
            dimension: wgt::TextureDimension::D2,
            size: desc.size,
            mip_level_count: 1,
            sample_count: 1,
            allocation: Allocation::none(
                AllocationType::Texture,
                desc.format.theoretical_memory_footprint(desc.size),
            ),
            plane_slice_override: None,
            _drop_guard: None,
        })
    }

    /// Creates a new NT handle to `texture`. The caller owns the handle.
    pub fn export_texture_handle(
        &self,
        texture: &super::Texture,
    ) -> Result<Foundation::HANDLE, crate::DeviceError> {
        self.export_handle(
            &texture
                .resource
                .cast()
                .into_device_result("Shared texture cast")?,
        )
    }

    /// Creates a fence that can be shared with other APIs or processes.
    pub fn create_shared_fence(&self) -> Result<SharedFence, crate::DeviceError> {
        let raw = unsafe { self.raw.CreateFence(0, Direct3D12::D3D12_FENCE_FLAG_SHARED) }
            .into_device_result("Shared fence creation")?;
        Ok(SharedFence { raw })
    }

    /// Creates a new NT handle to `fence`. The caller owns the handle.
    pub fn export_fence_handle(
        &self,
        fence: &SharedFence,
    ) -> Result<Foundation::HANDLE, crate::DeviceError> {
        self.export_handle(&fence.raw.cast().into_device_result("Shared fence cast")?)
    }

    fn export_handle(
        &self,
        object: &Direct3D12::ID3D12DeviceChild,
    ) -> Result<Foundation::HANDLE, crate::DeviceError> {
        unsafe {
            self.raw
                .CreateSharedHandle(object, None, Foundation::GENERIC_ALL.0, PCWSTR::null())
        }
        .into_device_result("Shared handle creation")
    }
}
