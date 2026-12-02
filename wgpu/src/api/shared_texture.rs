use alloc::{borrow::Cow, sync::Arc, vec::Vec};
use core::ops::Deref;

use crate::*;

pub use wgc::device::shared_texture::{
    DmaBufHandle, DmaBufPlane, SharedFenceHandle, SharedMemory, SharedTextureError,
    SharedTextureHandle, SHARED_TEXTURE_FORMATS,
};

/// Describes a [`SharedTexture`].
#[derive(Clone, Debug)]
pub struct SharedTextureDescriptor<'a> {
    /// Debug label of the texture.
    pub label: Label<'a>,
    /// Width and height of the texture. `depth_or_array_layers` must be 1.
    pub size: Extent3d,
    /// Format of the texture.
    pub format: TextureFormat,
    /// Allowed usages of the texture.
    pub usage: TextureUsages,
    /// The kind of memory to share.
    pub memory: SharedMemory<'a>,
}

/// A 2D texture whose memory can be shared with other APIs or processes.
///
/// The memory is allocated by wgpu and exported with [`Self::native_handle`].
/// The texture can only be used between [`Self::begin_access`] and
/// [`SharedTextureAccess::end`]. Submitting work that uses it at any other time,
/// including through a clone of the [`Texture`], is a validation error.
///
/// Outside of an access, the texture belongs to the other users of the memory:
/// on Vulkan it is released to them with a queue family ownership transfer, in
/// the `GENERAL` layout, and on DX12 it is in the `COMMON` state. Accesses are
/// ordered with the other users through [`SharedFence`]s, and, for DMA-bufs,
/// through the implicit synchronization of the kernel as well: no fence is
/// needed to share a DMA-buf with a compositor, a video decoder or GL.
///
/// Created with [`Device::create_shared_texture`].
#[derive(Debug)]
pub struct SharedTexture {
    texture: Texture,
    core: Arc<wgc::resource::Texture>,
}

impl SharedTexture {
    /// The native handle of the memory, to give to the other users of the texture.
    ///
    /// See [`SharedTextureHandle`] for which handles the caller owns.
    pub fn native_handle(&self) -> Result<SharedTextureHandle, SharedTextureError> {
        self.core.shared_native_handle()
    }

    /// Starts using the texture on `queue`.
    ///
    /// If `wait` is `Some((fence, value))`, work submitted during this access
    /// that uses the texture waits on the GPU until `fence` reaches `value`.
    pub fn begin_access(
        &self,
        queue: &Queue,
        wait: Option<(&SharedFence, u64)>,
    ) -> Result<SharedTextureAccess<'_>, SharedTextureError> {
        self.core
            .begin_shared_access(wait.map(|(fence, value)| (&*fence.inner, value)))?;
        Ok(SharedTextureAccess {
            shared: self,
            queue: queue.clone(),
            ended: false,
        })
    }
}

/// An access to a [`SharedTexture`], during which the texture can be used.
///
/// Dropping it ends the access without signaling a fence.
#[derive(Debug)]
pub struct SharedTextureAccess<'a> {
    shared: &'a SharedTexture,
    queue: Queue,
    ended: bool,
}

impl SharedTextureAccess<'_> {
    /// Ends the access.
    ///
    /// If `signal` is `Some((fence, value))`, `fence` reaches `value` once all
    /// submitted work that used the texture has completed.
    pub fn end(mut self, signal: Option<(&SharedFence, u64)>) -> Result<(), SharedTextureError> {
        self.ended = true;
        self.end_inner(signal)
    }

    fn end_inner(&self, signal: Option<(&SharedFence, u64)>) -> Result<(), SharedTextureError> {
        self.shared.core.end_shared_access(
            &self.queue.inner.as_core().wgpu_queue,
            signal.map(|(fence, value)| (&*fence.inner, value)),
        )
    }
}

impl Deref for SharedTextureAccess<'_> {
    type Target = Texture;

    fn deref(&self) -> &Texture {
        &self.shared.texture
    }
}

impl Drop for SharedTextureAccess<'_> {
    fn drop(&mut self) {
        if !self.ended {
            let _ = self.end_inner(None);
        }
    }
}

/// A GPU timeline shared with other APIs or processes, used to order accesses
/// to [`SharedTexture`]s.
///
/// Created with [`Device::create_shared_fence`].
#[derive(Clone, Debug)]
pub struct SharedFence {
    inner: Arc<wgc::device::shared_texture::SharedFence>,
}

impl SharedFence {
    /// The last value the fence has reached.
    pub fn completed_value(&self) -> u64 {
        self.inner.completed_value()
    }

    /// The native handle of the fence, to give to the other users of the texture.
    ///
    /// See [`SharedFenceHandle`] for which handles the caller owns.
    pub fn native_handle(&self) -> Result<SharedFenceHandle, SharedTextureError> {
        self.inner.native_handle()
    }
}

impl Device {
    /// Whether [`Self::create_shared_texture`] is supported.
    ///
    /// It is supported on Metal, on DX12, and on Vulkan when the driver can
    /// export memory (with `VK_EXT_metal_objects` on Apple platforms). It is
    /// not supported on GL or WebGPU.
    pub fn supports_shared_textures(&self) -> bool {
        self.inner
            .as_core_opt()
            .is_some_and(|core| core.wgpu_device.supports_shared_textures())
    }

    /// Whether [`Self::create_shared_fence`] is supported.
    ///
    /// It is supported on Metal, on DX12, and on Vulkan when the driver can
    /// export timeline semaphores. DMA-bufs do not need fences: the kernel
    /// orders their accesses.
    pub fn supports_shared_fences(&self) -> bool {
        self.inner
            .as_core_opt()
            .is_some_and(|core| core.wgpu_device.supports_shared_fences())
    }

    /// Creates a texture whose memory can be shared with other APIs or processes.
    ///
    /// The format must be one of [`SHARED_TEXTURE_FORMATS`]. Vulkan drivers
    /// may support fewer of them.
    pub fn create_shared_texture(
        &self,
        desc: &SharedTextureDescriptor<'_>,
    ) -> Result<SharedTexture, SharedTextureError> {
        let core_device = self
            .inner
            .as_core_opt()
            .ok_or(SharedTextureError::Unsupported)?;
        let core = core_device.wgpu_device.create_shared_texture(
            &wgt::TextureDescriptor {
                label: desc.label.map(Cow::Borrowed),
                size: desc.size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: desc.format,
                usage: desc.usage,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
            desc.memory,
        )?;
        Ok(SharedTexture {
            texture: Texture {
                inner: crate::backend::wgpu_core::CoreTexture {
                    wgpu_texture: core.clone(),
                }
                .into(),
            },
            core,
        })
    }

    /// Creates a fence that can be shared with other APIs or processes.
    pub fn create_shared_fence(&self) -> Result<SharedFence, SharedTextureError> {
        let core_device = self
            .inner
            .as_core_opt()
            .ok_or(SharedTextureError::Unsupported)?;
        Ok(SharedFence {
            inner: core_device.wgpu_device.create_shared_fence()?,
        })
    }
}
