//! The other user of the memory is simulated by opening the exported handles
//! again: the texture as a second wgpu texture, and the fence as an
//! `ID3D12Fence` signaled on the CPU.

use core::{ffi::c_void, ptr::NonNull};
use std::sync::atomic::Ordering;

use wgpu::{hal::dx12, *};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};
use windows::{
    core::Interface,
    Win32::{
        Foundation::{CloseHandle, HANDLE},
        Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource},
    },
};

use super::{
    copy_out, create,
    other_user::{assert_blocked, pattern_image},
    ROW_BYTES, SIZE,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(SHARED_TEXTURE_OPENED_FROM_HANDLES);
}

/// Opens a handle exported by wgpu, then closes it.
fn open<T: Interface>(device: &Device, handle: NonNull<c_void>) -> T {
    let raw_device = unsafe { device.as_hal::<dx12::Api>() }.unwrap();
    let handle = HANDLE(handle.as_ptr());
    let mut object = None;
    unsafe {
        raw_device
            .raw_device()
            .OpenSharedHandle(handle, &mut object)
    }
    .unwrap();
    unsafe { CloseHandle(handle) }.unwrap();
    object.unwrap()
}

#[apply(gpu_test!)]
static SHARED_TEXTURE_OPENED_FROM_HANDLES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().skip(wgpu_test::FailureCase::backend(!Backends::DX12)))
    .run_async(|ctx| async move {
        let shared = create(&ctx.device);
        let fence = ctx.device.create_shared_fence().unwrap();
        let SharedTextureHandle::D3D12Resource(handle) = shared.native_handle().unwrap() else {
            panic!("not a D3D12 resource");
        };
        let resource: ID3D12Resource = open(&ctx.device, handle);
        let SharedFenceHandle::D3D12Fence(handle) = fence.native_handle().unwrap() else {
            panic!("not a D3D12 fence");
        };
        let raw_fence: ID3D12Fence = open(&ctx.device, handle);

        let size = Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        };
        let access = shared.begin_access(&ctx.queue, Some((&fence, 1))).unwrap();
        ctx.queue.write_texture(
            access.as_image_copy(),
            &pattern_image(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ROW_BYTES),
                rows_per_image: None,
            },
            size,
        );
        ctx.queue.submit([]);
        let done = assert_blocked(&ctx);

        // The other user signals the fence it opened, which releases the write.
        unsafe { raw_fence.Signal(1) }.unwrap();
        access.end(Some((&fence, 2))).unwrap();
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(unsafe { raw_fence.GetCompletedValue() }, 2);

        // The other user reads what wgpu wrote, through the resource it opened.
        // wgpu released the texture, so the resource is in the `COMMON` state.
        let desc = TextureDescriptor {
            label: Some("other user"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let other = unsafe {
            let raw = dx12::Device::texture_from_raw(
                resource,
                desc.format,
                desc.dimension,
                desc.size,
                1,
                1,
                None,
            );
            ctx.device
                .create_texture_from_hal::<dx12::Api>(raw, &desc, TextureUses::PRESENT, true)
        };
        let (readback, commands) = copy_out(&ctx.device, &other);
        ctx.queue.submit([commands]);
        readback
            .assert_buffer_contents(&ctx, &pattern_image())
            .await;
    });
