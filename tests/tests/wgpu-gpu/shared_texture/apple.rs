//! The other user of the memory is simulated on the CPU, through the
//! `IOSurface` and the `MTLSharedEvent`.

use core::ptr::{null_mut, NonNull};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use objc2::{msg_send, runtime::AnyObject};
use objc2_io_surface::{IOSurfaceLockOptions, IOSurfaceRef};
use wgpu::*;
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

use super::{create, pattern, ROW_BYTES, SIZE};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        SHARED_TEXTURE_WAITS_FOR_PRODUCER,
        SHARED_TEXTURE_SIGNALS_CONSUMER,
    ]);
}

fn params() -> TestParameters {
    TestParameters::default().skip(wgpu_test::FailureCase::backend(
        !(Backends::METAL | Backends::VULKAN),
    ))
}

fn surface(texture: &SharedTexture) -> &IOSurfaceRef {
    match texture.native_handle().unwrap() {
        SharedTextureHandle::IoSurface(ptr) => unsafe { ptr.cast().as_ref() },
        _ => unreachable!(),
    }
}

fn with_surface_rows(surface: &IOSurfaceRef, read_only: bool, mut f: impl FnMut(u32, &mut [u8])) {
    let options = if read_only {
        IOSurfaceLockOptions::ReadOnly
    } else {
        IOSurfaceLockOptions::empty()
    };
    assert_eq!(unsafe { surface.lock(options, null_mut()) }, 0);
    let base = surface.base_address().cast::<u8>();
    let stride = surface.bytes_per_row();
    for y in 0..SIZE {
        let row = unsafe {
            core::slice::from_raw_parts_mut(
                base.as_ptr().add(y as usize * stride),
                ROW_BYTES as usize,
            )
        };
        f(y, row);
    }
    assert_eq!(unsafe { surface.unlock(options, null_mut()) }, 0);
}

fn signal_on_cpu(fence: &SharedFence, value: u64) {
    let SharedFenceHandle::MtlSharedEvent(ptr) = fence.native_handle().unwrap() else {
        unreachable!()
    };
    let event: &AnyObject = unsafe { NonNull::cast::<AnyObject>(ptr).as_ref() };
    let _: () = unsafe { msg_send![event, setSignaledValue: value] };
}

#[apply(gpu_test!)]
static SHARED_TEXTURE_WAITS_FOR_PRODUCER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_async(|ctx| async move {
        assert!(ctx.device.supports_shared_textures());
        let shared = create(&ctx.device);
        let fence = ctx.device.create_shared_fence().unwrap();
        let readback = ctx.device.create_buffer(&BufferDescriptor {
            label: None,
            size: (ROW_BYTES * SIZE) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let access = shared.begin_access(&ctx.queue, Some((&fence, 1))).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            access.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &readback,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW_BYTES),
                    rows_per_image: None,
                },
            },
            access.size(),
        );
        let commands = encoder.finish();
        // An unrelated submission between encoding and submitting must not
        // release the copy.
        ctx.queue.submit([]);
        ctx.queue.submit([commands]);
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = done.clone();
        ctx.queue
            .on_submitted_work_done(move || done_clone.store(true, Ordering::SeqCst));

        // The copy must stay blocked until the producer signals.
        std::thread::sleep(std::time::Duration::from_millis(100));
        ctx.device.poll(PollType::Poll).unwrap();
        assert!(
            !done.load(Ordering::SeqCst),
            "the copy did not wait for the fence"
        );

        with_surface_rows(surface(&shared), false, |y, row| {
            for (x, texel) in row.chunks_exact_mut(4).enumerate() {
                texel.copy_from_slice(&pattern(y, x as u32));
            }
        });
        signal_on_cpu(&fence, 1);
        access.end(Some((&fence, 2))).unwrap();

        readback.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(fence.completed_value(), 2);
        let data = readback.slice(..).get_mapped_range().unwrap();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let i = ((y * SIZE + x) * 4) as usize;
                assert_eq!(data[i..i + 4], pattern(y, x), "texel ({x}, {y})");
            }
        }
    });

#[apply(gpu_test!)]
static SHARED_TEXTURE_SIGNALS_CONSUMER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_async(|ctx| async move {
        let shared = create(&ctx.device);
        let fence = ctx.device.create_shared_fence().unwrap();

        let access = shared.begin_access(&ctx.queue, None).unwrap();
        let view = access.create_view(&Default::default());
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color {
                        r: 1.0,
                        g: 0.0,
                        b: 1.0,
                        a: 1.0,
                    }),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        ctx.queue.submit([encoder.finish()]);
        access.end(Some((&fence, 1))).unwrap();

        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(fence.completed_value(), 1);
        with_surface_rows(surface(&shared), true, |y, row| {
            for texel in row.chunks_exact(4) {
                assert_eq!(texel, [255, 0, 255, 255], "row {y}");
            }
        });
    });
