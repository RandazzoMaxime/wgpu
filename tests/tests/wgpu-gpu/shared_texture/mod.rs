//! Tests for `Device::create_shared_texture`. The platform modules simulate
//! the other user of the memory on the CPU.

#[cfg(target_vendor = "apple")]
mod apple;
#[cfg(target_os = "linux")]
mod dma_buf;

use wgpu::*;
use wgpu_test::{
    apply, fail, gpu_test, image::ReadbackBuffers, valid, GpuTestConfiguration, GpuTestInitializer,
    TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        SHARED_TEXTURE_USE_OUTSIDE_ACCESS,
        SHARED_TEXTURE_INVALID,
        SHARED_TEXTURE_UNSUPPORTED,
        SHARED_TEXTURE_FENCE_SIGNALS,
        SHARED_TEXTURE_NATIVE_HANDLES,
    ]);
    #[cfg(target_vendor = "apple")]
    apple::all_tests(vec);
    #[cfg(target_os = "linux")]
    dma_buf::all_tests(vec);
}

const SIZE: u32 = 64;
const ROW_BYTES: u32 = SIZE * 4;

fn params() -> TestParameters {
    TestParameters::default().skip(wgpu_test::FailureCase::backend(
        !(Backends::METAL | Backends::VULKAN | Backends::DX12),
    ))
}

fn descriptor(memory: SharedMemory<'_>) -> SharedTextureDescriptor<'_> {
    SharedTextureDescriptor {
        memory,
        label: Some("shared"),
        size: Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
    }
}

fn create(device: &Device) -> SharedTexture {
    let desc = descriptor(SharedMemory::Native);
    device.create_shared_texture(&desc).unwrap()
}

/// Commands that copy `texture` to the returned buffers.
fn copy_out(device: &Device, texture: &Texture) -> (ReadbackBuffers, CommandBuffer) {
    let readback = ReadbackBuffers::new(device, texture);
    let mut encoder = device.create_command_encoder(&Default::default());
    readback.copy_from(device, &mut encoder, texture);
    (readback, encoder.finish())
}

/// What the simulated other users of the memory write and check.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
mod other_user {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use wgpu::PollType;
    use wgpu_test::TestingContext;

    use super::SIZE;

    pub fn pattern(y: u32, x: u32) -> [u8; 4] {
        [x as u8, y as u8, (x ^ y) as u8, 255]
    }

    pub fn pattern_image() -> Vec<u8> {
        let texels = (0..SIZE).flat_map(|y| (0..SIZE).map(move |x| pattern(y, x)));
        texels.flatten().collect()
    }

    /// Asserts that the work submitted so far stays blocked, and returns a
    /// flag set once it completes.
    pub fn assert_blocked(ctx: &TestingContext) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = done.clone();
        ctx.queue
            .on_submitted_work_done(move || done_clone.store(true, Ordering::SeqCst));
        std::thread::sleep(std::time::Duration::from_millis(100));
        ctx.device.poll(PollType::Poll).unwrap();
        assert!(!done.load(Ordering::SeqCst), "the work did not wait");
        done
    }
}
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
use other_user::{assert_blocked, pattern, pattern_image};

/// Closes a file descriptor that was exported to the caller.
#[cfg(unix)]
fn close(fd: i32) {
    drop(unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) });
}

fn clear(device: &Device, queue: &Queue, texture: &Texture, color: Color) {
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(color),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    queue.submit([encoder.finish()]);
}

const MAGENTA: Color = Color {
    r: 1.0,
    g: 0.0,
    b: 1.0,
    a: 1.0,
};

#[apply(gpu_test!)]
static SHARED_TEXTURE_USE_OUTSIDE_ACCESS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_sync(|ctx| {
        let shared = create(&ctx.device);
        let access = shared.begin_access(&ctx.queue, None).unwrap();
        let texture: Texture = (*access).clone();
        assert!(matches!(
            shared.begin_access(&ctx.queue, None),
            Err(SharedTextureError::AlreadyAccessed(_))
        ));
        drop(access);

        // Recorded while not accessed, and submitted while not accessed.
        let (_, commands) = copy_out(&ctx.device, &texture);
        fail(
            &ctx.device,
            || ctx.queue.submit([commands]),
            Some("is shared and is not being accessed"),
        );

        fail(
            &ctx.device,
            || {
                ctx.queue.write_texture(
                    texture.as_image_copy(),
                    &[0; ROW_BYTES as usize],
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(ROW_BYTES),
                        rows_per_image: None,
                    },
                    Extent3d {
                        width: SIZE,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                )
            },
            Some("is shared and is not being accessed"),
        );

        // Recorded while not accessed, but submitted during an access.
        let (_, commands) = copy_out(&ctx.device, &texture);
        let access = shared.begin_access(&ctx.queue, None).unwrap();
        valid(&ctx.device, || ctx.queue.submit([commands]));
        access.end(None).unwrap();
    });

#[apply(gpu_test!)]
static SHARED_TEXTURE_INVALID: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_sync(|ctx| {
        let desc = |format, depth_or_array_layers| SharedTextureDescriptor {
            memory: Default::default(),
            label: None,
            size: Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers,
            },
            format,
            usage: TextureUsages::COPY_SRC,
        };
        assert!(matches!(
            ctx.device
                .create_shared_texture(&desc(TextureFormat::Rgba8Unorm, 2)),
            Err(SharedTextureError::InvalidDescriptor)
        ));
        assert!(matches!(
            ctx.device
                .create_shared_texture(&desc(TextureFormat::Rgba8Uint, 1)),
            Err(SharedTextureError::UnsupportedFormat(
                TextureFormat::Rgba8Uint
            ))
        ));
        let texture = ctx.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // Plain textures are unaffected by shared access validation.
        let (_, commands) = copy_out(&ctx.device, &texture);
        valid(&ctx.device, || ctx.queue.submit([commands]));
    });

#[apply(gpu_test!)]
static SHARED_TEXTURE_UNSUPPORTED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(wgpu_test::FailureCase::backend(
            Backends::METAL | Backends::VULKAN | Backends::DX12,
        )),
    )
    .run_sync(|ctx| {
        assert!(!ctx.device.supports_shared_textures());
        assert!(matches!(
            ctx.device.create_shared_fence(),
            Err(SharedTextureError::Unsupported)
        ));
    });

#[apply(gpu_test!)]
static SHARED_TEXTURE_FENCE_SIGNALS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_async(|ctx| async move {
        if !ctx.device.supports_shared_fences() {
            eprintln!("The device cannot export fences, skipping");
            return;
        }
        let shared = create(&ctx.device);
        let fence = ctx.device.create_shared_fence().unwrap();

        let access = shared.begin_access(&ctx.queue, None).unwrap();
        clear(&ctx.device, &ctx.queue, &access, MAGENTA);
        access.end(Some((&fence, 1))).unwrap();
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(fence.completed_value(), 1);

        // The second access waits for the first one, then reads what it wrote.
        let access = shared.begin_access(&ctx.queue, Some((&fence, 1))).unwrap();
        let (readback, commands) = copy_out(&ctx.device, &access);
        ctx.queue.submit([commands]);
        access.end(Some((&fence, 2))).unwrap();

        let magenta = [255, 0, 255, 255].repeat((SIZE * SIZE) as usize);
        readback.assert_buffer_contents(&ctx, &magenta).await;
        assert_eq!(fence.completed_value(), 2);
    });

#[apply(gpu_test!)]
static SHARED_TEXTURE_NATIVE_HANDLES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_sync(|ctx| {
        let shared = create(&ctx.device);
        let texture = shared.native_handle().unwrap();
        #[cfg(unix)]
        if let SharedTextureHandle::VulkanOpaqueFd { fd, .. } = texture {
            close(fd);
        }
        if !ctx.device.supports_shared_fences() {
            eprintln!("The device cannot export fences, skipping the fence handle");
            return;
        }
        let fence = ctx.device.create_shared_fence().unwrap();
        let fence = fence.native_handle().unwrap();
        match (texture, fence) {
            (SharedTextureHandle::IoSurface(_), SharedFenceHandle::MtlSharedEvent(_)) => {}
            #[cfg(unix)]
            (
                SharedTextureHandle::VulkanOpaqueFd { fd, size },
                SharedFenceHandle::VulkanOpaqueFd(fence_fd),
            ) => {
                assert!(fd >= 0 && fence_fd >= 0 && size >= (ROW_BYTES * SIZE) as u64);
                close(fence_fd);
            }
            (SharedTextureHandle::D3D12Resource(_), SharedFenceHandle::D3D12Fence(_))
            | (
                SharedTextureHandle::VulkanOpaqueWin32 { .. },
                SharedFenceHandle::VulkanOpaqueWin32(_),
            ) => {}
            other => panic!("unexpected handles {other:?}"),
        }
    });
