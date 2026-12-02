//! DMA-buf shared textures. The other user of the memory is simulated on the
//! CPU, by mapping the DMA-buf, and with `sw_sync` fences, when the kernel
//! exposes them, for the implicit synchronization.

use std::{
    os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use wgpu::{hal, *};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

use super::{clear, copy_to, pattern, readback_buffer, MAGENTA, ROW_BYTES, SIZE};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        DMA_BUF_LAYOUT,
        DMA_BUF_GPU_TO_CPU,
        DMA_BUF_CPU_TO_GPU,
        DMA_BUF_IMPLICIT_SYNC,
    ]);
}

const DRM_FORMAT_MOD_LINEAR: u64 = 0;
const DMA_BUF_SYNC_READ: u64 = 1;
const DMA_BUF_SYNC_WRITE: u64 = 2;
const DMA_BUF_SYNC_START: u64 = 0;
const DMA_BUF_SYNC_END: u64 = 4;
// _IOW('b', 0, struct dma_buf_sync)
const DMA_BUF_IOCTL_SYNC: libc::Ioctl = 0x4008_6200u32 as _;
// _IOW('b', 3, struct dma_buf_import_sync_file)
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::Ioctl = 0x4008_6203u32 as _;
// _IOWR('b', 2, struct dma_buf_export_sync_file)
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::Ioctl = 0xC008_6202u32 as _;
// _IOWR('W', 0, struct sw_sync_create_fence_data)
const SW_SYNC_IOC_CREATE_FENCE: libc::Ioctl = 0xC028_5700u32 as _;
// _IOW('W', 1, __u32)
const SW_SYNC_IOC_INC: libc::Ioctl = 0x4004_5701u32 as _;

fn params() -> TestParameters {
    TestParameters::default().skip(wgpu_test::FailureCase::backend(!Backends::VULKAN))
}

fn create(device: &Device, modifiers: &[u64]) -> Option<SharedTexture> {
    let result = device.create_shared_texture(&SharedTextureDescriptor {
        label: Some("dma-buf"),
        size: Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
        memory: SharedMemory::DmaBuf { modifiers },
    });
    match result {
        Ok(shared) => Some(shared),
        Err(SharedTextureError::Unsupported | SharedTextureError::UnsupportedFormat(_))
            if !device.supports_shared_textures() =>
        {
            eprintln!("The device cannot export memory, skipping");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn export(shared: &SharedTexture) -> (OwnedFd, DmaBufHandle) {
    let SharedTextureHandle::DmaBuf(handle) = shared.native_handle().unwrap() else {
        panic!("not a DMA-buf");
    };
    (unsafe { OwnedFd::from_raw_fd(handle.fd) }, handle)
}

/// A CPU mapping of a linear DMA-buf, synchronized with `DMA_BUF_IOCTL_SYNC`,
/// which waits for the implicit fences of the other users.
struct Mapping<'a> {
    fd: &'a OwnedFd,
    ptr: *mut u8,
    len: usize,
    flags: u64,
}

impl<'a> Mapping<'a> {
    fn new(fd: &'a OwnedFd, handle: &DmaBufHandle, write: bool) -> Self {
        let len = (handle.planes[0].offset + handle.planes[0].stride * SIZE as u64) as usize;
        let prot = libc::PROT_READ | if write { libc::PROT_WRITE } else { 0 };
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
        let flags = if write {
            DMA_BUF_SYNC_WRITE
        } else {
            DMA_BUF_SYNC_READ
        };
        sync(fd, DMA_BUF_SYNC_START | flags);
        Self {
            fd,
            ptr: ptr.cast(),
            len,
            flags,
        }
    }

    fn row(&mut self, handle: &DmaBufHandle, y: u32) -> &mut [u8] {
        let offset = (handle.planes[0].offset + handle.planes[0].stride * y as u64) as usize;
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(offset), ROW_BYTES as usize) }
    }
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        sync(self.fd, DMA_BUF_SYNC_END | self.flags);
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

fn sync(fd: &OwnedFd, flags: u64) {
    let ret = unsafe { libc::ioctl(fd.as_raw_fd(), DMA_BUF_IOCTL_SYNC, &flags) };
    assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
}

/// Whether `sync_file` has signaled.
fn signaled(sync_file: &OwnedFd) -> bool {
    let mut pollfd = libc::pollfd {
        fd: sync_file.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    unsafe { libc::poll(&mut pollfd, 1, 0) == 1 }
}

#[repr(C)]
struct SyncFileArg {
    flags: u32,
    fd: i32,
}

/// The fences a reader of the DMA-buf must wait for.
fn export_sync_file(dma_buf: &OwnedFd) -> OwnedFd {
    let mut arg = SyncFileArg {
        flags: DMA_BUF_SYNC_READ as u32,
        fd: -1,
    };
    let ret = unsafe {
        libc::ioctl(
            dma_buf.as_raw_fd(),
            DMA_BUF_IOCTL_EXPORT_SYNC_FILE,
            &mut arg,
        )
    };
    assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
    unsafe { OwnedFd::from_raw_fd(arg.fd) }
}

/// A `sw_sync` timeline, whose fences the test signals itself.
struct SwSync(OwnedFd);

#[repr(C)]
struct SwSyncCreateFence {
    value: u32,
    name: [u8; 32],
    fence: i32,
}

impl SwSync {
    fn open() -> Option<Self> {
        let path = c"/sys/kernel/debug/sync/sw_sync";
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        (fd >= 0).then(|| Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn fence(&self, value: u32) -> OwnedFd {
        let mut data = SwSyncCreateFence {
            value,
            name: [0; 32],
            fence: -1,
        };
        let ret = unsafe { libc::ioctl(self.0.as_raw_fd(), SW_SYNC_IOC_CREATE_FENCE, &mut data) };
        assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
        unsafe { OwnedFd::from_raw_fd(data.fence) }
    }

    fn signal(&self, increment: u32) {
        let ret = unsafe { libc::ioctl(self.0.as_raw_fd(), SW_SYNC_IOC_INC, &increment) };
        assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
    }
}

/// Makes the other users of `dma_buf` wait for `fence`, as a foreign writer would.
fn attach_write_fence(dma_buf: &OwnedFd, fence: &OwnedFd) {
    let arg = SyncFileArg {
        flags: DMA_BUF_SYNC_WRITE as u32,
        fd: fence.as_raw_fd(),
    };
    let ret = unsafe { libc::ioctl(dma_buf.as_raw_fd(), DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &arg) };
    assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
}

#[apply(gpu_test!)]
static DMA_BUF_LAYOUT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_sync(|ctx| {
        let Some(linear) = create(&ctx.device, &[DRM_FORMAT_MOD_LINEAR]) else {
            return;
        };
        let (_fd, handle) = export(&linear);
        assert_eq!(handle.fourcc, u32::from_le_bytes(*b"AB24"));
        assert_eq!(handle.modifier, DRM_FORMAT_MOD_LINEAR);
        assert_eq!(handle.plane_count, 1);
        assert!(handle.planes[0].stride >= ROW_BYTES as u64);

        // Without a modifier list, the driver picks one of its own.
        let any = create(&ctx.device, &[]).unwrap();
        let (_fd, handle) = export(&any);
        assert!((1..=4).contains(&handle.plane_count));

        assert!(matches!(
            ctx.device.create_shared_texture(&SharedTextureDescriptor {
                label: None,
                size: Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                format: TextureFormat::R32Float,
                usage: TextureUsages::COPY_SRC,
                memory: SharedMemory::DmaBuf { modifiers: &[] },
            }),
            Err(SharedTextureError::UnsupportedFormat(
                TextureFormat::R32Float
            ))
        ));
    });

#[apply(gpu_test!)]
static DMA_BUF_GPU_TO_CPU: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_sync(|ctx| {
        let Some(shared) = create(&ctx.device, &[DRM_FORMAT_MOD_LINEAR]) else {
            return;
        };
        let (fd, handle) = export(&shared);
        let access = shared.begin_access(&ctx.queue, None).unwrap();
        clear(&ctx.device, &ctx.queue, &access, MAGENTA);
        access.end(None).unwrap();

        // No poll: mapping the DMA-buf waits for the fence wgpu attached to it.
        let mut mapping = Mapping::new(&fd, &handle, false);
        for y in 0..SIZE {
            let row = mapping.row(&handle, y);
            assert!(
                row.chunks_exact(4).all(|t| t == [255, 0, 255, 255]),
                "row {y}"
            );
        }
    });

#[apply(gpu_test!)]
static DMA_BUF_CPU_TO_GPU: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_async(|ctx| async move {
        let Some(shared) = create(&ctx.device, &[DRM_FORMAT_MOD_LINEAR]) else {
            return;
        };
        let (fd, handle) = export(&shared);
        {
            let mut mapping = Mapping::new(&fd, &handle, true);
            for y in 0..SIZE {
                for (x, texel) in mapping.row(&handle, y).chunks_exact_mut(4).enumerate() {
                    texel.copy_from_slice(&pattern(y, x as u32));
                }
            }
        }

        let readback = readback_buffer(&ctx.device);
        let access = shared.begin_access(&ctx.queue, None).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        copy_to(&mut encoder, &access, &readback);
        ctx.queue.submit([encoder.finish()]);
        access.end(None).unwrap();

        readback.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let i = ((y * SIZE + x) * 4) as usize;
                assert_eq!(data[i..i + 4], pattern(y, x), "texel ({x}, {y})");
            }
        }
    });

#[apply(gpu_test!)]
static DMA_BUF_IMPLICIT_SYNC: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(params())
    .run_async(|ctx| async move {
        let Some(sw_sync) = SwSync::open() else {
            eprintln!("sw_sync is not available, skipping");
            return;
        };
        let Some(shared) = create(&ctx.device, &[DRM_FORMAT_MOD_LINEAR]) else {
            return;
        };
        let (fd, _) = export(&shared);
        let sync_files = unsafe { ctx.device.as_hal::<hal::api::Vulkan>() }
            .is_some_and(|device| device.supports_sync_files());
        eprintln!("sync files supported: {sync_files}");

        // A foreign writer that has not finished yet.
        attach_write_fence(&fd, &sw_sync.fence(1));
        let sw_sync = Arc::new(sw_sync);
        // Signals the writer if the test gets stuck, so that it fails instead.
        let watchdog = {
            let sw_sync = sw_sync.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(2));
                sw_sync.signal(1);
            })
        };

        let readback = readback_buffer(&ctx.device);
        let access = shared.begin_access(&ctx.queue, None).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        copy_to(&mut encoder, &access, &readback);
        ctx.queue.submit([encoder.finish()]);
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = done.clone();
        ctx.queue
            .on_submitted_work_done(move || done_clone.store(true, Ordering::SeqCst));

        std::thread::sleep(Duration::from_millis(100));
        ctx.device.poll(PollType::Poll).unwrap();
        assert!(
            !done.load(Ordering::SeqCst),
            "the copy did not wait for the foreign writer"
        );

        let start = Instant::now();
        access.end(None).unwrap();
        let ours = export_sync_file(&fd);
        if start.elapsed() < Duration::from_millis(1500) {
            // The next user of the DMA-buf waits for wgpu, which waits for the writer.
            assert!(
                !signaled(&ours),
                "wgpu did not attach its fence to the DMA-buf"
            );
        } else {
            // Drivers that wait on the CPU, like lavapipe, export the sync file
            // of a submission once it runs, or end fell back to a CPU wait.
            eprintln!("end waited for the writer (sync files: {sync_files})");
        }

        watchdog.join().unwrap();
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
        assert!(done.load(Ordering::SeqCst));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !signaled(&ours) {
            assert!(
                Instant::now() < deadline,
                "the fence of wgpu never signaled"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    });
