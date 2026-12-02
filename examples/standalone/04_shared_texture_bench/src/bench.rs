use std::time::{Duration, Instant};

#[cfg(target_vendor = "apple")]
use objc2::{msg_send, runtime::AnyObject};
#[cfg(target_vendor = "apple")]
use objc2_io_surface::{IOSurfaceLockOptions, IOSurfaceRef};

const WARMUP: usize = 20;
const FRAMES: usize = 200;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frame_sampler: sampler;

struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Out(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment fn fs(in: Out) -> @location(0) vec4f {
    return textureSample(frame, frame_sampler, in.uv);
}
"#;

#[derive(Default)]
struct Phases {
    ram_peak: u64,
    gpu_peak: Option<u64>,
    produce: Vec<Duration>,
    transfer: Vec<Duration>,
    gpu: Vec<Duration>,
}

impl Phases {
    fn sample_memory(&mut self, device: &wgpu::Device) {
        self.ram_peak = self.ram_peak.max(phys_footprint().unwrap_or(0));
        if let Some(gpu) = gpu_allocated(device) {
            self.gpu_peak = Some(self.gpu_peak.unwrap_or(0).max(gpu));
        }
    }

    /// Records the frame that went through its phases at `times`, after the warmup.
    fn record(&mut self, frame: usize, times: [Instant; 4]) {
        if frame >= WARMUP {
            self.produce.push(times[1] - times[0]);
            self.transfer.push(times[2] - times[1]);
            self.gpu.push(times[3] - times[2]);
        }
    }

    fn total(&self) -> Vec<Duration> {
        let frames = self.produce.iter().zip(&self.transfer).zip(&self.gpu);
        frames.map(|((&a, &b), &c)| a + b + c).collect()
    }
}

fn stats(samples: &[Duration]) -> (f64, f64) {
    let mut ms: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e3).collect();
    ms.sort_by(f64::total_cmp);
    let p = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
    (p(0.5), p(0.99))
}

/// The memory footprint of the process, where it can be measured.
fn phys_footprint() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        let mut info: libc::rusage_info_v4 = unsafe { core::mem::zeroed() };
        let ret = unsafe {
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut info).cast())
        };
        assert_eq!(ret, 0);
        Some(info.ri_phys_footprint)
    }
    #[cfg(not(target_vendor = "apple"))]
    None
}

/// The GPU memory allocated by the device, where it can be measured.
fn gpu_allocated(device: &wgpu::Device) -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLDevice as _;
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
        Some(hal.raw_device().currentAllocatedSize() as u64)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = device;
        None
    }
}

fn fill(frame: u32, width: u32, height: u32, base: *mut u8, stride: usize) {
    for y in 0..height {
        let row = unsafe { base.add(y as usize * stride) }.cast::<u32>();
        let row = unsafe { core::slice::from_raw_parts_mut(row, width as usize) };
        for (x, texel) in row.iter_mut().enumerate() {
            *texel = (x as u32 ^ y).wrapping_add(frame) | 0xff00_0000;
        }
    }
}

struct Renderer {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    target: wgpu::TextureView,
}

impl Renderer {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let target = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("display"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        Self {
            pipeline,
            sampler: device.create_sampler(&Default::default()),
            target,
        }
    }

    fn draw(&self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &wgpu::Texture) {
        let view = frame.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    }
}

fn frame_texture_desc(width: u32, height: u32) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("frame"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn wait(device: &wgpu::Device) {
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

fn run_copy(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Phases {
    let renderer = Renderer::new(device, width, height);
    let texture = device.create_texture(&frame_texture_desc(width, height));
    let mut producer = vec![0u8; (width * height * 4) as usize];
    let mut phases = Phases::default();
    for i in 0..WARMUP + FRAMES {
        let t0 = Instant::now();
        fill(
            i as u32,
            width,
            height,
            producer.as_mut_ptr(),
            width as usize * 4,
        );
        let t1 = Instant::now();
        queue.write_texture(
            texture.as_image_copy(),
            &producer,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: None,
            },
            texture.size(),
        );
        let t2 = Instant::now();
        renderer.draw(device, queue, &texture);
        phases.sample_memory(device);
        wait(device);
        let t3 = Instant::now();
        phases.record(i, [t0, t1, t2, t3]);
    }
    phases
}

fn create_shared(device: &wgpu::Device, width: u32, height: u32) -> wgpu::SharedTexture {
    device
        .create_shared_texture(&wgpu::SharedTextureDescriptor {
            memory: Default::default(),
            label: Some("frame"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
        })
        .unwrap()
}

/// The producer is the CPU, which writes into the `IOSurface`.
#[cfg(target_vendor = "apple")]
fn run_shared(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Phases {
    let renderer = Renderer::new(device, width, height);
    let shared = create_shared(device, width, height);
    let fence = device.create_shared_fence().unwrap();
    let wgpu::SharedTextureHandle::IoSurface(surface) = shared.native_handle().unwrap() else {
        unreachable!()
    };
    let surface: &IOSurfaceRef = unsafe { surface.cast().as_ref() };
    let wgpu::SharedFenceHandle::MtlSharedEvent(event) = fence.native_handle().unwrap() else {
        unreachable!()
    };
    let event: &AnyObject = unsafe { event.cast().as_ref() };

    let mut phases = Phases::default();
    let mut value = 0;
    for i in 0..WARMUP + FRAMES {
        let t0 = Instant::now();
        // The producer owns the memory: the previous access has signaled the fence.
        unsafe { surface.lock(IOSurfaceLockOptions::empty(), core::ptr::null_mut()) };
        let base = surface.base_address().as_ptr().cast::<u8>();
        fill(i as u32, width, height, base, surface.bytes_per_row());
        unsafe { surface.unlock(IOSurfaceLockOptions::empty(), core::ptr::null_mut()) };
        value += 1;
        let _: () = unsafe { msg_send![event, setSignaledValue: value] };
        let t1 = Instant::now();
        let access = shared.begin_access(queue, Some((&fence, value))).unwrap();
        let t2 = Instant::now();
        renderer.draw(device, queue, &access);
        phases.sample_memory(device);
        value += 1;
        access.end(Some((&fence, value))).unwrap();
        wait(device);
        let t3 = Instant::now();
        assert_eq!(fence.completed_value(), value);
        phases.record(i, [t0, t1, t2, t3]);
    }
    phases
}

/// Without a producer: the texture is drawn as it is, to measure what an
/// access costs. Compare it with the transfer and draw phases of the copy.
#[cfg(not(target_vendor = "apple"))]
fn run_shared(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Phases {
    let renderer = Renderer::new(device, width, height);
    let shared = create_shared(device, width, height);
    let fence = device
        .supports_shared_fences()
        .then(|| device.create_shared_fence().unwrap());
    let mut phases = Phases::default();
    for i in 0..WARMUP + FRAMES {
        let t0 = Instant::now();
        let access = shared.begin_access(queue, None).unwrap();
        let t1 = Instant::now();
        renderer.draw(device, queue, &access);
        phases.sample_memory(device);
        access
            .end(fence.as_ref().map(|fence| (fence, i as u64 + 1)))
            .unwrap();
        wait(device);
        let t2 = Instant::now();
        phases.record(i, [t0, t0, t1, t2]);
    }
    phases
}

fn report(name: &str, phases: &Phases) {
    let cell = |s: &[Duration]| {
        let (p50, p99) = stats(s);
        format!("{p50:7.3} / {p99:7.3}")
    };
    println!(
        "  {name:<8} | {} | {} | {} | {}",
        cell(&phases.produce),
        cell(&phases.transfer),
        cell(&phases.gpu),
        cell(&phases.total())
    );
}

pub fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    for adapter in adapters {
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        if !device.supports_shared_textures() {
            println!(
                "{:?} {}: shared textures unsupported",
                info.backend, info.name
            );
            continue;
        }
        println!(
            "\n{:?} / {} / {} ({FRAMES} frames, ms median / p99)",
            info.backend, info.name, info.driver
        );
        println!(
            "  {:<8} | {:^17} | {:^17} | {:^17} | {:^17}",
            "path", "produce", "transfer", "draw+wait", "total"
        );
        #[cfg(not(target_vendor = "apple"))]
        println!("  (shared has no producer here: compare it with transfer + draw+wait of copy)");
        // Warms up both paths so lazy driver allocations are not measured.
        run_copy(&device, &queue, 256, 256);
        run_shared(&device, &queue, 256, 256);
        for (width, height) in [(1920, 1080), (3840, 2160)] {
            println!("  -- {width}x{height}");
            for shared in [false, true] {
                wait(&device);
                let ram0 = phys_footprint();
                let gpu0 = gpu_allocated(&device);
                let phases = if shared {
                    run_shared(&device, &queue, width, height)
                } else {
                    run_copy(&device, &queue, width, height)
                };
                report(if shared { "shared" } else { "copy" }, &phases);
                let delta = |before: Option<u64>, peak: Option<u64>| match (before, peak) {
                    (Some(a), Some(b)) => format!("{:+.1} MiB", (b as f64 - a as f64) / 1048576.0),
                    _ => "n/a".into(),
                };
                println!(
                    "  {:<8}   peak RAM phys_footprint {}, peak GPU allocated {}",
                    "",
                    delta(ram0, ram0.map(|_| phases.ram_peak)),
                    delta(gpu0, phases.gpu_peak)
                );
                wait(&device);
            }
        }
    }
}
