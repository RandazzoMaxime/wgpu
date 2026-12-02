//! Compares displaying frames from a CPU producer by copying them into a
//! texture (`Queue::write_texture`) with sharing the texture memory
//! (`Device::create_shared_texture`).
//!
//! For each frame, the producer fills the frame, then wgpu draws it into a
//! render target with a full screen pass, and the CPU waits for the GPU.

//! The producer writes into the `IOSurface` of the shared texture, so this
//! benchmark runs on Apple platforms, on Metal and on Vulkan (MoltenVK).

#[cfg(target_vendor = "apple")]
mod bench;

fn main() {
    #[cfg(target_vendor = "apple")]
    bench::main();
    #[cfg(not(target_vendor = "apple"))]
    eprintln!("This benchmark runs on Apple platforms only.");
}
