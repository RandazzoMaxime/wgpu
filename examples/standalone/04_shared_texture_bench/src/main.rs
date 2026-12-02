//! Compares displaying frames from a CPU producer by copying them into a
//! texture (`Queue::write_texture`) with sharing the texture memory
//! (`Device::create_shared_texture`).
//!
//! On Apple platforms, the producer writes into the `IOSurface` of the shared
//! texture. Elsewhere, the shared path has no producer.

mod bench;

fn main() {
    bench::main();
}
