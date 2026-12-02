//! `IOSurface`s backing shared textures on Apple platforms.

use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_io_surface::{
    kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceHeight, kIOSurfacePixelFormat,
    kIOSurfaceWidth, IOSurfaceRef,
};

/// The `IOSurface` pixel format of shared textures of `format`, if it can be shared.
pub(crate) fn pixel_format(format: wgt::TextureFormat) -> Option<u32> {
    use wgt::TextureFormat as Tf;
    let code = match format {
        Tf::Bgra8Unorm => b"BGRA",
        Tf::Rgba8Unorm => b"RGBA",
        Tf::R8Unorm => b"L008",
        Tf::Rgba16Float => b"RGhA",
        Tf::R32Float => b"L00f",
        _ => return None,
    };
    Some(u32::from_be_bytes(*code))
}

/// Creates an `IOSurface` for a shared 2D texture.
pub(crate) fn create(
    format: wgt::TextureFormat,
    width: u32,
    height: u32,
) -> Result<CFRetained<IOSurfaceRef>, crate::DeviceError> {
    let pixel_format = pixel_format(format).ok_or(crate::DeviceError::Unexpected)?;
    let bytes_per_element = format.block_copy_size(None).unwrap() as usize;
    let (width, height) = (width as usize, height as usize);
    let bytes_per_row = (width * bytes_per_element).next_multiple_of(256);

    let numbers: [CFRetained<CFNumber>; 5] = [
        CFNumber::new_isize(width as isize),
        CFNumber::new_isize(height as isize),
        CFNumber::new_isize(bytes_per_element as isize),
        CFNumber::new_isize(bytes_per_row as isize),
        CFNumber::new_i64(pixel_format.into()),
    ];
    let keys: [&CFString; 5] = unsafe {
        [
            kIOSurfaceWidth,
            kIOSurfaceHeight,
            kIOSurfaceBytesPerElement,
            kIOSurfaceBytesPerRow,
            kIOSurfacePixelFormat,
        ]
    };
    let values: [&CFType; 5] = numbers.each_ref().map(|n| n.as_ref());
    let properties = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
    unsafe { IOSurfaceRef::new(properties.as_opaque()) }.ok_or(crate::DeviceError::OutOfMemory)
}
