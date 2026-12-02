//! `IOSurface`s backing shared textures on Apple platforms.

use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_io_surface::{
    kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceHeight, kIOSurfacePixelFormat,
    kIOSurfaceWidth, IOSurfaceRef,
};

/// Returns the `IOSurface` pixel format and bytes per element used for
/// shared textures of `format`, or `None` if `format` cannot be shared.
pub fn shared_texture_format(format: wgt::TextureFormat) -> Option<(u32, usize)> {
    use wgt::TextureFormat as Tf;
    Some(match format {
        Tf::Bgra8Unorm => (u32::from_be_bytes(*b"BGRA"), 4),
        Tf::Rgba8Unorm => (u32::from_be_bytes(*b"RGBA"), 4),
        Tf::R8Unorm => (u32::from_be_bytes(*b"L008"), 1),
        Tf::Rgba16Float => (u32::from_be_bytes(*b"RGhA"), 8),
        Tf::R32Float => (u32::from_be_bytes(*b"L00f"), 4),
        _ => return None,
    })
}

/// Creates an `IOSurface` for a shared 2D texture.
pub(crate) fn create(
    format: wgt::TextureFormat,
    width: u32,
    height: u32,
) -> Result<CFRetained<IOSurfaceRef>, crate::DeviceError> {
    let (pixel_format, bytes_per_element) =
        shared_texture_format(format).ok_or(crate::DeviceError::Unexpected)?;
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
