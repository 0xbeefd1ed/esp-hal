#![cfg_attr(docsrs, procmacros::doc_replace(
    "image_alignment" => {
        cfg(soc_internal_memory_cached) => "The image address and buffer length must be multiples of 64 bytes in internal RAM and 128 bytes in PSRAM.",
        _ => "The PSRAM image address and buffer length must be multiples of 64 bytes."
    }
))]
//! # Painting
//!
//! ## Overview
//!
//! [`Painter`] draws many small rectangles and masks into one image, for example a user interface.
//!
//! [`Fill`](super::fill::Fill) and [`Blend`](super::blend::Blend) synchronize the CPU cache for
//! each operation, which takes longer than a small operation itself. [`Painter`] synchronizes it
//! only when access to the image changes between the CPU and the PPA. It also does not wait for an
//! operation before the next one, so the CPU can prepare the next operation at the same time.
//!
//! ## Configuration
//!
//! [`Painter::paint`] borrows an RGB888 [`Image`] and passes a [`Canvas`] to a closure.
//! __image_alignment__
//!
//! ## Examples
//!
//! ### Draw a frame
//!
//! ```rust, no_run
//! # {before_snippet}
//! use esp_hal::ppa::{
//!     Offset,
//!     Size,
//!     blend::Rgb,
//!     paint::{Image, Painter},
//! };
//!
//! #[repr(C, align(64))]
//! struct Pixels([u8; 64 * 64 * 3]);
//! let mut pixels = Pixels([0; 64 * 64 * 3]);
//!
//! let mut painter = Painter::new(
//!     peripherals.PPA,
//!     peripherals.DMA2D_TX_CH0,
//!     peripherals.DMA2D_TX_CH1,
//!     peripherals.DMA2D_RX_CH0,
//! );
//! let image = Image {
//!     data: &mut pixels.0,
//!     size: Size {
//!         width: 64,
//!         height: 64,
//!     },
//! };
//! painter.paint(image, |canvas| {
//!     let red = Rgb { r: 255, g: 0, b: 0 };
//!     let bar = Size {
//!         width: 8,
//!         height: 32,
//!     };
//!     canvas.fill(Offset { x: 0, y: 32 }, bar, red)?;
//!     canvas.fill(Offset { x: 16, y: 32 }, bar, red)
//! })??;
//! # {after_snippet}
//! ```

use core::marker::PhantomData;

use super::{
    BLEND_RX_TRIGGER,
    BlendMode,
    Descriptor,
    DescriptorMode,
    Error,
    FormatSpec,
    Offset,
    PpaPeripheral,
    Size,
    blend::{BLEND_BG_TX_TRIGGER, BLEND_FG_TX_TRIGGER, Rgb, configure_color_key},
    configure_dma_channels,
    validate_memory_region,
    validate_output_memory,
    validate_region,
    wait_blend_transfer,
};
use crate::{
    Blocking,
    DriverMode,
    dma2d::{AnyDma2dRxChannel, AnyDma2dTxChannel, Channels, invalidate, writeback},
    peripherals::PPA,
};

/// RGB888 image that [`Painter::paint`] draws into.
#[derive(Debug)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[instability::unstable]
pub struct Image<'a> {
    /// Pixels, in the byte order blue, green, and red. See the [buffer requirements][self].
    pub data: &'a mut [u8],
    /// Image dimensions.
    pub size: Size,
}

/// Image with eight bits of opacity for each pixel, for example a letter.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[instability::unstable]
pub struct Mask {
    data: &'static [u8],
    size: Size,
}

impl Mask {
    /// Creates a new mask from one byte for each pixel, where `255` is opaque.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSize`] when `size` is invalid or `data` is too short for it.
    /// - [`Error::UnsupportedMemoryRegion`] when `data` is outside internal RAM and initialized
    ///   PSRAM.
    #[instability::unstable]
    pub fn new(data: &'static [u8], size: Size) -> Result<Self, Error> {
        validate_region(size, size, Offset::default(), data.len(), FormatSpec::A8)?;
        validate_memory_region(data)?;
        // The data cannot change, so this is enough for all operations.
        writeback(data);
        Ok(Self { data, size })
    }

    /// Returns the dimensions of the mask.
    #[instability::unstable]
    pub fn size(&self) -> Size {
        self.size
    }
}

/// PPA painting driver.
///
/// The driver owns the PPA, two DMA2D transmit channels (image and mask), and one DMA2D receive
/// channel.
#[derive(Debug)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[instability::unstable]
pub struct Painter<'d, Dm: DriverMode> {
    ppa: PpaPeripheral<'d>,
    channels: Channels<'d, 2>,
    _mode: PhantomData<Dm>,
}

impl<'d> Painter<'d, Blocking> {
    /// Creates a new blocking painting driver with two DMA2D transmit channels and one receive
    /// channel.
    #[instability::unstable]
    pub fn new(
        ppa: PPA<'d>,
        image_tx: impl Into<AnyDma2dTxChannel<'d>>,
        mask_tx: impl Into<AnyDma2dTxChannel<'d>>,
        rx: impl Into<AnyDma2dRxChannel<'d>>,
    ) -> Self {
        Self {
            ppa: PpaPeripheral::new(ppa),
            channels: Channels::new([image_tx.into(), mask_tx.into()], rx),
            _mode: PhantomData,
        }
    }
}

impl<'d, Dm: DriverMode> Painter<'d, Dm> {
    /// Passes a [`Canvas`] for `image` to `draw`, and waits until all its operations are complete.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSize`] when the image size or buffer length is invalid.
    /// - [`Error::UnalignedBuffer`] when the image address or length is unaligned.
    /// - [`Error::UnsupportedMemoryRegion`] when the image is outside internal RAM and initialized
    ///   PSRAM.
    /// - [`Error::Hardware`] when the last operation failed.
    #[instability::unstable]
    pub fn paint<R>(
        &mut self,
        image: Image<'_>,
        draw: impl FnOnce(&mut Canvas<'_, 'd>) -> R,
    ) -> Result<R, Error> {
        validate_region(
            image.size,
            image.size,
            Offset::default(),
            image.data.len(),
            FormatSpec::RGB888,
        )?;
        validate_output_memory(image.data)?;

        let mut canvas = Canvas {
            image,
            ppa: &mut self.ppa,
            channels: &mut self.channels,
            descriptors: [const { Descriptor([0; 6]) }; 3],
            state: State::Cpu,
        };
        canvas.reset();
        let result = draw(&mut canvas);
        canvas.pixels()?;
        Ok(result)
    }
}

/// Who can access the image of a [`Canvas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
enum State {
    /// The CPU. The cache can hold changes that are not in the memory.
    Cpu,
    /// The PPA. The cache can hold data that is out of date.
    Ppa,
    /// The PPA, which can still be busy with the last operation.
    PpaRunning,
}

/// Image that the PPA draws into. See [`Painter::paint`].
///
/// An operation can return before it is complete. The next operation, [`Self::pixels`], or the end
/// of [`Painter::paint`] waits for it and reports its hardware error.
#[instability::unstable]
pub struct Canvas<'a, 'd> {
    image: Image<'a>,
    ppa: &'a mut PpaPeripheral<'d>,
    channels: &'a mut Channels<'d, 2>,
    /// For the result, the image, and the mask. The last operation can still use them.
    descriptors: [Descriptor; 3],
    state: State,
}

impl Canvas<'_, '_> {
    /// Fills a rectangle of the image with a constant `color`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSize`] when the rectangle is empty or not inside the image.
    /// - [`Error::Hardware`] when the operation before this one failed.
    #[instability::unstable]
    pub fn fill(&mut self, offset: Offset, size: Size, color: Rgb) -> Result<(), Error> {
        self.validate(offset, size)?;
        self.prepare()?;
        self.descriptors[0] = self.image_descriptor(offset, size);
        writeback(&self.descriptors[..1]);

        let ppa = self.ppa.regs();
        ppa.blend_color_mode()
            .write(|w| unsafe { w.blend_tx_cm().bits(FormatSpec::RGB888.color_mode) });
        let Rgb { r, g, b } = color;
        ppa.blend_fix_pixel().write(|w| unsafe {
            w.blend_tx_fix_pixel()
                .bits(u32::from_be_bytes([0, r, g, b]))
        });

        // SAFETY: The descriptor and the image stay valid until `wait`, which `Painter::paint`
        // always calls.
        unsafe {
            self.channels
                .start_rx(BLEND_RX_TRIGGER, &raw const self.descriptors[0] as u32)
        };
        self.ppa.start_blend_engine(size, BlendMode::Fill);
        self.state = State::PpaRunning;
        Ok(())
    }

    /// Draws a rectangle of `mask` with a constant `color`.
    ///
    /// `offset` is the position in the image, and `mask_offset` is the position in the mask.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSize`] when the rectangle is empty, or not inside the image and the mask.
    /// - [`Error::Hardware`] when the operation before this one failed.
    #[instability::unstable]
    pub fn draw_mask(
        &mut self,
        offset: Offset,
        size: Size,
        mask: &Mask,
        mask_offset: Offset,
        color: Rgb,
    ) -> Result<(), Error> {
        self.validate(offset, size)?;
        validate_region(
            mask.size,
            size,
            mask_offset,
            mask.data.len(),
            FormatSpec::A8,
        )?;
        self.prepare()?;
        self.descriptors = [
            self.image_descriptor(offset, size),
            self.image_descriptor(offset, size),
            Descriptor::new(
                mask.data.as_ptr(),
                mask.size,
                size,
                mask_offset,
                FormatSpec::A8.dma_pixel_size,
            ),
        ];
        writeback(&self.descriptors);

        self.channels
            .connect([BLEND_BG_TX_TRIGGER, BLEND_FG_TX_TRIGGER], BLEND_RX_TRIGGER);
        let ppa = self.ppa.regs();
        ppa.blend_color_mode().write(|w| unsafe {
            w.blend0_rx_cm().bits(FormatSpec::RGB888.color_mode);
            w.blend1_rx_cm().bits(FormatSpec::A8.color_mode);
            w.blend_tx_cm().bits(FormatSpec::RGB888.color_mode)
        });
        ppa.blend_rgb().write(|w| unsafe {
            w.blend1_rx_r().bits(color.r);
            w.blend1_rx_g().bits(color.g);
            w.blend1_rx_b().bits(color.b)
        });

        let [result, image, mask] = self.descriptors.each_ref().map(|d| &raw const *d as u32);
        // SAFETY: The descriptors and the image stay valid until `wait`, which `Painter::paint`
        // always calls. The mask is always valid.
        unsafe { self.channels.start([image, mask], result) };
        self.ppa.start_blend_engine(size, BlendMode::Blend);
        self.state = State::PpaRunning;
        Ok(())
    }

    /// Copies a rectangle to another position in the image.
    ///
    /// The two rectangles must not overlap. Otherwise, the pixels in the second one are
    /// unspecified.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSize`] when a rectangle is empty or not inside the image.
    /// - [`Error::Hardware`] when the operation before this one failed.
    #[instability::unstable]
    pub fn copy(&mut self, from: Offset, to: Offset, size: Size) -> Result<(), Error> {
        self.validate(from, size)?;
        self.validate(to, size)?;
        self.prepare()?;
        self.descriptors[0] = self.image_descriptor(to, size);
        self.descriptors[1] = self.image_descriptor(from, size);
        writeback(&self.descriptors[..2]);

        // The DMA does this without the PPA.
        // SAFETY: The descriptors and the image stay valid until `wait`, which `Painter::paint`
        // always calls.
        unsafe {
            self.channels.start_copy(
                &raw const self.descriptors[1] as u32,
                &raw const self.descriptors[0] as u32,
            )
        };
        self.state = State::PpaRunning;
        Ok(())
    }

    /// Waits for the last operation and returns the pixels for access by the CPU.
    ///
    /// The next operation then has to synchronize the cache for the whole image.
    ///
    /// # Errors
    ///
    /// - [`Error::Hardware`] when the last operation failed.
    #[instability::unstable]
    pub fn pixels(&mut self) -> Result<&mut [u8], Error> {
        let result = self.wait();
        if self.state == State::Ppa {
            // SAFETY: The image covers whole cache lines because of the alignment check, and the
            // CPU did not write to it after `prepare` wrote the cache back.
            unsafe { invalidate(self.image.data) };
            self.state = State::Cpu;
        }
        result?;
        Ok(self.image.data)
    }

    /// Returns the dimensions of the image.
    #[instability::unstable]
    pub fn size(&self) -> Size {
        self.image.size
    }

    fn validate(&self, offset: Offset, size: Size) -> Result<(), Error> {
        validate_region(
            self.image.size,
            size,
            offset,
            self.image.data.len(),
            FormatSpec::RGB888,
        )
    }

    fn image_descriptor(&mut self, offset: Offset, size: Size) -> Descriptor {
        Descriptor::new(
            self.image.data.as_mut_ptr(),
            self.image.size,
            size,
            offset,
            FormatSpec::RGB888.dma_pixel_size,
        )
    }

    /// Makes the PPA and the image ready for an operation.
    fn prepare(&mut self) -> Result<(), Error> {
        self.wait()?;
        if self.state == State::Cpu {
            writeback(self.image.data);
            self.state = State::Ppa;
        }
        configure_dma_channels(self.channels, DescriptorMode::Block);
        Ok(())
    }

    /// Waits for the last operation. Then the DMA does not use the descriptors anymore.
    fn wait(&mut self) -> Result<(), Error> {
        if self.state != State::PpaRunning {
            return Ok(());
        }
        let result = wait_blend_transfer(self.ppa, self.channels);
        self.state = State::Ppa;
        if result.is_err() {
            self.ppa.reset();
            self.reset();
        } else {
            self.stop();
        }
        result
    }

    /// Resets the engine and the channels.
    fn stop(&mut self) {
        // For a fill of one pixel, the engine sends more data than the DMA takes. The engine has to
        // stop first, or the channels receive the rest of it in the next operation.
        self.ppa.reset_blend_engine();
        self.channels.reset();
    }

    /// Sets the options that are the same for all operations.
    fn reset(&mut self) {
        self.stop();
        let ppa = self.ppa.regs();
        ppa.blend_byte_order().reset();
        ppa.blend_fix_alpha().reset();
        configure_color_key(ppa, None);
    }
}

impl core::fmt::Debug for Canvas<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Canvas")
            .field("size", &self.image.size)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "defmt")]
impl defmt::Format for Canvas<'_, '_> {
    fn format(&self, f: defmt::Formatter<'_>) {
        defmt::write!(
            f,
            "Canvas {{ size: {}, state: {} }}",
            self.image.size,
            self.state
        )
    }
}
