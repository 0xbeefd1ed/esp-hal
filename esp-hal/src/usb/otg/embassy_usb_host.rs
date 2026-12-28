//! USB OTG host driver for the `embassy-usb` host stack.

use embassy_usb_driver::host::{DeviceEvent, UsbHostController};
#[cfg(soc_internal_memory_cached)]
use embassy_usb_synopsys_otg::host::DataCache;
use embassy_usb_synopsys_otg::{
    host::{OtgHost as OtgHostDriver, OtgHostInstance},
    otg_v1::Otg,
};

use crate::usb::otg::{Usb, UsbMutex};

/// Asynchronous USB host controller.
pub struct Driver<'d> {
    inner: OtgHostDriver<'d, UsbMutex>,
    _usb: Usb<'d>,
}

impl<'d> Driver<'d> {
    /// Creates a new host controller driver for the `embassy-usb` host stack.
    ///
    /// The CPU moves the data.
    pub fn new(peri: Usb<'d>) -> Self {
        Self::create(peri, |host| host)
    }

    /// Creates a new host controller driver for the `embassy-usb` host stack, whose controller
    /// moves the data itself.
    ///
    /// Isochronous pipes then only stream, through
    /// [`UsbPipe::into_reader`](embassy_usb_driver::host::UsbPipe::into_reader) and
    /// [`UsbPipe::into_writer`](embassy_usb_driver::host::UsbPipe::into_writer).
    ///
    /// `buffer` is the controller's working memory: 512 bytes, plus 512 bytes for each of the 8
    /// channels of a full-speed controller or the 16 of a high-speed one. Pipes with packets of
    /// more than 448 bytes, such as high-speed bulk pipes, need 1024 bytes per channel. Align the
    /// buffer to 512 bytes, because the bytes before such a boundary go unused. If the buffer is
    /// too small, the CPU moves the data.
    ///
    /// The buffer and the rings of streams have to be in internal memory.
    pub fn new_with_dma(peri: Usb<'d>, buffer: &'d mut [u8]) -> Self {
        Self::create(peri, |host| {
            let host = host.with_dma(buffer);
            #[cfg(soc_internal_memory_cached)]
            let host = host.with_data_cache(&DataCache {
                clean: |ptr, len| unsafe {
                    crate::soc::cache_writeback_addr(ptr as u32, len as u32)
                },
                invalidate: |ptr, len| unsafe {
                    crate::soc::cache_invalidate_addr(ptr as u32, len as u32)
                },
            });
            host
        })
    }

    fn create(
        peri: Usb<'d>,
        configure: impl FnOnce(OtgHostDriver<'d, UsbMutex>) -> OtgHostDriver<'d, UsbMutex>,
    ) -> Self {
        let i = peri.info();
        let instance = OtgHostInstance {
            regs: unsafe { Otg::from_ptr(i.register_ptr.cast_mut()) },
            state: peri.embassy_host_state(),
            fifo_depth_words: i.fifo_depth_words as u16,
            phy_type: i.phy_type,
        };

        (i.enable_host_mode)();
        peri.bind_host_interrupt();

        Self {
            inner: configure(OtgHostDriver::new(instance)),
            _usb: peri,
        }
    }
}

impl<'d> UsbHostController<'d> for Driver<'d> {
    type Allocator = <OtgHostDriver<'d, UsbMutex> as UsbHostController<'d>>::Allocator;

    fn allocator(&self) -> Self::Allocator {
        self.inner.allocator()
    }

    async fn wait_for_device_event(&mut self) -> DeviceEvent {
        self.inner.wait_for_device_event().await
    }

    async fn bus_reset(&mut self) {
        self.inner.bus_reset().await
    }
}

impl<'d> Drop for Driver<'d> {
    fn drop(&mut self) {
        self._usb.disable_host_interrupt();
        (self._usb.info().platform_bus_disable_on_drop)();
    }
}
