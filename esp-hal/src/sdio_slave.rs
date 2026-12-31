//! # Secure Digital Input Output (SDIO) slave
//!
//! ## Overview
//!
//! Makes the chip an SDIO card, which exchanges packets with an SDIO host such as another ESP chip.
//! Each direction has its own ring of buffers, so both can be busy at the same time.
//!
//! ## Protocol
//!
//! The host uses function 1, with these registers:
//!
//! | Address | Contents |
//! | ------- | -------- |
//! | `0x44`  | Bits 16 to 27: how many receive buffers the slave has provided so far, modulo 2^12 |
//! | `0x58`  | Interrupts. Bit 23: there is a new packet to read |
//! | `0x60`  | Bits 0 to 19: how many bytes the slave has provided so far, modulo 2^20 |
//! | `0xD4`  | Clears the interrupts whose bits are set |
//! | `0xDC`  | Enables the interrupts whose bits are set |
//!
//! The host transfers a packet of `n` bytes with CMD53, from or to the addresses `0x1F800 - n` to
//! `0x1F7FF`. It has to count what it transferred itself:
//!
//! - It may only send a packet while the slave has provided more buffers than the host has used. A
//!   packet that is longer than a buffer uses several of them.
//! - The length of the next packet to read is the number of bytes that the slave has provided, less
//!   the number of bytes that the host has read.
//!
//! ## Example
//!
//! ```rust, no_run
#![doc = crate::before_snippet!()]
//! # use esp_hal::sdio_slave::{SdioSlave, SdioSlaveDmaStorage, SdioSlavePins};
//! # use static_cell::ConstStaticCell;
//! static STORAGE: ConstStaticCell<SdioSlaveDmaStorage<4, 4, 1536>> =
//!     ConstStaticCell::new(SdioSlaveDmaStorage::new());
//!
//! let (mut receiver, mut sender) = SdioSlave::new(
//!     peripherals.HINF,
//!     peripherals.SLC,
//!     peripherals.SLCHOST,
//!     SdioSlavePins {
//!         cmd: peripherals.GPIO18,
//!         clk: peripherals.GPIO19,
//!         data0: peripherals.GPIO20,
//!         data1: peripherals.GPIO21,
//!         data2: peripherals.GPIO22,
//!         data3: peripherals.GPIO23,
//!     },
//!     STORAGE.take(),
//! )
//! .split();
//!
//! // Sends every packet back.
//! loop {
//!     let received = receiver.receive().await;
//!     let mut packet = sender.packet().await;
//!     packet[..received.len()].copy_from_slice(&received);
//!     packet.send(received.len());
//! }
//! # }
//! ```

use core::{
    future::poll_fn,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    ptr,
    slice,
    sync::atomic::{Ordering, fence},
    task::Poll,
};

use esp_sync::NonReentrantMutex;

use crate::{
    asynch::AtomicWaker,
    gpio::{AlternateFunction, Pin},
    peripherals::{GPIO18, GPIO19, GPIO20, GPIO21, GPIO22, GPIO23, HINF, SLC, SLCHOST},
    system::{Peripheral, PeripheralGuard},
};

static RECEIVED: AtomicWaker = AtomicWaker::new();
static SENT: AtomicWaker = AtomicWaker::new();
static SEND_QUEUE: NonReentrantMutex<SendQueue> = NonReentrantMutex::new(SendQueue {
    ring: Ring {
        descriptors: ptr::null_mut(),
        count: 0,
        capacity: 0,
    },
    first: 0,
    len: 0,
});

/// The pins of the SDIO slave. The hardware does not support others.
pub struct SdioSlavePins<'d> {
    /// Command and response.
    pub cmd: GPIO18<'d>,
    /// Clock, which the host provides.
    pub clk: GPIO19<'d>,
    /// Data line 0.
    pub data0: GPIO20<'d>,
    /// Data line 1, also the interrupt to the host.
    pub data1: GPIO21<'d>,
    /// Data line 2.
    pub data2: GPIO22<'d>,
    /// Data line 3.
    pub data3: GPIO23<'d>,
}

/// The memory for the packets: `RX` buffers to receive and `TX` buffers to send, of `LEN` bytes
/// each.
///
/// `RX` has to be at least 2, `TX` at least 1, and `LEN` a multiple of 4 and less than 16384.
pub struct SdioSlaveDmaStorage<const RX: usize, const TX: usize, const LEN: usize> {
    rx_descriptors: [Descriptor; RX],
    tx_descriptors: [Descriptor; TX],
    rx_buffers: [Buffer<LEN>; RX],
    tx_buffers: [Buffer<LEN>; TX],
}

impl<const RX: usize, const TX: usize, const LEN: usize> SdioSlaveDmaStorage<RX, TX, LEN> {
    /// Creates the storage.
    pub const fn new() -> Self {
        const {
            ::core::assert!(RX >= 2);
            ::core::assert!(TX >= 1);
            ::core::assert!(LEN > 0 && LEN < 1 << 14 && LEN.is_multiple_of(4));
        }
        Self {
            rx_descriptors: [const { Descriptor::new() }; RX],
            tx_descriptors: [const { Descriptor::new() }; TX],
            rx_buffers: [const { Buffer([0; LEN]) }; RX],
            tx_buffers: [const { Buffer([0; LEN]) }; TX],
        }
    }
}

impl<const RX: usize, const TX: usize, const LEN: usize> Default
    for SdioSlaveDmaStorage<RX, TX, LEN>
{
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the pointers in the descriptors are only used while the driver owns the storage.
unsafe impl<const RX: usize, const TX: usize, const LEN: usize> Send
    for SdioSlaveDmaStorage<RX, TX, LEN>
{
}

#[repr(C, align(4))]
struct Buffer<const LEN: usize>([u8; LEN]);

#[repr(C, align(4))]
struct Descriptor {
    /// Bits 0 to 13: size of the buffer. Bits 14 to 27: length of the data. Then the flags below.
    state: u32,
    buffer: *mut u8,
    next: *mut Descriptor,
}

impl Descriptor {
    /// The end of a packet.
    const EOF: u32 = 1 << 30;
    /// The DMA may use the buffer. It clears this once it has filled the buffer.
    const OWNED_BY_DMA: u32 = 1 << 31;

    const fn new() -> Self {
        Self {
            state: 0,
            buffer: ptr::null_mut(),
            next: ptr::null_mut(),
        }
    }
}

/// Buffers that are used in turn. Indices wrap around.
#[derive(Clone, Copy)]
struct Ring {
    descriptors: *mut Descriptor,
    count: usize,
    /// The size of each buffer
    capacity: usize,
}

// SAFETY: a ring points to static memory that belongs to the driver alone.
unsafe impl Send for Ring {}

impl Ring {
    fn new<const LEN: usize>(
        descriptors: &'static mut [Descriptor],
        buffers: &'static mut [Buffer<LEN>],
    ) -> Self {
        for (descriptor, buffer) in descriptors.iter_mut().zip(buffers) {
            descriptor.buffer = buffer.0.as_mut_ptr();
        }
        Self {
            count: descriptors.len(),
            descriptors: descriptors.as_mut_ptr(),
            capacity: LEN,
        }
    }

    fn descriptor(&self, index: usize) -> *mut Descriptor {
        // SAFETY: the index is in bounds.
        unsafe { self.descriptors.add(index % self.count) }
    }

    fn state(&self, index: usize) -> u32 {
        // SAFETY: the pointer is valid, and the DMA writes whole words.
        unsafe { (&raw const (*self.descriptor(index)).state).read_volatile() }
    }

    fn set_state(&self, index: usize, state: u32) {
        // SAFETY: as in `state`.
        unsafe { (&raw mut (*self.descriptor(index)).state).write_volatile(state) }
    }

    fn set_next(&self, index: usize, next: *mut Descriptor) {
        // SAFETY: the pointer is valid, and the DMA only reads this field.
        unsafe { (&raw mut (*self.descriptor(index)).next).write_volatile(next) }
    }

    fn buffer(&self, index: usize) -> *mut u8 {
        // SAFETY: the pointer is valid, and nothing changes this field anymore.
        unsafe { (*self.descriptor(index)).buffer }
    }
}

/// An SDIO slave.
pub struct SdioSlave<'d> {
    receiver: Receiver<'d>,
    sender: Sender<'d>,
}

impl<'d> SdioSlave<'d> {
    /// Connects the slave to the bus, ready for the host to use.
    ///
    /// The bus needs pull-up resistors, which this does not enable.
    pub fn new<const RX: usize, const TX: usize, const LEN: usize>(
        _hinf: HINF<'d>,
        slc: SLC<'d>,
        _slchost: SLCHOST<'d>,
        pins: SdioSlavePins<'d>,
        storage: &'static mut SdioSlaveDmaStorage<RX, TX, LEN>,
    ) -> Self {
        // The first guard resets the peripheral.
        let receiver_guard = PeripheralGuard::new(Peripheral::SdioSlave);
        let sender_guard = PeripheralGuard::new(Peripheral::SdioSlave);

        let regs = SLC::regs();
        regs.slcconf0().modify(|_, w| {
            w.sdio_slc0_rx_auto_wrback().set_bit();
            w.sdio_slc0_token_auto_clr().clear_bit();
            w.sdio_slc0_rx_loop_test().clear_bit();
            w.sdio_slc0_tx_loop_test().clear_bit()
        });
        regs.slcconf1().modify(|_, w| {
            w.sdio_slc0_len_auto_clr().clear_bit();
            w.sdio_slc0_rx_stitch_en().clear_bit();
            w.sdio_slc0_tx_stitch_en().clear_bit()
        });
        // TOKEN_NO_REPLACE is bit 0. The PAC has it at bit 1.
        regs.slc_rx_dscr_conf()
            .modify(|r, w| unsafe { w.bits(r.bits() | 1) });

        HINF::regs()
            .cfg_data1()
            .modify(|_, w| w.highspeed_enable().set_bit());
        // Sends and samples at the rising clock edge. Otherwise strapping pins decide.
        SLCHOST::regs().conf().modify(|_, w| unsafe {
            w.frc_sdio11().bits(0);
            w.frc_sdio20().bits(0x1F);
            w.frc_neg_samp().bits(0);
            w.frc_pos_samp().bits(0x1F)
        });

        let SdioSlaveDmaStorage {
            rx_descriptors,
            tx_descriptors,
            rx_buffers,
            tx_buffers,
        } = storage;
        let mut receiver = Receiver {
            ring: Ring::new(rx_descriptors, rx_buffers),
            next: 0,
            _guard: receiver_guard,
            _lifetime: PhantomData,
        };
        let sender = Sender {
            ring: Ring::new(tx_descriptors, tx_buffers),
            _guard: sender_guard,
            _lifetime: PhantomData,
        };
        receiver.start();
        SEND_QUEUE.with(|queue| {
            *queue = SendQueue {
                ring: sender.ring,
                first: 0,
                len: 0,
            }
        });

        slc.disable_ch0_interrupt_on_all_cores();
        slc.bind_ch0_interrupt(interrupt_handler);
        regs.slc0int_ena().write(|w| {
            w.sdio_slc0_tx_done_int_ena().set_bit();
            w.sdio_slc0_rx_eof_int_ena().set_bit()
        });

        for pin in [
            pins.cmd.degrade(),
            pins.clk.degrade(),
            pins.data0.degrade(),
            pins.data1.degrade(),
            pins.data2.degrade(),
            pins.data3.degrade(),
        ] {
            pin.init_gpio();
            pin.set_alternate_function(AlternateFunction::_0);
            pin.set_input_enable(true);
        }
        HINF::regs()
            .cfg_data1()
            .modify(|_, w| w.sdio_ioready1().set_bit());

        Self { receiver, sender }
    }

    /// Splits the slave, so that different tasks can receive and send.
    pub fn split(self) -> (Receiver<'d>, Sender<'d>) {
        (self.receiver, self.sender)
    }
}

/// Receives packets from the host.
pub struct Receiver<'d> {
    ring: Ring,
    /// The buffer that is filled next
    next: usize,
    _guard: PeripheralGuard,
    _lifetime: PhantomData<&'d mut ()>,
}

impl Receiver<'_> {
    /// Waits for a packet.
    ///
    /// A packet that is longer than the buffers arrives in several parts.
    ///
    /// ## Cancellation Safety
    ///
    /// No packet is lost if the future is dropped.
    pub async fn receive(&mut self) -> ReceivedPacket<'_> {
        let state = poll_fn(|cx| {
            RECEIVED.register(cx.waker());
            let state = self.ring.state(self.next);
            if state & Descriptor::OWNED_BY_DMA == 0 {
                Poll::Ready(state)
            } else {
                Poll::Pending
            }
        })
        .await;
        // The data was written before the descriptor.
        fence(Ordering::SeqCst);
        ReceivedPacket {
            data: self.ring.buffer(self.next),
            len: (state >> 14 & 0x3FFF) as usize,
            ring: &self.ring,
            next: &mut self.next,
        }
    }

    /// Gives all buffers to the DMA.
    fn start(&mut self) {
        for index in 0..self.ring.count {
            self.ring
                .set_state(index, Descriptor::OWNED_BY_DMA | self.ring.capacity as u32);
            let next = if index + 1 < self.ring.count {
                self.ring.descriptor(index + 1)
            } else {
                ptr::null_mut()
            };
            self.ring.set_next(index, next);
        }
        fence(Ordering::SeqCst);

        let regs = SLC::regs();
        regs.slcconf0()
            .modify(|_, w| w.sdio_slc0_tx_rst().set_bit());
        regs.slcconf0()
            .modify(|_, w| w.sdio_slc0_tx_rst().clear_bit());
        regs.slc0tx_link_addr().write(|w| unsafe {
            w.sdio_slc0_txlink_addr()
                .bits(self.ring.descriptor(0) as u32)
        });
        regs.slc0tx_link()
            .modify(|_, w| w.sdio_slc0_txlink_start().set_bit());
        announce_buffers(self.ring.count);
    }
}

impl Drop for Receiver<'_> {
    fn drop(&mut self) {
        disconnect();
        SLC::regs()
            .slc0tx_link()
            .modify(|_, w| w.sdio_slc0_txlink_stop().set_bit());
    }
}

/// Tells the host that it can fill more buffers.
fn announce_buffers(count: usize) {
    SLC::regs().slc0token1().write(|w| {
        unsafe { w.sdio_slc0_token1_wdata().bits(count as _) };
        w.sdio_slc0_token1_inc_more().set_bit()
    });
}

/// A packet from the host. The host can use the buffer again once this is dropped.
pub struct ReceivedPacket<'a> {
    data: *mut u8,
    len: usize,
    ring: &'a Ring,
    next: &'a mut usize,
}

impl Deref for ReceivedPacket<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the DMA initialized this part of the buffer, and does not own it until the drop.
        unsafe { slice::from_raw_parts(self.data, self.len) }
    }
}

impl DerefMut for ReceivedPacket<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `deref`, and nothing else has a reference to the buffer.
        unsafe { slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl Drop for ReceivedPacket<'_> {
    fn drop(&mut self) {
        let index = *self.next;
        self.ring.set_next(index, ptr::null_mut());
        self.ring
            .set_state(index, Descriptor::OWNED_BY_DMA | self.ring.capacity as u32);
        fence(Ordering::SeqCst);
        // Appends it to the list that the DMA works through.
        self.ring
            .set_next(index + self.ring.count - 1, self.ring.descriptor(index));
        fence(Ordering::SeqCst);
        SLC::regs()
            .slc0tx_link()
            .modify(|_, w| w.sdio_slc0_txlink_restart().set_bit());
        announce_buffers(1);
        *self.next = (index + 1) % self.ring.count;
    }
}

/// Sends packets to the host.
pub struct Sender<'d> {
    ring: Ring,
    _guard: PeripheralGuard,
    _lifetime: PhantomData<&'d mut ()>,
}

impl Sender<'_> {
    /// Waits for a free buffer.
    ///
    /// Nothing is sent before [`Packet::send`].
    pub async fn packet(&mut self) -> Packet<'_> {
        let index = poll_fn(|cx| {
            SENT.register(cx.waker());
            SEND_QUEUE.with(|queue| {
                if queue.len < queue.ring.count {
                    Poll::Ready(queue.first + queue.len)
                } else {
                    Poll::Pending
                }
            })
        })
        .await;
        Packet {
            // SAFETY: the buffer is initialized, and nothing else uses it until it is sent.
            data: unsafe { slice::from_raw_parts_mut(self.ring.buffer(index), self.ring.capacity) },
            index,
        }
    }
}

impl Drop for Sender<'_> {
    fn drop(&mut self) {
        disconnect();
        SEND_QUEUE.with(|queue| {
            queue.len = 0;
            SLC::regs()
                .slc0rx_link()
                .modify(|_, w| w.sdio_slc0_rxlink_stop().set_bit());
        });
    }
}

/// A packet to fill. It starts with old data.
pub struct Packet<'a> {
    data: &'a mut [u8],
    index: usize,
}

impl Packet<'_> {
    /// Queues the first `len` bytes for the host. This does not wait until the host reads them.
    ///
    /// ## Panics
    ///
    /// If `len` is 0 or greater than the length of the buffer.
    pub fn send(self, len: usize) {
        assert!(len > 0 && len <= self.data.len());
        SEND_QUEUE.with(|queue| {
            queue.ring.set_state(
                self.index,
                Descriptor::OWNED_BY_DMA
                    | Descriptor::EOF
                    | (len as u32) << 14
                    | queue.ring.capacity as u32,
            );
            queue.len += 1;
            if queue.len == 1 {
                queue.start();
            }
        });
    }
}

impl Deref for Packet<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.data
    }
}

impl DerefMut for Packet<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.data
    }
}

/// The packets that the host has not read yet. Only the first one is given to the DMA, because the
/// host has to be able to tell where it ends.
struct SendQueue {
    ring: Ring,
    first: usize,
    len: usize,
}

impl SendQueue {
    /// Offers the first packet to the host.
    fn start(&self) {
        fence(Ordering::SeqCst);
        let regs = SLC::regs();
        regs.slc0rx_link()
            .modify(|_, w| w.sdio_slc0_rxlink_stop().set_bit());
        regs.slcconf0()
            .modify(|_, w| w.sdio_slc0_rx_rst().set_bit());
        regs.slcconf0()
            .modify(|_, w| w.sdio_slc0_rx_rst().clear_bit());
        regs.slc0rx_link_addr().write(|w| unsafe {
            w.sdio_slc0_rxlink_addr()
                .bits(self.ring.descriptor(self.first) as u32)
        });
        regs.slc0rx_link()
            .modify(|_, w| w.sdio_slc0_rxlink_start().set_bit());
        let len = self.ring.state(self.first) >> 14 & 0x3FFF;
        regs.slc0_len_conf().write(|w| {
            unsafe { w.sdio_slc0_len_wdata().bits(len) };
            w.sdio_slc0_len_inc_more().set_bit()
        });
    }
}

/// Tells the host that it can no longer use the slave.
fn disconnect() {
    HINF::regs()
        .cfg_data1()
        .modify(|_, w| w.sdio_ioready1().clear_bit());
}

#[crate::handler]
fn interrupt_handler() {
    let regs = SLC::regs();
    let status = regs.slc0int_st().read();
    regs.slc0int_clr()
        .write(|w| unsafe { w.bits(status.bits()) });

    if status.sdio_slc0_tx_done_int_st().bit_is_set() {
        RECEIVED.wake();
    }
    if status.sdio_slc0_rx_eof_int_st().bit_is_set() {
        SEND_QUEUE.with(|queue| {
            // A dropped sender has emptied the queue.
            if queue.len > 0 {
                queue.first = (queue.first + 1) % queue.ring.count;
                queue.len -= 1;
                if queue.len > 0 {
                    queue.start();
                }
            }
        });
        SENT.wake();
    }
}
