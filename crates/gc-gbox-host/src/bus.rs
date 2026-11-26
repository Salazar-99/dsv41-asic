//! `GboxBus` hardware transport trait and error types.

use std::fmt;

use crate::wire::DESC_BYTES;

/// Errors returned by `GboxBus` implementations and `GboxClient` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GboxError {
    /// `DEV_ID_VERSION` did not match `GC_DEV_ID_MAGIC` (`0x6763_0100`).
    BadDeviceMagic { expected: u32, actual: u32 },
    /// MMIO offset was out of range or misaligned.
    InvalidMmioOffset(u16),
    /// DMA read/write address was misaligned or out of bounds.
    InvalidDmaAccess { addr: u64, len: usize },
    /// Caller provided an invalid parameter (e.g., zero ring depth or zero shards).
    InvalidArgument(&'static str),
    /// `REQ_RING` is full; host must wait for hardware to advance `REQ_HEAD`.
    ReqRingFull,
    /// `gchip` reported `FsmPhase::Fault` in `CHIP_STATUS`.
    HardwareFault,
    /// Polling operation (boot or token stream) exceeded configured iteration limit.
    Timeout(&'static str),
    /// Transport / DPI-C backend reported an error code.
    Transport(i32),
}

impl fmt::Display for GboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadDeviceMagic { expected, actual } => {
                write!(
                    f,
                    "unexpected DEV_ID_VERSION: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::InvalidMmioOffset(off) => write!(f, "invalid BAR0 MMIO offset 0x{off:03x}"),
            Self::InvalidDmaAccess { addr, len } => {
                write!(f, "invalid DMA access at 0x{addr:016x} ({len} bytes)")
            }
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::ReqRingFull => write!(f, "REQ_RING is full"),
            Self::HardwareFault => write!(f, "gchip entered FSM_FAULT"),
            Self::Timeout(op) => write!(f, "timeout waiting for {op}"),
            Self::Transport(code) => write!(f, "bus transport error ({code})"),
        }
    }
}

impl std::error::Error for GboxError {}

/// Optional host callback invoked whenever an MSI-X interrupt is observed.
pub type MsixCallback = Box<dyn FnMut(u64) + Send>;

/// Hardware abstraction for `gchiplet 0` <-> `gbox` USB4 / PCIe `BAR0` MMIO,
/// 512-bit (64-byte) host/NVMe DMA memory, and MSI-X interrupt delivery.
pub trait GboxBus {
    /// Read a 32-bit `BAR0` AXI4-Lite CSR at byte offset `offset` (`0x000..=0x050`).
    fn mmio_read32(&mut self, offset: u16) -> Result<u32, GboxError>;

    /// Write a 32-bit `BAR0` AXI4-Lite CSR at byte offset `offset` (`0x000..=0x050`).
    fn mmio_write32(&mut self, offset: u16, value: u32) -> Result<(), GboxError>;

    /// Read a 64-byte (`512-bit`) block from host/NVMe DMA address space.
    fn dma_read64(&mut self, addr: u64, dst: &mut [u8; DESC_BYTES]) -> Result<(), GboxError>;

    /// Write a 64-byte (`512-bit`) block into host/NVMe DMA address space.
    fn dma_write64(&mut self, addr: u64, src: &[u8; DESC_BYTES]) -> Result<(), GboxError>;

    /// Read an arbitrary byte buffer from host/NVMe DMA address space.
    /// Defaults to chunked 64-byte aligned reads via [`Self::dma_read64`].
    fn dma_read_bytes(&mut self, addr: u64, dst: &mut [u8]) -> Result<(), GboxError> {
        let mut offset = 0usize;
        let mut block = [0u8; DESC_BYTES];
        while offset < dst.len() {
            let cur_addr = addr
                .checked_add(offset as u64)
                .ok_or(GboxError::InvalidDmaAccess {
                    addr,
                    len: dst.len(),
                })?;
            let aligned = cur_addr & !(DESC_BYTES as u64 - 1);
            let in_block = (cur_addr - aligned) as usize;
            let take = (DESC_BYTES - in_block).min(dst.len() - offset);
            self.dma_read64(aligned, &mut block)?;
            dst[offset..offset + take].copy_from_slice(&block[in_block..in_block + take]);
            offset += take;
        }
        Ok(())
    }

    /// Write an arbitrary byte buffer into host/NVMe DMA address space.
    /// Defaults to chunked 64-byte read-modify-write via [`Self::dma_read64`]/[`Self::dma_write64`].
    fn dma_write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), GboxError> {
        let mut offset = 0usize;
        let mut block = [0u8; DESC_BYTES];
        while offset < src.len() {
            let cur_addr = addr
                .checked_add(offset as u64)
                .ok_or(GboxError::InvalidDmaAccess {
                    addr,
                    len: src.len(),
                })?;
            let aligned = cur_addr & !(DESC_BYTES as u64 - 1);
            let in_block = (cur_addr - aligned) as usize;
            let take = (DESC_BYTES - in_block).min(src.len() - offset);
            if in_block != 0 || take < DESC_BYTES {
                self.dma_read64(aligned, &mut block)?;
            }
            block[in_block..in_block + take].copy_from_slice(&src[offset..offset + take]);
            self.dma_write64(aligned, &block)?;
            offset += take;
        }
        Ok(())
    }

    /// Poll and acknowledge pending MSI-X interrupts, returning the number of pulses observed.
    fn poll_msix(&mut self) -> u64;

    /// Advance the underlying simulation/transport by one polling tick (no-op on real hardware).
    fn tick(&mut self) {}
}
