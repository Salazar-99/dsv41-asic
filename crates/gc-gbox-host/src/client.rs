//! High-level `GboxClient<B: GboxBus>` USB4 / PCIe `BAR0` ring-buffer driver.

use gc_types::{csr, FsmPhase, GcHostReqDesc, PwrMode, GC_DEV_ID_MAGIC};

use crate::bus::{GboxBus, GboxError, MsixCallback};
use crate::wire::{
    decode_tok_batch, default_hbm_credits, encode_req_desc, pack_boot_dma_ctrl, pack_pwr_mode_csr,
    pack_ring_head_tail, unpack_perf_step_stats, unpack_pwr_mode_csr, unpack_ring_head_tail,
    ChipStatus, DecodedTokBatch, Telemetry, DESC_BYTES,
};

/// Default number of 64-byte entries in `REQ_RING` and `TOK_RING`.
pub const DEFAULT_RING_DEPTH: u16 = 16;

/// Default host DMA base address for `REQ_RING`.
pub const DEFAULT_REQ_RING_BASE: u64 = 0x0001_0000;

/// Default host DMA base address for `TOK_RING`.
pub const DEFAULT_TOK_RING_BASE: u64 = 0x0002_0000;

/// Default host DMA base address for staged prompt & image buffers.
pub const DEFAULT_STAGING_BASE: u64 = 0x0010_0000;

/// Default host DMA staging region size (`16 MB`).
pub const DEFAULT_STAGING_SIZE: u64 = 0x0100_0000;

/// Configuration for `GboxClient` ring buffers and polling limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GboxConfig {
    pub ring_depth: u16,
    pub req_ring_base: u64,
    pub tok_ring_base: u64,
    pub staging_base: u64,
    pub staging_size: u64,
    pub max_boot_polls: usize,
}

impl Default for GboxConfig {
    fn default() -> Self {
        Self {
            ring_depth: DEFAULT_RING_DEPTH,
            req_ring_base: DEFAULT_REQ_RING_BASE,
            tok_ring_base: DEFAULT_TOK_RING_BASE,
            staging_base: DEFAULT_STAGING_BASE,
            staging_size: DEFAULT_STAGING_SIZE,
            max_boot_polls: 100_000,
        }
    }
}

/// Result returned by [`GboxClient::probe_device`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub dev_id: u32,
    pub status: ChipStatus,
    pub peak_hbm_decic: u32,
}

/// High-level laptop-side `gbox` USB4 / PCIe driver over any [`GboxBus`].
pub struct GboxClient<B: GboxBus> {
    bus: B,
    cfg: GboxConfig,
    staging_cursor: u64,
    msix_total: u64,
    msix_cb: Option<MsixCallback>,
}

impl<B: GboxBus> GboxClient<B> {
    /// Create a new `GboxClient` with default ring addresses and depth (`16`).
    pub fn new(bus: B) -> Result<Self, GboxError> {
        Self::with_config(bus, GboxConfig::default())
    }

    /// Create a new `GboxClient` with custom ring/staging configuration.
    pub fn with_config(bus: B, cfg: GboxConfig) -> Result<Self, GboxError> {
        if cfg.ring_depth < 2 {
            return Err(GboxError::InvalidArgument("ring_depth must be >= 2"));
        }
        if cfg.req_ring_base % (DESC_BYTES as u64) != 0
            || cfg.tok_ring_base % (DESC_BYTES as u64) != 0
            || cfg.staging_base % (DESC_BYTES as u64) != 0
        {
            return Err(GboxError::InvalidArgument(
                "ring and staging base addresses must be 64-byte aligned",
            ));
        }
        if cfg.staging_size < DESC_BYTES as u64 {
            return Err(GboxError::InvalidArgument("staging_size too small"));
        }
        Ok(Self {
            bus,
            cfg,
            staging_cursor: 0,
            msix_total: 0,
            msix_cb: None,
        })
    }

    /// Borrow the underlying bus transport.
    pub fn bus(&self) -> &B {
        &self.bus
    }

    /// Mutably borrow the underlying bus transport.
    pub fn bus_mut(&mut self) -> &mut B {
        &mut self.bus
    }

    /// Consume the client and return the underlying bus transport.
    pub fn into_bus(self) -> B {
        self.bus
    }

    /// Return the active client configuration.
    pub const fn config(&self) -> &GboxConfig {
        &self.cfg
    }

    /// Register a callback invoked whenever MSI-X interrupts are observed during polling.
    pub fn set_msix_callback(&mut self, cb: Option<MsixCallback>) {
        self.msix_cb = cb;
    }

    /// Total MSI-X interrupt pulses observed by this client so far.
    pub const fn msix_count(&self) -> u64 {
        self.msix_total
    }

    /// Verify `CSR::DEV_ID_VERSION == GC_DEV_ID_MAGIC` (`0x6763_0100`) and program ring base CSRs.
    pub fn probe_device(&mut self) -> Result<DeviceInfo, GboxError> {
        let dev_id = self.bus.mmio_read32(csr::DEV_ID_VERSION)?;
        if dev_id != GC_DEV_ID_MAGIC {
            return Err(GboxError::BadDeviceMagic {
                expected: GC_DEV_ID_MAGIC,
                actual: dev_id,
            });
        }
        self.init_rings()?;
        let status = ChipStatus::from_raw(self.bus.mmio_read32(csr::CHIP_STATUS)?);
        let peak_hbm_decic = self.bus.mmio_read32(csr::THERM_MAX_DECIC)?;
        Ok(DeviceInfo {
            dev_id,
            status,
            peak_hbm_decic,
        })
    }

    /// Program `REQ_RING` and `TOK_RING` base address registers and reset head/tail pointers.
    pub fn init_rings(&mut self) -> Result<(), GboxError> {
        self.bus
            .mmio_write32(csr::REQ_RING_LO, self.cfg.req_ring_base as u32)?;
        self.bus
            .mmio_write32(csr::REQ_RING_HI, (self.cfg.req_ring_base >> 32) as u32)?;
        self.bus
            .mmio_write32(csr::TOK_RING_LO, self.cfg.tok_ring_base as u32)?;
        self.bus
            .mmio_write32(csr::TOK_RING_HI, (self.cfg.tok_ring_base >> 32) as u32)?;
        self.bus.mmio_write32(csr::REQ_HEAD_TAIL, 0)?;
        self.bus.mmio_write32(csr::TOK_HEAD_TAIL, 0)?;
        Ok(())
    }

    /// Configure `PWR_MODE_CSR` (`0x008`) with the requested [`PwrMode`] and optional custom
    /// HBM token-bucket credits/cycle.
    pub fn set_power_mode(
        &mut self,
        mode: PwrMode,
        custom_credits: Option<u8>,
    ) -> Result<(), GboxError> {
        let credits = custom_credits.unwrap_or_else(|| default_hbm_credits(mode));
        self.bus
            .mmio_write32(csr::PWR_MODE, pack_pwr_mode_csr(mode, credits))
    }

    /// Read cycle counter, step/token stats, peak HBM deci-Celsius temperature, status, and power mode.
    pub fn read_telemetry(&mut self) -> Result<Telemetry, GboxError> {
        let cyc_lo = self.bus.mmio_read32(csr::PERF_CYCLE_LO)? as u64;
        let cyc_hi = self.bus.mmio_read32(csr::PERF_CYCLE_HI)? as u64;
        let step_stats = self.bus.mmio_read32(csr::PERF_STEP_STATS)?;
        let (steps_completed, tokens_accepted_total) = unpack_perf_step_stats(step_stats);
        let peak_hbm_decic = self.bus.mmio_read32(csr::THERM_MAX_DECIC)?;
        let status = ChipStatus::from_raw(self.bus.mmio_read32(csr::CHIP_STATUS)?);
        let (power_mode, hbm_credits) =
            unpack_pwr_mode_csr(self.bus.mmio_read32(csr::PWR_MODE)?);
        Ok(Telemetry {
            cycles: cyc_lo | (cyc_hi << 32),
            steps_completed,
            tokens_accepted_total,
            peak_hbm_decic,
            status,
            power_mode,
            hbm_credits,
        })
    }

    /// Orchestrate NVMe P2P cold boot: programs `BOOT_SRC_LO/HI` and `BOOT_DMA_CTRL`, then polls
    /// `CHIP_STATUS[2]` (`boot_done`).
    pub fn cold_boot_from_nvme(
        &mut self,
        nvme_src_addr: u64,
        shard_count: u16,
    ) -> Result<ChipStatus, GboxError> {
        if shard_count == 0 {
            return Err(GboxError::InvalidArgument("shard_count must be > 0"));
        }
        self.bus
            .mmio_write32(csr::BOOT_SRC_LO, nvme_src_addr as u32)?;
        self.bus
            .mmio_write32(csr::BOOT_SRC_HI, (nvme_src_addr >> 32) as u32)?;
        self.bus
            .mmio_write32(csr::BOOT_DMA_CTRL, pack_boot_dma_ctrl(true, shard_count))?;

        for _ in 0..self.cfg.max_boot_polls {
            self.bus.tick();
            let status = ChipStatus::from_raw(self.bus.mmio_read32(csr::CHIP_STATUS)?);
            if status.fsm_phase == FsmPhase::Fault {
                return Err(GboxError::HardwareFault);
            }
            if status.boot_done {
                return Ok(status);
            }
        }
        Err(GboxError::Timeout("NVMe cold boot (CHIP_STATUS.boot_done)"))
    }

    /// Stage prompt tokens and optional BF16 image patches in host DMA memory, write the 64-byte
    /// `GcHostReqDesc` into `REQ_RING`, and ring the `REQ_HEAD_TAIL` doorbell.
    ///
    /// Returns the `REQ_RING` slot index written.
    pub fn submit_request(
        &mut self,
        mut desc: GcHostReqDesc,
        prompt_tokens: &[u32],
        image_patches: &[u16],
    ) -> Result<u16, GboxError> {
        let req_ht = self.bus.mmio_read32(csr::REQ_HEAD_TAIL)?;
        let (head, tail) = unpack_ring_head_tail(req_ht);
        let next_tail = ((tail as usize + 1) % self.cfg.ring_depth as usize) as u16;
        if next_tail == head {
            return Err(GboxError::ReqRingFull);
        }

        if !prompt_tokens.is_empty() {
            let prompt_bytes_len = prompt_tokens.len() * 4;
            let addr = if desc.prompt_dma_addr != 0 {
                desc.prompt_dma_addr
            } else {
                self.alloc_staging(prompt_bytes_len)?
            };
            let mut bytes = Vec::with_capacity(prompt_bytes_len);
            for &tok in prompt_tokens {
                bytes.extend_from_slice(&tok.to_le_bytes());
            }
            self.bus.dma_write_bytes(addr, &bytes)?;
            desc.prompt_dma_addr = addr;
            if desc.prompt_len == 0 {
                desc.prompt_len = prompt_tokens.len() as u32;
            }
        }

        if !image_patches.is_empty() {
            let img_bytes_len = image_patches.len() * 2;
            let addr = if desc.image_dma_addr != 0 {
                desc.image_dma_addr
            } else {
                self.alloc_staging(img_bytes_len)?
            };
            let mut bytes = Vec::with_capacity(img_bytes_len);
            for &px in image_patches {
                bytes.extend_from_slice(&px.to_le_bytes());
            }
            self.bus.dma_write_bytes(addr, &bytes)?;
            desc.image_dma_addr = addr;
        }

        let slot_addr = self.cfg.req_ring_base + (tail as u64) * (DESC_BYTES as u64);
        let wire = encode_req_desc(&desc);
        self.bus.dma_write64(slot_addr, &wire)?;
        self.bus
            .mmio_write32(csr::REQ_HEAD_TAIL, pack_ring_head_tail(head, next_tail))?;
        Ok(tail)
    }

    /// Poll MSI-X and `TOK_RING_HEAD_TAIL`, consuming all available `GcHostTokBatch` entries,
    /// unpacking `(n_accepted, is_eos, step_cycles, token_ids[0..n_accepted])`, and advancing
    /// `TOK_HEAD`.
    pub fn poll_token_stream(&mut self) -> Result<Vec<DecodedTokBatch>, GboxError> {
        self.bus.tick();
        let irqs = self.bus.poll_msix();
        if irqs > 0 {
            self.msix_total = self.msix_total.saturating_add(irqs);
            if let Some(cb) = self.msix_cb.as_mut() {
                cb(irqs);
            }
        }

        let tok_ht = self.bus.mmio_read32(csr::TOK_HEAD_TAIL)?;
        let (mut head, tail) = unpack_ring_head_tail(tok_ht);
        let mut batches = Vec::new();
        let mut raw_buf = [0u8; DESC_BYTES];

        while head != tail {
            let slot_addr = self.cfg.tok_ring_base + (head as u64) * (DESC_BYTES as u64);
            self.bus.dma_read64(slot_addr, &mut raw_buf)?;
            let wire = decode_tok_batch(&raw_buf);
            batches.push(DecodedTokBatch::from_wire(&wire));
            head = ((head as usize + 1) % self.cfg.ring_depth as usize) as u16;
            self.bus
                .mmio_write32(csr::TOK_HEAD_TAIL, pack_ring_head_tail(head, tail))?;
        }
        Ok(batches)
    }

    /// Convenience helper that polls `TOK_RING` until an `is_eos` batch is received or
    /// `max_polls` iterations elapse.
    pub fn collect_until_eos(
        &mut self,
        max_polls: usize,
    ) -> Result<Vec<DecodedTokBatch>, GboxError> {
        let mut all = Vec::new();
        for _ in 0..max_polls {
            let batch_vec = self.poll_token_stream()?;
            let mut saw_eos = false;
            for b in batch_vec {
                if b.is_eos {
                    saw_eos = true;
                }
                all.push(b);
            }
            if saw_eos {
                return Ok(all);
            }
        }
        Err(GboxError::Timeout("token stream EOS"))
    }

    fn alloc_staging(&mut self, len: usize) -> Result<u64, GboxError> {
        let aligned_len = ((len as u64) + (DESC_BYTES as u64 - 1)) & !(DESC_BYTES as u64 - 1);
        if aligned_len > self.cfg.staging_size {
            return Err(GboxError::InvalidDmaAccess {
                addr: self.cfg.staging_base,
                len,
            });
        }
        if self.staging_cursor + aligned_len > self.cfg.staging_size {
            self.staging_cursor = 0;
        }
        let addr = self.cfg.staging_base + self.staging_cursor;
        self.staging_cursor += aligned_len;
        Ok(addr)
    }
}
