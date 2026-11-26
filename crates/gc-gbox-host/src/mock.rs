//! Software behavioral model of `gc_gbox_host_if` + `gchip` speculative token emission.

use std::collections::{BTreeMap, VecDeque};

use gc_types::{csr, FsmPhase, GcHostReqDesc, GcHostTokBatch, PwrMode, GC_DEV_ID_MAGIC};

use crate::bus::{GboxBus, GboxError};
use crate::client::DEFAULT_RING_DEPTH;
use crate::wire::{
    decode_req_desc, default_hbm_credits, encode_tok_batch, pack_perf_step_stats,
    pack_pwr_mode_csr, pack_ring_head_tail, pack_tok_status, unpack_boot_dma_ctrl,
    unpack_pwr_mode_csr, unpack_ring_head_tail, ChipStatus, DESC_BYTES, MAX_TOKENS_PER_BATCH,
    THERM_THROTTLE_DECIC,
};

/// Configuration for [`MockGchipBehavioralBus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MockGchipConfig {
    pub ring_depth: u16,
    pub boot_ticks_per_shard: u32,
    pub vocab_size: u32,
    pub eos_token_id: u32,
    pub dspark_blk: u8,
    pub ambient_decic: u32,
}

impl Default for MockGchipConfig {
    fn default() -> Self {
        Self {
            ring_depth: DEFAULT_RING_DEPTH,
            boot_ticks_per_shard: 1,
            vocab_size: 256,
            eos_token_id: 2,
            dspark_blk: 4,
            ambient_decic: 420, // 42.0 C idle cold-plate baseline
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveRequest {
    desc: GcHostReqDesc,
    rng_state: u64,
    emitted_tokens: u32,
    step_idx: u32,
    cur_pos: u32,
    vision_done: bool,
    prefill_done: bool,
}

/// Software behavioral model of `gchiplet 0`'s `BAR0` MMIO slave, 512-bit DMA memory,
/// NVMe P2P cold-boot FSM, `REQ_RING`/`TOK_RING` engines, MSI-X pulse generator, and
/// `85.0 °C` automatic thermal Eco-throttle.
pub struct MockGchipBehavioralBus {
    cfg: MockGchipConfig,
    dma_mem: BTreeMap<u64, [u8; DESC_BYTES]>,
    // CSR state
    dev_id: u32,
    status: ChipStatus,
    pwr_mode: PwrMode,
    hbm_credits: u8,
    boot_dma_ctrl: u32,
    boot_src_addr: u64,
    req_ring_base: u64,
    req_head: u16,
    req_tail: u16,
    tok_ring_base: u64,
    tok_head: u16,
    tok_tail: u16,
    perf_cycles: u64,
    steps_completed: u16,
    tokens_accepted_total: u16,
    therm_max_decic: u32,
    thermal_override: Option<u32>,
    // Behavioral engine state
    boot_ticks_remaining: u32,
    msix_pending: u64,
    req_queue: VecDeque<ActiveRequest>,
    active: Option<ActiveRequest>,
    pub observed_prompts: Vec<Vec<u32>>,
    pub observed_images: Vec<Vec<u16>>,
    pub boot_history: Vec<(u64, u16)>,
}

impl Default for MockGchipBehavioralBus {
    fn default() -> Self {
        Self::new(MockGchipConfig::default())
    }
}

impl MockGchipBehavioralBus {
    pub fn new(cfg: MockGchipConfig) -> Self {
        Self {
            cfg,
            dma_mem: BTreeMap::new(),
            dev_id: GC_DEV_ID_MAGIC,
            status: ChipStatus {
                idle: true,
                busy: false,
                boot_done: false,
                fsm_phase: FsmPhase::Idle,
                active_m: 0,
            },
            pwr_mode: PwrMode::Eco300W,
            hbm_credits: default_hbm_credits(PwrMode::Eco300W),
            boot_dma_ctrl: 0,
            boot_src_addr: 0,
            req_ring_base: 0,
            req_head: 0,
            req_tail: 0,
            tok_ring_base: 0,
            tok_head: 0,
            tok_tail: 0,
            perf_cycles: 0,
            steps_completed: 0,
            tokens_accepted_total: 0,
            therm_max_decic: cfg.ambient_decic,
            thermal_override: None,
            boot_ticks_remaining: 0,
            msix_pending: 0,
            req_queue: VecDeque::new(),
            active: None,
            observed_prompts: Vec::new(),
            observed_images: Vec::new(),
            boot_history: Vec::new(),
        }
    }

    /// Override `DEV_ID_VERSION` for negative probe tests.
    pub fn set_dev_id_override(&mut self, dev_id: u32) {
        self.dev_id = dev_id;
    }

    /// Inject a simulated peak HBM temperature in deci-Celsius (`850` = `85.0 °C`).
    /// Immediately applies the hardware `85.0 °C` automatic Eco-throttle rule.
    pub fn inject_temperature_decic(&mut self, decic: u32) {
        self.thermal_override = Some(decic);
        self.therm_max_decic = decic;
        self.enforce_thermal_throttle();
    }

    /// Clear any injected temperature override.
    pub fn clear_temperature_override(&mut self) {
        self.thermal_override = None;
    }

    /// Force `FsmPhase::Fault` for fault-handling tests.
    pub fn inject_fault(&mut self) {
        self.status.fsm_phase = FsmPhase::Fault;
        self.status.idle = false;
        self.status.busy = false;
    }

    /// Current hardware `REQ_RING` `(head, tail)`.
    pub const fn req_head_tail(&self) -> (u16, u16) {
        (self.req_head, self.req_tail)
    }

    /// Current hardware `TOK_RING` `(head, tail)`.
    pub const fn tok_head_tail(&self) -> (u16, u16) {
        (self.tok_head, self.tok_tail)
    }

    fn enforce_thermal_throttle(&mut self) {
        if self.therm_max_decic >= THERM_THROTTLE_DECIC && self.pwr_mode == PwrMode::Turbo770W {
            self.pwr_mode = PwrMode::Eco300W;
            self.hbm_credits = default_hbm_credits(PwrMode::Eco300W);
        }
    }

    fn update_temperature(&mut self, active_compute: bool) {
        if let Some(forced) = self.thermal_override {
            self.therm_max_decic = forced;
            self.enforce_thermal_throttle();
            return;
        }
        let target = if !active_compute {
            self.cfg.ambient_decic
        } else {
            match self.pwr_mode {
                PwrMode::Sleep48W => 460,  // 46.0 C
                PwrMode::Eco300W => 640,   // 64.0 C
                PwrMode::Turbo770W => 785, // 78.5 C (< 85.0 C cold-plate spec)
                PwrMode::Custom => 700,    // 70.0 C
            }
        };
        if self.therm_max_decic < target {
            self.therm_max_decic = (self.therm_max_decic + 15).min(target);
        } else if self.therm_max_decic > target {
            self.therm_max_decic = self.therm_max_decic.saturating_sub(10).max(target);
        }
        self.enforce_thermal_throttle();
    }

    fn step_cycles_for_mode(&self) -> u32 {
        match self.pwr_mode {
            PwrMode::Turbo770W => 420,
            PwrMode::Eco300W => 980,
            PwrMode::Custom => {
                let c = (self.hbm_credits as u32).max(1);
                (94_000 / c).clamp(350, 4096)
            }
            PwrMode::Sleep48W => 3200,
        }
    }

    fn dma_read_bytes_internal(&self, addr: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut offset = 0usize;
        while offset < len {
            let cur_addr = addr.wrapping_add(offset as u64);
            let aligned = cur_addr & !(DESC_BYTES as u64 - 1);
            let in_block = (cur_addr - aligned) as usize;
            let take = (DESC_BYTES - in_block).min(len - offset);
            if let Some(block) = self.dma_mem.get(&aligned) {
                out[offset..offset + take].copy_from_slice(&block[in_block..in_block + take]);
            }
            offset += take;
        }
        out
    }

    fn ingest_pending_requests(&mut self) {
        while self.req_head != self.req_tail {
            let slot_addr = self.req_ring_base + (self.req_head as u64) * (DESC_BYTES as u64);
            let block = self
                .dma_mem
                .get(&slot_addr)
                .copied()
                .unwrap_or([0u8; DESC_BYTES]);
            let desc = decode_req_desc(&block);
            self.req_head = ((self.req_head as usize + 1) % self.cfg.ring_depth as usize) as u16;

            if desc.prompt_len > 0 && desc.prompt_dma_addr != 0 {
                let raw =
                    self.dma_read_bytes_internal(desc.prompt_dma_addr, desc.prompt_len as usize * 4);
                let toks: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                self.observed_prompts.push(toks);
            }

            if desc.n_image_spans > 0 && desc.image_dma_addr != 0 {
                let n_elems = (desc.img_grid_h as usize)
                    .saturating_mul(desc.img_grid_w as usize)
                    .max(1);
                let raw = self.dma_read_bytes_internal(desc.image_dma_addr, n_elems * 2);
                let patches: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                self.observed_images.push(patches);
            }

            let seed = if desc.seed == 0 {
                0x9E37_79B9_7F4A_7C15 ^ (desc.seq_id as u64)
            } else {
                desc.seed
            };
            self.req_queue.push_back(ActiveRequest {
                cur_pos: desc.start_pos.saturating_add(desc.prompt_len),
                desc,
                rng_state: seed,
                emitted_tokens: 0,
                step_idx: 0,
                vision_done: false,
                prefill_done: false,
            });
        }
    }

    fn next_xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        if x == 0 {
            x = 0x2545_F491_4F6C_DD1D;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn tok_ring_full(&self) -> bool {
        let next_tail = ((self.tok_tail as usize + 1) % self.cfg.ring_depth as usize) as u16;
        next_tail == self.tok_head
    }

    fn advance_engine(&mut self) {
        if self.status.fsm_phase == FsmPhase::Fault {
            return;
        }

        // 1. NVMe P2P Cold Boot FSM
        if self.boot_ticks_remaining > 0 {
            self.boot_ticks_remaining -= 1;
            self.perf_cycles = self.perf_cycles.wrapping_add(256);
            self.status.fsm_phase = FsmPhase::NvmeBootLoad;
            self.status.idle = false;
            self.status.busy = true;
            self.update_temperature(true);
            if self.boot_ticks_remaining == 0 {
                self.status.boot_done = true;
                self.status.fsm_phase = FsmPhase::Idle;
                self.status.idle = true;
                self.status.busy = false;
                self.boot_dma_ctrl &= !1u32;
            }
            return;
        }

        // 2. Drain REQ_RING descriptors into internal queue
        self.ingest_pending_requests();

        if self.active.is_none() {
            self.active = self.req_queue.pop_front();
        }

        // 3. Execute active inference request (one speculative step per tick)
        let Some(mut req) = self.active.take() else {
            self.status.idle = true;
            self.status.busy = false;
            self.status.fsm_phase = FsmPhase::Idle;
            self.status.active_m = 0;
            self.update_temperature(false);
            return;
        };

        // Respect TOK_RING backpressure
        if self.tok_ring_full() {
            self.status.idle = false;
            self.status.busy = true;
            self.status.fsm_phase = FsmPhase::VerifyAccept;
            self.active = Some(req);
            return;
        }

        self.status.idle = false;
        self.status.busy = true;
        self.update_temperature(true);

        let mut step_cycles = self.step_cycles_for_mode();
        if req.desc.n_image_spans > 0 && !req.vision_done {
            req.vision_done = true;
            step_cycles += 180;
            self.status.fsm_phase = FsmPhase::VisionPrefill;
        }
        if !req.prefill_done {
            req.prefill_done = true;
            step_cycles += req.desc.prompt_len.min(1024) * 2;
            self.status.fsm_phase = FsmPhase::BackbonePrefill;
        } else {
            self.status.fsm_phase = FsmPhase::VerifyAccept;
        }

        let remaining = req.desc.max_new_tokens.saturating_sub(req.emitted_tokens);
        let max_accept = ((self.cfg.dspark_blk as u32) + 1).min(MAX_TOKENS_PER_BATCH as u32);
        let rnd = Self::next_xorshift64(&mut req.rng_state);
        let desired = 1 + ((rnd as u32) % max_accept.max(1));
        let n_accepted = if remaining == 0 {
            0
        } else {
            desired.min(remaining)
        } as u8;

        let mut token_ids = [0u32; MAX_TOKENS_PER_BATCH];
        let vocab = self.cfg.vocab_size.max(4);
        for slot in token_ids.iter_mut().take(n_accepted as usize) {
            let r = Self::next_xorshift64(&mut req.rng_state);
            let mut tok = (r as u32) % vocab;
            if tok == self.cfg.eos_token_id {
                tok = (tok + 1) % vocab;
            }
            *slot = tok;
        }

        req.emitted_tokens = req.emitted_tokens.saturating_add(n_accepted as u32);
        req.cur_pos = req.cur_pos.saturating_add(n_accepted as u32);
        let is_eos = req.emitted_tokens >= req.desc.max_new_tokens;
        if is_eos && n_accepted > 0 {
            token_ids[(n_accepted - 1) as usize] = self.cfg.eos_token_id;
        }

        let batch = GcHostTokBatch {
            seq_id: req.desc.seq_id,
            step_idx: req.step_idx,
            new_pos: req.cur_pos,
            status_and_cycles: pack_tok_status(n_accepted, is_eos, step_cycles),
            token_ids,
            reserved: [0u8; 12],
        };

        let slot_addr = self.tok_ring_base + (self.tok_tail as u64) * (DESC_BYTES as u64);
        self.dma_mem.insert(slot_addr, encode_tok_batch(&batch));
        self.tok_tail = ((self.tok_tail as usize + 1) % self.cfg.ring_depth as usize) as u16;
        self.msix_pending = self.msix_pending.saturating_add(1);

        self.perf_cycles = self.perf_cycles.wrapping_add(step_cycles as u64);
        self.steps_completed = self.steps_completed.wrapping_add(1);
        self.tokens_accepted_total = self
            .tokens_accepted_total
            .wrapping_add(n_accepted as u16);
        self.status.active_m = n_accepted;

        req.step_idx = req.step_idx.wrapping_add(1);
        if is_eos {
            self.status.fsm_phase = FsmPhase::ReqComplete;
            if self.req_queue.is_empty() && self.req_head == self.req_tail {
                self.status.idle = true;
                self.status.busy = false;
            }
        } else {
            self.active = Some(req);
        }
    }
}

impl GboxBus for MockGchipBehavioralBus {
    fn mmio_read32(&mut self, offset: u16) -> Result<u32, GboxError> {
        let val = match offset {
            csr::DEV_ID_VERSION => self.dev_id,
            csr::CHIP_STATUS => self.status.to_raw(),
            csr::PWR_MODE => pack_pwr_mode_csr(self.pwr_mode, self.hbm_credits),
            csr::BOOT_DMA_CTRL => self.boot_dma_ctrl,
            csr::BOOT_SRC_LO => self.boot_src_addr as u32,
            csr::BOOT_SRC_HI => (self.boot_src_addr >> 32) as u32,
            csr::REQ_RING_LO => self.req_ring_base as u32,
            csr::REQ_RING_HI => (self.req_ring_base >> 32) as u32,
            csr::REQ_HEAD_TAIL => pack_ring_head_tail(self.req_head, self.req_tail),
            csr::TOK_RING_LO => self.tok_ring_base as u32,
            csr::TOK_RING_HI => (self.tok_ring_base >> 32) as u32,
            csr::TOK_HEAD_TAIL => pack_ring_head_tail(self.tok_head, self.tok_tail),
            csr::PERF_CYCLE_LO => self.perf_cycles as u32,
            csr::PERF_CYCLE_HI => (self.perf_cycles >> 32) as u32,
            csr::PERF_STEP_STATS => {
                pack_perf_step_stats(self.steps_completed, self.tokens_accepted_total)
            }
            csr::THERM_MAX_DECIC => self.therm_max_decic,
            _ => return Err(GboxError::InvalidMmioOffset(offset)),
        };
        Ok(val)
    }

    fn mmio_write32(&mut self, offset: u16, value: u32) -> Result<(), GboxError> {
        match offset {
            // Read-only CSRs silently ignore writes per AXI4-Lite convention
            csr::DEV_ID_VERSION
            | csr::CHIP_STATUS
            | csr::PERF_CYCLE_LO
            | csr::PERF_CYCLE_HI
            | csr::PERF_STEP_STATS
            | csr::THERM_MAX_DECIC => {}
            csr::PWR_MODE => {
                let (mode, credits) = unpack_pwr_mode_csr(value);
                self.pwr_mode = mode;
                self.hbm_credits = credits;
                self.enforce_thermal_throttle();
            }
            csr::BOOT_DMA_CTRL => {
                self.boot_dma_ctrl = value;
                if self.status.fsm_phase == FsmPhase::Fault {
                    return Ok(());
                }
                let (start, shard_count) = unpack_boot_dma_ctrl(value);
                if start && shard_count > 0 {
                    self.status.boot_done = false;
                    self.status.idle = false;
                    self.status.busy = true;
                    self.status.fsm_phase = FsmPhase::NvmeBootLoad;
                    self.boot_ticks_remaining =
                        (shard_count as u32).saturating_mul(self.cfg.boot_ticks_per_shard.max(1));
                    self.boot_history.push((self.boot_src_addr, shard_count));
                }
            }
            csr::BOOT_SRC_LO => {
                self.boot_src_addr = (self.boot_src_addr & 0xFFFF_FFFF_0000_0000) | (value as u64);
            }
            csr::BOOT_SRC_HI => {
                self.boot_src_addr =
                    (self.boot_src_addr & 0x0000_0000_FFFF_FFFF) | ((value as u64) << 32);
            }
            csr::REQ_RING_LO => {
                self.req_ring_base = (self.req_ring_base & 0xFFFF_FFFF_0000_0000) | (value as u64);
            }
            csr::REQ_RING_HI => {
                self.req_ring_base =
                    (self.req_ring_base & 0x0000_0000_FFFF_FFFF) | ((value as u64) << 32);
            }
            csr::REQ_HEAD_TAIL => {
                // [15:0]=head is HW consumer RO; [31:16]=tail is Host producer RW doorbell.
                let (_, new_tail) = unpack_ring_head_tail(value);
                self.req_tail = new_tail % self.cfg.ring_depth;
            }
            csr::TOK_RING_LO => {
                self.tok_ring_base = (self.tok_ring_base & 0xFFFF_FFFF_0000_0000) | (value as u64);
            }
            csr::TOK_RING_HI => {
                self.tok_ring_base =
                    (self.tok_ring_base & 0x0000_0000_FFFF_FFFF) | ((value as u64) << 32);
            }
            csr::TOK_HEAD_TAIL => {
                // [15:0]=head is Host consumer RW; [31:16]=tail is HW producer RO.
                let (new_head, _) = unpack_ring_head_tail(value);
                self.tok_head = new_head % self.cfg.ring_depth;
            }
            _ => return Err(GboxError::InvalidMmioOffset(offset)),
        }
        Ok(())
    }

    fn dma_read64(&mut self, addr: u64, dst: &mut [u8; DESC_BYTES]) -> Result<(), GboxError> {
        if addr % (DESC_BYTES as u64) != 0 {
            return Err(GboxError::InvalidDmaAccess {
                addr,
                len: DESC_BYTES,
            });
        }
        if let Some(block) = self.dma_mem.get(&addr) {
            *dst = *block;
        } else {
            dst.fill(0);
        }
        Ok(())
    }

    fn dma_write64(&mut self, addr: u64, src: &[u8; DESC_BYTES]) -> Result<(), GboxError> {
        if addr % (DESC_BYTES as u64) != 0 {
            return Err(GboxError::InvalidDmaAccess {
                addr,
                len: DESC_BYTES,
            });
        }
        self.dma_mem.insert(addr, *src);
        Ok(())
    }

    fn poll_msix(&mut self) -> u64 {
        let count = self.msix_pending;
        self.msix_pending = 0;
        count
    }

    fn tick(&mut self) {
        self.advance_engine();
    }
}
