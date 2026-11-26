//! Wire-format codecs and `BAR0` CSR bitfield helpers for `gchiplet 0` <-> `gbox`.

use gc_types::{FsmPhase, GcHostReqDesc, GcHostTokBatch, PwrMode};

/// Size in bytes of a single `REQ_RING` or `TOK_RING` descriptor (`512` bits).
pub const DESC_BYTES: usize = 64;

/// Maximum accepted tokens per `GcHostTokBatch` (`DSPARK_BLK + 1 = 9`).
pub const MAX_TOKENS_PER_BATCH: usize = 9;

/// Hardware thermal throttle trip threshold in deci-Celsius (`850` = `85.0 °C`).
pub const THERM_THROTTLE_DECIC: u32 = 850;

/// Default HBM token-bucket credits/cycle per `PwrMode` (`PWR_MODE_CSR[15:8]`).
pub const fn default_hbm_credits(mode: PwrMode) -> u8 {
    match mode {
        PwrMode::Sleep48W => 4,
        PwrMode::Eco300W => 88,   // ~11 TB/s
        PwrMode::Turbo770W => 224, // ~28 TB/s
        PwrMode::Custom => 128,
    }
}

/// Convert raw 2-bit `PWR_MODE_CSR[1:0]` value into `PwrMode`.
pub const fn pwr_mode_from_bits(bits: u32) -> PwrMode {
    match bits & 0x3 {
        0 => PwrMode::Sleep48W,
        1 => PwrMode::Eco300W,
        2 => PwrMode::Turbo770W,
        _ => PwrMode::Custom,
    }
}

/// Convert raw 4-bit `CHIP_STATUS[7:4]` value into `FsmPhase`.
pub const fn fsm_phase_from_bits(bits: u32) -> FsmPhase {
    match bits & 0xF {
        0 => FsmPhase::Idle,
        1 => FsmPhase::NvmeBootLoad,
        2 => FsmPhase::HostIngressDma,
        3 => FsmPhase::VisionPrefill,
        4 => FsmPhase::BackbonePrefill,
        5 => FsmPhase::DsparkDraft,
        6 => FsmPhase::BackboneVerify,
        7 => FsmPhase::VerifyAccept,
        8 => FsmPhase::ReqComplete,
        _ => FsmPhase::Fault,
    }
}

/// Decoded `CHIP_STATUS` (`0x004`) register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipStatus {
    pub idle: bool,
    pub busy: bool,
    pub boot_done: bool,
    pub fsm_phase: FsmPhase,
    pub active_m: u8,
}

impl ChipStatus {
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            idle: (raw & 0x1) != 0,
            busy: ((raw >> 1) & 0x1) != 0,
            boot_done: ((raw >> 2) & 0x1) != 0,
            fsm_phase: fsm_phase_from_bits(raw >> 4),
            active_m: ((raw >> 8) & 0xFF) as u8,
        }
    }

    pub const fn to_raw(self) -> u32 {
        (self.idle as u32)
            | ((self.busy as u32) << 1)
            | ((self.boot_done as u32) << 2)
            | (((self.fsm_phase as u32) & 0xF) << 4)
            | ((self.active_m as u32) << 8)
    }
}

/// Pack `PWR_MODE_CSR` (`0x008`): `[1:0]=mode`, `[15:8]=hbm_credits`.
pub const fn pack_pwr_mode_csr(mode: PwrMode, credits: u8) -> u32 {
    ((mode as u32) & 0x3) | ((credits as u32) << 8)
}

/// Unpack `PWR_MODE_CSR` (`0x008`) into `(PwrMode, hbm_credits)`.
pub const fn unpack_pwr_mode_csr(raw: u32) -> (PwrMode, u8) {
    (pwr_mode_from_bits(raw), ((raw >> 8) & 0xFF) as u8)
}

/// Pack `BOOT_DMA_CTRL` (`0x00C`): `[0]=start_nvme_boot`, `[31:16]=shard_count`.
pub const fn pack_boot_dma_ctrl(start_nvme_boot: bool, shard_count: u16) -> u32 {
    (start_nvme_boot as u32) | ((shard_count as u32) << 16)
}

/// Unpack `BOOT_DMA_CTRL` (`0x00C`) into `(start_nvme_boot, shard_count)`.
pub const fn unpack_boot_dma_ctrl(raw: u32) -> (bool, u16) {
    ((raw & 0x1) != 0, ((raw >> 16) & 0xFFFF) as u16)
}

/// Pack `REQ_HEAD_TAIL` (`0x028`) or `TOK_HEAD_TAIL` (`0x038`): `[15:0]=head`, `[31:16]=tail`.
pub const fn pack_ring_head_tail(head: u16, tail: u16) -> u32 {
    (head as u32) | ((tail as u32) << 16)
}

/// Unpack `REQ_HEAD_TAIL` or `TOK_HEAD_TAIL` into `(head, tail)`.
pub const fn unpack_ring_head_tail(raw: u32) -> (u16, u16) {
    ((raw & 0xFFFF) as u16, ((raw >> 16) & 0xFFFF) as u16)
}

/// Pack `PERF_STEP_STATS` (`0x048`): `[15:0]=steps_completed`, `[31:16]=tokens_accepted_total`.
pub const fn pack_perf_step_stats(steps_completed: u16, tokens_accepted_total: u16) -> u32 {
    (steps_completed as u32) | ((tokens_accepted_total as u32) << 16)
}

/// Unpack `PERF_STEP_STATS` (`0x048`) into `(steps_completed, tokens_accepted_total)`.
pub const fn unpack_perf_step_stats(raw: u32) -> (u16, u16) {
    ((raw & 0xFFFF) as u16, ((raw >> 16) & 0xFFFF) as u16)
}

/// Pack `GcHostTokBatch::status_and_cycles`:
/// `[31:24]=n_accepted`, `[23]=is_eos`, `[22:0]=step_cycles`.
pub const fn pack_tok_status(n_accepted: u8, is_eos: bool, step_cycles: u32) -> u32 {
    ((n_accepted as u32) << 24) | ((is_eos as u32) << 23) | (step_cycles & 0x007F_FFFF)
}

/// Unpack `GcHostTokBatch::status_and_cycles` into `(n_accepted, is_eos, step_cycles)`.
pub const fn unpack_tok_status(status_and_cycles: u32) -> (u8, bool, u32) {
    let n_accepted = ((status_and_cycles >> 24) & 0xFF) as u8;
    let is_eos = ((status_and_cycles >> 23) & 0x1) != 0;
    let step_cycles = status_and_cycles & 0x007F_FFFF;
    (n_accepted, is_eos, step_cycles)
}

/// Snapshot of `gchip` performance, status, power, and thermal telemetry CSRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Telemetry {
    pub cycles: u64,
    pub steps_completed: u16,
    pub tokens_accepted_total: u16,
    pub peak_hbm_decic: u32,
    pub status: ChipStatus,
    pub power_mode: PwrMode,
    pub hbm_credits: u8,
}

impl Telemetry {
    /// Peak HBM temperature in degrees Celsius.
    pub fn peak_hbm_celsius(&self) -> f32 {
        self.peak_hbm_decic as f32 / 10.0
    }

    /// Returns `true` when peak HBM temperature is strictly below the `85.0 °C` (`850`) trip point.
    pub const fn is_thermal_safe(&self) -> bool {
        self.peak_hbm_decic < THERM_THROTTLE_DECIC
    }

    /// Returns `true` when peak HBM temperature has reached or exceeded `85.0 °C`.
    pub const fn is_thermal_throttled(&self) -> bool {
        self.peak_hbm_decic >= THERM_THROTTLE_DECIC
    }
}

/// Decoded streaming token batch consumed from `TOK_RING`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedTokBatch {
    pub seq_id: u32,
    pub step_idx: u32,
    pub new_pos: u32,
    pub n_accepted: u8,
    pub is_eos: bool,
    pub step_cycles: u32,
    pub tokens: Vec<u32>,
}

impl DecodedTokBatch {
    /// Unpack a wire `GcHostTokBatch` into a validated `DecodedTokBatch`.
    pub fn from_wire(raw: &GcHostTokBatch) -> Self {
        let (n_accepted, is_eos, step_cycles) = unpack_tok_status(raw.status_and_cycles);
        let count = (n_accepted as usize).min(MAX_TOKENS_PER_BATCH);
        Self {
            seq_id: raw.seq_id,
            step_idx: raw.step_idx,
            new_pos: raw.new_pos,
            n_accepted,
            is_eos,
            step_cycles,
            tokens: raw.token_ids[..count].to_vec(),
        }
    }
}

/// Serialize `GcHostReqDesc` to its exact 64-byte little-endian wire representation.
pub fn encode_req_desc(desc: &GcHostReqDesc) -> [u8; DESC_BYTES] {
    let mut out = [0u8; DESC_BYTES];
    out[0..8].copy_from_slice(&desc.seed.to_le_bytes());
    out[8..16].copy_from_slice(&desc.prompt_dma_addr.to_le_bytes());
    out[16..24].copy_from_slice(&desc.image_dma_addr.to_le_bytes());
    out[24..28].copy_from_slice(&desc.seq_id.to_le_bytes());
    out[28..32].copy_from_slice(&desc.start_pos.to_le_bytes());
    out[32..36].copy_from_slice(&desc.prompt_len.to_le_bytes());
    out[36..40].copy_from_slice(&desc.max_new_tokens.to_le_bytes());
    out[40..42].copy_from_slice(&desc.n_image_spans.to_le_bytes());
    out[42..44].copy_from_slice(&desc.img_grid_h.to_le_bytes());
    out[44..46].copy_from_slice(&desc.img_grid_w.to_le_bytes());
    out[46..48].copy_from_slice(&desc.temperature_bf16.to_le_bytes());
    out[48..64].copy_from_slice(&desc.reserved);
    out
}

/// Deserialize a 64-byte little-endian wire block into `GcHostReqDesc`.
pub fn decode_req_desc(bytes: &[u8; DESC_BYTES]) -> GcHostReqDesc {
    let mut reserved = [0u8; 16];
    reserved.copy_from_slice(&bytes[48..64]);
    GcHostReqDesc {
        seed: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        prompt_dma_addr: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        image_dma_addr: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        seq_id: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        start_pos: u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
        prompt_len: u32::from_le_bytes(bytes[32..36].try_into().unwrap()),
        max_new_tokens: u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
        n_image_spans: u16::from_le_bytes(bytes[40..42].try_into().unwrap()),
        img_grid_h: u16::from_le_bytes(bytes[42..44].try_into().unwrap()),
        img_grid_w: u16::from_le_bytes(bytes[44..46].try_into().unwrap()),
        temperature_bf16: u16::from_le_bytes(bytes[46..48].try_into().unwrap()),
        reserved,
    }
}

/// Serialize `GcHostTokBatch` to its exact 64-byte little-endian wire representation.
pub fn encode_tok_batch(batch: &GcHostTokBatch) -> [u8; DESC_BYTES] {
    let mut out = [0u8; DESC_BYTES];
    out[0..4].copy_from_slice(&batch.seq_id.to_le_bytes());
    out[4..8].copy_from_slice(&batch.step_idx.to_le_bytes());
    out[8..12].copy_from_slice(&batch.new_pos.to_le_bytes());
    out[12..16].copy_from_slice(&batch.status_and_cycles.to_le_bytes());
    for (i, tok) in batch.token_ids.iter().enumerate() {
        let off = 16 + i * 4;
        out[off..off + 4].copy_from_slice(&tok.to_le_bytes());
    }
    out[52..64].copy_from_slice(&batch.reserved);
    out
}

/// Deserialize a 64-byte little-endian wire block into `GcHostTokBatch`.
pub fn decode_tok_batch(bytes: &[u8; DESC_BYTES]) -> GcHostTokBatch {
    let mut token_ids = [0u32; 9];
    for (i, slot) in token_ids.iter_mut().enumerate() {
        let off = 16 + i * 4;
        *slot = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    }
    let mut reserved = [0u8; 12];
    reserved.copy_from_slice(&bytes[52..64]);
    GcHostTokBatch {
        seq_id: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        step_idx: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        new_pos: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        status_and_cycles: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        token_ids,
        reserved,
    }
}
