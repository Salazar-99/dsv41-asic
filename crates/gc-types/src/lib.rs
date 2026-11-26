//! Frozen `gc_` hardware types, numeric codecs (`E2M1`, `E4M3`, `E8M0`, `BF16`),
//! `gbox` BAR0 USB4/PCIe registers, and `gchip-full` / `gchip-tiny` geometry contracts.
//! Mirrors `rtl/include/gc_pkg.sv` bit-for-bit with zero external dependencies.

pub const TP_WAYS: usize = 4; // 4x gchiplet dies per gchip
pub const BLOCK_K: usize = 32;
pub const MAX_M: usize = 16;
pub const HC_MULT: usize = 4;
pub const GC_DEV_ID_MAGIC: u32 = 0x6763_0100; // ASCII "gc" v1.0

/// `gchiplet 0` <-> `gbox` USB4 / PCIe BAR0 MMIO register byte offsets (`12-bit` AXI4-Lite space).
pub mod csr {
    pub const DEV_ID_VERSION: u16 = 0x000;
    pub const CHIP_STATUS: u16 = 0x004;
    pub const PWR_MODE: u16 = 0x008;
    pub const BOOT_DMA_CTRL: u16 = 0x00C;
    pub const BOOT_SRC_LO: u16 = 0x010;
    pub const BOOT_SRC_HI: u16 = 0x014;
    pub const REQ_RING_LO: u16 = 0x020;
    pub const REQ_RING_HI: u16 = 0x024;
    pub const REQ_HEAD_TAIL: u16 = 0x028;
    pub const TOK_RING_LO: u16 = 0x030;
    pub const TOK_RING_HI: u16 = 0x034;
    pub const TOK_HEAD_TAIL: u16 = 0x038;
    pub const PERF_CYCLE_LO: u16 = 0x040;
    pub const PERF_CYCLE_HI: u16 = 0x044;
    pub const PERF_STEP_STATS: u16 = 0x048;
    pub const THERM_MAX_DECIC: u16 = 0x050;
}

/// `gbox` power & HBM bandwidth throttle modes (`PWR_MODE_CSR[1:0]`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PwrMode {
    Sleep48W = 0,
    Eco300W = 1,
    Turbo770W = 2,
    Custom = 3,
}

/// Tri-mode `gcore` MXU precision selector (`mxu_mode_e`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxuMode {
    Mxfp4XFp8 = 0,
    Fp8XFp8 = 1,
    Bf16XBf16 = 2,
}

/// Top-level Hardwired 4-Phase Layer Sequencer states (`fsm_phase_e`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsmPhase {
    Idle = 0,
    NvmeBootLoad = 1,
    HostIngressDma = 2,
    VisionPrefill = 3,
    BackbonePrefill = 4,
    DsparkDraft = 5,
    BackboneVerify = 6,
    VerifyAccept = 7,
    ReqComplete = 8,
    Fault = 15,
}

/// `gchip` UCIe 2x2 mesh packet opcodes (`ucie_op_e`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UcieOp {
    Nop = 0,
    ReduceScatterBf16 = 1,
    AllGatherBf16 = 2,
    TopkLogitSync = 3,
    EngramPeerExch = 4,
    BootBcast = 5,
    BarrierSync = 6,
}

/// Parameterized `gchip` (`4× gchiplet`) geometry profile (`gchip-full` vs. `gchip-tiny`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchProfile {
    pub name: &'static str,
    pub tp_ways: usize,
    pub model_dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_mtp_layers: usize,
    pub n_routed_experts: usize,
    pub top_k_experts: usize,
    pub mtp_routed_experts: usize,
    pub mtp_top_k_experts: usize,
    pub dspark_blk: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub vision_dim: usize,
    pub vision_inter_dim: usize,
    pub vocab_size: usize,
    pub image_token_id: u32,
    pub gcores_per_die: usize,
    pub engram_layers: &'static [usize],
}

impl ArchProfile {
    pub const fn gchip_full() -> Self {
        Self {
            name: "gchip-full",
            tp_ways: 4,
            model_dim: 5120,
            moe_inter_dim: 2304,
            n_layers: 40,
            n_mtp_layers: 3,
            n_routed_experts: 384,
            top_k_experts: 6,
            mtp_routed_experts: 128,
            mtp_top_k_experts: 3,
            dspark_blk: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            n_heads: 16,
            head_dim: 512,
            vision_dim: 1024,
            vision_inter_dim: 2816,
            vocab_size: 129_280,
            image_token_id: 129_264,
            gcores_per_die: 32,
            engram_layers: &[1, 14],
        }
    }

    pub const fn gchip_tiny() -> Self {
        Self {
            name: "gchip-tiny",
            tp_ways: 4,
            model_dim: 128,
            moe_inter_dim: 128,
            n_layers: 4,
            n_mtp_layers: 1,
            n_routed_experts: 16,
            top_k_experts: 2,
            mtp_routed_experts: 8,
            mtp_top_k_experts: 2,
            dspark_blk: 4,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            n_heads: 8,
            head_dim: 32,
            vision_dim: 64,
            vision_inter_dim: 128,
            vocab_size: 256,
            image_token_id: 240,
            gcores_per_die: 2,
            engram_layers: &[1],
        }
    }

    pub const fn inter_per_gchiplet(&self) -> usize {
        self.moe_inter_dim / self.tp_ways
    }

    pub const fn heads_per_gchiplet(&self) -> usize {
        self.n_heads / self.tp_ways
    }

    pub const fn vocab_per_gchiplet(&self) -> usize {
        self.vocab_size / self.tp_ways
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.tp_ways != TP_WAYS {
            return Err("tp_ways must equal 4 (4x gchiplet per gchip)");
        }
        if self.model_dim % BLOCK_K != 0 || self.model_dim % self.tp_ways != 0 {
            return Err("model_dim must be divisible by BLOCK_K (32) and tp_ways (4)");
        }
        if self.moe_inter_dim % (self.tp_ways * BLOCK_K) != 0 {
            return Err("moe_inter_dim must divide cleanly into 4x gchiplet BLOCK_K shards");
        }
        if self.dspark_blk + 1 > MAX_M {
            return Err("dspark_blk + 1 exceeds MAX_M");
        }
        Ok(())
    }
}

/// 64-byte (`512-bit`) `gbox` Host -> `gchiplet 0` request descriptor (`gc_host_req_desc_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcHostReqDesc {
    pub seed: u64,
    pub prompt_dma_addr: u64,
    pub image_dma_addr: u64,
    pub seq_id: u32,
    pub start_pos: u32,
    pub prompt_len: u32,
    pub max_new_tokens: u32,
    pub n_image_spans: u16,
    pub img_grid_h: u16,
    pub img_grid_w: u16,
    pub temperature_bf16: u16,
    pub reserved: [u8; 16],
}

/// 64-byte (`512-bit`) `gchiplet 0` -> `gbox` Host accepted token batch (`gc_host_tok_batch_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcHostTokBatch {
    pub seq_id: u32,
    pub step_idx: u32,
    pub new_pos: u32,
    /// Packed status word: `[31:24]=n_accepted`, `[23]=is_eos`, `[22:0]=step_cycles`.
    pub status_and_cycles: u32,
    pub token_ids: [u32; 9],
    pub reserved: [u8; 12],
}

// ===========================================================================
// Exact Hardware Numeric Codecs (Ported 1-to-1 from deepseek-ultrafast-model)
// ===========================================================================

const E2M1_MAG_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAG_LUT[(nibble & 0x7) as usize];
    if nibble & 0x8 != 0 { -mag } else { mag }
}

#[inline]
pub fn f32_to_e2m1_rne(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    let sign = if x.is_sign_negative() { 0x8u8 } else { 0u8 };
    let a = x.abs().min(6.0);
    let mut best = 0u8;
    let mut best_diff = f32::INFINITY;
    for code in 0u8..8 {
        let diff = (E2M1_MAG_LUT[code as usize] - a).abs();
        if diff < best_diff || (diff == best_diff && (code & 1) == 0) {
            best_diff = diff;
            best = code;
        }
    }
    sign | best
}

#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 0xf && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 {
        s * (m / 8.0) * 2f32.powi(-6)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

#[inline]
pub fn f32_to_e4m3_rne(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let s: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if a >= 448.0 {
        return s | 0x7e;
    }
    if a < 0.015625 {
        let q = a * 512.0;
        let f = q.floor();
        let d = q - f;
        let m = if d > 0.5 || (d == 0.5 && (f as u32) & 1 == 1) {
            f as u32 + 1
        } else {
            f as u32
        };
        return s | m as u8;
    }
    let b = a.to_bits();
    let r = (b + 0x7ffff + ((b >> 20) & 1)) >> 20;
    let e = (r >> 3) as i32 - 127 + 7;
    s | ((e as u8) << 3) | (r & 7) as u8
}

#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    f32::from_bits((b as u32) << 23)
}

#[inline]
pub fn round_scale_e8m0(amax: f32, qmax_inv: f32) -> u8 {
    let bits = (amax.max(1e-30) * qmax_inv).to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127 + i32::from(bits & 0x7fffff != 0);
    (e + 127).clamp(0, 254) as u8
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[derive(Clone, Copy, Debug)]
pub struct AccuracyReport {
    pub cosine_sim: f64,
    pub rel_l2_err: f64,
    pub has_non_finite: bool,
}

impl AccuracyReport {
    pub fn compute(expected: &[f32], actual: &[f32]) -> Self {
        assert_eq!(expected.len(), actual.len(), "vector length mismatch");
        let (mut dot, mut na, mut nb, mut diff_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut has_non_finite = false;
        for (&e, &a) in expected.iter().zip(actual.iter()) {
            if !e.is_finite() || !a.is_finite() {
                has_non_finite = true;
                continue;
            }
            let (ef, af) = (e as f64, a as f64);
            dot += ef * af;
            na += ef * ef;
            nb += af * af;
            diff_sq += (ef - af) * (ef - af);
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-30);
        let cosine_sim = if na == 0.0 && nb == 0.0 { 1.0 } else { dot / denom };
        let rel_l2_err = if na == 0.0 { diff_sq.sqrt() } else { (diff_sq / na).sqrt() };
        Self { cosine_sim, rel_l2_err, has_non_finite }
    }

    pub fn passes_spec(&self) -> bool {
        !self.has_non_finite && self.cosine_sim >= 0.9995 && self.rel_l2_err <= 2.5e-2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn wire_descriptor_sizes_match_sv_512bit() {
        assert_eq!(size_of::<GcHostReqDesc>(), 64);
        assert_eq!(size_of::<GcHostTokBatch>(), 64);
    }

    #[test]
    fn gchip_profiles_satisfy_hardware_alignment() {
        ArchProfile::gchip_full().validate().unwrap();
        ArchProfile::gchip_tiny().validate().unwrap();
        assert_eq!(ArchProfile::gchip_full().inter_per_gchiplet(), 576);
        assert_eq!(ArchProfile::gchip_tiny().inter_per_gchiplet(), 32);
    }

    #[test]
    fn e2m1_and_e4m3_codecs_roundtrip() {
        for (code, val) in E2M1_MAG_LUT.iter().copied().enumerate() {
            assert_eq!(e2m1_to_f32(code as u8), val);
            assert_eq!(f32_to_e2m1_rne(val), code as u8);
            if val > 0.0 {
                assert_eq!(e2m1_to_f32(0x8 | code as u8), -val);
                assert_eq!(f32_to_e2m1_rne(-val), 0x8 | code as u8);
            }
        }
        for b in 0u8..=0x7e {
            let v = e4m3_to_f32(b);
            assert_eq!(f32_to_e4m3_rne(v), b);
            if v > 0.0 {
                assert_eq!(f32_to_e4m3_rne(-v), 0x80 | b);
            }
        }
        assert!(e4m3_to_f32(0x7f).is_nan());
    }
}
