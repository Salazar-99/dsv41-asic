//! Verilator `DPI-C` host test harness shims (`#[no_mangle] pub extern "C"`).
//!
//! Allows Wave 3 C++/SystemVerilog Verilator testbenches to attach [`GboxClient`] directly to
//! `gc_gbox_host_if` / `gc_gchip_top` via C function-pointer callbacks, or to pack/unpack
//! 512-bit `GcHostReqDesc` / `GcHostTokBatch` wire structs.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::slice;

use gc_types::{GcHostReqDesc, GcHostTokBatch};

use crate::bus::{GboxBus, GboxError};
use crate::client::{GboxClient, GboxConfig};
use crate::mock::{MockGchipBehavioralBus, MockGchipConfig};
use crate::wire::{
    decode_tok_batch, encode_req_desc, pwr_mode_from_bits, unpack_tok_status, DecodedTokBatch,
    DESC_BYTES, MAX_TOKENS_PER_BATCH,
};

/// C ABI return status codes for `gc_host_dpi_*` functions.
pub const DPI_OK: i32 = 0;
pub const DPI_ERR_NULL: i32 = -1;
pub const DPI_ERR_BAD_MAGIC: i32 = -2;
pub const DPI_ERR_RING_FULL: i32 = -3;
pub const DPI_ERR_TIMEOUT: i32 = -4;
pub const DPI_ERR_FAULT: i32 = -5;
pub const DPI_ERR_INVALID_ARG: i32 = -6;
pub const DPI_ERR_TRANSPORT: i32 = -7;

fn err_to_code(err: GboxError) -> i32 {
    match err {
        GboxError::BadDeviceMagic { .. } => DPI_ERR_BAD_MAGIC,
        GboxError::ReqRingFull => DPI_ERR_RING_FULL,
        GboxError::Timeout(_) => DPI_ERR_TIMEOUT,
        GboxError::HardwareFault => DPI_ERR_FAULT,
        GboxError::InvalidArgument(_)
        | GboxError::InvalidMmioOffset(_)
        | GboxError::InvalidDmaAccess { .. } => DPI_ERR_INVALID_ARG,
        GboxError::Transport(_) => DPI_ERR_TRANSPORT,
    }
}

/// C ABI callback table implemented by a Verilator C++ harness to wire [`DpiGboxBus`]
/// to `gc_gbox_host_if` / `gc_gchip_top` pins.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GboxDpiCallbacks {
    pub ctx: *mut c_void,
    pub mmio_read32: Option<unsafe extern "C" fn(ctx: *mut c_void, offset: u16, out_val: *mut u32) -> i32>,
    pub mmio_write32: Option<unsafe extern "C" fn(ctx: *mut c_void, offset: u16, val: u32) -> i32>,
    pub dma_read64: Option<unsafe extern "C" fn(ctx: *mut c_void, addr: u64, dst: *mut u8) -> i32>,
    pub dma_write64: Option<unsafe extern "C" fn(ctx: *mut c_void, addr: u64, src: *const u8) -> i32>,
    pub poll_msix: Option<unsafe extern "C" fn(ctx: *mut c_void) -> u64>,
    pub tick: Option<unsafe extern "C" fn(ctx: *mut c_void)>,
}

/// C ABI telemetry snapshot returned by [`gc_host_dpi_read_telemetry`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GboxDpiTelemetry {
    pub cycles: u64,
    pub steps_completed: u16,
    pub tokens_accepted_total: u16,
    pub peak_hbm_decic: u32,
    pub chip_status_raw: u32,
    pub power_mode: u8,
    pub hbm_credits: u8,
    pub thermal_safe: u8,
    pub reserved: u8,
}

/// [`GboxBus`] adapter backed by a Verilator C++/DPI-C callback table.
pub struct DpiGboxBus {
    cb: GboxDpiCallbacks,
}

impl DpiGboxBus {
    pub fn new(cb: GboxDpiCallbacks) -> Result<Self, GboxError> {
        if cb.mmio_read32.is_none()
            || cb.mmio_write32.is_none()
            || cb.dma_read64.is_none()
            || cb.dma_write64.is_none()
        {
            return Err(GboxError::InvalidArgument(
                "GboxDpiCallbacks requires mmio_read32, mmio_write32, dma_read64, and dma_write64",
            ));
        }
        Ok(Self { cb })
    }
}

impl GboxBus for DpiGboxBus {
    fn mmio_read32(&mut self, offset: u16) -> Result<u32, GboxError> {
        let f = self.cb.mmio_read32.ok_or(GboxError::Transport(DPI_ERR_NULL))?;
        let mut val = 0u32;
        let rc = unsafe { f(self.cb.ctx, offset, &mut val as *mut u32) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(GboxError::Transport(rc))
        }
    }

    fn mmio_write32(&mut self, offset: u16, value: u32) -> Result<(), GboxError> {
        let f = self.cb.mmio_write32.ok_or(GboxError::Transport(DPI_ERR_NULL))?;
        let rc = unsafe { f(self.cb.ctx, offset, value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(GboxError::Transport(rc))
        }
    }

    fn dma_read64(&mut self, addr: u64, dst: &mut [u8; DESC_BYTES]) -> Result<(), GboxError> {
        let f = self.cb.dma_read64.ok_or(GboxError::Transport(DPI_ERR_NULL))?;
        let rc = unsafe { f(self.cb.ctx, addr, dst.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(GboxError::Transport(rc))
        }
    }

    fn dma_write64(&mut self, addr: u64, src: &[u8; DESC_BYTES]) -> Result<(), GboxError> {
        let f = self.cb.dma_write64.ok_or(GboxError::Transport(DPI_ERR_NULL))?;
        let rc = unsafe { f(self.cb.ctx, addr, src.as_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(GboxError::Transport(rc))
        }
    }

    fn poll_msix(&mut self) -> u64 {
        if let Some(f) = self.cb.poll_msix {
            unsafe { f(self.cb.ctx) }
        } else {
            0
        }
    }

    fn tick(&mut self) {
        if let Some(f) = self.cb.tick {
            unsafe { f(self.cb.ctx) }
        }
    }
}

enum HandleInner {
    Dpi(GboxClient<DpiGboxBus>),
    Mock(GboxClient<MockGchipBehavioralBus>),
}

/// Opaque FFI handle owning a [`GboxClient`] and buffered decoded token batches.
pub struct GboxDpiHandle {
    inner: HandleInner,
    pending_batches: VecDeque<DecodedTokBatch>,
}

impl GboxDpiHandle {
    fn probe(&mut self) -> Result<u32, GboxError> {
        match &mut self.inner {
            HandleInner::Dpi(c) => c.probe_device().map(|i| i.dev_id),
            HandleInner::Mock(c) => c.probe_device().map(|i| i.dev_id),
        }
    }

    fn set_power_mode(&mut self, mode: u8, credits: u8) -> Result<(), GboxError> {
        let pwr = pwr_mode_from_bits(mode as u32);
        let custom = if credits == 0 { None } else { Some(credits) };
        match &mut self.inner {
            HandleInner::Dpi(c) => c.set_power_mode(pwr, custom),
            HandleInner::Mock(c) => c.set_power_mode(pwr, custom),
        }
    }

    fn cold_boot(&mut self, nvme_src_addr: u64, shard_count: u16) -> Result<(), GboxError> {
        match &mut self.inner {
            HandleInner::Dpi(c) => c.cold_boot_from_nvme(nvme_src_addr, shard_count).map(|_| ()),
            HandleInner::Mock(c) => c.cold_boot_from_nvme(nvme_src_addr, shard_count).map(|_| ()),
        }
    }

    fn submit_req(
        &mut self,
        desc: GcHostReqDesc,
        prompt: &[u32],
        image: &[u16],
    ) -> Result<u16, GboxError> {
        match &mut self.inner {
            HandleInner::Dpi(c) => c.submit_request(desc, prompt, image),
            HandleInner::Mock(c) => c.submit_request(desc, prompt, image),
        }
    }

    fn poll_one(&mut self) -> Result<Option<DecodedTokBatch>, GboxError> {
        if let Some(b) = self.pending_batches.pop_front() {
            return Ok(Some(b));
        }
        let polled = match &mut self.inner {
            HandleInner::Dpi(c) => c.poll_token_stream()?,
            HandleInner::Mock(c) => c.poll_token_stream()?,
        };
        for b in polled {
            self.pending_batches.push_back(b);
        }
        Ok(self.pending_batches.pop_front())
    }

    fn read_telemetry(&mut self) -> Result<GboxDpiTelemetry, GboxError> {
        let t = match &mut self.inner {
            HandleInner::Dpi(c) => c.read_telemetry()?,
            HandleInner::Mock(c) => c.read_telemetry()?,
        };
        Ok(GboxDpiTelemetry {
            cycles: t.cycles,
            steps_completed: t.steps_completed,
            tokens_accepted_total: t.tokens_accepted_total,
            peak_hbm_decic: t.peak_hbm_decic,
            chip_status_raw: t.status.to_raw(),
            power_mode: t.power_mode as u8,
            hbm_credits: t.hbm_credits,
            thermal_safe: t.is_thermal_safe() as u8,
            reserved: 0,
        })
    }
}

/// Create a [`GboxDpiHandle`] attached to Verilator RTL via [`GboxDpiCallbacks`].
///
/// # Safety
/// `callbacks` must point to a valid [`GboxDpiCallbacks`] struct.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_create(
    ring_depth: u16,
    req_ring_base: u64,
    tok_ring_base: u64,
    callbacks: *const GboxDpiCallbacks,
) -> *mut GboxDpiHandle {
    if callbacks.is_null() {
        return std::ptr::null_mut();
    }
    let cb = *callbacks;
    let Ok(bus) = DpiGboxBus::new(cb) else {
        return std::ptr::null_mut();
    };
    let mut cfg = GboxConfig::default();
    if ring_depth >= 2 {
        cfg.ring_depth = ring_depth;
    }
    if req_ring_base != 0 {
        cfg.req_ring_base = req_ring_base;
    }
    if tok_ring_base != 0 {
        cfg.tok_ring_base = tok_ring_base;
    }
    let Ok(client) = GboxClient::with_config(bus, cfg) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(GboxDpiHandle {
        inner: HandleInner::Dpi(client),
        pending_batches: VecDeque::new(),
    }))
}

/// Create a [`GboxDpiHandle`] backed by [`MockGchipBehavioralBus`] for standalone C/SV smoke tests.
#[no_mangle]
pub extern "C" fn gc_host_dpi_create_mock(ring_depth: u16) -> *mut GboxDpiHandle {
    let depth = if ring_depth >= 2 { ring_depth } else { 16 };
    let bus = MockGchipBehavioralBus::new(MockGchipConfig {
        ring_depth: depth,
        ..MockGchipConfig::default()
    });
    let cfg = GboxConfig {
        ring_depth: depth,
        ..GboxConfig::default()
    };
    let Ok(client) = GboxClient::with_config(bus, cfg) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(GboxDpiHandle {
        inner: HandleInner::Mock(client),
        pending_batches: VecDeque::new(),
    }))
}

/// Destroy a [`GboxDpiHandle`] previously created by [`gc_host_dpi_create`] or
/// [`gc_host_dpi_create_mock`].
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `gc_host_dpi_create*`.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_destroy(handle: *mut GboxDpiHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Probe `DEV_ID_VERSION` (`0x6763_0100`) and initialize `REQ_RING`/`TOK_RING` CSRs.
///
/// # Safety
/// `handle` must be a valid pointer; `out_dev_id` may be null.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_probe(
    handle: *mut GboxDpiHandle,
    out_dev_id: *mut u32,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return DPI_ERR_NULL;
    };
    match h.probe() {
        Ok(id) => {
            if !out_dev_id.is_null() {
                *out_dev_id = id;
            }
            DPI_OK
        }
        Err(e) => err_to_code(e),
    }
}

/// Set `PWR_MODE_CSR` (`0=Sleep`, `1=Eco`, `2=Turbo`, `3=Custom`; `credits=0` uses mode default).
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_set_power_mode(
    handle: *mut GboxDpiHandle,
    mode: u8,
    credits: u8,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return DPI_ERR_NULL;
    };
    match h.set_power_mode(mode, credits) {
        Ok(()) => DPI_OK,
        Err(e) => err_to_code(e),
    }
}

/// Run NVMe P2P cold boot and poll until `CHIP_STATUS.boot_done`.
///
/// # Safety
/// `handle` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_cold_boot(
    handle: *mut GboxDpiHandle,
    nvme_src_addr: u64,
    shard_count: u16,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return DPI_ERR_NULL;
    };
    match h.cold_boot(nvme_src_addr, shard_count) {
        Ok(()) => DPI_OK,
        Err(e) => err_to_code(e),
    }
}

/// Submit an inference request descriptor and optional prompt/image buffers.
/// Returns the `REQ_RING` slot index (`>= 0`) on success, or a negative `DPI_ERR_*` code.
///
/// # Safety
/// `handle` and `desc` must be valid pointers. `prompt_ptr` and `img_ptr` must be valid for
/// `prompt_len` / `img_len` elements whenever non-zero.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_submit_req(
    handle: *mut GboxDpiHandle,
    desc: *const GcHostReqDesc,
    prompt_ptr: *const u32,
    prompt_len: u32,
    img_ptr: *const u16,
    img_len: u32,
) -> i32 {
    let (Some(h), Some(d)) = (handle.as_mut(), desc.as_ref()) else {
        return DPI_ERR_NULL;
    };
    let prompt = if prompt_len > 0 && !prompt_ptr.is_null() {
        slice::from_raw_parts(prompt_ptr, prompt_len as usize)
    } else {
        &[]
    };
    let image = if img_len > 0 && !img_ptr.is_null() {
        slice::from_raw_parts(img_ptr, img_len as usize)
    } else {
        &[]
    };
    match h.submit_req(*d, prompt, image) {
        Ok(slot) => slot as i32,
        Err(e) => err_to_code(e),
    }
}

/// Poll `TOK_RING` for one accepted token batch.
/// Returns `1` if a batch was written to `out_batch`, `0` if none available, or `< 0` on error.
///
/// # Safety
/// `handle` and `out_batch` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_poll_tok_batch(
    handle: *mut GboxDpiHandle,
    out_batch: *mut GcHostTokBatch,
) -> i32 {
    let (Some(h), Some(out)) = (handle.as_mut(), out_batch.as_mut()) else {
        return DPI_ERR_NULL;
    };
    match h.poll_one() {
        Ok(Some(decoded)) => {
            let mut token_ids = [0u32; MAX_TOKENS_PER_BATCH];
            for (i, &tok) in decoded.tokens.iter().take(MAX_TOKENS_PER_BATCH).enumerate() {
                token_ids[i] = tok;
            }
            *out = GcHostTokBatch {
                seq_id: decoded.seq_id,
                step_idx: decoded.step_idx,
                new_pos: decoded.new_pos,
                status_and_cycles: crate::wire::pack_tok_status(
                    decoded.n_accepted,
                    decoded.is_eos,
                    decoded.step_cycles,
                ),
                token_ids,
                reserved: [0u8; 12],
            };
            1
        }
        Ok(None) => 0,
        Err(e) => err_to_code(e),
    }
}

/// Read telemetry snapshot into `out_telem`.
///
/// # Safety
/// `handle` and `out_telem` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_read_telemetry(
    handle: *mut GboxDpiHandle,
    out_telem: *mut GboxDpiTelemetry,
) -> i32 {
    let (Some(h), Some(out)) = (handle.as_mut(), out_telem.as_mut()) else {
        return DPI_ERR_NULL;
    };
    match h.read_telemetry() {
        Ok(t) => {
            *out = t;
            DPI_OK
        }
        Err(e) => err_to_code(e),
    }
}

/// Pack a `GcHostReqDesc` into a 64-byte little-endian buffer for direct SystemVerilog DPI-C use.
///
/// # Safety
/// `desc` must be valid and `out_bytes` must point to at least 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_pack_req_desc(
    desc: *const GcHostReqDesc,
    out_bytes: *mut u8,
) -> i32 {
    let Some(d) = desc.as_ref() else {
        return DPI_ERR_NULL;
    };
    if out_bytes.is_null() {
        return DPI_ERR_NULL;
    }
    let wire = encode_req_desc(d);
    slice::from_raw_parts_mut(out_bytes, DESC_BYTES).copy_from_slice(&wire);
    DPI_OK
}

/// Unpack a 64-byte little-endian `GcHostTokBatch` buffer into scalar fields for SystemVerilog DPI-C.
///
/// # Safety
/// `in_bytes` must point to at least 64 readable bytes. Non-null output pointers must be valid;
/// `out_tokens` (if non-null) must hold at least 9 `u32` elements.
#[no_mangle]
pub unsafe extern "C" fn gc_host_dpi_unpack_tok_batch(
    in_bytes: *const u8,
    out_seq_id: *mut u32,
    out_step_idx: *mut u32,
    out_new_pos: *mut u32,
    out_n_accepted: *mut u8,
    out_is_eos: *mut u8,
    out_step_cycles: *mut u32,
    out_tokens: *mut u32,
) -> i32 {
    if in_bytes.is_null() {
        return DPI_ERR_NULL;
    }
    let bytes: [u8; DESC_BYTES] = slice::from_raw_parts(in_bytes, DESC_BYTES)
        .try_into()
        .unwrap();
    let batch = decode_tok_batch(&bytes);
    let (n_accepted, is_eos, step_cycles) = unpack_tok_status(batch.status_and_cycles);
    if !out_seq_id.is_null() {
        *out_seq_id = batch.seq_id;
    }
    if !out_step_idx.is_null() {
        *out_step_idx = batch.step_idx;
    }
    if !out_new_pos.is_null() {
        *out_new_pos = batch.new_pos;
    }
    if !out_n_accepted.is_null() {
        *out_n_accepted = n_accepted;
    }
    if !out_is_eos.is_null() {
        *out_is_eos = is_eos as u8;
    }
    if !out_step_cycles.is_null() {
        *out_step_cycles = step_cycles;
    }
    if !out_tokens.is_null() {
        slice::from_raw_parts_mut(out_tokens, MAX_TOKENS_PER_BATCH)
            .copy_from_slice(&batch.token_ids);
    }
    DPI_OK
}
