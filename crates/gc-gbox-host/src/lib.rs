//! Laptop-side `gbox` USB4 / PCIe `BAR0` MMIO ring-buffer driver, NVMe P2P cold-boot
//! orchestrator, software behavioral bus, and Verilator `DPI-C` host test harness.
//! Owned by the `usb4-host` swarm worker.

pub mod bus;
pub mod client;
pub mod dpi;
pub mod mock;
pub mod wire;

pub use gc_types::{csr, FsmPhase, GcHostReqDesc, GcHostTokBatch, PwrMode, GC_DEV_ID_MAGIC};

pub use bus::{GboxBus, GboxError, MsixCallback};
pub use client::{
    DeviceInfo, GboxClient, GboxConfig, DEFAULT_REQ_RING_BASE, DEFAULT_RING_DEPTH,
    DEFAULT_STAGING_BASE, DEFAULT_STAGING_SIZE, DEFAULT_TOK_RING_BASE,
};
pub use dpi::{
    gc_host_dpi_cold_boot, gc_host_dpi_create, gc_host_dpi_create_mock, gc_host_dpi_destroy,
    gc_host_dpi_pack_req_desc, gc_host_dpi_poll_tok_batch, gc_host_dpi_probe,
    gc_host_dpi_read_telemetry, gc_host_dpi_set_power_mode, gc_host_dpi_submit_req,
    gc_host_dpi_unpack_tok_batch, DpiGboxBus, GboxDpiCallbacks, GboxDpiHandle, GboxDpiTelemetry,
};
pub use mock::{MockGchipBehavioralBus, MockGchipConfig};
pub use wire::{
    decode_req_desc, decode_tok_batch, default_hbm_credits, encode_req_desc, encode_tok_batch,
    fsm_phase_from_bits, pack_boot_dma_ctrl, pack_perf_step_stats, pack_pwr_mode_csr,
    pack_ring_head_tail, pack_tok_status, pwr_mode_from_bits, unpack_boot_dma_ctrl,
    unpack_perf_step_stats, unpack_pwr_mode_csr, unpack_ring_head_tail, unpack_tok_status,
    ChipStatus, DecodedTokBatch, Telemetry, DESC_BYTES, MAX_TOKENS_PER_BATCH, THERM_THROTTLE_DECIC,
};

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };

    use super::*;

    #[test]
    fn wire_roundtrip_req_and_tok_descriptors() {
        let req = GcHostReqDesc {
            seed: 0xDEAD_BEEF_CAFE_BABE,
            prompt_dma_addr: 0x0000_0001_0010_0040,
            image_dma_addr: 0x0000_0001_0020_0080,
            seq_id: 42,
            start_pos: 128,
            prompt_len: 32,
            max_new_tokens: 64,
            n_image_spans: 2,
            img_grid_h: 14,
            img_grid_w: 14,
            temperature_bf16: 0x3F80,
            reserved: [0xAA; 16],
        };
        let wire = encode_req_desc(&req);
        assert_eq!(wire.len(), DESC_BYTES);
        assert_eq!(decode_req_desc(&wire), req);

        let batch = GcHostTokBatch {
            seq_id: 42,
            step_idx: 7,
            new_pos: 165,
            status_and_cycles: pack_tok_status(5, true, 123_456),
            token_ids: [10, 20, 30, 40, 2, 0, 0, 0, 0],
            reserved: [0x55; 12],
        };
        let bwire = encode_tok_batch(&batch);
        assert_eq!(bwire.len(), DESC_BYTES);
        assert_eq!(decode_tok_batch(&bwire), batch);

        let decoded = DecodedTokBatch::from_wire(&batch);
        assert_eq!(decoded.n_accepted, 5);
        assert!(decoded.is_eos);
        assert_eq!(decoded.step_cycles, 123_456);
        assert_eq!(decoded.tokens, vec![10, 20, 30, 40, 2]);
    }

    #[test]
    fn probe_device_verifies_magic_and_rejects_mismatch() {
        let mut client = GboxClient::new(MockGchipBehavioralBus::default()).unwrap();
        let info = client.probe_device().unwrap();
        assert_eq!(info.dev_id, GC_DEV_ID_MAGIC);
        assert!(info.status.idle);
        assert!(!info.status.boot_done);

        let mut bad_bus = MockGchipBehavioralBus::default();
        bad_bus.set_dev_id_override(0x1234_5678);
        let mut bad_client = GboxClient::new(bad_bus).unwrap();
        assert_eq!(
            bad_client.probe_device(),
            Err(GboxError::BadDeviceMagic {
                expected: GC_DEV_ID_MAGIC,
                actual: 0x1234_5678,
            })
        );
    }

    #[test]
    fn nvme_cold_boot_programs_csrs_and_waits_for_boot_done() {
        let bus = MockGchipBehavioralBus::new(MockGchipConfig {
            boot_ticks_per_shard: 2,
            ..MockGchipConfig::default()
        });
        let mut client = GboxClient::new(bus).unwrap();
        client.probe_device().unwrap();

        assert_eq!(
            client.cold_boot_from_nvme(0x0000_00F0_0000_0000, 0),
            Err(GboxError::InvalidArgument("shard_count must be > 0"))
        );

        let status = client.cold_boot_from_nvme(0x0000_00F0_8000_0000, 16).unwrap();
        assert!(status.boot_done);
        assert!(status.idle);
        assert_eq!(status.fsm_phase, FsmPhase::Idle);
        assert_eq!(
            client.bus().boot_history,
            vec![(0x0000_00F0_8000_0000, 16)]
        );
    }

    #[test]
    fn power_mode_eco_turbo_and_custom_switching() {
        let mut client = GboxClient::new(MockGchipBehavioralBus::default()).unwrap();
        client.probe_device().unwrap();

        client.set_power_mode(PwrMode::Sleep48W, None).unwrap();
        let t = client.read_telemetry().unwrap();
        assert_eq!(t.power_mode, PwrMode::Sleep48W);
        assert_eq!(t.hbm_credits, default_hbm_credits(PwrMode::Sleep48W));

        client.set_power_mode(PwrMode::Eco300W, None).unwrap();
        let t = client.read_telemetry().unwrap();
        assert_eq!(t.power_mode, PwrMode::Eco300W);
        assert_eq!(t.hbm_credits, 88);

        client.set_power_mode(PwrMode::Turbo770W, None).unwrap();
        let t = client.read_telemetry().unwrap();
        assert_eq!(t.power_mode, PwrMode::Turbo770W);
        assert_eq!(t.hbm_credits, 224);

        client.set_power_mode(PwrMode::Custom, Some(160)).unwrap();
        let t = client.read_telemetry().unwrap();
        assert_eq!(t.power_mode, PwrMode::Custom);
        assert_eq!(t.hbm_credits, 160);
    }

    #[test]
    fn multimodal_request_and_multistep_token_streaming_with_msix_callback() {
        let mut client = GboxClient::new(MockGchipBehavioralBus::default()).unwrap();
        let msix_seen = Arc::new(AtomicU64::new(0));
        let msix_seen_clone = Arc::clone(&msix_seen);
        client.set_msix_callback(Some(Box::new(move |n| {
            msix_seen_clone.fetch_add(n, Ordering::SeqCst);
        })));

        client.probe_device().unwrap();
        client.cold_boot_from_nvme(0x0000_0010_0000_0000, 4).unwrap();
        client.set_power_mode(PwrMode::Turbo770W, None).unwrap();

        let prompt = vec![101, 240, 240, 55, 77, 88];
        let image_patches = vec![0x3C00u16; 16];
        let desc = GcHostReqDesc {
            seed: 0x1337,
            seq_id: 7,
            start_pos: 0,
            prompt_len: prompt.len() as u32,
            max_new_tokens: 18,
            n_image_spans: 1,
            img_grid_h: 4,
            img_grid_w: 4,
            temperature_bf16: 0x3F80,
            ..GcHostReqDesc::default()
        };
        let slot = client.submit_request(desc, &prompt, &image_patches).unwrap();
        assert_eq!(slot, 0);

        let batches = client.collect_until_eos(64).unwrap();
        assert!(batches.len() >= 4, "expected multi-step speculative decode");

        let total_toks: usize = batches.iter().map(|b| b.tokens.len()).sum();
        assert_eq!(total_toks, 18);
        assert!(batches.last().unwrap().is_eos);
        assert_eq!(*batches.last().unwrap().tokens.last().unwrap(), 2);
        assert_eq!(batches.last().unwrap().new_pos, 6 + 18);
        for (idx, b) in batches.iter().enumerate() {
            assert_eq!(b.seq_id, 7);
            assert_eq!(b.step_idx, idx as u32);
            assert_eq!(b.n_accepted as usize, b.tokens.len());
            assert!(b.step_cycles > 0);
        }

        // Verify staged DMA buffers were read by hardware
        assert_eq!(client.bus().observed_prompts, vec![prompt]);
        assert_eq!(client.bus().observed_images, vec![image_patches]);

        // Verify MSI-X interrupts fired and telemetry stays < 85.0 C
        assert_eq!(client.msix_count(), batches.len() as u64);
        assert_eq!(msix_seen.load(Ordering::SeqCst), batches.len() as u64);
        let telem = client.read_telemetry().unwrap();
        assert!(telem.cycles > 0);
        assert_eq!(telem.steps_completed as usize, batches.len());
        assert_eq!(telem.tokens_accepted_total, 18);
        assert!(telem.is_thermal_safe());
        assert!(telem.peak_hbm_celsius() < 85.0);
    }

    #[test]
    fn req_and_tok_ring_wraparound_over_24_requests() {
        // Small ring_depth=4 forces frequent wrap-around on both REQ_RING and TOK_RING.
        let cfg = GboxConfig {
            ring_depth: 4,
            ..GboxConfig::default()
        };
        let bus = MockGchipBehavioralBus::new(MockGchipConfig {
            ring_depth: 4,
            ..MockGchipConfig::default()
        });
        let mut client = GboxClient::with_config(bus, cfg).unwrap();
        client.probe_device().unwrap();
        client.cold_boot_from_nvme(0x1000, 2).unwrap();

        let mut total_batches = 0usize;
        let mut total_tokens = 0usize;
        for seq_id in 0u32..24 {
            let desc = GcHostReqDesc {
                seed: 100 + seq_id as u64,
                seq_id,
                prompt_len: 4,
                max_new_tokens: 9,
                ..GcHostReqDesc::default()
            };
            let slot = client
                .submit_request(desc, &[1, 2, 3, 4], &[])
                .unwrap();
            assert_eq!(slot, (seq_id % 4) as u16);

            let batches = client.collect_until_eos(32).unwrap();
            assert!(batches.last().unwrap().is_eos);
            total_batches += batches.len();
            total_tokens += batches.iter().map(|b| b.tokens.len()).sum::<usize>();
        }

        assert!(total_batches >= 24);
        assert_eq!(total_tokens, 24 * 9);
        let (rh, rt) = client.bus().req_head_tail();
        assert_eq!(rh, rt);
        let (th, tt) = client.bus().tok_head_tail();
        assert_eq!(th, tt);
    }

    #[test]
    fn req_ring_full_backpressure_detected() {
        let cfg = GboxConfig {
            ring_depth: 4, // 3 usable slots before wrap collision
            ..GboxConfig::default()
        };
        let bus = MockGchipBehavioralBus::new(MockGchipConfig {
            ring_depth: 4,
            ..MockGchipConfig::default()
        });
        let mut client = GboxClient::with_config(bus, cfg).unwrap();
        client.probe_device().unwrap();

        for i in 0..3 {
            let desc = GcHostReqDesc {
                seq_id: i,
                max_new_tokens: 2,
                ..GcHostReqDesc::default()
            };
            client.submit_request(desc, &[5, 6], &[]).unwrap();
        }
        // 4th submission without ticking/draining must fail with ReqRingFull
        let overflow = client.submit_request(
            GcHostReqDesc {
                seq_id: 99,
                max_new_tokens: 2,
                ..GcHostReqDesc::default()
            },
            &[7],
            &[],
        );
        assert_eq!(overflow, Err(GboxError::ReqRingFull));
    }

    #[test]
    fn thermal_85c_check_and_automatic_eco_throttle() {
        let mut client = GboxClient::new(MockGchipBehavioralBus::default()).unwrap();
        client.probe_device().unwrap();
        client.set_power_mode(PwrMode::Turbo770W, None).unwrap();

        let t_ok = client.read_telemetry().unwrap();
        assert!(t_ok.is_thermal_safe());
        assert!(!t_ok.is_thermal_throttled());
        assert_eq!(t_ok.power_mode, PwrMode::Turbo770W);

        // Inject 84.9 C (still safe)
        client.bus_mut().inject_temperature_decic(849);
        let t_edge = client.read_telemetry().unwrap();
        assert!(t_edge.is_thermal_safe());
        assert_eq!(t_edge.power_mode, PwrMode::Turbo770W);

        // Inject 85.0 C (850 deci-C): triggers thermal throttle to Eco300W
        client.bus_mut().inject_temperature_decic(THERM_THROTTLE_DECIC);
        let t_hot = client.read_telemetry().unwrap();
        assert!(!t_hot.is_thermal_safe());
        assert!(t_hot.is_thermal_throttled());
        assert_eq!(t_hot.peak_hbm_decic, 850);
        assert_eq!(t_hot.power_mode, PwrMode::Eco300W);
        assert_eq!(t_hot.hbm_credits, default_hbm_credits(PwrMode::Eco300W));
    }

    #[test]
    fn dpi_c_callback_bus_and_extern_c_shims_end_to_end() {
        // Wire C callbacks directly to a MockGchipBehavioralBus to test the full Verilator DPI-C path.
        unsafe extern "C" fn cb_mmio_read32(
            ctx: *mut c_void,
            offset: u16,
            out_val: *mut u32,
        ) -> i32 {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            match bus.mmio_read32(offset) {
                Ok(v) => {
                    *out_val = v;
                    0
                }
                Err(_) => -1,
            }
        }
        unsafe extern "C" fn cb_mmio_write32(ctx: *mut c_void, offset: u16, val: u32) -> i32 {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            if bus.mmio_write32(offset, val).is_ok() { 0 } else { -1 }
        }
        unsafe extern "C" fn cb_dma_read64(ctx: *mut c_void, addr: u64, dst: *mut u8) -> i32 {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            let mut buf = [0u8; DESC_BYTES];
            if bus.dma_read64(addr, &mut buf).is_ok() {
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, DESC_BYTES);
                0
            } else {
                -1
            }
        }
        unsafe extern "C" fn cb_dma_write64(ctx: *mut c_void, addr: u64, src: *const u8) -> i32 {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            let mut buf = [0u8; DESC_BYTES];
            std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), DESC_BYTES);
            if bus.dma_write64(addr, &buf).is_ok() { 0 } else { -1 }
        }
        unsafe extern "C" fn cb_poll_msix(ctx: *mut c_void) -> u64 {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            bus.poll_msix()
        }
        unsafe extern "C" fn cb_tick(ctx: *mut c_void) {
            let bus = &mut *(ctx as *mut MockGchipBehavioralBus);
            bus.tick();
        }

        let mut backend = Box::new(MockGchipBehavioralBus::default());
        let callbacks = GboxDpiCallbacks {
            ctx: (&mut *backend as *mut MockGchipBehavioralBus) as *mut c_void,
            mmio_read32: Some(cb_mmio_read32),
            mmio_write32: Some(cb_mmio_write32),
            dma_read64: Some(cb_dma_read64),
            dma_write64: Some(cb_dma_write64),
            poll_msix: Some(cb_poll_msix),
            tick: Some(cb_tick),
        };

        unsafe {
            let handle = gc_host_dpi_create(16, DEFAULT_REQ_RING_BASE, DEFAULT_TOK_RING_BASE, &callbacks);
            assert!(!handle.is_null());

            let mut dev_id = 0u32;
            assert_eq!(gc_host_dpi_probe(handle, &mut dev_id), dpi::DPI_OK);
            assert_eq!(dev_id, GC_DEV_ID_MAGIC);

            assert_eq!(
                gc_host_dpi_set_power_mode(handle, PwrMode::Turbo770W as u8, 0),
                dpi::DPI_OK
            );
            assert_eq!(gc_host_dpi_cold_boot(handle, 0x8000_0000, 4), dpi::DPI_OK);

            let prompt = [11u32, 22, 33, 44];
            let desc = GcHostReqDesc {
                seed: 99,
                seq_id: 3,
                prompt_len: prompt.len() as u32,
                max_new_tokens: 10,
                ..GcHostReqDesc::default()
            };
            let slot = gc_host_dpi_submit_req(
                handle,
                &desc,
                prompt.as_ptr(),
                prompt.len() as u32,
                std::ptr::null(),
                0,
            );
            assert_eq!(slot, 0);

            let mut total = 0usize;
            let mut saw_eos = false;
            for _ in 0..32 {
                let mut raw_batch = GcHostTokBatch::default();
                let rc = gc_host_dpi_poll_tok_batch(handle, &mut raw_batch);
                assert!(rc >= 0);
                if rc == 1 {
                    let wire = encode_tok_batch(&raw_batch);
                    let (mut seq, mut step, mut pos, mut n_acc, mut eos, mut cyc) =
                        (0u32, 0u32, 0u32, 0u8, 0u8, 0u32);
                    let mut toks = [0u32; MAX_TOKENS_PER_BATCH];
                    assert_eq!(
                        gc_host_dpi_unpack_tok_batch(
                            wire.as_ptr(),
                            &mut seq,
                            &mut step,
                            &mut pos,
                            &mut n_acc,
                            &mut eos,
                            &mut cyc,
                            toks.as_mut_ptr(),
                        ),
                        dpi::DPI_OK
                    );
                    assert_eq!(seq, 3);
                    total += n_acc as usize;
                    if eos != 0 {
                        saw_eos = true;
                        break;
                    }
                }
            }
            assert!(saw_eos);
            assert_eq!(total, 10);

            let mut telem = GboxDpiTelemetry::default();
            assert_eq!(gc_host_dpi_read_telemetry(handle, &mut telem), dpi::DPI_OK);
            assert_eq!(telem.tokens_accepted_total, 10);
            assert_eq!(telem.thermal_safe, 1);

            gc_host_dpi_destroy(handle);
        }
    }

    #[test]
    fn tok_ring_backpressure_and_boot_fault_handling() {
        // 1. TOK_RING backpressure: depth=4 holds 3 batches before HW must stall.
        let cfg = GboxConfig {
            ring_depth: 4,
            ..GboxConfig::default()
        };
        let bus = MockGchipBehavioralBus::new(MockGchipConfig {
            ring_depth: 4,
            dspark_blk: 1, // max 2 tokens/step -> guarantees >= 5 batches for 10 tokens
            ..MockGchipConfig::default()
        });
        let mut client = GboxClient::with_config(bus, cfg).unwrap();
        client.probe_device().unwrap();
        client.cold_boot_from_nvme(0x2000, 1).unwrap();
        client
            .submit_request(
                GcHostReqDesc {
                    seed: 7,
                    seq_id: 1,
                    max_new_tokens: 10,
                    ..GcHostReqDesc::default()
                },
                &[1, 2],
                &[],
            )
            .unwrap();

        // Tick hardware 10 times without draining TOK_RING; it must stall at 3 entries.
        for _ in 0..10 {
            client.bus_mut().tick();
        }
        let (th, tt) = client.bus().tok_head_tail();
        assert_eq!(th, 0);
        assert_eq!(tt, 3);

        // Now drain until EOS and verify all 10 tokens arrive intact.
        let batches = client.collect_until_eos(32).unwrap();
        let total_toks: usize = batches.iter().map(|b| b.tokens.len()).sum();
        assert_eq!(total_toks, 10);
        assert!(batches.last().unwrap().is_eos);

        // 2. Boot fault & DPI mock handle + null safety checks
        client.bus_mut().inject_fault();
        assert_eq!(
            client.cold_boot_from_nvme(0x3000, 2),
            Err(GboxError::HardwareFault)
        );

        unsafe {
            assert_eq!(gc_host_dpi_probe(std::ptr::null_mut(), std::ptr::null_mut()), dpi::DPI_ERR_NULL);
            let h = gc_host_dpi_create_mock(8);
            assert!(!h.is_null());
            assert_eq!(gc_host_dpi_probe(h, std::ptr::null_mut()), dpi::DPI_OK);
            let req = GcHostReqDesc {
                seq_id: 55,
                max_new_tokens: 4,
                ..GcHostReqDesc::default()
            };
            let mut packed = [0u8; DESC_BYTES];
            assert_eq!(gc_host_dpi_pack_req_desc(&req, packed.as_mut_ptr()), dpi::DPI_OK);
            assert_eq!(decode_req_desc(&packed), req);
            gc_host_dpi_destroy(h);
        }
    }
}
