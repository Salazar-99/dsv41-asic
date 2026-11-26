// SPDX-License-Identifier: Apache-2.0
// Self-checking testbench for gc_mxu, gc_mxu_dot32, and gc_quant_fp8_b32.
// Tests all 3 precision modes (MXFP4xFP8, FP8xFP8, BF16xBF16), multi-K accumulation,
// gc_quant_fp8_b32 bit-exactness & roundtrip, edge cases (saturation, zero, negative,
// cancellation, subnormals), and randomized out_ready_i backpressure stalls.

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_mxu;
  import gc_pkg::*;

  // ===========================================================================
  // Clock & Reset
  // ===========================================================================
  logic clk;
  logic rst_n;

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ===========================================================================
  // DUT 1: gc_mxu (Top-Level Tri-Mode Tensor Core)
  // ===========================================================================
  mxu_mode_e     mxu_mode;
  logic          mxu_acc_clear;
  logic          mxu_in_valid;
  logic          mxu_in_ready;
  logic [511:0]  mxu_act_block;
  logic [511:0]  mxu_wgt_block;
  logic [3:0]    mxu_m_idx;
  logic [4:0]    mxu_n_idx;
  logic          mxu_out_valid;
  logic          mxu_out_ready;
  fp32_t         mxu_acc_fp32;
  bf16_t         mxu_acc_bf16;
  logic [3:0]    mxu_out_m_idx;
  logic [4:0]    mxu_out_n_idx;

  gc_mxu #(
    .M_ROWS(MAX_M),
    .N_COLS(32)
  ) u_dut_mxu (
    .clk        (clk),
    .rst_n      (rst_n),
    .mode_i     (mxu_mode),
    .acc_clear_i(mxu_acc_clear),
    .in_valid_i (mxu_in_valid),
    .in_ready_o (mxu_in_ready),
    .act_block_i(mxu_act_block),
    .wgt_block_i(mxu_wgt_block),
    .m_idx_i    (mxu_m_idx),
    .n_idx_i    (mxu_n_idx),
    .out_valid_o(mxu_out_valid),
    .out_ready_i(mxu_out_ready),
    .acc_fp32_o (mxu_acc_fp32),
    .acc_bf16_o (mxu_acc_bf16),
    .out_m_idx_o(mxu_out_m_idx),
    .out_n_idx_o(mxu_out_n_idx)
  );

  // ===========================================================================
  // DUT 2: gc_quant_fp8_b32 (Dynamic Block-32 BF16 -> FP8 Quantizer)
  // ===========================================================================
  logic          q_in_valid;
  logic          q_in_ready;
  block32_bf16_t q_in_block;
  logic          q_out_valid;
  logic          q_out_ready;
  block32_fp8_t  q_out_block;

  gc_quant_fp8_b32 u_dut_quant (
    .clk        (clk),
    .rst_n      (rst_n),
    .in_valid_i (q_in_valid),
    .in_ready_o (q_in_ready),
    .in_block_i (q_in_block),
    .out_valid_o(q_out_valid),
    .out_ready_i(q_out_ready),
    .out_block_o(q_out_block)
  );

  // ===========================================================================
  // Protocol Stability Checker (valid & payload must hold while stalled)
  // ===========================================================================
  logic        prev_mxu_stalled;
  fp32_t       prev_mxu_fp32;
  bf16_t       prev_mxu_bf16;
  logic [3:0]  prev_mxu_m;
  logic [4:0]  prev_mxu_n;
  logic        prev_q_stalled;
  block32_fp8_t prev_q_block;
  integer      err_cnt;

  always @(posedge clk) begin
    if (!rst_n) begin
      prev_mxu_stalled <= 1'b0;
      prev_q_stalled   <= 1'b0;
    end else begin
      if (prev_mxu_stalled) begin
        if (!mxu_out_valid || mxu_acc_fp32 !== prev_mxu_fp32 || mxu_acc_bf16 !== prev_mxu_bf16 ||
            mxu_out_m_idx !== prev_mxu_m || mxu_out_n_idx !== prev_mxu_n) begin
          $display("[FAIL] gc_mxu output changed while stalled (out_valid=%b)", mxu_out_valid);
          err_cnt = err_cnt + 1;
        end
      end
      prev_mxu_stalled <= mxu_out_valid && !mxu_out_ready;
      prev_mxu_fp32    <= mxu_acc_fp32;
      prev_mxu_bf16    <= mxu_acc_bf16;
      prev_mxu_m       <= mxu_out_m_idx;
      prev_mxu_n       <= mxu_out_n_idx;

      if (prev_q_stalled) begin
        if (!q_out_valid || q_out_block !== prev_q_block) begin
          $display("[FAIL] gc_quant_fp8_b32 output changed while stalled");
          err_cnt = err_cnt + 1;
        end
      end
      prev_q_stalled <= q_out_valid && !q_out_ready;
      prev_q_block   <= q_out_block;
    end
  end

  // ===========================================================================
  // Golden Reference Numeric Helpers (Matches crates/gc-types/src/lib.rs)
  // ===========================================================================
  function automatic real pow2_i(input integer e);
    real r;
    integer k;
    begin
      r = 1.0;
      if (e >= 0) begin
        for (k = 0; k < e; k = k + 1) r = r * 2.0;
      end else begin
        for (k = 0; k < -e; k = k + 1) r = r * 0.5;
      end
      pow2_i = r;
    end
  endfunction

  function automatic real fp32_to_real(input logic [31:0] b);
    integer e;
    real m, val;
    begin
      e = b[30:23];
      if (e == 255) begin
        fp32_to_real = 0.0; // Checked separately by is_fp32_finite
      end else if (e == 0) begin
        m = $itor(b[22:0]) / 8388608.0;
        val = m * pow2_i(-126);
        fp32_to_real = b[31] ? -val : val;
      end else begin
        m = 1.0 + ($itor(b[22:0]) / 8388608.0);
        val = m * pow2_i(e - 127);
        fp32_to_real = b[31] ? -val : val;
      end
    end
  endfunction

  function automatic logic is_fp32_finite(input logic [31:0] b);
    begin
      is_fp32_finite = (b[30:23] != 8'hFF);
    end
  endfunction

  function automatic logic is_bf16_finite(input logic [15:0] b);
    begin
      is_bf16_finite = (b[14:7] != 8'hFF);
    end
  endfunction

  function automatic real bf16_to_real(input logic [15:0] b);
    begin
      bf16_to_real = fp32_to_real({b, 16'h0000});
    end
  endfunction

  function automatic logic [15:0] fp32_to_bf16_rne_ref(input logic [31:0] b);
    logic [31:0] r;
    begin
      if (b[30:23] == 8'hFF && b[22:0] != 23'd0) begin
        fp32_to_bf16_rne_ref = 16'h7FC0;
      end else begin
        r = b + 32'h0000_7FFF + {31'd0, b[16]};
        fp32_to_bf16_rne_ref = r[31:16];
      end
    end
  endfunction

  function automatic logic [15:0] real_to_bf16_rne(input real x);
    real ax, norm;
    integer e, m_int, lsb;
    real frac, rem;
    logic s;
    logic [7:0] exp_b;
    begin
      if (x == 0.0) begin
        real_to_bf16_rne = 16'h0000;
      end else begin
        s  = (x < 0.0);
        ax = s ? -x : x;
        e  = 0;
        norm = ax;
        while (norm >= 2.0) begin norm = norm * 0.5; e = e + 1; end
        while (norm < 1.0 && e > -126) begin norm = norm * 2.0; e = e - 1; end
        if (norm < 1.0) begin
          // Subnormal
          frac  = norm * 128.0;
          m_int = $rtoi(frac);
          rem   = frac - $itor(m_int);
          if (rem > 0.5 || (rem == 0.5 && (m_int & 1) == 1)) m_int = m_int + 1;
          if (m_int >= 128) real_to_bf16_rne = {s, 8'd1, 7'd0};
          else              real_to_bf16_rne = {s, 8'd0, m_int[6:0]};
        end else begin
          frac  = (norm - 1.0) * 128.0;
          m_int = $rtoi(frac);
          rem   = frac - $itor(m_int);
          lsb   = m_int & 1;
          if (rem > 0.5 || (rem == 0.5 && lsb == 1)) m_int = m_int + 1;
          if (m_int >= 128) begin m_int = 0; e = e + 1; end
          if (e + 127 >= 255) begin
            real_to_bf16_rne = {s, 8'h7F, 7'h7F}; // clamp max finite
          end else begin
            exp_b = e + 127;
            real_to_bf16_rne = {s, exp_b, m_int[6:0]};
          end
        end
      end
    end
  endfunction

  function automatic real e2m1_to_real(input logic [3:0] nib);
    real mag;
    begin
      case (nib[2:0])
        3'd0: mag = 0.0;
        3'd1: mag = 0.5;
        3'd2: mag = 1.0;
        3'd3: mag = 1.5;
        3'd4: mag = 2.0;
        3'd5: mag = 3.0;
        3'd6: mag = 4.0;
        3'd7: mag = 6.0;
        default: mag = 0.0;
      endcase
      e2m1_to_real = nib[3] ? -mag : mag;
    end
  endfunction

  function automatic real e4m3_to_real(input logic [7:0] b);
    integer e, m;
    real val;
    begin
      e = b[6:3];
      m = b[2:0];
      if (e == 15 && m == 7) begin
        e4m3_to_real = 0.0;
      end else if (e == 0) begin
        val = ($itor(m) / 8.0) * pow2_i(-6);
        e4m3_to_real = b[7] ? -val : val;
      end else begin
        val = (1.0 + $itor(m) / 8.0) * pow2_i(e - 7);
        e4m3_to_real = b[7] ? -val : val;
      end
    end
  endfunction

  function automatic real e8m0_to_real(input logic [7:0] b);
    begin
      e8m0_to_real = pow2_i(b - 127);
    end
  endfunction

  function automatic logic [7:0] round_scale_e8m0_ref(input real amax);
    real a, v;
    integer e, sc;
    begin
      a = (amax < 1.0e-30) ? 1.0e-30 : amax;
      v = a / 448.0;
      e = 0;
      while (v >= 2.0) begin v = v * 0.5; e = e + 1; end
      while (v < 1.0)  begin v = v * 2.0; e = e - 1; end
      if (v > 1.0 + 1.0e-12) e = e + 1;
      sc = e + 127;
      if (sc < 0) sc = 0;
      if (sc > 254) sc = 254;
      round_scale_e8m0_ref = sc[7:0];
    end
  endfunction

  function automatic logic [7:0] real_to_e4m3_rne_ref(input real x, input logic neg_zero_sign);
    real a, q, d, norm, frac, rem;
    integer f, m_int, e;
    logic s;
    logic [3:0] exp4;
    begin
      s = (x < 0.0) || ((x == 0.0) && neg_zero_sign);
      a = (x < 0.0) ? -x : x;
      if (a >= 448.0) begin
        real_to_e4m3_rne_ref = {s, 7'h7E};
      end else if (a < 0.015625) begin
        q = a * 512.0;
        f = $rtoi(q);
        d = q - $itor(f);
        if (d > 0.5 || (d == 0.5 && (f & 1) == 1)) m_int = f + 1;
        else                                      m_int = f;
        real_to_e4m3_rne_ref = {s, m_int[6:0]};
      end else begin
        e = 0;
        norm = a;
        while (norm >= 2.0) begin norm = norm * 0.5; e = e + 1; end
        while (norm < 1.0)  begin norm = norm * 2.0; e = e - 1; end
        frac  = (norm - 1.0) * 8.0;
        m_int = $rtoi(frac);
        rem   = frac - $itor(m_int);
        if (rem > 0.5 || (rem == 0.5 && (m_int & 1) == 1)) m_int = m_int + 1;
        if (m_int >= 8) begin m_int = 0; e = e + 1; end
        exp4 = e + 7;
        real_to_e4m3_rne_ref = {s, exp4, m_int[2:0]};
      end
    end
  endfunction

  // Deterministic PRNG (XorShift64*)
  logic [63:0] rng_state;
  function automatic logic [31:0] next_rand();
    logic [63:0] x;
    begin
      x = rng_state;
      x = x ^ (x >> 12);
      x = x ^ (x << 25);
      x = x ^ (x >> 27);
      rng_state = x;
      next_rand = (x * 64'h2545F4914F6CDD1D) >> 32;
    end
  endfunction

  function automatic real rand_uniform(input real lo, input real hi);
    logic [31:0] r;
    real u;
    begin
      r = next_rand();
      u = $itor(r[23:0]) / 16777216.0;
      rand_uniform = lo + u * (hi - lo);
    end
  endfunction

  function automatic logic [7:0] rand_finite_e4m3();
    logic [31:0] r;
    logic [7:0] b;
    begin
      r = next_rand();
      b = r[7:0];
      if (b[6:3] == 4'hF && b[2:0] == 3'h7) b[2:0] = 3'h6;
      rand_finite_e4m3 = b;
    end
  endfunction

  // Compute exact dot-32 reference in double precision
  function automatic real ref_dot32(
    input mxu_mode_e    mode,
    input logic [511:0] act_blk,
    input logic [511:0] wgt_blk
  );
    integer k;
    real acc, sa, sw;
    begin
      acc = 0.0;
      if (mode == MXU_MODE_MXFP4_X_FP8) begin
        sa = e8m0_to_real(act_blk[263:256]);
        sw = e8m0_to_real(wgt_blk[135:128]);
        for (k = 0; k < 32; k = k + 1) begin
          acc = acc + e4m3_to_real(act_blk[k*8 +: 8]) * e2m1_to_real(wgt_blk[k*4 +: 4]);
        end
        ref_dot32 = acc * sa * sw;
      end else if (mode == MXU_MODE_FP8_X_FP8) begin
        sa = e8m0_to_real(act_blk[263:256]);
        sw = e8m0_to_real(wgt_blk[263:256]);
        for (k = 0; k < 32; k = k + 1) begin
          acc = acc + e4m3_to_real(act_blk[k*8 +: 8]) * e4m3_to_real(wgt_blk[k*8 +: 8]);
        end
        ref_dot32 = acc * sa * sw;
      end else begin
        for (k = 0; k < 32; k = k + 1) begin
          acc = acc + bf16_to_real(act_blk[k*16 +: 16]) * bf16_to_real(wgt_blk[k*16 +: 16]);
        end
        ref_dot32 = acc;
      end
    end
  endfunction

  // ===========================================================================
  // Accuracy Accumulator Helper Variables
  // ===========================================================================
  real m_dot, m_na, m_nb, m_diff2;
  integer m_nonfinite;

  task automatic metric_reset();
    begin
      m_dot       = 0.0;
      m_na        = 0.0;
      m_nb        = 0.0;
      m_diff2     = 0.0;
      m_nonfinite = 0;
    end
  endtask

  task automatic metric_push(input real exp_v, input real act_v, input logic act_finite);
    begin
      if (!act_finite) begin
        m_nonfinite = m_nonfinite + 1;
      end else begin
        m_dot   = m_dot   + exp_v * act_v;
        m_na    = m_na    + exp_v * exp_v;
        m_nb    = m_nb    + act_v * act_v;
        m_diff2 = m_diff2 + (exp_v - act_v) * (exp_v - act_v);
      end
    end
  endtask

  task automatic metric_report(
    input string label,
    input real   min_cos,
    input real   max_rel_l2
  );
    real cos_sim, rel_l2, denom;
    begin
      if (m_na == 0.0 && m_nb == 0.0) begin
        cos_sim = 1.0;
        rel_l2  = 0.0;
      end else begin
        denom   = $sqrt(m_na) * $sqrt(m_nb);
        if (denom < 1.0e-30) denom = 1.0e-30;
        cos_sim = m_dot / denom;
        rel_l2  = (m_na == 0.0) ? $sqrt(m_diff2) : $sqrt(m_diff2 / m_na);
      end
      $display("[METRIC] %-28s | cos_sim = %0.7f | rel_l2 = %0.6e | non_finite = %0d",
               label, cos_sim, rel_l2, m_nonfinite);
      if (m_nonfinite != 0 || cos_sim < min_cos || rel_l2 > max_rel_l2) begin
        $display("[FAIL] %s failed spec threshold (min_cos=%0.5f, max_rel_l2=%0.3e)",
                 label, min_cos, max_rel_l2);
        err_cnt = err_cnt + 1;
      end
    end
  endtask

  // ===========================================================================
  // Helper: Run a Single Quantizer Block & Check Bit-Exactness
  // ===========================================================================
  task automatic run_quant_single(
    input  logic [511:0]  blk_in,
    output logic [263:0]  blk_out,
    input  logic          check_bitexact
  );
    integer k;
    real amax, v, sc_r, dq;
    logic [7:0] exp_sc, exp_q;
    begin
      @(negedge clk);
      q_in_valid  = 1'b1;
      q_in_block  = blk_in;
      q_out_ready = 1'b1;
      @(posedge clk);
      while (!q_in_ready) @(posedge clk);
      @(negedge clk);
      q_in_valid = 1'b0;

      while (!q_out_valid) @(posedge clk);
      blk_out = q_out_block;

      if (check_bitexact) begin
        amax = 0.0;
        for (k = 0; k < 32; k = k + 1) begin
          v = bf16_to_real(blk_in[k*16 +: 16]);
          if (v < 0.0) v = -v;
          if (v > amax) amax = v;
        end
        exp_sc = round_scale_e8m0_ref(amax);
        if (blk_out[263:256] !== exp_sc) begin
          $display("[FAIL] quant scale mismatch: got 0x%02x expected 0x%02x (amax=%e)",
                   blk_out[263:256], exp_sc, amax);
          err_cnt = err_cnt + 1;
        end
        sc_r = e8m0_to_real(exp_sc);
        for (k = 0; k < 32; k = k + 1) begin
          v = bf16_to_real(blk_in[k*16 +: 16]);
          exp_q = real_to_e4m3_rne_ref(v / sc_r, blk_in[k*16 + 15]);
          if (blk_out[k*8 +: 8] !== exp_q) begin
            $display("[FAIL] quant lane %0d mismatch: bf16=0x%04x sc=%0d got 0x%02x exp 0x%02x",
                     k, blk_in[k*16 +: 16], exp_sc, blk_out[k*8 +: 8], exp_q);
            err_cnt = err_cnt + 1;
          end
          dq = e4m3_to_real(blk_out[k*8 +: 8]) * sc_r;
          metric_push(v, dq, 1'b1);
        end
      end
    end
  endtask

  // ===========================================================================
  // Helper: Batch-Stream Transactions Through gc_mxu With Optional Random Stalls
  // ===========================================================================
  localparam int MAX_BATCH = 256;
  mxu_mode_e     tx_mode    [0:MAX_BATCH-1];
  logic          tx_clear   [0:MAX_BATCH-1];
  logic [511:0]  tx_act     [0:MAX_BATCH-1];
  logic [511:0]  tx_wgt     [0:MAX_BATCH-1];
  logic [3:0]    tx_m       [0:MAX_BATCH-1];
  logic [4:0]    tx_n       [0:MAX_BATCH-1];
  real           exp_acc_r  [0:MAX_BATCH-1];

  real           gold_rf    [0:MAX_M-1][0:31];
  real           dut_rf     [0:MAX_M-1][0:31];

  task automatic run_mxu_batch(
    input integer count,
    input logic   enable_rand_stalls,
    input logic   enable_in_bubbles,
    input string  metric_label,
    input real    min_cos,
    input real    max_rel_l2
  );
    integer sent, recvd, cyc;
    real    dot_r, got_f32_r, got_bf16_r;
    bf16_t  exp_bf16;
    logic   want_send;
    begin
      metric_reset();
      // Precompute golden running accumulator sequence
      for (sent = 0; sent < count; sent = sent + 1) begin
        dot_r = ref_dot32(tx_mode[sent], tx_act[sent], tx_wgt[sent]);
        if (tx_clear[sent]) begin
          gold_rf[tx_m[sent]][tx_n[sent]] = dot_r;
        end else begin
          gold_rf[tx_m[sent]][tx_n[sent]] = gold_rf[tx_m[sent]][tx_n[sent]] + dot_r;
        end
        exp_acc_r[sent] = gold_rf[tx_m[sent]][tx_n[sent]];
      end

      sent  = 0;
      recvd = 0;
      cyc   = 0;

      while (recvd < count) begin
        @(negedge clk);
        // Drive input
        want_send = (sent < count) && (!enable_in_bubbles || ((next_rand() & 32'd3) != 32'd0));
        if (want_send) begin
          mxu_in_valid  = 1'b1;
          mxu_mode      = tx_mode[sent];
          mxu_acc_clear = tx_clear[sent];
          mxu_act_block = tx_act[sent];
          mxu_wgt_block = tx_wgt[sent];
          mxu_m_idx     = tx_m[sent];
          mxu_n_idx     = tx_n[sent];
        end else begin
          mxu_in_valid  = 1'b0;
        end

        // Drive output ready (randomized stalls including multi-cycle bursts)
        if (enable_rand_stalls) begin
          if ((cyc % 19) >= 12 && (cyc % 19) <= 16) begin
            mxu_out_ready = 1'b0; // 5-cycle stall burst
          end else begin
            mxu_out_ready = ((next_rand() & 32'd1) == 32'd1);
          end
        end else begin
          mxu_out_ready = 1'b1;
        end

        @(posedge clk);
        if (mxu_in_valid && mxu_in_ready) begin
          sent = sent + 1;
        end
        if (mxu_out_valid && mxu_out_ready) begin
          if (mxu_out_m_idx !== tx_m[recvd] || mxu_out_n_idx !== tx_n[recvd]) begin
            $display("[FAIL] %s beat %0d idx mismatch: got (%0d,%0d) exp (%0d,%0d)",
                     metric_label, recvd, mxu_out_m_idx, mxu_out_n_idx, tx_m[recvd], tx_n[recvd]);
            err_cnt = err_cnt + 1;
          end
          if (!is_fp32_finite(mxu_acc_fp32) || !is_bf16_finite(mxu_acc_bf16)) begin
            $display("[FAIL] %s beat %0d non-finite output fp32=0x%08x bf16=0x%04x",
                     metric_label, recvd, mxu_acc_fp32, mxu_acc_bf16);
            err_cnt = err_cnt + 1;
          end
          exp_bf16 = fp32_to_bf16_rne_ref(mxu_acc_fp32);
          if (mxu_acc_bf16 !== exp_bf16) begin
            $display("[FAIL] %s beat %0d RNE bf16 mismatch: fp32=0x%08x got 0x%04x exp 0x%04x",
                     metric_label, recvd, mxu_acc_fp32, mxu_acc_bf16, exp_bf16);
            err_cnt = err_cnt + 1;
          end

          got_f32_r  = fp32_to_real(mxu_acc_fp32);
          got_bf16_r = bf16_to_real(mxu_acc_bf16);
          dut_rf[mxu_out_m_idx][mxu_out_n_idx] = got_f32_r;
          metric_push(exp_acc_r[recvd], got_f32_r, is_fp32_finite(mxu_acc_fp32));
          recvd = recvd + 1;
        end

        cyc = cyc + 1;
        if (cyc > 20000) begin
          $display("[FAIL] %s timeout (sent=%0d recvd=%0d/%0d)", metric_label, sent, recvd, count);
          err_cnt = err_cnt + 1;
          $fatal(1, "Simulation timeout");
        end
      end

      @(negedge clk);
      mxu_in_valid  = 1'b0;
      mxu_out_ready = 1'b1;
      metric_report(metric_label, min_cos, max_rel_l2);
    end
  endtask

  // ===========================================================================
  // Main Test Sequence
  // ===========================================================================
  integer t, k, idx, r_i, c_i, q_sent, q_recvd, q_cyc;
  logic [511:0]  bf_blk;
  logic [263:0]  fp8_blk;
  logic [263:0]  q_exp_fifo [0:63];
  logic [511:0]  q_in_fifo  [0:63];
  logic [511:0]  act_tmp, wgt_tmp;
  real           v_r, a_r, w_r, sc_r, exact_fp8_dot, unquant_dot;

  initial begin
    err_cnt       = 0;
    rng_state     = 64'h9E3779B97F4A7C15;
    rst_n         = 1'b0;
    mxu_mode      = MXU_MODE_MXFP4_X_FP8;
    mxu_acc_clear = 1'b0;
    mxu_in_valid  = 1'b0;
    mxu_act_block = 512'd0;
    mxu_wgt_block = 512'd0;
    mxu_m_idx     = 4'd0;
    mxu_n_idx     = 5'd0;
    mxu_out_ready = 1'b1;

    q_in_valid    = 1'b0;
    q_in_block    = 512'd0;
    q_out_ready   = 1'b1;

    for (r_i = 0; r_i < MAX_M; r_i = r_i + 1)
      for (c_i = 0; c_i < 32; c_i = c_i + 1)
        gold_rf[r_i][c_i] = 0.0;

    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    $display("=======================================================================");
    $display(" gc_mxu & gc_quant_fp8_b32 Verification Suite");
    $display("=======================================================================");

    // -------------------------------------------------------------------------
    // TEST 1: gc_quant_fp8_b32 Edge Cases + 64-Block Randomized Stream w/ Stalls
    // -------------------------------------------------------------------------
    $display("--- Test 1: gc_quant_fp8_b32 Edge Cases & Backpressure Stream ---");
    metric_reset();

    // 1a. All zeros (+0 and -0)
    for (k = 0; k < 32; k = k + 1) bf_blk[k*16 +: 16] = (k[0] ? 16'h8000 : 16'h0000);
    run_quant_single(bf_blk, fp8_blk, 1'b1);
    if (fp8_blk[263:256] !== 8'd19) begin
      $display("[FAIL] zero block scale expected 19, got %0d", fp8_blk[263:256]);
      err_cnt = err_cnt + 1;
    end

    // 1b. Exact saturation & boundary values (+/-448.0, 1.75, -1.75, subnormal)
    for (k = 0; k < 32; k = k + 1) begin
      case (k % 8)
        0: bf_blk[k*16 +: 16] = 16'h43E0; // +448.0
        1: bf_blk[k*16 +: 16] = 16'hC3E0; // -448.0
        2: bf_blk[k*16 +: 16] = 16'h3FE0; // +1.75
        3: bf_blk[k*16 +: 16] = 16'hBFE0; // -1.75
        4: bf_blk[k*16 +: 16] = 16'h3C80; // +0.015625
        5: bf_blk[k*16 +: 16] = 16'h3B00; // +0.001953125
        6: bf_blk[k*16 +: 16] = 16'h0001; // BF16 smallest subnormal
        default: bf_blk[k*16 +: 16] = 16'h0000;
      endcase
    end
    run_quant_single(bf_blk, fp8_blk, 1'b1);

    // 1c. 40x Outlier Stress Block (1 outlier = 40.0, 31 lanes in [-1, +1])
    for (k = 0; k < 32; k = k + 1) begin
      if (k == 7) bf_blk[k*16 +: 16] = real_to_bf16_rne(40.0);
      else        bf_blk[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-1.0, 1.0));
    end
    run_quant_single(bf_blk, fp8_blk, 1'b1);

    // 1d. 64 Randomized BF16 Blocks streamed continuously with randomized out_ready_i stalls
    for (t = 0; t < 64; t = t + 1) begin
      real amax_t;
      logic [7:0] sc_t;
      amax_t = 0.0;
      for (k = 0; k < 32; k = k + 1) begin
        if (t < 16)      v_r = rand_uniform(-2.0, 2.0);
        else if (t < 32) v_r = rand_uniform(-500.0, 500.0);
        else if (t < 48) v_r = rand_uniform(-0.05, 0.05);
        else             v_r = rand_uniform(-30.0, 30.0);
        q_in_fifo[t][k*16 +: 16] = real_to_bf16_rne(v_r);
        v_r = bf16_to_real(q_in_fifo[t][k*16 +: 16]);
        if (v_r < 0.0) v_r = -v_r;
        if (v_r > amax_t) amax_t = v_r;
      end
      sc_t = round_scale_e8m0_ref(amax_t);
      q_exp_fifo[t][263:256] = sc_t;
      sc_r = e8m0_to_real(sc_t);
      for (k = 0; k < 32; k = k + 1) begin
        v_r = bf16_to_real(q_in_fifo[t][k*16 +: 16]);
        q_exp_fifo[t][k*8 +: 8] = real_to_e4m3_rne_ref(v_r / sc_r, q_in_fifo[t][k*16 + 15]);
      end
    end

    q_sent  = 0;
    q_recvd = 0;
    q_cyc   = 0;
    while (q_recvd < 64) begin
      @(negedge clk);
      q_in_valid  = (q_sent < 64) && ((next_rand() & 32'd3) != 32'd0);
      q_in_block  = (q_sent < 64) ? q_in_fifo[q_sent] : 512'd0;
      q_out_ready = ((next_rand() & 32'd1) == 32'd1);
      @(posedge clk);
      if (q_in_valid && q_in_ready) q_sent = q_sent + 1;
      if (q_out_valid && q_out_ready) begin
        if (q_out_block !== q_exp_fifo[q_recvd]) begin
          $display("[FAIL] quant stream block %0d bit-mismatch! sc got=%0d exp=%0d",
                   q_recvd, q_out_block[263:256], q_exp_fifo[q_recvd][263:256]);
          err_cnt = err_cnt + 1;
        end
        sc_r = e8m0_to_real(q_out_block[263:256]);
        for (k = 0; k < 32; k = k + 1) begin
          v_r = bf16_to_real(q_in_fifo[q_recvd][k*16 +: 16]);
          metric_push(v_r, e4m3_to_real(q_out_block[k*8 +: 8]) * sc_r, 1'b1);
        end
        q_recvd = q_recvd + 1;
      end
      q_cyc = q_cyc + 1;
      if (q_cyc > 5000) $fatal(1, "Quantizer stream timeout");
    end
    @(negedge clk);
    q_in_valid  = 1'b0;
    q_out_ready = 1'b1;
    metric_report("quant_fp8_b32 roundtrip", 0.9995, 2.5e-2);

    // -------------------------------------------------------------------------
    // TEST 2: gc_mxu Mode 0 (MXFP4 x FP8) — Edge Cases + Multi-K Accumulation
    // -------------------------------------------------------------------------
    $display("--- Test 2: gc_mxu MXFP4 x FP8 (Edge Cases + Multi-K K=128) ---");
    idx = 0;
    // 2a. All-zero block
    tx_mode[idx]  = MXU_MODE_MXFP4_X_FP8;
    tx_clear[idx] = 1'b1;
    tx_m[idx]     = 4'd0; tx_n[idx] = 5'd0;
    tx_act[idx]   = {248'd0, 8'd127, 256'd0};
    tx_wgt[idx]   = {376'd0, 8'd127, 128'd0};
    idx = idx + 1;

    // 2b. Max positive saturation (32 lanes x 448.0 x 6.0 = 86016.0)
    act_tmp = 512'd0; wgt_tmp = 512'd0;
    act_tmp[263:256] = 8'd129; // x4
    wgt_tmp[135:128] = 8'd128; // x2
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*8 +: 8] = 8'h7E; // +448.0
      wgt_tmp[k*4 +: 4] = 4'h7;  // +6.0
    end
    tx_mode[idx] = MXU_MODE_MXFP4_X_FP8; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd1; tx_n[idx] = 5'd1;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 2c. Exact cancellation (16 positive lanes + 16 equal negative lanes -> 0.0)
    act_tmp = 512'd0; wgt_tmp = 512'd0;
    act_tmp[263:256] = 8'd127;
    wgt_tmp[135:128] = 8'd127;
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*8 +: 8] = 8'h38; // +1.0
      wgt_tmp[k*4 +: 4] = (k < 16) ? 4'h7 : 4'hF; // +6.0 / -6.0
    end
    tx_mode[idx] = MXU_MODE_MXFP4_X_FP8; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd2; tx_n[idx] = 5'd2;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 2d. All negative product sum (wgt = -6.0, act = +subnormals & normals)
    act_tmp = 512'd0; wgt_tmp = 512'd0;
    act_tmp[263:256] = 8'd124;
    wgt_tmp[135:128] = 8'd126;
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*8 +: 8] = (k < 8) ? (8'h01 + k[7:0]) : 8'h48; // subnormals + 4.0
      wgt_tmp[k*4 +: 4] = 4'hF; // -6.0
    end
    tx_mode[idx] = MXU_MODE_MXFP4_X_FP8; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd3; tx_n[idx] = 5'd3;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 2e. Multi-K accumulation (K=128 -> 4 consecutive K-blocks per output) across 16 outputs
    //     Back-to-back writes to same (m, n) verify zero-hazard RAW forwarding!
    for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
      for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
        for (t = 0; t < 4; t = t + 1) begin
          act_tmp = 512'd0; wgt_tmp = 512'd0;
          act_tmp[263:256] = 8'd120 + (next_rand() % 16);
          wgt_tmp[135:128] = 8'd120 + (next_rand() % 16);
          for (k = 0; k < 32; k = k + 1) begin
            act_tmp[k*8 +: 8] = rand_finite_e4m3();
            wgt_tmp[k*4 +: 4] = next_rand() & 4'hF;
          end
          tx_mode[idx]  = MXU_MODE_MXFP4_X_FP8;
          tx_clear[idx] = (t == 0);
          tx_m[idx]     = r_i[3:0];
          tx_n[idx]     = c_i[4:0];
          tx_act[idx]   = act_tmp;
          tx_wgt[idx]   = wgt_tmp;
          idx = idx + 1;
        end
      end
    end

    run_mxu_batch(idx, 1'b0, 1'b0, "MXU MXFP4xFP8 (K=128+edge)", 0.99999, 1.0e-4);

    // -------------------------------------------------------------------------
    // TEST 3: gc_mxu Mode 1 (FP8 x FP8) — Edge Cases + Quantized E2E Multi-K
    // -------------------------------------------------------------------------
    $display("--- Test 3: gc_mxu FP8 x FP8 (Edge Cases + Quantizer-to-MXU K=128) ---");
    idx = 0;

    // 3a. Max saturation (32 * 448 * 448 = 6,422,528)
    act_tmp = 512'd0; wgt_tmp = 512'd0;
    act_tmp[263:256] = 8'd127;
    wgt_tmp[263:256] = 8'd127;
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*8 +: 8] = 8'h7E;
      wgt_tmp[k*8 +: 8] = 8'h7E;
    end
    tx_mode[idx] = MXU_MODE_FP8_X_FP8; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd4; tx_n[idx] = 5'd4;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 3b. Negative max saturation (-6,422,528)
    for (k = 0; k < 32; k = k + 1) wgt_tmp[k*8 +: 8] = 8'hFE; // -448.0
    tx_mode[idx] = MXU_MODE_FP8_X_FP8; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd5; tx_n[idx] = 5'd5;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 3c. Quantizer -> MXU E2E Multi-K (quantize BF16 act & wgt via DUT gc_quant_fp8_b32!)
    //     Record both exact quantized-FP8 reference AND unquantized BF16 reference!
    begin : test3_e2e
      real unquant_ref [0:15];
      real e2e_dot, e2e_na, e2e_nb, e2e_diff2, e2e_cos, e2e_l2, e2e_denom;
      real bf16_acc_r;
      for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
        for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
          unquant_ref[r_i*4 + c_i] = 0.0;
          for (t = 0; t < 4; t = t + 1) begin
            logic [511:0] a_bf, w_bf;
            logic [263:0] a_fp8, w_fp8;
            for (k = 0; k < 32; k = k + 1) begin
              a_bf[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-4.0, 4.0));
              w_bf[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-4.0, 4.0));
              unquant_ref[r_i*4 + c_i] = unquant_ref[r_i*4 + c_i] +
                bf16_to_real(a_bf[k*16 +: 16]) * bf16_to_real(w_bf[k*16 +: 16]);
            end
            run_quant_single(a_bf, a_fp8, 1'b0);
            run_quant_single(w_bf, w_fp8, 1'b0);
            tx_mode[idx]  = MXU_MODE_FP8_X_FP8;
            tx_clear[idx] = (t == 0);
            tx_m[idx]     = r_i[3:0] + 4'd8;
            tx_n[idx]     = c_i[4:0] + 5'd16;
            tx_act[idx]   = {248'd0, a_fp8};
            tx_wgt[idx]   = {248'd0, w_fp8};
            idx = idx + 1;
          end
        end
      end

      run_mxu_batch(idx, 1'b0, 1'b0, "MXU FP8xFP8 (Quant->MXU)", 0.99999, 1.0e-4);

      // Compare final K=128 quantized FP8xFP8 outputs against unquantized BF16 reference
      e2e_dot = 0.0; e2e_na = 0.0; e2e_nb = 0.0; e2e_diff2 = 0.0;
      for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
        for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
          bf16_acc_r = dut_rf[r_i + 8][c_i + 16];
          e2e_dot   = e2e_dot   + unquant_ref[r_i*4 + c_i] * bf16_acc_r;
          e2e_na    = e2e_na    + unquant_ref[r_i*4 + c_i] * unquant_ref[r_i*4 + c_i];
          e2e_nb    = e2e_nb    + bf16_acc_r * bf16_acc_r;
          e2e_diff2 = e2e_diff2 + (unquant_ref[r_i*4 + c_i] - bf16_acc_r) * (unquant_ref[r_i*4 + c_i] - bf16_acc_r);
        end
      end
      e2e_denom = $sqrt(e2e_na) * $sqrt(e2e_nb);
      e2e_cos   = e2e_dot / e2e_denom;
      e2e_l2    = $sqrt(e2e_diff2 / e2e_na);
      $display("[METRIC] %-28s | cos_sim = %0.7f | rel_l2 = %0.6e | non_finite = 0",
               "E2E Quant+FP8 vs BF16 Ref", e2e_cos, e2e_l2);
      // Theoretical double-E4M3 quantization noise is ~sqrt(2)*2.4% (~3.4-5.5% rel L2, cos > 0.995)
      if (e2e_cos < 0.995 || e2e_l2 > 6.5e-2) begin
        $display("[FAIL] E2E Quant+FP8 vs BF16 Ref failed double-FP8 sanity threshold");
        err_cnt = err_cnt + 1;
      end
    end

    // -------------------------------------------------------------------------
    // TEST 4: gc_mxu Mode 2 (BF16 x BF16) — Multi-K & Edge Cases
    // -------------------------------------------------------------------------
    $display("--- Test 4: gc_mxu BF16 x BF16 (Multi-K K=128 + Edge Cases) ---");
    idx = 0;

    // 4a. Zero & signed-zero cancellation
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*16 +: 16] = (k < 16) ? 16'h3F80 : 16'hBF80; // +1.0 / -1.0
      wgt_tmp[k*16 +: 16] = 16'h4040; // +3.0
    end
    tx_mode[idx] = MXU_MODE_BF16_X_BF16; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd0; tx_n[idx] = 5'd31;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 4b. Subnormal BF16 products
    for (k = 0; k < 32; k = k + 1) begin
      act_tmp[k*16 +: 16] = 16'h0040; // subnormal 2^-127
      wgt_tmp[k*16 +: 16] = 16'h4480; // 1024.0
    end
    tx_mode[idx] = MXU_MODE_BF16_X_BF16; tx_clear[idx] = 1'b1; tx_m[idx] = 4'd1; tx_n[idx] = 5'd31;
    tx_act[idx]  = act_tmp; tx_wgt[idx] = wgt_tmp;
    idx = idx + 1;

    // 4c. Multi-K (K=128) across 16 outputs with mixed ranges & negatives
    for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
      for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
        for (t = 0; t < 4; t = t + 1) begin
          for (k = 0; k < 32; k = k + 1) begin
            act_tmp[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-16.0, 16.0));
            wgt_tmp[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-8.0, 8.0));
          end
          tx_mode[idx]  = MXU_MODE_BF16_X_BF16;
          tx_clear[idx] = (t == 0);
          tx_m[idx]     = r_i[3:0] + 4'd12;
          tx_n[idx]     = c_i[4:0] + 5'd24;
          tx_act[idx]   = act_tmp;
          tx_wgt[idx]   = wgt_tmp;
          idx = idx + 1;
        end
      end
    end

    run_mxu_batch(idx, 1'b0, 1'b0, "MXU BF16xBF16 (K=128+edge)", 0.99999, 1.0e-4);

    // -------------------------------------------------------------------------
    // TEST 5: Heavy Mixed-Mode + Randomized Backpressure Stalls + Input Bubbles
    // -------------------------------------------------------------------------
    $display("--- Test 5: Mixed-Mode Stress w/ Randomized out_ready_i Stalls ---");
    idx = 0;
    for (t = 0; t < 128; t = t + 1) begin
      integer m_sel;
      m_sel = t % 3;
      tx_clear[idx] = ((t % 4) == 0);
      tx_m[idx]     = (t / 4) % MAX_M;
      tx_n[idx]     = (t / 4) % 32;

      if (m_sel == 0) begin
        tx_mode[idx] = MXU_MODE_MXFP4_X_FP8;
        act_tmp = 512'd0; wgt_tmp = 512'd0;
        act_tmp[263:256] = 8'd124 + (next_rand() % 8);
        wgt_tmp[135:128] = 8'd124 + (next_rand() % 8);
        for (k = 0; k < 32; k = k + 1) begin
          act_tmp[k*8 +: 8] = rand_finite_e4m3();
          wgt_tmp[k*4 +: 4] = next_rand() & 4'hF;
        end
      end else if (m_sel == 1) begin
        tx_mode[idx] = MXU_MODE_FP8_X_FP8;
        act_tmp = 512'd0; wgt_tmp = 512'd0;
        act_tmp[263:256] = 8'd123 + (next_rand() % 8);
        wgt_tmp[263:256] = 8'd123 + (next_rand() % 8);
        for (k = 0; k < 32; k = k + 1) begin
          act_tmp[k*8 +: 8] = rand_finite_e4m3();
          wgt_tmp[k*8 +: 8] = rand_finite_e4m3();
        end
      end else begin
        tx_mode[idx] = MXU_MODE_BF16_X_BF16;
        for (k = 0; k < 32; k = k + 1) begin
          act_tmp[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-10.0, 10.0));
          wgt_tmp[k*16 +: 16] = real_to_bf16_rne(rand_uniform(-10.0, 10.0));
        end
      end
      tx_act[idx] = act_tmp;
      tx_wgt[idx] = wgt_tmp;
      idx = idx + 1;
    end

    run_mxu_batch(idx, 1'b1, 1'b1, "MXU Mixed-Mode + Stalls", 0.99999, 1.0e-4);

    // -------------------------------------------------------------------------
    // Summary
    // -------------------------------------------------------------------------
    $display("=======================================================================");
    if (err_cnt == 0) begin
      $display("[PASS] ALL gc_mxu & gc_quant_fp8_b32 TESTS PASSED (0 errors)!");
    end else begin
      $display("[FAIL] %0d ERRORS DETECTED!", err_cnt);
      $fatal(1, "Testbench failed with %0d errors", err_cnt);
    end
    $display("=======================================================================");
    $finish;
  end

endmodule
