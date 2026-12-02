// SPDX-License-Identifier: Apache-2.0
// tb_gc_attn_kv.sv — Comprehensive self-checking testbench for gc_attn_kv:
//   1. KV-FP4 pack -> unpack (KV_FP4_GRP32_E8M0 & KV_FP4_GRP16_E4M3, 0 ULP unpack exactness)
//   2. ReLU Sparse Indexer + Streaming Top-K (negative dot clipping, ties, back-to-back)
//   3. Online Softmax with Learned Sink (causal MLA) & Dense ViT SDPA (vs exact real math)

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_attn_kv;
  import gc_pkg::*;

  localparam int unsigned HEAD_DIM = 32;
  localparam int unsigned IDX_TOPK = 4;

  logic                        clk;
  logic                        rst_n;
  kv_fp4_mode_e                kv_mode_i;
  logic                        vit_dense_mode_i;
  fp32_t                       attn_sink_i;

  logic                        kv_pack_valid_i;
  logic                        kv_pack_ready_o;
  block32_bf16_t               kv_bf16_in_i;
  logic                        kv_pack_out_valid_o;
  block32_fp4_t                kv_fp4_out_o;

  logic                        kv_unpack_valid_i;
  logic                        kv_unpack_ready_o;
  block32_fp4_t                kv_fp4_in_i;
  logic                        kv_unpack_out_valid_o;
  block32_bf16_t               kv_bf16_out_o;

  logic                        idx_valid_i;
  logic                        idx_ready_o;
  logic                        idx_first_i;
  logic                        idx_last_i;
  fp32_t                       idx_raw_dot_i;
  fp32_t                       idx_head_weight_i;
  logic [15:0]                 idx_block_id_i;
  logic                        topk_valid_o;
  logic [IDX_TOPK-1:0][15:0]   topk_block_ids_o;

  logic                        smax_valid_i;
  logic                        smax_ready_o;
  logic                        smax_first_i;
  logic                        smax_last_i;
  fp32_t                       smax_logit_i;
  bf16_t                       smax_val_i;
  logic                        smax_out_valid_o;
  bf16_t                       smax_out_bf16_o;

  gc_attn_kv #(
    .HEAD_DIM (HEAD_DIM),
    .IDX_TOPK (IDX_TOPK)
  ) dut (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .kv_mode_i             (kv_mode_i),
    .vit_dense_mode_i      (vit_dense_mode_i),
    .attn_sink_i           (attn_sink_i),
    .kv_pack_valid_i       (kv_pack_valid_i),
    .kv_pack_ready_o       (kv_pack_ready_o),
    .kv_bf16_in_i          (kv_bf16_in_i),
    .kv_pack_out_valid_o   (kv_pack_out_valid_o),
    .kv_fp4_out_o          (kv_fp4_out_o),
    .kv_unpack_valid_i     (kv_unpack_valid_i),
    .kv_unpack_ready_o     (kv_unpack_ready_o),
    .kv_fp4_in_i           (kv_fp4_in_i),
    .kv_unpack_out_valid_o (kv_unpack_out_valid_o),
    .kv_bf16_out_o         (kv_bf16_out_o),
    .idx_valid_i           (idx_valid_i),
    .idx_ready_o           (idx_ready_o),
    .idx_first_i           (idx_first_i),
    .idx_last_i            (idx_last_i),
    .idx_raw_dot_i         (idx_raw_dot_i),
    .idx_head_weight_i     (idx_head_weight_i),
    .idx_block_id_i        (idx_block_id_i),
    .topk_valid_o          (topk_valid_o),
    .topk_block_ids_o      (topk_block_ids_o),
    .smax_valid_i          (smax_valid_i),
    .smax_ready_o          (smax_ready_o),
    .smax_first_i          (smax_first_i),
    .smax_last_i           (smax_last_i),
    .smax_logit_i          (smax_logit_i),
    .smax_val_i            (smax_val_i),
    .smax_out_valid_o      (smax_out_valid_o),
    .smax_out_bf16_o       (smax_out_bf16_o)
  );

  // Clock generation: 10ns period
  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ===========================================================================
  // Real-Math Reference Helpers (Allowed in DV testbench)
  // ===========================================================================
  int n_pass = 0;
  int n_fail = 0;

  function automatic logic [31:0] real_to_fp32(input real x);
    logic [63:0] d;
    logic        s;
    int          e;
    logic [51:0] m;
    int          e32;
    logic [22:0] m32;
    logic        g, r, stk, rup;
    logic [23:0] mr;
    begin
      if (x == 0.0) begin
        real_to_fp32 = 32'h0000_0000;
      end else begin
        d   = $realtobits(x);
        s   = d[63];
        e   = d[62:52];
        m   = d[51:0];
        e32 = e - 1023 + 127;
        m32 = m[51:29];
        g   = m[28];
        r   = m[27];
        stk = |m[26:0];
        rup = g & (r | stk | m32[0]);
        mr  = {1'b0, m32} + {23'd0, rup};
        if (mr[23]) begin
          e32 = e32 + 1;
          m32 = 23'd0;
        end else begin
          m32 = mr[22:0];
        end
        if (e32 <= 0)
          real_to_fp32 = 32'h0000_0000;
        else if (e32 >= 255)
          real_to_fp32 = {s, 8'hFF, 23'd0};
        else
          real_to_fp32 = {s, e32[7:0], m32};
      end
    end
  endfunction

  function automatic real fp32_to_real(input logic [31:0] b);
    logic        s;
    int          e;
    logic [22:0] m;
    logic [63:0] d;
    int          e64;
    begin
      s = b[31];
      e = b[30:23];
      m = b[22:0];
      if (e == 0) begin
        fp32_to_real = 0.0;
      end else if (e == 255) begin
        d            = {s, 11'h7FF, m, 29'd0};
        fp32_to_real = $bitstoreal(d);
      end else begin
        e64          = e - 127 + 1023;
        d            = {s, e64[10:0], m, 29'd0};
        fp32_to_real = $bitstoreal(d);
      end
    end
  endfunction

  function automatic logic [15:0] real_to_bf16_rne(input real x);
    logic [31:0] f;
    logic [31:0] r;
    begin
      f = real_to_fp32(x);
      r = f + 32'h0000_7FFF + {31'd0, f[16]};
      real_to_bf16_rne = r[31:16];
    end
  endfunction

  function automatic real bf16_to_real(input logic [15:0] b);
    begin
      bf16_to_real = fp32_to_real({b, 16'h0000});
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
      endcase
      e2m1_to_real = nib[3] ? -mag : mag;
    end
  endfunction

  function automatic real e4m3_to_real(input logic [7:0] b);
    int  e;
    real m, val;
    begin
      e = b[6:3];
      m = b[2:0];
      if (e == 0)
        val = (m / 8.0) * (2.0 ** (-6));
      else
        val = (1.0 + m / 8.0) * (2.0 ** (e - 7));
      e4m3_to_real = b[7] ? -val : val;
    end
  endfunction

  function automatic real e8m0_to_real(input logic [7:0] b);
    begin
      e8m0_to_real = fp32_to_real({1'b0, b, 23'd0});
    end
  endfunction

  function automatic real rabs(input real x);
    begin
      rabs = (x < 0.0) ? -x : x;
    end
  endfunction

  // Module-scope stimulus arrays (avoids Icarus unpacked task-port limitation)
  real         kv_vec [0:31];
  real         tdots  [0:15];
  real         twgts  [0:15];
  logic [15:0] tids   [0:15];
  logic [15:0] texp   [0:IDX_TOPK-1];
  real         slogits[0:15];
  logic        sninf  [0:15];
  real         svals  [0:15];

  // Helper extractors for packed 2D vectors (clean indexed part-selects in Icarus)
  function automatic logic [3:0] get_fp4_elem(input logic [127:0] elems_flat, input int idx);
    begin
      get_fp4_elem = elems_flat[idx*4 +: 4];
    end
  endfunction

  function automatic logic [15:0] get_bf16_elem(input logic [511:0] blk_flat, input int idx);
    begin
      get_bf16_elem = blk_flat[idx*16 +: 16];
    end
  endfunction

  function automatic logic [15:0] get_topk_id(input logic [IDX_TOPK*16-1:0] ids_flat, input int idx);
    begin
      get_topk_id = ids_flat[idx*16 +: 16];
    end
  endfunction

  // ===========================================================================
  // Task 1: Test KV-FP4 Pack & Unpack Roundtrip + 0-ULP Unpack Exactness
  // ===========================================================================
  task automatic run_kv_fp4_test(
    input string        name,
    input kv_fp4_mode_e mode,
    input real          max_rel_l2
  );
    int            i;
    block32_fp4_t  packed_blk;
    logic [511:0]  in_flat;
    logic [511:0]  unp_flat;
    logic [127:0]  elems_flat;
    logic [3:0]    cur_nib;
    logic [15:0]   cur_unp_bits, cur_in_bits, exp_bf16_bits;
    real           sc_real, exp_unp, got_unp, orig_bf16;
    real           dot_p, norm_a, norm_b, diff_sq, cos_sim, rel_l2;
    int            ulp_err_cnt;
    begin
      kv_mode_i = mode;
      in_flat   = 512'd0;
      for (i = 0; i < 32; i = i + 1) begin
        in_flat[i*16 +: 16] = real_to_bf16_rne(kv_vec[i]);
      end
      kv_bf16_in_i = in_flat;

      // Drive pack (3-stage pipelined)
      @(negedge clk);
      kv_pack_valid_i = 1'b1;
      @(posedge clk);
      #1;
      kv_pack_valid_i = 1'b0;
      begin : wait_pack
        int pw;
        pw = 0;
        while (!kv_pack_out_valid_o && pw < 16) begin
          @(posedge clk);
          #1;
          pw = pw + 1;
        end
      end
      if (!kv_pack_out_valid_o) begin
        $display("[FAIL] %s: kv_pack_out_valid_o did not assert!", name);
        n_fail = n_fail + 1;
        return;
      end
      packed_blk = kv_fp4_out_o;
      elems_flat = packed_blk.elems;

      // Feed packed output directly into unpack
      @(negedge clk);
      kv_fp4_in_i       = packed_blk;
      kv_unpack_valid_i = 1'b1;
      @(posedge clk);
      #1;
      kv_unpack_valid_i = 1'b0;
      if (!kv_unpack_out_valid_o) begin
        $display("[FAIL] %s: kv_unpack_out_valid_o did not assert!", name);
        n_fail = n_fail + 1;
        return;
      end
      unp_flat = kv_bf16_out_o;

      // Verify 0-ULP bit-exact unpack against golden scale * e2m1
      sc_real = (mode == KV_FP4_GRP32_E8M0) ? e8m0_to_real(packed_blk.scale)
                                            : e4m3_to_real(packed_blk.scale);
      ulp_err_cnt = 0;
      dot_p = 0.0; norm_a = 0.0; norm_b = 0.0; diff_sq = 0.0;

      for (i = 0; i < 32; i = i + 1) begin
        cur_nib       = get_fp4_elem(elems_flat, i);
        cur_unp_bits  = get_bf16_elem(unp_flat, i);
        cur_in_bits   = get_bf16_elem(in_flat, i);
        exp_unp       = e2m1_to_real(cur_nib) * sc_real;
        exp_bf16_bits = real_to_bf16_rne(exp_unp);
        // Preserve sign bit of -0.0 when e2m1 is -0.0
        if (exp_bf16_bits[14:0] == 15'd0)
          exp_bf16_bits[15] = cur_nib[3];

        if (cur_unp_bits !== exp_bf16_bits) begin
          $display("[FAIL] %s lane %0d unpack mismatch: got 0x%04x exp 0x%04x (nib=0x%01x sc=0x%02x)",
                   name, i, cur_unp_bits, exp_bf16_bits, cur_nib, packed_blk.scale);
          ulp_err_cnt = ulp_err_cnt + 1;
        end

        orig_bf16 = bf16_to_real(cur_in_bits);
        got_unp   = bf16_to_real(cur_unp_bits);
        dot_p     = dot_p + orig_bf16 * got_unp;
        norm_a    = norm_a + orig_bf16 * orig_bf16;
        norm_b    = norm_b + got_unp * got_unp;
        diff_sq   = diff_sq + (orig_bf16 - got_unp) * (orig_bf16 - got_unp);
      end

      if (norm_a == 0.0 && norm_b == 0.0) begin
        cos_sim = 1.0;
        rel_l2  = 0.0;
      end else begin
        cos_sim = dot_p / ($sqrt(norm_a) * $sqrt(norm_b));
        rel_l2  = $sqrt(diff_sq / norm_a);
      end

      if (ulp_err_cnt == 0 && rel_l2 <= max_rel_l2) begin
        $display("[PASS] %s: scale=0x%02x (%.5g) cos_sim=%.6f rel_l2=%.5f (0 ULP unpack)",
                 name, packed_blk.scale, sc_real, cos_sim, rel_l2);
        n_pass = n_pass + 1;
      end else begin
        $display("[FAIL] %s: ulp_errs=%0d cos_sim=%.6f rel_l2=%.5f (limit %.5f)",
                 name, ulp_err_cnt, cos_sim, rel_l2, max_rel_l2);
        n_fail = n_fail + 1;
      end
    end
  endtask

  // ===========================================================================
  // Task 2: Test ReLU Sparse Indexer + Streaming Top-K Selector
  // ===========================================================================
  task automatic run_topk_test(
    input string name,
    input int    n_items
  );
    int                   i;
    bit                   ok;
    logic [IDX_TOPK*16-1:0] ids_flat;
    logic [15:0]          got_id;
    begin
      for (i = 0; i < n_items; i = i + 1) begin
        @(negedge clk);
        idx_valid_i       = 1'b1;
        idx_first_i       = (i == 0);
        idx_last_i        = (i == n_items - 1);
        idx_raw_dot_i     = real_to_fp32(tdots[i]);
        idx_head_weight_i = real_to_fp32(twgts[i]);
        idx_block_id_i    = tids[i];
        @(posedge clk);
        #1;
      end
      idx_valid_i = 1'b0;
      idx_first_i = 1'b0;
      idx_last_i  = 1'b0;

      // Wait for pipelined Top-K output valid
      begin : wait_topk
        int tw;
        tw = 0;
        while (!topk_valid_o && tw < 16) begin
          @(posedge clk);
          #1;
          tw = tw + 1;
        end
      end

      ids_flat = topk_block_ids_o;
      ok = 1'b1;
      if (!topk_valid_o) begin
        $display("[FAIL] %s: topk_valid_o did not assert on last item!", name);
        ok = 1'b0;
      end
      for (i = 0; i < IDX_TOPK; i = i + 1) begin
        got_id = get_topk_id(ids_flat, i);
        if (got_id !== texp[i]) begin
          $display("[FAIL] %s: topk[%0d] got %0d exp %0d", name, i, got_id, texp[i]);
          ok = 1'b0;
        end
      end

      if (ok) begin
        $display("[PASS] %s: topk=[%0d, %0d, %0d, %0d]", name,
                 get_topk_id(ids_flat, 0), get_topk_id(ids_flat, 1),
                 get_topk_id(ids_flat, 2), get_topk_id(ids_flat, 3));
        n_pass = n_pass + 1;
      end else begin
        n_fail = n_fail + 1;
      end
    end
  endtask

  // ===========================================================================
  // Task 3: Test Online Softmax w/ Learned Sink or ViT Dense Mode
  // ===========================================================================
  task automatic run_softmax_test(
    input string name,
    input logic  dense_mode,
    input real   sink_val,
    input int    n_items,
    input real   abs_tol,
    input real   rel_tol
  );
    int    i;
    real   m_ref, d_ref, acc_ref, exp_out, got_out, abs_err, rel_err;
    real   bf_val;
    logic  has_finite;
    begin
      vit_dense_mode_i = dense_mode;
      attn_sink_i      = real_to_fp32(sink_val);

      // Compute exact double-precision reference
      has_finite = 1'b0;
      m_ref      = -1.0e300;
      if (!dense_mode) begin
        m_ref      = sink_val;
        has_finite = 1'b1;
      end
      for (i = 0; i < n_items; i = i + 1) begin
        if (!sninf[i]) begin
          if (!has_finite || slogits[i] > m_ref) m_ref = slogits[i];
          has_finite = 1'b1;
        end
      end

      d_ref   = dense_mode ? 0.0 : $exp(sink_val - m_ref);
      acc_ref = 0.0;
      for (i = 0; i < n_items; i = i + 1) begin
        if (!sninf[i]) begin
          bf_val  = bf16_to_real(real_to_bf16_rne(svals[i]));
          d_ref   = d_ref + $exp(slogits[i] - m_ref);
          acc_ref = acc_ref + $exp(slogits[i] - m_ref) * bf_val;
        end
      end
      exp_out = (d_ref == 0.0) ? 0.0 : (acc_ref / d_ref);

      // Stream into DUT (respecting smax_ready_o backpressure)
      for (i = 0; i < n_items; i = i + 1) begin
        @(negedge clk);
        while (!smax_ready_o) @(negedge clk);
        smax_valid_i = 1'b1;
        smax_first_i = (i == 0);
        smax_last_i  = (i == n_items - 1);
        smax_logit_i = sninf[i] ? 32'hFF80_0000 : real_to_fp32(slogits[i]);
        smax_val_i   = real_to_bf16_rne(svals[i]);
        @(posedge clk);
        #1;
        smax_valid_i = 1'b0;
      end
      smax_valid_i = 1'b0;
      smax_first_i = 1'b0;
      smax_last_i  = 1'b0;

      begin : wait_smax
        int sw;
        sw = 0;
        while (!smax_out_valid_o && sw < 128) begin
          @(posedge clk);
          #1;
          sw = sw + 1;
        end
      end

      if (!smax_out_valid_o) begin
        $display("[FAIL] %s: smax_out_valid_o did not assert!", name);
        n_fail = n_fail + 1;
        return;
      end

      // Check for NaN/Inf
      if (smax_out_bf16_o.exp == 8'hFF) begin
        $display("[FAIL] %s: spurious NaN/Inf output 0x%04x!", name, smax_out_bf16_o);
        n_fail = n_fail + 1;
        return;
      end

      got_out = bf16_to_real(smax_out_bf16_o);
      abs_err = rabs(got_out - exp_out);
      rel_err = (rabs(exp_out) > 1.0e-6) ? (abs_err / rabs(exp_out)) : abs_err;

      if (abs_err <= abs_tol || rel_err <= rel_tol) begin
        $display("[PASS] %s: got=%.6f (0x%04x) exp=%.6f abs_err=%.2e rel_err=%.2e",
                 name, got_out, smax_out_bf16_o, exp_out, abs_err, rel_err);
        n_pass = n_pass + 1;
      end else begin
        $display("[FAIL] %s: got=%.6f (0x%04x) exp=%.6f abs_err=%.2e rel_err=%.2e",
                 name, got_out, smax_out_bf16_o, exp_out, abs_err, rel_err);
        n_fail = n_fail + 1;
      end
    end
  endtask

  // ===========================================================================
  // Main Test Sequence
  // ===========================================================================
  int k;

  initial begin
    // Default idle inputs
    rst_n             = 1'b0;
    kv_mode_i         = KV_FP4_GRP32_E8M0;
    vit_dense_mode_i  = 1'b0;
    attn_sink_i       = 32'h0000_0000;
    kv_pack_valid_i   = 1'b0;
    kv_bf16_in_i      = '0;
    kv_unpack_valid_i = 1'b0;
    kv_fp4_in_i       = '0;
    idx_valid_i       = 1'b0;
    idx_first_i       = 1'b0;
    idx_last_i        = 1'b0;
    idx_raw_dot_i     = 32'h0000_0000;
    idx_head_weight_i = 32'h0000_0000;
    idx_block_id_i    = 16'd0;
    smax_valid_i      = 1'b0;
    smax_first_i      = 1'b0;
    smax_last_i       = 1'b0;
    smax_logit_i      = 32'h0000_0000;
    smax_val_i        = '0;

    repeat (3) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    $display("=== [1] Testing KV-FP4 Codec (E8M0 & E4M3) ===");

    // 1a. Exact E2M1 grid values scaled by 2.0 -> 0.0 error roundtrip!
    for (k = 0; k < 32; k = k + 1) begin
      case (k % 8)
        0: kv_vec[k] =  0.0;
        1: kv_vec[k] =  1.0;
        2: kv_vec[k] =  2.0;
        3: kv_vec[k] =  3.0;
        4: kv_vec[k] =  4.0;
        5: kv_vec[k] =  6.0;
        6: kv_vec[k] =  8.0;
        7: kv_vec[k] = 12.0;
      endcase
      if (k >= 16) kv_vec[k] = -kv_vec[k];
    end
    run_kv_fp4_test("KV_FP4_E8M0_exact_grid", KV_FP4_GRP32_E8M0, 1.0e-6);
    run_kv_fp4_test("KV_FP4_E4M3_exact_grid", KV_FP4_GRP16_E4M3, 1.0e-6);

    // 1b. Non-power-of-2 amax (= 9.0 -> E4M3 scale=1.5 exact, E8M0 scale=2.0)
    for (k = 0; k < 32; k = k + 1) begin
      kv_vec[k] = ((k - 16) * 0.5625); // spans -9.0 .. +8.4375
    end
    run_kv_fp4_test("KV_FP4_E8M0_ramp_9", KV_FP4_GRP32_E8M0, 0.16);
    run_kv_fp4_test("KV_FP4_E4M3_ramp_9", KV_FP4_GRP16_E4M3, 0.12);

    // 1c. All-zeros stress test (must produce exact 0.0 and no NaN)
    for (k = 0; k < 32; k = k + 1) kv_vec[k] = 0.0;
    run_kv_fp4_test("KV_FP4_E8M0_all_zero", KV_FP4_GRP32_E8M0, 1.0e-6);
    run_kv_fp4_test("KV_FP4_E4M3_all_zero", KV_FP4_GRP16_E4M3, 1.0e-6);

    // 1d. Subnormal E4M3 tiny scale stress test (amax = 0.03)
    for (k = 0; k < 32; k = k + 1) begin
      kv_vec[k] = ((k % 2 == 0) ? 1.0 : -1.0) * (0.03 * (k + 1) / 32.0);
    end
    run_kv_fp4_test("KV_FP4_E4M3_subnorm_scale", KV_FP4_GRP16_E4M3, 0.16);

    // 1e. Large dynamic range stress test (amax = 2400.0)
    for (k = 0; k < 32; k = k + 1) begin
      kv_vec[k] = ((k % 3 == 0) ? -1.0 : 1.0) * (2400.0 * (k + 1) / 32.0);
    end
    run_kv_fp4_test("KV_FP4_E8M0_large_2400", KV_FP4_GRP32_E8M0, 0.16);
    run_kv_fp4_test("KV_FP4_E4M3_large_2400", KV_FP4_GRP16_E4M3, 0.14);

    $display("=== [2] Testing ReLU Sparse Indexer + Streaming Top-K ===");

    // 2a. General positive + negative dot clipping test
    tdots[0] =  2.5; twgts[0] =  1.0; tids[0] = 16'd100;
    tdots[1] = -9.0; twgts[1] =  5.0; tids[1] = 16'd101;
    tdots[2] =  4.0; twgts[2] =  2.0; tids[2] = 16'd102;
    tdots[3] = -5.0; twgts[3] = -3.0; tids[3] = 16'd103;
    tdots[4] =  3.0; twgts[4] =  2.5; tids[4] = 16'd104;
    tdots[5] =  1.0; twgts[5] =  0.5; tids[5] = 16'd105;
    tdots[6] =  6.0; twgts[6] =  1.0; tids[6] = 16'd106;
    tdots[7] =  2.0; twgts[7] =  2.0; tids[7] = 16'd107;
    texp[0] = 16'd102; texp[1] = 16'd104; texp[2] = 16'd106; texp[3] = 16'd107;
    run_topk_test("TOPK_relu_clip_general", 8);

    // 2b. Exact ties + negative-dot-clipped ties (smaller block_id wins deterministically)
    tdots[0] =  3.0; twgts[0] = 2.0; tids[0] = 16'd50;
    tdots[1] =  6.0; twgts[1] = 1.0; tids[1] = 16'd20;
    tdots[2] = -1.0; twgts[2] = 4.0; tids[2] = 16'd80;
    tdots[3] = -2.0; twgts[3] = 9.0; tids[3] = 16'd10;
    tdots[4] =  0.0; twgts[4] = 5.0; tids[4] = 16'd30;
    tdots[5] =  1.5; twgts[5] = 4.0; tids[5] = 16'd40;
    texp[0] = 16'd20; texp[1] = 16'd40; texp[2] = 16'd50; texp[3] = 16'd10;
    run_topk_test("TOPK_exact_ties_and_zeros", 6);

    // 2c. Back-to-back immediate stream + all negative dots clipped to 0
    tdots[0] = -4.0; twgts[0] = 1.0; tids[0] = 16'd9;
    tdots[1] = -3.0; twgts[1] = 2.0; tids[1] = 16'd2;
    tdots[2] = -2.0; twgts[2] = 3.0; tids[2] = 16'd7;
    tdots[3] = -1.0; twgts[3] = 4.0; tids[3] = 16'd1;
    tdots[4] = -5.0; twgts[4] = 5.0; tids[4] = 16'd4;
    texp[0] = 16'd1; texp[1] = 16'd2; texp[2] = 16'd4; texp[3] = 16'd7;
    run_topk_test("TOPK_all_negative_clipped", 5);

    $display("=== [3] Testing Online Softmax w/ Learned Sink & ViT Dense SDPA ===");

    for (k = 0; k < 16; k = k + 1) sninf[k] = 1'b0;

    // 3a. Causal MLA with sink = 1.5, ascending & descending logits
    slogits[0] = -1.0; svals[0] =  1.5;
    slogits[1] =  0.5; svals[1] = -2.0;
    slogits[2] =  2.2; svals[2] =  3.5;
    slogits[3] =  1.1; svals[3] =  0.75;
    slogits[4] = -0.3; svals[4] = -1.25;
    slogits[5] =  3.0; svals[5] =  4.0;
    run_softmax_test("SMAX_mla_sink_1p5", 1'b0, 1.5, 6, 2.0e-2, 1.0e-2);

    // 3b. ViT Dense SDPA (vit_dense_mode_i=1): MUST ignore large attn_sink=10.0!
    run_softmax_test("SMAX_vit_dense_ignores_sink", 1'b1, 10.0, 6, 2.0e-2, 1.0e-2);

    // 3c. Strong sink damping (sink = +6.0 vs logits around 0.0 -> output strongly attenuated)
    slogits[0] = 0.0; svals[0] = 10.0;
    slogits[1] = 0.5; svals[1] = 12.0;
    slogits[2] = 1.0; svals[2] =  8.0;
    slogits[3] = 0.2; svals[3] =  9.0;
    run_softmax_test("SMAX_mla_strong_sink", 1'b0, 6.0, 4, 2.0e-2, 1.0e-2);

    // 3d. Extreme high-magnitude logits & sink (+100.0) -> must NOT overflow FP32!
    slogits[0] =  98.5; svals[0] = -3.0;
    slogits[1] = 101.0; svals[1] =  5.5;
    slogits[2] =  99.5; svals[2] =  2.0;
    slogits[3] = 100.5; svals[3] = -1.5;
    run_softmax_test("SMAX_mla_extreme_100_no_ovf", 1'b0, 100.0, 4, 2.0e-2, 1.0e-2);

    // 3e. Masked causal tokens (-Inf logits interleaved)
    slogits[0] = 0.0; sninf[0] = 1'b1; svals[0] = 99.0; // masked!
    slogits[1] = 1.2; sninf[1] = 1'b0; svals[1] =  2.5;
    slogits[2] = 0.0; sninf[2] = 1'b1; svals[2] = -50.0; // masked!
    slogits[3] = 2.4; sninf[3] = 1'b0; svals[3] = -1.0;
    run_softmax_test("SMAX_mla_masked_neginf", 1'b0, 0.5, 4, 2.0e-2, 1.0e-2);
    run_softmax_test("SMAX_vit_masked_neginf", 1'b1, 0.5, 4, 2.0e-2, 1.0e-2);

    // 3f. Single-element stream (smax_first_i && smax_last_i)
    sninf[0] = 1'b0;
    slogits[0] = 2.0; svals[0] = -3.25;
    run_softmax_test("SMAX_vit_single_elem", 1'b1, 5.0, 1, 1.0e-3, 1.0e-3);
    run_softmax_test("SMAX_mla_single_elem", 1'b0, 2.0, 1, 2.0e-2, 1.0e-2);

    // Summary
    $display("================================================================");
    $display("tb_gc_attn_kv SUMMARY: %0d PASSED, %0d FAILED", n_pass, n_fail);
    $display("================================================================");
    if (n_fail != 0)
      $fatal(1, "tb_gc_attn_kv FAILED with %0d errors!", n_fail);
    $finish;
  end

endmodule : tb_gc_attn_kv
