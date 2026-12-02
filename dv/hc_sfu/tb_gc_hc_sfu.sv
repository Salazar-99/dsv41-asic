// SPDX-License-Identifier: Apache-2.0
// Self-checking testbench for gc_hc_sfu (Highway SRAM, Sinkhorn-Knopp Mixer, Vector SFU)

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_hc_sfu;
  import gc_pkg::*;

  localparam int unsigned TB_MODEL_DIM      = TINY_MODEL_DIM;
  localparam int unsigned TB_SINKHORN_ITERS = 4;

  logic                  clk;
  logic                  rst_n;
  logic                  hw_bank_swap_i;
  logic                  hw_wr_en_i;
  logic [3:0]            hw_wr_row_i;
  logic [1:0]            hw_wr_stream_i;
  logic [15:0]           hw_wr_col_i;
  bf16_t                 hw_wr_data_i;
  logic                  hw_rd_en_i;
  logic [3:0]            hw_rd_row_i;
  logic [1:0]            hw_rd_stream_i;
  logic [15:0]           hw_rd_col_i;
  bf16_t                 hw_rd_data_o;
  logic                  hw_rd_valid_o;
  logic                  sink_valid_i;
  logic                  sink_ready_o;
  logic [3:0][3:0][31:0] sink_logits_i;
  logic                  sink_out_valid_o;
  logic [3:0][3:0][31:0] sink_mat_o;

  // Unpacked bridge arrays for Icarus-13 constant-index packed 3D array rules
  logic [31:0] tb_sink_logits_unp [0:3][0:3];
  logic [31:0] tb_sink_mat_unp    [0:3][0:3];

  genvar tgr, tgc;
  generate
    for (tgr = 0; tgr < 4; tgr = tgr + 1) begin : tb_gen_r
      for (tgc = 0; tgc < 4; tgc = tgc + 1) begin : tb_gen_c
        assign sink_logits_i[tgr][tgc]   = tb_sink_logits_unp[tgr][tgc];
        assign tb_sink_mat_unp[tgr][tgc] = sink_mat_o[tgr][tgc];
      end
    end
  endgenerate

  // Module-scope stimulus arrays (avoids Icarus unpacked task-port limitation)
  real tb_sink_m [0:3][0:3];
  real tb_va     [0:31];
  real tb_vb     [0:31];
  real tb_vaux   [0:31];
  sfu_op_e               sfu_op_i;
  logic                  sfu_valid_i;
  logic                  sfu_ready_o;
  bf16_t                 sfu_in_a_i;
  bf16_t                 sfu_in_b_i;
  fp32_t                 sfu_aux_f32_i;
  logic                  sfu_out_valid_o;
  bf16_t                 sfu_out_bf16_o;

  gc_hc_sfu #(
    .MODEL_DIM      (TB_MODEL_DIM),
    .SINKHORN_ITERS (TB_SINKHORN_ITERS)
  ) dut (
    .clk              (clk),
    .rst_n            (rst_n),
    .hw_bank_swap_i   (hw_bank_swap_i),
    .hw_wr_en_i       (hw_wr_en_i),
    .hw_wr_row_i      (hw_wr_row_i),
    .hw_wr_stream_i   (hw_wr_stream_i),
    .hw_wr_col_i      (hw_wr_col_i),
    .hw_wr_data_i     (hw_wr_data_i),
    .hw_rd_en_i       (hw_rd_en_i),
    .hw_rd_row_i      (hw_rd_row_i),
    .hw_rd_stream_i   (hw_rd_stream_i),
    .hw_rd_col_i      (hw_rd_col_i),
    .hw_rd_data_o     (hw_rd_data_o),
    .hw_rd_valid_o    (hw_rd_valid_o),
    .sink_valid_i     (sink_valid_i),
    .sink_ready_o     (sink_ready_o),
    .sink_logits_i    (sink_logits_i),
    .sink_out_valid_o (sink_out_valid_o),
    .sink_mat_o       (sink_mat_o),
    .sfu_op_i         (sfu_op_i),
    .sfu_valid_i      (sfu_valid_i),
    .sfu_ready_o      (sfu_ready_o),
    .sfu_in_a_i       (sfu_in_a_i),
    .sfu_in_b_i       (sfu_in_b_i),
    .sfu_aux_f32_i    (sfu_aux_f32_i),
    .sfu_out_valid_o  (sfu_out_valid_o),
    .sfu_out_bf16_o   (sfu_out_bf16_o)
  );

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ---------------------------------------------------------------------------
  // TB Real <-> FP32 / BF16 Conversion Helpers
  // ---------------------------------------------------------------------------
  function automatic logic [31:0] real_to_fp32(input real x);
    real    ax, norm;
    integer exp_i;
    logic   sign;
    logic [22:0] mant;
    longint unsigned m_scaled;
    begin
      if (x == 0.0) begin
        real_to_fp32 = 32'h0000_0000;
      end else begin
        sign = (x < 0.0) ? 1'b1 : 1'b0;
        ax   = sign ? -x : x;
        exp_i = 127;
        norm  = ax;
        while (norm >= 2.0 && exp_i < 254) begin
          norm  = norm * 0.5;
          exp_i = exp_i + 1;
        end
        while (norm < 1.0 && exp_i > 1) begin
          norm  = norm * 2.0;
          exp_i = exp_i - 1;
        end
        m_scaled = $rtoi((norm - 1.0) * 8388608.0 + 0.5);
        if (m_scaled >= 8388608) begin
          m_scaled = 0;
          exp_i = exp_i + 1;
        end
        mant = m_scaled[22:0];
        real_to_fp32 = {sign, exp_i[7:0], mant};
      end
    end
  endfunction

  function automatic real fp32_to_real(input logic [31:0] b);
    logic   sign;
    integer exp_i;
    real    val, p2;
    integer k;
    begin
      if (b[30:23] == 8'h00) begin
        fp32_to_real = 0.0;
      end else begin
        sign  = b[31];
        exp_i = b[30:23] - 127;
        val   = 1.0 + ($itor(b[22:0]) / 8388608.0);
        p2    = 1.0;
        if (exp_i >= 0) begin
          for (k = 0; k < exp_i; k = k + 1) p2 = p2 * 2.0;
        end else begin
          for (k = 0; k < -exp_i; k = k + 1) p2 = p2 * 0.5;
        end
        fp32_to_real = sign ? -(val * p2) : (val * p2);
      end
    end
  endfunction

  function automatic bf16_t real_to_bf16(input real x);
    logic [31:0] f, r;
    bf16_t       res;
    begin
      f = real_to_fp32(x);
      r = f + 32'h0000_7FFF + {31'd0, f[16]};
      res.sign = r[31];
      res.exp  = r[30:23];
      res.man  = r[22:16];
      real_to_bf16 = res;
    end
  endfunction

  function automatic real bf16_to_real(input bf16_t b);
    begin
      bf16_to_real = fp32_to_real({b.sign, b.exp, b.man, 16'h0000});
    end
  endfunction

  function automatic real r_abs(input real x);
    r_abs = (x < 0.0) ? -x : x;
  endfunction

  // Real erf(x) reference (Abramowitz & Stegun 7.1.26, < 1.5e-7 error)
  function automatic real r_erf(input real x);
    real ax, t, poly, y;
    begin
      ax   = r_abs(x);
      t    = 1.0 / (1.0 + 0.3275911 * ax);
      poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t;
      y    = 1.0 - poly * $exp(-(ax * ax));
      r_erf = (x < 0.0) ? -y : y;
    end
  endfunction

  function automatic real r_clamp(input real x, input real lim);
    begin
      if (x > lim)       r_clamp = lim;
      else if (x < -lim) r_clamp = -lim;
      else               r_clamp = x;
    end
  endfunction

  function automatic real r_sqrt_softplus(input real x);
    real sp;
    begin
      if (x > 20.0) sp = x;
      else          sp = $ln(1.0 + $exp(x));
      r_sqrt_softplus = $sqrt(sp);
    end
  endfunction

  // ---------------------------------------------------------------------------
  // Test Counters & Helpers
  // ---------------------------------------------------------------------------
  integer total_errors;

  task automatic check_cond(input logic cond, input string msg);
    begin
      if (!cond) begin
        $display("[FAIL] %s", msg);
        total_errors = total_errors + 1;
      end
    end
  endtask

  // ---------------------------------------------------------------------------
  // TEST 1: Double-Buffered Highway SRAM (1-cycle latency & ping-pong isolation)
  // ---------------------------------------------------------------------------
  task automatic test_highway_sram();
    integer r, s, c;
    logic [15:0] exp_bits, got_bits;
    bf16_t       wval;
    integer      sram_checks;
    begin
      sram_checks = 0;
      $display("--- TEST 1: Highway SRAM (1-cycle latency & ping-pong swap) ---");

      // Write Bank 1 (shadow bank while bank_sel=0)
      for (r = 0; r < 4; r = r + 1) begin
        for (s = 0; s < 4; s = s + 1) begin
          for (c = 0; c < 8; c = c + 1) begin
            exp_bits = {1'b0, 8'h3F, r[1:0], s[1:0], c[2:0]};
            wval.sign = exp_bits[15];
            wval.exp  = exp_bits[14:7];
            wval.man  = exp_bits[6:0];
            @(negedge clk);
            hw_wr_en_i     = 1'b1;
            hw_wr_row_i    = r[3:0];
            hw_wr_stream_i = s[1:0];
            hw_wr_col_i    = c[15:0];
            hw_wr_data_i   = wval;
          end
        end
      end
      @(negedge clk);
      hw_wr_en_i = 1'b0;

      // Pulse hw_bank_swap_i -> Bank 1 becomes active read bank, Bank 0 becomes shadow write bank
      hw_bank_swap_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      hw_bank_swap_i = 1'b0;

      // Verify strictly 1-cycle read latency AND simultaneous write to Bank 0 without corrupting Bank 1
      for (r = 0; r < 4; r = r + 1) begin
        for (s = 0; s < 4; s = s + 1) begin
          for (c = 0; c < 8; c = c + 1) begin
            exp_bits = {1'b0, 8'h3F, r[1:0], s[1:0], c[2:0]};
            // Write distinct inverted pattern into shadow Bank 0 at same coordinates
            wval.sign = 1'b1;
            wval.exp  = 8'h40;
            wval.man  = {r[1:0], s[1:0], c[2:0]} ^ 7'h55;
            @(negedge clk);
            hw_rd_en_i     = 1'b1;
            hw_rd_row_i    = r[3:0];
            hw_rd_stream_i = s[1:0];
            hw_rd_col_i    = c[15:0];
            hw_wr_en_i     = 1'b1;
            hw_wr_row_i    = r[3:0];
            hw_wr_stream_i = s[1:0];
            hw_wr_col_i    = c[15:0];
            hw_wr_data_i   = wval;

            @(posedge clk);
            #1;
            got_bits = {hw_rd_data_o.sign, hw_rd_data_o.exp, hw_rd_data_o.man};
            check_cond(hw_rd_valid_o === 1'b1, "SRAM hw_rd_valid_o must assert strictly 1 cycle after hw_rd_en_i");
            check_cond(got_bits === exp_bits, $sformatf("SRAM Bank1 mismatch at (r=%0d,s=%0d,c=%0d): got 0x%04x exp 0x%04x", r, s, c, got_bits, exp_bits));
            sram_checks = sram_checks + 1;
          end
        end
      end

      // Deassert rd_en and verify hw_rd_valid_o drops strictly 1 cycle later
      @(negedge clk);
      hw_rd_en_i = 1'b0;
      hw_wr_en_i = 1'b0;
      @(posedge clk);
      #1;
      check_cond(hw_rd_valid_o === 1'b0, "SRAM hw_rd_valid_o must deassert 1 cycle after hw_rd_en_i drops");

      // Second bank swap -> Bank 0 becomes active read bank; verify new pattern
      @(negedge clk);
      hw_bank_swap_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      hw_bank_swap_i = 1'b0;

      // Also test boundary row=15, stream=3, col=MODEL_DIM-1
      for (r = 0; r < 4; r = r + 1) begin
        for (s = 0; s < 4; s = s + 1) begin
          exp_bits = {1'b1, 8'h40, ({r[1:0], s[1:0], 3'd3} ^ 7'h55)};
          @(negedge clk);
          hw_rd_en_i     = 1'b1;
          hw_rd_row_i    = r[3:0];
          hw_rd_stream_i = s[1:0];
          hw_rd_col_i    = 16'd3;
          @(posedge clk);
          #1;
          got_bits = {hw_rd_data_o.sign, hw_rd_data_o.exp, hw_rd_data_o.man};
          check_cond(hw_rd_valid_o === 1'b1, "SRAM Bank0 rd_valid_o missing");
          check_cond(got_bits === exp_bits, $sformatf("SRAM Bank0 mismatch at (r=%0d,s=%0d,c=3): got 0x%04x exp 0x%04x", r, s, got_bits, exp_bits));
          sram_checks = sram_checks + 1;
        end
      end

      // Write & read max corner address (row=15, stream=3, col=TB_MODEL_DIM-1)
      @(negedge clk);
      hw_rd_en_i     = 1'b0;
      hw_wr_en_i     = 1'b1;
      hw_wr_row_i    = 4'd15;
      hw_wr_stream_i = 2'd3;
      hw_wr_col_i    = TB_MODEL_DIM - 1;
      hw_wr_data_i   = real_to_bf16(-3.25);
      @(posedge clk);
      @(negedge clk);
      hw_wr_en_i     = 1'b0;
      hw_bank_swap_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      hw_bank_swap_i = 1'b0;
      hw_rd_en_i     = 1'b1;
      hw_rd_row_i    = 4'd15;
      hw_rd_stream_i = 2'd3;
      hw_rd_col_i    = TB_MODEL_DIM - 1;
      @(posedge clk);
      #1;
      wval = real_to_bf16(-3.25);
      exp_bits = {wval.sign, wval.exp, wval.man};
      got_bits = {hw_rd_data_o.sign, hw_rd_data_o.exp, hw_rd_data_o.man};
      check_cond(hw_rd_valid_o === 1'b1 && got_bits === exp_bits, "SRAM corner (15,3,DIM-1) mismatch");
      sram_checks = sram_checks + 1;

      @(negedge clk);
      hw_rd_en_i = 1'b0;
      $display("[PASS] Highway SRAM: %0d ping-pong 1-cycle read checks passed.", sram_checks);
    end
  endtask

  // ---------------------------------------------------------------------------
  // TEST 2: 4x4 Sinkhorn-Knopp Doubly-Stochastic Mixer
  // ---------------------------------------------------------------------------
  task automatic run_sinkhorn_case(
    input string case_name
  );
    integer r, c, it, cyc;
    real    ref_m [0:3][0:3];
    real    got_m [0:3][0:3];
    real    rmax, rsum, csum;
    real    max_row_err, max_col_err, max_elem_err;
    real    dot, na, nb, cos_sim;
    begin
      // Compute golden reference Sinkhorn in real from tb_sink_m
      for (r = 0; r < 4; r = r + 1) begin
        rmax = tb_sink_m[r][0];
        for (c = 1; c < 4; c = c + 1)
          if (tb_sink_m[r][c] > rmax) rmax = tb_sink_m[r][c];
        for (c = 0; c < 4; c = c + 1) begin
          ref_m[r][c] = $exp(tb_sink_m[r][c] - rmax);
          if (ref_m[r][c] < 1.0e-6) ref_m[r][c] = 1.0e-6;
        end
      end
      for (it = 0; it < TB_SINKHORN_ITERS; it = it + 1) begin
        for (r = 0; r < 4; r = r + 1) begin
          rsum = ref_m[r][0] + ref_m[r][1] + ref_m[r][2] + ref_m[r][3];
          for (c = 0; c < 4; c = c + 1) ref_m[r][c] = ref_m[r][c] / rsum;
        end
        for (c = 0; c < 4; c = c + 1) begin
          csum = ref_m[0][c] + ref_m[1][c] + ref_m[2][c] + ref_m[3][c];
          for (r = 0; r < 4; r = r + 1) ref_m[r][c] = ref_m[r][c] / csum;
        end
      end

      // Drive DUT
      while (!sink_ready_o) @(posedge clk);
      @(negedge clk);
      for (r = 0; r < 4; r = r + 1)
        for (c = 0; c < 4; c = c + 1)
          tb_sink_logits_unp[r][c] = real_to_fp32(tb_sink_m[r][c]);
      sink_valid_i = 1'b1;
      @(posedge clk);
      @(negedge clk);
      sink_valid_i = 1'b0;

      cyc = 0;
      while (!sink_out_valid_o && cyc < 1000) begin
        @(posedge clk);
        #1;
        cyc = cyc + 1;
      end
      check_cond(sink_out_valid_o === 1'b1, $sformatf("Sinkhorn %s timed out", case_name));

      max_row_err  = 0.0;
      max_col_err  = 0.0;
      max_elem_err = 0.0;
      dot = 0.0; na = 0.0; nb = 0.0;

      for (r = 0; r < 4; r = r + 1) begin
        for (c = 0; c < 4; c = c + 1) begin
          check_cond(tb_sink_mat_unp[r][c][30:23] != 8'hFF, $sformatf("Sinkhorn %s NaN/Inf at [%0d][%0d]", case_name, r, c));
          got_m[r][c] = fp32_to_real(tb_sink_mat_unp[r][c]);
          check_cond(got_m[r][c] > 0.0, $sformatf("Sinkhorn %s non-positive entry at [%0d][%0d]", case_name, r, c));
          if (r_abs(got_m[r][c] - ref_m[r][c]) > max_elem_err)
            max_elem_err = r_abs(got_m[r][c] - ref_m[r][c]);
          dot = dot + ref_m[r][c] * got_m[r][c];
          na  = na  + ref_m[r][c] * ref_m[r][c];
          nb  = nb  + got_m[r][c] * got_m[r][c];
        end
      end

      for (r = 0; r < 4; r = r + 1) begin
        rsum = got_m[r][0] + got_m[r][1] + got_m[r][2] + got_m[r][3];
        if (r_abs(rsum - 1.0) > max_row_err) max_row_err = r_abs(rsum - 1.0);
      end
      for (c = 0; c < 4; c = c + 1) begin
        csum = got_m[0][c] + got_m[1][c] + got_m[2][c] + got_m[3][c];
        if (r_abs(csum - 1.0) > max_col_err) max_col_err = r_abs(csum - 1.0);
      end
      cos_sim = dot / ($sqrt(na) * $sqrt(nb));

      check_cond(max_row_err < 1.0e-2, $sformatf("Sinkhorn %s row sum err %.6f >= 1e-2", case_name, max_row_err));
      check_cond(max_col_err < 1.0e-2, $sformatf("Sinkhorn %s col sum err %.6f >= 1e-2", case_name, max_col_err));
      check_cond(cos_sim >= 0.9995,    $sformatf("Sinkhorn %s cos_sim %.6f < 0.9995", case_name, cos_sim));

      $display("[PASS] Sinkhorn %-16s (%0d cyc): row_err=%.2e col_err=%.2e elem_err=%.2e cos_sim=%.6f",
               case_name, cyc, max_row_err, max_col_err, max_elem_err, cos_sim);
    end
  endtask

  task automatic test_sinkhorn();
    integer r, c;
    begin
      $display("--- TEST 2: Iterative 4x4 Sinkhorn-Knopp Mixer ---");

      // Case 1: All zeros
      for (r = 0; r < 4; r = r + 1)
        for (c = 0; c < 4; c = c + 1) tb_sink_m[r][c] = 0.0;
      run_sinkhorn_case("all_zeros");

      // Case 2: Identity-dominant logits
      for (r = 0; r < 4; r = r + 1)
        for (c = 0; c < 4; c = c + 1) tb_sink_m[r][c] = (r == c) ? 2.5 : -0.5;
      run_sinkhorn_case("diag_dominant");

      // Case 3: Asymmetric mixed HC logits (realistic [-1.2, +1.5] scale)
      tb_sink_m[0][0] =  1.2; tb_sink_m[0][1] = -0.6; tb_sink_m[0][2] =  0.3; tb_sink_m[0][3] = -0.9;
      tb_sink_m[1][0] = -0.4; tb_sink_m[1][1] =  1.4; tb_sink_m[1][2] = -0.8; tb_sink_m[1][3] =  0.5;
      tb_sink_m[2][0] =  0.7; tb_sink_m[2][1] = -0.7; tb_sink_m[2][2] =  1.3; tb_sink_m[2][3] = -0.2;
      tb_sink_m[3][0] = -0.8; tb_sink_m[3][1] =  0.4; tb_sink_m[3][2] = -0.5; tb_sink_m[3][3] =  1.5;
      run_sinkhorn_case("asymmetric");

      // Case 4: Large positive shift (+50..+53) verifying row-max shift invariance
      tb_sink_m[0][0] = 52.5; tb_sink_m[0][1] = 50.5; tb_sink_m[0][2] = 51.2; tb_sink_m[0][3] = 50.1;
      tb_sink_m[1][0] = 50.2; tb_sink_m[1][1] = 52.4; tb_sink_m[1][2] = 51.0; tb_sink_m[1][3] = 50.7;
      tb_sink_m[2][0] = 51.5; tb_sink_m[2][1] = 50.3; tb_sink_m[2][2] = 52.6; tb_sink_m[2][3] = 51.1;
      tb_sink_m[3][0] = 50.8; tb_sink_m[3][1] = 51.9; tb_sink_m[3][2] = 50.4; tb_sink_m[3][3] = 52.3;
      run_sinkhorn_case("large_positive");

      // Case 5: Steep negative logits (-50..-47) verifying zero underflow / NaN
      tb_sink_m[0][0] = -47.2; tb_sink_m[0][1] = -49.1; tb_sink_m[0][2] = -48.3; tb_sink_m[0][3] = -48.0;
      tb_sink_m[1][0] = -48.5; tb_sink_m[1][1] = -47.1; tb_sink_m[1][2] = -49.0; tb_sink_m[1][3] = -47.9;
      tb_sink_m[2][0] = -47.8; tb_sink_m[2][1] = -48.6; tb_sink_m[2][2] = -47.0; tb_sink_m[2][3] = -48.9;
      tb_sink_m[3][0] = -48.8; tb_sink_m[3][1] = -47.6; tb_sink_m[3][2] = -48.2; tb_sink_m[3][3] = -46.9;
      run_sinkhorn_case("steep_negative");

      // Case 6: Skewed non-symmetric logits
      tb_sink_m[0][0] =  1.8; tb_sink_m[0][1] =  0.7; tb_sink_m[0][2] = -0.9; tb_sink_m[0][3] =  0.1;
      tb_sink_m[1][0] =  1.4; tb_sink_m[1][1] = -0.7; tb_sink_m[1][2] =  1.0; tb_sink_m[1][3] = -0.4;
      tb_sink_m[2][0] = -0.6; tb_sink_m[2][1] =  1.3; tb_sink_m[2][2] =  0.4; tb_sink_m[2][3] =  0.9;
      tb_sink_m[3][0] =  0.2; tb_sink_m[3][1] = -0.3; tb_sink_m[3][2] =  1.5; tb_sink_m[3][3] =  1.1;
      run_sinkhorn_case("skewed_wide");
    end
  endtask

  // ---------------------------------------------------------------------------
  // TEST 3: Vector SFU Streaming Datapath (All Opcodes + Back-to-Back Mix)
  // ---------------------------------------------------------------------------
  task automatic run_sfu_vector_op(
    input string   op_name,
    input sfu_op_e op,
    input integer  n_vecs
  );
    integer i, rx_cnt, cyc;
    real    exp_v [0:31];
    real    got_v [0:31];
    real    aq, bq, auxq, ac, bc, lim, x_silu;
    real    dot, na, nb, diff_sq, cos_sim, rel_l2, max_abs;
    begin
      // Compute golden expectations using BF16-quantized inputs (matching DUT input precision)
      for (i = 0; i < n_vecs; i = i + 1) begin
        aq   = bf16_to_real(real_to_bf16(tb_va[i]));
        bq   = bf16_to_real(real_to_bf16(tb_vb[i]));
        auxq = fp32_to_real(real_to_fp32(tb_vaux[i]));
        case (op)
          SFU_OP_RMSNORM:
            exp_v[i] = (aq * auxq) * bq;
          SFU_OP_SWIGLU_CLAMP: begin
            lim    = (auxq > 0.0) ? auxq : 7.0;
            ac     = r_clamp(aq, lim);
            bc     = r_clamp(bq, lim);
            x_silu = ac / (1.0 + $exp(-ac));
            exp_v[i] = x_silu * bc;
          end
          SFU_OP_GELU_ERF:
            exp_v[i] = 0.5 * aq * (1.0 + r_erf(aq * 0.7071067811865475));
          SFU_OP_ROPE_1D_YARN,
          SFU_OP_ROPE_2D_VIT:
            exp_v[i] = aq * $cos(auxq) - bq * $sin(auxq);
          SFU_OP_SQRT_SOFTPLUS:
            exp_v[i] = r_sqrt_softplus(aq);
          default:
            exp_v[i] = aq;
        endcase
      end

      // Stream all n_vecs back-to-back at 1 element/cycle and capture pipelined outputs
      rx_cnt = 0;
      i      = 0;
      cyc    = 0;
      while (rx_cnt < n_vecs && cyc < (n_vecs * 120 + 64)) begin
        @(negedge clk);
        if (i < n_vecs) begin
          sfu_valid_i   = 1'b1;
          sfu_op_i      = op;
          sfu_in_a_i    = real_to_bf16(tb_va[i]);
          sfu_in_b_i    = real_to_bf16(tb_vb[i]);
          sfu_aux_f32_i = real_to_fp32(tb_vaux[i]);
        end else begin
          sfu_valid_i   = 1'b0;
        end

        @(posedge clk);
        #1;
        if (sfu_valid_i && sfu_ready_o) i = i + 1;
        if (sfu_out_valid_o) begin
          check_cond(sfu_out_bf16_o.exp != 8'hFF, $sformatf("SFU %s NaN/Inf at idx %0d", op_name, rx_cnt));
          got_v[rx_cnt] = bf16_to_real(sfu_out_bf16_o);
          rx_cnt = rx_cnt + 1;
        end
        cyc = cyc + 1;
      end
      @(negedge clk);
      sfu_valid_i = 1'b0;

      check_cond(rx_cnt == n_vecs, $sformatf("SFU %s rx_cnt=%0d != %0d", op_name, rx_cnt, n_vecs));

      dot = 0.0; na = 0.0; nb = 0.0; diff_sq = 0.0; max_abs = 0.0;
      for (i = 0; i < n_vecs; i = i + 1) begin
        dot     = dot + exp_v[i] * got_v[i];
        na      = na  + exp_v[i] * exp_v[i];
        nb      = nb  + got_v[i] * got_v[i];
        diff_sq = diff_sq + (exp_v[i] - got_v[i]) * (exp_v[i] - got_v[i]);
        if (r_abs(exp_v[i] - got_v[i]) > max_abs) max_abs = r_abs(exp_v[i] - got_v[i]);
      end
      cos_sim = dot / ($sqrt(na) * $sqrt(nb));
      rel_l2  = $sqrt(diff_sq / na);

      check_cond(cos_sim >= 0.9995, $sformatf("SFU %s cos_sim %.6f < 0.9995", op_name, cos_sim));
      check_cond(rel_l2  <= 2.5e-2, $sformatf("SFU %s rel_l2 %.4e > 2.5e-2", op_name, rel_l2));

      $display("[PASS] SFU %-16s (%0d elems): cos_sim=%.6f rel_l2=%.3e max_abs=%.4e",
               op_name, n_vecs, cos_sim, rel_l2, max_abs);
    end
  endtask

  task automatic test_vector_sfu();
    integer i, rx_cnt, cyc;
    sfu_op_e mix_ops [0:5];
    real     mix_exp [0:5];
    real     got_r;
    begin
      $display("--- TEST 3: Vector SFU (All Opcodes + Interleaved Stream) ---");

      // 3a. SFU_OP_RMSNORM
      for (i = 0; i < 24; i = i + 1) begin
        tb_va[i]   = -6.0 + 0.52 * i;
        tb_vb[i]   = 0.5 + 0.1 * (i % 7);
        tb_vaux[i] = 0.25 + 0.05 * (i % 5);
      end
      run_sfu_vector_op("RMSNORM", SFU_OP_RMSNORM, 24);

      // 3b. SFU_OP_SWIGLU_CLAMP (includes out-of-range values > 7.0 and < -7.0 to verify clamp!)
      for (i = 0; i < 24; i = i + 1) begin
        tb_va[i]   = -12.0 + 1.05 * i;
        tb_vb[i]   = 11.0 - 0.95 * i;
        tb_vaux[i] = (i < 12) ? 7.0 : 0.0; // Both explicit 7.0 and default-0 -> 7.0
      end
      run_sfu_vector_op("SWIGLU_CLAMP", SFU_OP_SWIGLU_CLAMP, 24);

      // 3c. SFU_OP_GELU_ERF (covers deep negative, near zero, positive)
      for (i = 0; i < 24; i = i + 1) begin
        tb_va[i]   = -4.5 + 0.4 * i;
        tb_vb[i]   = 0.0;
        tb_vaux[i] = 0.0;
      end
      run_sfu_vector_op("GELU_ERF", SFU_OP_GELU_ERF, 24);

      // 3d. SFU_OP_ROPE_1D_YARN (covers all 4 quadrants, negative angles, large multi-turn angles)
      for (i = 0; i < 24; i = i + 1) begin
        tb_va[i]   = -3.0 + 0.28 * i;
        tb_vb[i]   = 2.5 - 0.22 * i;
        tb_vaux[i] = -10.5 + 1.37 * i;
      end
      run_sfu_vector_op("ROPE_1D_YARN", SFU_OP_ROPE_1D_YARN, 24);

      // 3e. SFU_OP_ROPE_2D_VIT (2D spatial grid phase angles)
      for (i = 0; i < 24; i = i + 1) begin
        tb_va[i]   = 1.25 * ((i % 5) - 2);
        tb_vb[i]   = -0.75 * ((i % 4) - 1.5);
        tb_vaux[i] = 0.31415926 * i;
      end
      run_sfu_vector_op("ROPE_2D_VIT", SFU_OP_ROPE_2D_VIT, 24);

      // 3f. SFU_OP_SQRT_SOFTPLUS (covers x < -24, negative, 0, positive, x > 20)
      tb_va[0]  = -30.0; tb_va[1]  = -12.0; tb_va[2]  = -5.0;  tb_va[3]  = -2.0;
      tb_va[4]  = -1.0;  tb_va[5]  = -0.5;  tb_va[6]  = -0.1;  tb_va[7]  =  0.0;
      tb_va[8]  =  0.1;  tb_va[9]  =  0.5;  tb_va[10] =  1.0;  tb_va[11] =  2.0;
      tb_va[12] =  4.0;  tb_va[13] =  8.0;  tb_va[14] = 15.0;  tb_va[15] = 19.5;
      tb_va[16] = 20.5;  tb_va[17] = 36.0;  tb_va[18] = 64.0;  tb_va[19] = 100.0;
      for (i = 0; i < 20; i = i + 1) begin
        tb_vb[i]   = 0.0;
        tb_vaux[i] = 0.0;
      end
      run_sfu_vector_op("SQRT_SOFTPLUS", SFU_OP_SQRT_SOFTPLUS, 20);

      // 3g. Back-to-back mixed opcode pipeline isolation check (1 op/cycle)
      mix_ops[0] = SFU_OP_RMSNORM;       mix_exp[0] = 2.0 * 0.5 * 1.5;
      mix_ops[1] = SFU_OP_SWIGLU_CLAMP;  mix_exp[1] = (2.0 / (1.0 + $exp(-2.0))) * 1.5;
      mix_ops[2] = SFU_OP_GELU_ERF;      mix_exp[2] = 0.5 * 2.0 * (1.0 + r_erf(2.0 * 0.7071067811865475));
      mix_ops[3] = SFU_OP_ROPE_1D_YARN;  mix_exp[3] = 2.0 * $cos(0.5) - 1.5 * $sin(0.5);
      mix_ops[4] = SFU_OP_ROPE_2D_VIT;   mix_exp[4] = 2.0 * $cos(0.5) - 1.5 * $sin(0.5);
      mix_ops[5] = SFU_OP_SQRT_SOFTPLUS; mix_exp[5] = r_sqrt_softplus(2.0);

      rx_cnt = 0; i = 0; cyc = 0;
      while (rx_cnt < 6 && cyc < 800) begin
        @(negedge clk);
        if (i < 6) begin
          sfu_valid_i   = 1'b1;
          sfu_op_i      = mix_ops[i];
          sfu_in_a_i    = real_to_bf16(2.0);
          sfu_in_b_i    = real_to_bf16(1.5);
          sfu_aux_f32_i = (i == 1) ? real_to_fp32(7.0) : real_to_fp32(0.5);
        end else begin
          sfu_valid_i = 1'b0;
        end
        @(posedge clk);
        #1;
        if (sfu_valid_i && sfu_ready_o) i = i + 1;
        if (sfu_out_valid_o) begin
          got_r = bf16_to_real(sfu_out_bf16_o);
          check_cond(r_abs(got_r - mix_exp[rx_cnt]) < 0.03,
                     $sformatf("SFU mixed pipe idx %0d: got %.5f exp %.5f", rx_cnt, got_r, mix_exp[rx_cnt]));
          rx_cnt = rx_cnt + 1;
        end
        cyc = cyc + 1;
      end
      @(negedge clk);
      sfu_valid_i = 1'b0;
      check_cond(rx_cnt == 6, "SFU mixed pipe rx_cnt != 6");
      $display("[PASS] SFU MIXED_PIPELINE   (6 back-to-back opcodes): all matched!");
    end
  endtask

  // ---------------------------------------------------------------------------
  // Main Test Sequence
  // ---------------------------------------------------------------------------
  initial begin
    total_errors   = 0;
    rst_n          = 1'b0;
    hw_bank_swap_i = 1'b0;
    hw_wr_en_i     = 1'b0;
    hw_wr_row_i    = 4'd0;
    hw_wr_stream_i = 2'd0;
    hw_wr_col_i    = 16'd0;
    hw_wr_data_i   = '0;
    hw_rd_en_i     = 1'b0;
    hw_rd_row_i    = 4'd0;
    hw_rd_stream_i = 2'd0;
    hw_rd_col_i    = 16'd0;
    sink_valid_i   = 1'b0;
    for (int ir = 0; ir < 4; ir = ir + 1)
      for (int ic = 0; ic < 4; ic = ic + 1)
        tb_sink_logits_unp[ir][ic] = 32'd0;
    sfu_op_i       = SFU_OP_RMSNORM;
    sfu_valid_i    = 1'b0;
    sfu_in_a_i     = '0;
    sfu_in_b_i     = '0;
    sfu_aux_f32_i  = 32'd0;

    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    test_highway_sram();
    test_sinkhorn();
    test_vector_sfu();

    if (total_errors == 0) begin
      $display("============================================================");
      $display("[ALL PASS] gc_hc_sfu verification passed with 0 errors!");
      $display("============================================================");
      $finish;
    end else begin
      $display("============================================================");
      $display("[FAILED] gc_hc_sfu verification had %0d errors!", total_errors);
      $display("============================================================");
      $fatal(1, "gc_hc_sfu testbench failed");
    end
  end

endmodule : tb_gc_hc_sfu
