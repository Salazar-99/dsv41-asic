// SPDX-License-Identifier: Apache-2.0
// tb_gc_mem_route.sv — Self-checking testbench for gc_mem_route

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_mem_route;
  import gc_pkg::*;

  localparam int unsigned N_EXP = TINY_N_ROUTED_EXP; // 16
  localparam int unsigned TOP_K = TINY_TOP_K_EXP;    // 2

  logic                         clk;
  logic                         rst_n;
  pwr_mode_e                    pwr_mode_i;
  logic [7:0]                   custom_credits_i;

  // MoE Router signals
  logic                         route_valid_i;
  logic                         route_ready_o;
  logic [31:0]                  token_pos_i;
  logic                         img_span_en_i;
  logic [31:0]                  img_span_start_i;
  logic [31:0]                  img_span_end_i;
  logic [N_EXP-1:0][31:0]       gate_scores_i;
  logic [N_EXP-1:0][31:0]       bias_text_i;
  logic [N_EXP-1:0][31:0]       bias_vl_i;
  logic                         route_out_valid_o;
  logic [TOP_K-1:0][15:0]       topk_expert_ids_o;
  logic [TOP_K-1:0][31:0]       topk_expert_weights_o;

  // Engram AGU signals
  logic                         eng_valid_i;
  logic                         eng_ready_o;
  logic [3:0][31:0]             ngram_tokens_i;
  logic [3:0][63:0]             hash_mults_i;
  logic [63:0]                  prime_mod_i;
  logic [HBM_ADDR_W-1:0]        table_base_addr_i;
  logic [15:0]                  row_stride_bytes_i;
  logic                         eng_addr_valid_o;
  logic [HBM_ADDR_W-1:0]        eng_hbm_addr_o;

  // HBM Throttle & Vision Unfold signals
  logic                         hbm_req_valid_i;
  logic                         hbm_req_grant_o;
  logic [15:0]                  vit_h_i;
  logic [15:0]                  vit_w_i;
  logic [31:0]                  unfold_linear_idx_i;
  logic [31:0]                  unfold_src_patch_idx_o;
  logic                         unfold_zero_pad_o;

  gc_mem_route #(
    .N_EXPERTS (N_EXP),
    .TOP_K     (TOP_K)
  ) dut (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .pwr_mode_i             (pwr_mode_i),
    .custom_credits_i       (custom_credits_i),
    .route_valid_i          (route_valid_i),
    .route_ready_o          (route_ready_o),
    .token_pos_i            (token_pos_i),
    .img_span_en_i          (img_span_en_i),
    .img_span_start_i       (img_span_start_i),
    .img_span_end_i         (img_span_end_i),
    .gate_scores_i          (gate_scores_i),
    .bias_text_i            (bias_text_i),
    .bias_vl_i              (bias_vl_i),
    .route_out_valid_o      (route_out_valid_o),
    .topk_expert_ids_o      (topk_expert_ids_o),
    .topk_expert_weights_o  (topk_expert_weights_o),
    .eng_valid_i            (eng_valid_i),
    .eng_ready_o            (eng_ready_o),
    .ngram_tokens_i         (ngram_tokens_i),
    .hash_mults_i           (hash_mults_i),
    .prime_mod_i            (prime_mod_i),
    .table_base_addr_i      (table_base_addr_i),
    .row_stride_bytes_i     (row_stride_bytes_i),
    .eng_addr_valid_o       (eng_addr_valid_o),
    .eng_hbm_addr_o         (eng_hbm_addr_o),
    .hbm_req_valid_i        (hbm_req_valid_i),
    .hbm_req_grant_o        (hbm_req_grant_o),
    .vit_h_i                (vit_h_i),
    .vit_w_i                (vit_w_i),
    .unfold_linear_idx_i    (unfold_linear_idx_i),
    .unfold_src_patch_idx_o (unfold_src_patch_idx_o),
    .unfold_zero_pad_o      (unfold_zero_pad_o)
  );

  // 10ns clock
  initial clk = 1'b0;
  always #5 clk = ~clk;

  // IEEE-754 FP32 constants for testbench readability
  localparam logic [31:0] FP_ZERO   = 32'h0000_0000; //  0.0
  localparam logic [31:0] FP_0P1    = 32'h3DCC_CCCD; //  0.1
  localparam logic [31:0] FP_0P2    = 32'h3E4C_CCCD; //  0.2
  localparam logic [31:0] FP_0P25   = 32'h3E80_0000; //  0.25
  localparam logic [31:0] FP_0P3    = 32'h3E99_999A; //  0.3
  localparam logic [31:0] FP_0P5    = 32'h3F00_0000; //  0.5
  localparam logic [31:0] FP_0P6    = 32'h3F19_999A; //  0.6
  localparam logic [31:0] FP_0P75   = 32'h3F40_0000; //  0.75
  localparam logic [31:0] FP_0P8    = 32'h3F4C_CCCD; //  0.8
  localparam logic [31:0] FP_1P0    = 32'h3F80_0000; //  1.0
  localparam logic [31:0] FP_1P5    = 32'h3FC0_0000; //  1.5
  localparam logic [31:0] FP_2P0    = 32'h4000_0000; //  2.0
  localparam logic [31:0] FP_3P0    = 32'h4040_0000; //  3.0
  localparam logic [31:0] FP_4P0    = 32'h4080_0000; //  4.0
  localparam logic [31:0] FP_5P0    = 32'h40A0_0000; //  5.0
  localparam logic [31:0] FP_M1P0   = 32'hBF80_0000; // -1.0
  localparam logic [31:0] FP_M2P0   = 32'hC000_0000; // -2.0
  localparam logic [31:0] FP_M5P0   = 32'hC0A0_0000; // -5.0

  integer err_cnt;
  integer pass_cnt;

  // Check FP32 within 1 ULP
  task automatic check_fp32(
    input string       label,
    input logic [31:0] got,
    input logic [31:0] exp
  );
    logic [31:0] diff;
    begin
      if (got[30:23] == 8'hFF) begin
        $display("[FAIL] %s: got NaN/Inf 0x%08x (exp 0x%08x)", label, got, exp);
        err_cnt = err_cnt + 1;
      end else begin
        diff = (got >= exp) ? (got - exp) : (exp - got);
        if (diff > 32'd1) begin
          $display("[FAIL] %s: got 0x%08x, exp 0x%08x (ULP diff=%0d)", label, got, exp, diff);
          err_cnt = err_cnt + 1;
        end else begin
          pass_cnt = pass_cnt + 1;
        end
      end
    end
  endtask

  task automatic run_route_tx(
    input logic [31:0] pos,
    input logic        span_en,
    input logic [31:0] span_s,
    input logic [31:0] span_e,
    input logic [15:0] exp_id0,
    input logic [15:0] exp_id1,
    input logic [31:0] exp_w0,
    input logic [31:0] exp_w1,
    input string       tag
  );
    integer timeout;
    begin
      @(negedge clk);
      while (!route_ready_o) @(negedge clk);
      token_pos_i      = pos;
      img_span_en_i    = span_en;
      img_span_start_i = span_s;
      img_span_end_i   = span_e;
      route_valid_i    = 1'b1;
      @(posedge clk);
      @(negedge clk);
      route_valid_i    = 1'b0;

      timeout = 0;
      while (!route_out_valid_o && timeout < 200) begin
        @(posedge clk);
        #1;
        timeout = timeout + 1;
      end
      if (!route_out_valid_o) begin
        $display("[FAIL] %s: timeout waiting for route_out_valid_o", tag);
        err_cnt = err_cnt + 1;
      end else begin
        if (topk_expert_ids_o[0] !== exp_id0 || topk_expert_ids_o[1] !== exp_id1) begin
          $display("[FAIL] %s: ids got=[%0d, %0d] exp=[%0d, %0d]",
                   tag, topk_expert_ids_o[0], topk_expert_ids_o[1], exp_id0, exp_id1);
          err_cnt = err_cnt + 1;
        end else begin
          pass_cnt = pass_cnt + 1;
        end
        check_fp32({tag, ".w0"}, topk_expert_weights_o[0], exp_w0);
        check_fp32({tag, ".w1"}, topk_expert_weights_o[1], exp_w1);
      end
      @(posedge clk);
    end
  endtask

  // Reference 64-bit Engram hash address
  function automatic logic [HBM_ADDR_W-1:0] ref_engram_addr(
    input logic [3:0][31:0]      toks,
    input logic [3:0][63:0]      mults,
    input logic [63:0]           pmod,
    input logic [HBM_ADDR_W-1:0] base_addr,
    input logic [15:0]           stride
  );
    logic [63:0] hsum, bucket;
    logic [HBM_ADDR_W-1:0] off;
    begin
      hsum = ({32'd0, toks[0]} * mults[0]) +
             ({32'd0, toks[1]} * mults[1]) +
             ({32'd0, toks[2]} * mults[2]) +
             ({32'd0, toks[3]} * mults[3]);
      bucket = (pmod == 64'd0) ? 64'd0 : (hsum % pmod);
      off    = bucket[HBM_ADDR_W-1:0] * {{(HBM_ADDR_W-16){1'b0}}, stride};
      ref_engram_addr = base_addr + off;
    end
  endfunction

  // Test variables
  integer i, cyc, grants;
  logic [HBM_ADDR_W-1:0] eng_exp_q [0:7];
  integer eng_rx_idx;

  initial begin
    err_cnt  = 0;
    pass_cnt = 0;

    // Default inputs
    rst_n               = 1'b0;
    pwr_mode_i          = PWR_MODE_TURBO_770W;
    custom_credits_i    = 8'd0;
    route_valid_i       = 1'b0;
    token_pos_i         = 32'd0;
    img_span_en_i       = 1'b0;
    img_span_start_i    = 32'd0;
    img_span_end_i      = 32'd0;
    gate_scores_i       = '0;
    bias_text_i         = '0;
    bias_vl_i           = '0;
    eng_valid_i         = 1'b0;
    ngram_tokens_i      = '0;
    hash_mults_i        = '0;
    prime_mod_i         = 64'd1;
    table_base_addr_i   = '0;
    row_stride_bytes_i  = 16'd0;
    hbm_req_valid_i     = 1'b0;
    vit_h_i             = 16'd0;
    vit_w_i             = 16'd0;
    unfold_linear_idx_i = 32'd0;

    repeat (4) @(posedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    // =========================================================================
    // TEST 1: Modality-Aware Top-K MoE Router (bias_text vs bias_vl)
    // =========================================================================
    $display("--- TEST 1: Modality-Aware MoE Router ---");
    for (i = 0; i < N_EXP; i = i + 1) begin
      gate_scores_i[i] = FP_0P1;
      bias_text_i[i]   = FP_ZERO;
      bias_vl_i[i]     = FP_ZERO;
    end
    // Set distinct unbiased gate scores:
    // Expert 3: score=3.0, Expert 7: score=1.0 -> sum=4.0 -> norm weights = 0.75, 0.25
    // Expert 11: score=1.0, Expert 14: score=3.0 -> sum=4.0 -> norm weights = 0.25, 0.75
    gate_scores_i[3]  = FP_3P0;
    gate_scores_i[7]  = FP_1P0;
    gate_scores_i[11] = FP_1P0;
    gate_scores_i[14] = FP_3P0;

    // Text bias boosts experts 3 (+2.0 -> 5.0) and 7 (+3.0 -> 4.0)
    bias_text_i[3]    = FP_2P0;
    bias_text_i[7]    = FP_3P0;
    bias_text_i[11]   = FP_M2P0;
    bias_text_i[14]   = FP_M2P0;

    // Vision bias boosts experts 11 (+5.0 -> 6.0) and 14 (+2.0 -> 5.0)
    bias_vl_i[3]      = FP_M2P0;
    bias_vl_i[7]      = FP_M2P0;
    bias_vl_i[11]     = FP_5P0;
    bias_vl_i[14]     = FP_2P0;

    // 1a. Before image span [10, 20) -> text bias -> experts [3, 7], weights [0.75, 0.25]
    run_route_tx(32'd9,  1'b1, 32'd10, 32'd20, 16'd3,  16'd7,  FP_0P75, FP_0P25, "route_before_span");
    // 1b. At image span start (pos=10) -> vision bias -> experts [11, 14], weights [0.25, 0.75]
    run_route_tx(32'd10, 1'b1, 32'd10, 32'd20, 16'd11, 16'd14, FP_0P25, FP_0P75, "route_in_span_start");
    // 1c. Inside image span (pos=19) -> vision bias -> experts [11, 14], weights [0.25, 0.75]
    run_route_tx(32'd19, 1'b1, 32'd10, 32'd20, 16'd11, 16'd14, FP_0P25, FP_0P75, "route_in_span_last");
    // 1d. At image span end (pos=20, half-open) -> text bias -> experts [3, 7]
    run_route_tx(32'd20, 1'b1, 32'd10, 32'd20, 16'd3,  16'd7,  FP_0P75, FP_0P25, "route_at_span_end");
    // 1e. Inside span coords but img_span_en=0 -> text bias -> experts [3, 7]
    run_route_tx(32'd15, 1'b0, 32'd10, 32'd20, 16'd3,  16'd7,  FP_0P75, FP_0P25, "route_span_disabled");

    // 1f. Tie-breaking & negative scores: all experts negative except ties at 2 and 5
    for (i = 0; i < N_EXP; i = i + 1) begin
      gate_scores_i[i] = FP_M5P0;
      bias_text_i[i]   = FP_ZERO;
      bias_vl_i[i]     = FP_ZERO;
    end
    gate_scores_i[2]  = FP_1P0;
    gate_scores_i[5]  = FP_1P0;
    gate_scores_i[9]  = FP_1P0;
    // Equal biased score 1.0 -> lowest IDs 2 and 5 win, weights 0.5 and 0.5
    run_route_tx(32'd0, 1'b0, 32'd0, 32'd0, 16'd2, 16'd5, FP_0P5, FP_0P5, "route_tie_break");

    // 1g. All-zero gate scores guard (no NaN/Inf)
    for (i = 0; i < N_EXP; i = i + 1) begin
      gate_scores_i[i] = FP_ZERO;
      bias_text_i[i]   = FP_ZERO;
    end
    run_route_tx(32'd0, 1'b0, 32'd0, 32'd0, 16'd0, 16'd1, FP_ZERO, FP_ZERO, "route_all_zero");

    // =========================================================================
    // TEST 2: 64-bit Prime-Hash Engram Gather AGU (pipelined streaming)
    // =========================================================================
    $display("--- TEST 2: 64-bit Prime-Hash Engram Gather AGU ---");
    if (!eng_ready_o) begin
      $display("[FAIL] eng_ready_o expected 1'b1");
      err_cnt = err_cnt + 1;
    end else begin
      pass_cnt = pass_cnt + 1;
    end

    eng_rx_idx = 0;
    fork
      // Producer: 6 back-to-back streaming requests
      begin : eng_prod
        integer k;
        logic [3:0][31:0]      t_v;
        logic [3:0][63:0]      m_v;
        logic [63:0]           p_v;
        logic [HBM_ADDR_W-1:0] b_v;
        logic [15:0]           s_v;

        for (k = 0; k < 6; k = k + 1) begin
          @(negedge clk);
          case (k)
            0: begin
              t_v = {32'd42, 32'd17, 32'd999, 32'd12345};
              m_v = {64'h9E37_79B9_7F4A_7C15, 64'hBF58_476D_1CE4_E5B9,
                     64'h94D0_49BB_1331_11EB, 64'h2545_F491_4F6C_DD1D};
              p_v = 64'd1000003;
              b_v = 40'h13_0000_0000;
              s_v = 16'd512;
            end
            1: begin
              t_v = {32'hFFFF_FFFF, 32'h8000_0001, 32'd129264, 32'd7};
              m_v = {64'hDEAD_BEEF_CAFE_BABE, 64'h0123_4567_89AB_CDEF,
                     64'hFEDC_BA98_7654_3210, 64'h1111_2222_3333_4444};
              p_v = 64'd999999937;
              b_v = 40'h15_1234_0000;
              s_v = 16'd128;
            end
            2: begin
              // Large 64-bit prime near 2^32
              t_v = {32'd1, 32'd2, 32'd3, 32'd4};
              m_v = {64'hFFFF_FFFF_FFFF_FFFF, 64'h8000_0000_0000_0001,
                     64'h0000_0001_0000_0001, 64'h0000_0000_0000_0003};
              p_v = 64'h0000_0000_FFFF_FFFB;
              b_v = 40'h18_0000_1000;
              s_v = 16'd64;
            end
            3: begin
              // Small prime
              t_v = {32'd100, 32'd200, 32'd300, 32'd400};
              m_v = {64'd31, 64'd37, 64'd41, 64'd43};
              p_v = 64'd97;
              b_v = 40'h1A_ABCD_0000;
              s_v = 16'd4096;
            end
            4: begin
              // Zero tokens -> bucket 0 -> base address
              t_v = {32'd0, 32'd0, 32'd0, 32'd0};
              m_v = {64'd123, 64'd456, 64'd789, 64'd1011};
              p_v = 64'd65521;
              b_v = 40'h1F_0000_0040;
              s_v = 16'd256;
            end
            default: begin
              // Zero prime_mod guard
              t_v = {32'd5, 32'd6, 32'd7, 32'd8};
              m_v = {64'd9, 64'd10, 64'd11, 64'd12};
              p_v = 64'd0;
              b_v = 40'h14_0000_0080;
              s_v = 16'd128;
            end
          endcase

          eng_exp_q[k]       = ref_engram_addr(t_v, m_v, p_v, b_v, s_v);
          ngram_tokens_i     = t_v;
          hash_mults_i       = m_v;
          prime_mod_i        = p_v;
          table_base_addr_i  = b_v;
          row_stride_bytes_i = s_v;
          eng_valid_i        = 1'b1;
          @(posedge clk);
        end
        @(negedge clk);
        eng_valid_i = 1'b0;
      end

      // Consumer: collect 6 valid outputs
      begin : eng_cons
        integer wait_cyc;
        wait_cyc = 0;
        while (eng_rx_idx < 6 && wait_cyc < 200) begin
          @(posedge clk);
          #1;
          wait_cyc = wait_cyc + 1;
          if (eng_addr_valid_o) begin
            if (eng_hbm_addr_o !== eng_exp_q[eng_rx_idx]) begin
              $display("[FAIL] engram[%0d]: got 0x%010x exp 0x%010x",
                       eng_rx_idx, eng_hbm_addr_o, eng_exp_q[eng_rx_idx]);
              err_cnt = err_cnt + 1;
            end else begin
              pass_cnt = pass_cnt + 1;
            end
            eng_rx_idx = eng_rx_idx + 1;
          end
        end
      end
    join

    if (eng_rx_idx !== 6) begin
      $display("[FAIL] engram: received %0d/6 valid outputs", eng_rx_idx);
      err_cnt = err_cnt + 1;
    end

    // =========================================================================
    // TEST 3: 3x3 Vision Unfold Patch Coordinate Mapper
    // =========================================================================
    $display("--- TEST 3: 3x3 Vision Unfold Coordinate Mapper ---");
    begin : test_unfold
      integer h, w, nh, nw, lin, tile, pos, yy, xx, exp_idx;
      logic exp_pad;

      // 3a. Non-multiple-of-3 grid: 5x4 -> nh=2, nw=2 -> 36 indices
      h = 5; w = 4;
      nh = (h + 2) / 3; nw = (w + 2) / 3;
      vit_h_i = h[15:0];
      vit_w_i = w[15:0];
      for (lin = 0; lin < nh * nw * 9; lin = lin + 1) begin
        unfold_linear_idx_i = lin;
        repeat (6) @(posedge clk);
        #1;
        tile = lin / 9;
        pos  = lin % 9;
        yy   = (tile / nw) * 3 + (pos / 3);
        xx   = (tile % nw) * 3 + (pos % 3);
        if (yy < h && xx < w) begin
          exp_pad = 1'b0;
          exp_idx = yy * w + xx;
        end else begin
          exp_pad = 1'b1;
          exp_idx = 0;
        end
        if (unfold_zero_pad_o !== exp_pad || unfold_src_patch_idx_o !== exp_idx) begin
          $display("[FAIL] unfold 5x4 lin=%0d (yy=%0d,xx=%0d): got pad=%0b idx=%0d, exp pad=%0b idx=%0d",
                   lin, yy, xx, unfold_zero_pad_o, unfold_src_patch_idx_o, exp_pad, exp_idx);
          err_cnt = err_cnt + 1;
        end else begin
          pass_cnt = pass_cnt + 1;
        end
      end

      // 3b. Exact 6x6 grid (no zero padding)
      h = 6; w = 6;
      nh = (h + 2) / 3; nw = (w + 2) / 3;
      vit_h_i = h[15:0];
      vit_w_i = w[15:0];
      for (lin = 0; lin < nh * nw * 9; lin = lin + 1) begin
        unfold_linear_idx_i = lin;
        repeat (6) @(posedge clk);
        #1;
        tile = lin / 9;
        pos  = lin % 9;
        yy   = (tile / nw) * 3 + (pos / 3);
        xx   = (tile % nw) * 3 + (pos % 3);
        exp_idx = yy * w + xx;
        if (unfold_zero_pad_o !== 1'b0 || unfold_src_patch_idx_o !== exp_idx) begin
          $display("[FAIL] unfold 6x6 lin=%0d: got pad=%0b idx=%0d, exp pad=0 idx=%0d",
                   lin, unfold_zero_pad_o, unfold_src_patch_idx_o, exp_idx);
          err_cnt = err_cnt + 1;
        end else begin
          pass_cnt = pass_cnt + 1;
        end
      end

      // 3c. 1x1 grid (only pos=0 is valid; pos=1..8 padded)
      vit_h_i = 16'd1;
      vit_w_i = 16'd1;
      for (lin = 0; lin < 9; lin = lin + 1) begin
        unfold_linear_idx_i = lin;
        repeat (6) @(posedge clk);
        #1;
        exp_pad = (lin != 0);
        if (unfold_zero_pad_o !== exp_pad || unfold_src_patch_idx_o !== 32'd0) begin
          $display("[FAIL] unfold 1x1 lin=%0d: got pad=%0b idx=%0d, exp pad=%0b idx=0",
                   lin, unfold_zero_pad_o, unfold_src_patch_idx_o, exp_pad);
          err_cnt = err_cnt + 1;
        end else begin
          pass_cnt = pass_cnt + 1;
        end
      end
    end

    // =========================================================================
    // TEST 4: gbox HBM Token-Bucket Throttle (SLEEP / ECO / TURBO / CUSTOM)
    // =========================================================================
    $display("--- TEST 4: gbox HBM Token-Bucket Throttle ---");

    // 4a. SLEEP: 0 grants in 256 cycles
    @(negedge clk);
    pwr_mode_i      = PWR_MODE_SLEEP_48W;
    hbm_req_valid_i = 1'b1;
    grants = 0;
    for (cyc = 0; cyc < 256; cyc = cyc + 1) begin
      @(posedge clk);
      if (hbm_req_grant_o) grants = grants + 1;
    end
    if (grants !== 0) begin
      $display("[FAIL] throttle SLEEP: got %0d/256 grants, exp 0", grants);
      err_cnt = err_cnt + 1;
    end else begin
      $display("  [OK] SLEEP:  %0d/256 grants (0.0%%)", grants);
      pass_cnt = pass_cnt + 1;
    end

    // 4b. ECO: ~40% duty (102/256 = 39.84%)
    @(negedge clk);
    pwr_mode_i      = PWR_MODE_ECO_300W;
    hbm_req_valid_i = 1'b1;
    grants = 0;
    for (cyc = 0; cyc < 256; cyc = cyc + 1) begin
      @(posedge clk);
      if (hbm_req_grant_o) grants = grants + 1;
    end
    if (grants < 98 || grants > 106) begin
      $display("[FAIL] throttle ECO: got %0d/256 grants, exp ~102 (~40%%)", grants);
      err_cnt = err_cnt + 1;
    end else begin
      $display("  [OK] ECO:    %0d/256 grants (%.2f%%)", grants, (grants * 100.0) / 256.0);
      pass_cnt = pass_cnt + 1;
    end

    // 4c. TURBO: 100% duty (256/256)
    @(negedge clk);
    pwr_mode_i      = PWR_MODE_TURBO_770W;
    hbm_req_valid_i = 1'b1;
    grants = 0;
    for (cyc = 0; cyc < 256; cyc = cyc + 1) begin
      @(posedge clk);
      if (hbm_req_grant_o) grants = grants + 1;
    end
    if (grants !== 256) begin
      $display("[FAIL] throttle TURBO: got %0d/256 grants, exp 256", grants);
      err_cnt = err_cnt + 1;
    end else begin
      $display("  [OK] TURBO:  %0d/256 grants (100.0%%)", grants);
      pass_cnt = pass_cnt + 1;
    end

    // 4d. Immediate TURBO -> SLEEP cutoff
    @(negedge clk);
    pwr_mode_i = PWR_MODE_SLEEP_48W;
    #1;
    if (hbm_req_grant_o !== 1'b0) begin
      $display("[FAIL] throttle TURBO->SLEEP immediate cutoff failed");
      err_cnt = err_cnt + 1;
    end else begin
      pass_cnt = pass_cnt + 1;
    end
    @(posedge clk); // Clears bucket_q to 0

    // 4e. CUSTOM 64/256 (25%)
    @(negedge clk);
    pwr_mode_i       = PWR_MODE_CUSTOM;
    custom_credits_i = 8'd64;
    hbm_req_valid_i  = 1'b1;
    grants = 0;
    for (cyc = 0; cyc < 256; cyc = cyc + 1) begin
      @(posedge clk);
      if (hbm_req_grant_o) grants = grants + 1;
    end
    if (grants !== 64) begin
      $display("[FAIL] throttle CUSTOM(64): got %0d/256 grants, exp 64", grants);
      err_cnt = err_cnt + 1;
    end else begin
      $display("  [OK] CUSTOM(64): %0d/256 grants (25.0%%)", grants);
      pass_cnt = pass_cnt + 1;
    end

    // 4f. CUSTOM 192/256 (75%)
    @(negedge clk);
    pwr_mode_i       = PWR_MODE_SLEEP_48W;
    @(posedge clk);
    @(negedge clk);
    pwr_mode_i       = PWR_MODE_CUSTOM;
    custom_credits_i = 8'd192;
    hbm_req_valid_i  = 1'b1;
    grants = 0;
    for (cyc = 0; cyc < 256; cyc = cyc + 1) begin
      @(posedge clk);
      if (hbm_req_grant_o) grants = grants + 1;
    end
    if (grants !== 192) begin
      $display("[FAIL] throttle CUSTOM(192): got %0d/256 grants, exp 192", grants);
      err_cnt = err_cnt + 1;
    end else begin
      $display("  [OK] CUSTOM(192): %0d/256 grants (75.0%%)", grants);
      pass_cnt = pass_cnt + 1;
    end

    // =========================================================================
    // Summary
    // =========================================================================
    if (err_cnt == 0) begin
      $display("[PASS] tb_gc_mem_route: ALL %0d CHECKS PASSED (0 errors)", pass_cnt);
    end else begin
      $display("[FAIL] tb_gc_mem_route: %0d ERRORS (%0d passed)", err_cnt, pass_cnt);
      $fatal(1, "tb_gc_mem_route failed");
    end
    $finish;
  end

endmodule
