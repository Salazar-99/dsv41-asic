// SPDX-License-Identifier: Apache-2.0
// gc_sparse_indexer_topk.sv — ReLU Sparse Indexer + Streaming Top-K Selector
// Computes score = max(idx_raw_dot_i, 0.0) * idx_head_weight_i in synthesizable FP32
// and maintains a descending sorted IDX_TOPK insertion-sort register array.
// Ties break deterministically by smaller block_id (permutation-invariant).

`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_sparse_indexer_topk import gc_pkg::*; #(
  parameter int unsigned IDX_TOPK = 4
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      idx_valid_i,
  output logic                      idx_ready_o,
  input  logic                      idx_first_i,
  input  logic                      idx_last_i,
  input  fp32_t                     idx_raw_dot_i,
  input  fp32_t                     idx_head_weight_i,
  input  logic [15:0]               idx_block_id_i,
  output logic                      topk_valid_o,
  output logic [IDX_TOPK-1:0][15:0] topk_block_ids_o
);

  // Always ready (1 item/cycle streaming, zero bubbles between sequences)
  assign idx_ready_o = 1'b1;

  // ===========================================================================
  // Synthesizable FP32 ReLU + FP32 RNE Multiplier + Sortable Key Conversion
  // ===========================================================================

  // ReLU in FP32: negative, zero, subnormal, or NaN -> +0.0
  function automatic fp32_t fp32_relu(input fp32_t x);
    begin
      if (x[31] || (x[30:23] == 8'h00) || ((x[30:23] == 8'hFF) && (x[22:0] != 23'd0)))
        fp32_relu = 32'h0000_0000;
      else
        fp32_relu = x;
    end
  endfunction

  // Synthesizable IEEE-754 FP32 multiply (RNE, flush subnormals to 0, saturate Inf, NaN -> 0)
  function automatic fp32_t fp32_mul(input fp32_t a, input fp32_t b);
    logic        sa, sb, sr;
    logic [7:0]  ea, eb;
    logic [22:0] ma, mb;
    logic [47:0] prod;
    logic [22:0] mant;
    logic        grd, rnd, stk, rup;
    logic [23:0] mant_r;
    logic signed [10:0] er;
    begin
      sa = a[31]; ea = a[30:23]; ma = a[22:0];
      sb = b[31]; eb = b[30:23]; mb = b[22:0];
      sr = sa ^ sb;

      // Flush zero/subnormals and NaN to +0.0
      if ((ea == 8'h00) || (eb == 8'h00) ||
          ((ea == 8'hFF) && (ma != 23'd0)) ||
          ((eb == 8'hFF) && (mb != 23'd0))) begin
        fp32_mul = 32'h0000_0000;
      end else if ((ea == 8'hFF) || (eb == 8'hFF)) begin
        fp32_mul = {sr, 8'hFE, 23'h7FFFFF};
      end else begin
        prod = {24'd0, 1'b1, ma} * {24'd0, 1'b1, mb};
        if (prod[47]) begin
          mant = prod[46:24];
          grd  = prod[23];
          rnd  = prod[22];
          stk  = |prod[21:0];
          er   = $signed({3'b000, ea}) + $signed({3'b000, eb}) - 11'sd126;
        end else begin
          mant = prod[45:23];
          grd  = prod[22];
          rnd  = prod[21];
          stk  = |prod[20:0];
          er   = $signed({3'b000, ea}) + $signed({3'b000, eb}) - 11'sd127;
        end

        rup    = grd & (rnd | stk | mant[0]);
        mant_r = {1'b0, mant} + {23'd0, rup};
        if (mant_r[23]) begin
          er   = er + 11'sd1;
          mant = 23'd0;
        end else begin
          mant = mant_r[22:0];
        end

        if (er <= 11'sd0)
          fp32_mul = 32'h0000_0000;
        else if (er >= 11'sd255)
          fp32_mul = {sr, 8'hFE, 23'h7FFFFF};
        else
          fp32_mul = {sr, er[7:0], mant};
      end
    end
  endfunction

  // Monotonic unsigned sort key for IEEE-754 FP32 (canonicalizes -0.0 to +0.0)
  function automatic logic [31:0] fp32_to_sort_key(input fp32_t x);
    logic [31:0] canon;
    begin
      canon = (x[30:0] == 31'd0) ? 32'h0000_0000 : x;
      if (canon[31])
        fp32_to_sort_key = ~canon;
      else
        fp32_to_sort_key = canon | 32'h8000_0000;
    end
  endfunction

  // ===========================================================================
  // 3-Stage Pipelined FP32 ReLU * Weight (via gc_fp32_mul_pipe) + Sort Key
  // ===========================================================================
  fp32_t       relu_dot_c;
  logic        mul_out_valid_w;
  fp32_t       score_fp32_w;
  logic [31:0] in_key_c;

  // Delay-matched control/block_id shift register (3 cycles matching gc_fp32_mul_pipe)
  logic [2:0]  d_first_q;
  logic [2:0]  d_last_q;
  logic [15:0] d_id_q [0:2];

  assign relu_dot_c = fp32_relu(idx_raw_dot_i);

  gc_fp32_mul_pipe u_score_mul (
    .clk         (clk),
    .rst_n       (rst_n),
    .in_valid_i  (idx_valid_i),
    .a_i         (relu_dot_c),
    .b_i         (idx_head_weight_i),
    .out_valid_o (mul_out_valid_w),
    .prod_o      (score_fp32_w)
  );

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      d_first_q <= 3'd0;
      d_last_q  <= 3'd0;
      d_id_q[0] <= 16'd0;
      d_id_q[1] <= 16'd0;
      d_id_q[2] <= 16'd0;
    end else begin
      d_first_q <= {d_first_q[1:0], idx_first_i};
      d_last_q  <= {d_last_q[1:0],  idx_last_i};
      d_id_q[0] <= idx_block_id_i;
      d_id_q[1] <= d_id_q[0];
      d_id_q[2] <= d_id_q[1];
    end
  end

  wire        pipe_first_w = d_first_q[2];
  wire        pipe_last_w  = d_last_q[2];
  wire [15:0] pipe_id_w    = d_id_q[2];

  // ===========================================================================
  // Streaming Insertion-Sort Register Array (Descending by score, then asc ID)
  // ===========================================================================
  logic [IDX_TOPK-1:0]       reg_valid;
  logic [IDX_TOPK-1:0][31:0] reg_key;
  logic [IDX_TOPK-1:0][15:0] reg_id;

  logic [IDX_TOPK-1:0]       cur_valid_c;
  logic [IDX_TOPK-1:0][31:0] cur_key_c;
  logic [IDX_TOPK-1:0][15:0] cur_id_c;
  logic [IDX_TOPK-1:0]       beats_c;

  logic [IDX_TOPK-1:0]       nxt_valid_c;
  logic [IDX_TOPK-1:0][31:0] nxt_key_c;
  logic [IDX_TOPK-1:0][15:0] nxt_id_c;

  always @* begin
    in_key_c = fp32_to_sort_key(score_fp32_w);
  end

  genvar gk;
  generate
    for (gk = 0; gk < IDX_TOPK; gk = gk + 1) begin : gen_topk_cmp
      assign cur_valid_c[gk] = pipe_first_w ? 1'b0  : reg_valid[gk];
      assign cur_key_c[gk]   = pipe_first_w ? 32'd0 : reg_key[gk];
      assign cur_id_c[gk]    = pipe_first_w ? 16'd0 : reg_id[gk];

      assign beats_c[gk] = (!cur_valid_c[gk]) ||
                           (in_key_c > cur_key_c[gk]) ||
                           ((in_key_c == cur_key_c[gk]) && (pipe_id_w < cur_id_c[gk]));
    end

    for (gk = 0; gk < IDX_TOPK; gk = gk + 1) begin : gen_topk_ins
      if (gk == 0) begin : gen_slot0
        always @* begin
          if (!beats_c[0]) begin
            nxt_valid_c[0] = cur_valid_c[0];
            nxt_key_c[0]   = cur_key_c[0];
            nxt_id_c[0]    = cur_id_c[0];
          end else begin
            nxt_valid_c[0] = 1'b1;
            nxt_key_c[0]   = in_key_c;
            nxt_id_c[0]    = pipe_id_w;
          end
        end
      end else begin : gen_slotn
        always @* begin
          if (!beats_c[gk]) begin
            nxt_valid_c[gk] = cur_valid_c[gk];
            nxt_key_c[gk]   = cur_key_c[gk];
            nxt_id_c[gk]    = cur_id_c[gk];
          end else if (!beats_c[gk-1]) begin
            nxt_valid_c[gk] = 1'b1;
            nxt_key_c[gk]   = in_key_c;
            nxt_id_c[gk]    = pipe_id_w;
          end else begin
            nxt_valid_c[gk] = cur_valid_c[gk-1];
            nxt_key_c[gk]   = cur_key_c[gk-1];
            nxt_id_c[gk]    = cur_id_c[gk-1];
          end
        end
      end
    end
  endgenerate

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      reg_valid        <= '0;
      reg_key          <= '0;
      reg_id           <= '0;
      topk_valid_o     <= 1'b0;
      topk_block_ids_o <= '0;
    end else begin
      topk_valid_o <= mul_out_valid_w && pipe_last_w;
      if (mul_out_valid_w) begin
        reg_valid <= nxt_valid_c;
        reg_key   <= nxt_key_c;
        reg_id    <= nxt_id_c;
        if (pipe_last_w) begin
          topk_block_ids_o <= nxt_id_c;
        end
      end
    end
  end

endmodule : gc_sparse_indexer_topk
