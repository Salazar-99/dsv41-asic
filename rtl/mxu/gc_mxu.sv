// SPDX-License-Identifier: Apache-2.0
// gc_mxu — gcore Tri-Mode (MXFP4 / FP8 / BF16) Block-32 Tensor Core.
// Wraps gc_mxu_dot32 with an M_ROWS x N_COLS FP32 accumulator register file
// (zero-bubble RAW forwarding across back-to-back K-tiles) and a fully
// decoupled 2-entry registered output skid buffer (out_valid_o independent of out_ready_i).

`ifndef GC_MXU_SV
`define GC_MXU_SV

`include "gc_pkg.sv"

module gc_mxu import gc_pkg::*; #(
  parameter int unsigned M_ROWS = MAX_M,
  parameter int unsigned N_COLS = 32
) (
  input  logic          clk,
  input  logic          rst_n,
  input  mxu_mode_e     mode_i,
  input  logic          acc_clear_i,
  input  logic          in_valid_i,
  output logic          in_ready_o,
  input  logic [511:0]  act_block_i, // MXFP4/FP8: low 264b = block32_fp8_t; BF16: 512b = block32_bf16_t
  input  logic [511:0]  wgt_block_i, // MXFP4: low 136b = block32_fp4_t; FP8: low 264b = block32_fp8_t; BF16: 512b
  input  logic [3:0]    m_idx_i,
  input  logic [4:0]    n_idx_i,
  output logic          out_valid_o,
  input  logic          out_ready_i,
  output fp32_t         acc_fp32_o,
  output bf16_t         acc_bf16_o,
  output logic [3:0]    out_m_idx_o,
  output logic [4:0]    out_n_idx_o
);

  // ===========================================================================
  // 1. Pipelined K=32 Tri-Mode Dot-Product Engine
  // ===========================================================================
  localparam int unsigned TAG_W = 10; // {acc_clear, m_idx[3:0], n_idx[4:0]}

  logic [TAG_W-1:0] dot_tag_in, dot_tag_out;
  logic             dot_out_valid;
  logic             dot_out_ready;
  fp32_t            dot_fp32;
  bf16_t            dot_bf16_unused;

  assign dot_tag_in = {acc_clear_i, m_idx_i, n_idx_i};

  gc_mxu_dot32 #(
    .TAG_W(TAG_W)
  ) u_dot32 (
    .clk        (clk),
    .rst_n      (rst_n),
    .mode_i     (mode_i),
    .tag_i      (dot_tag_in),
    .in_valid_i (in_valid_i),
    .in_ready_o (in_ready_o),
    .act_block_i(act_block_i),
    .wgt_block_i(wgt_block_i),
    .out_valid_o(dot_out_valid),
    .out_ready_i(dot_out_ready),
    .dot_fp32_o (dot_fp32),
    .dot_bf16_o (dot_bf16_unused),
    .tag_o      (dot_tag_out)
  );

  logic       dot_acc_clear;
  logic [3:0] dot_m_idx;
  logic [4:0] dot_n_idx;

  assign dot_acc_clear = dot_tag_out[9];
  assign dot_m_idx     = dot_tag_out[8:5];
  assign dot_n_idx     = dot_tag_out[4:0];

  // ===========================================================================
  // 2. M_ROWS x N_COLS FP32 Accumulator Register File
  // ===========================================================================
  fp32_t acc_rf_q [0:M_ROWS-1][0:N_COLS-1];

  logic  idx_in_bounds;
  fp32_t prev_acc_fp32;
  fp32_t added_acc_fp32;
  fp32_t next_acc_fp32;
  bf16_t next_acc_bf16;

  assign idx_in_bounds = ({28'd0, dot_m_idx} < M_ROWS) && ({27'd0, dot_n_idx} < N_COLS);

  always @(*) begin
    if (dot_acc_clear || !idx_in_bounds) begin
      prev_acc_fp32 = 32'h0000_0000;
    end else begin
      prev_acc_fp32 = acc_rf_q[dot_m_idx][dot_n_idx];
    end
  end

  gc_fp32_add u_acc_add (
    .a_i  (prev_acc_fp32),
    .b_i  (dot_fp32),
    .sum_o(added_acc_fp32)
  );

  assign next_acc_fp32 = dot_acc_clear ? dot_fp32 : added_acc_fp32;

  gc_fp32_to_bf16_rne u_acc_to_bf16 (
    .in_i (next_acc_fp32),
    .out_o(next_acc_bf16)
  );

  // ===========================================================================
  // 3. Fully Registered 2-Entry Output Skid Buffer
  //    - out_valid_o   = main_valid_q   (no comb path from out_ready_i!)
  //    - dot_out_ready = !skid_valid_q  (no comb path from out_ready_i!)
  // ===========================================================================
  localparam int unsigned PAYLOAD_W = 32 + 16 + 4 + 5; // 57 bits

  logic                 main_valid_q, skid_valid_q;
  logic [PAYLOAD_W-1:0] main_data_q,  skid_data_q;
  logic [PAYLOAD_W-1:0] acc_payload_c;
  logic                 acc_push;

  assign acc_payload_c = {next_acc_fp32, next_acc_bf16, dot_m_idx, dot_n_idx};
  assign dot_out_ready = !skid_valid_q;
  assign acc_push      = dot_out_valid && dot_out_ready;

  assign out_valid_o = main_valid_q;
  assign acc_fp32_o  = main_data_q[56:25];
  assign acc_bf16_o  = main_data_q[24:9];
  assign out_m_idx_o = main_data_q[8:5];
  assign out_n_idx_o = main_data_q[4:0];

  integer rm, rn;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      main_valid_q <= 1'b0;
      skid_valid_q <= 1'b0;
      main_data_q  <= '0;
      skid_data_q  <= '0;
      for (rm = 0; rm < M_ROWS; rm = rm + 1) begin
        for (rn = 0; rn < N_COLS; rn = rn + 1) begin
          acc_rf_q[rm][rn] <= 32'h0000_0000;
        end
      end
    end else begin
      // Update accumulator register file strictly on accepted dot32 beat
      if (acc_push && idx_in_bounds) begin
        acc_rf_q[dot_m_idx][dot_n_idx] <= next_acc_fp32;
      end

      // 2-entry skid buffer transitions
      if (skid_valid_q) begin
        // Main and skid are both full; acc_push is guaranteed 0
        if (out_ready_i) begin
          main_data_q  <= skid_data_q;
          main_valid_q <= 1'b1;
          skid_valid_q <= 1'b0;
        end
      end else begin
        // Skid is empty
        if (!main_valid_q) begin
          if (acc_push) begin
            main_data_q  <= acc_payload_c;
            main_valid_q <= 1'b1;
          end
        end else begin
          // Main is valid, skid is empty
          if (out_ready_i) begin
            if (acc_push) begin
              main_data_q  <= acc_payload_c;
              main_valid_q <= 1'b1;
            end else begin
              main_valid_q <= 1'b0;
            end
          end else if (acc_push) begin
            // Downstream stalled while new beat arrives -> absorb into skid
            skid_data_q  <= acc_payload_c;
            skid_valid_q <= 1'b1;
          end
        end
      end
    end
  end
endmodule

`endif // GC_MXU_SV
