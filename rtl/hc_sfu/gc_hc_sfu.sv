// SPDX-License-Identifier: Apache-2.0
// gcore Hyper-Connection Highway SRAM + Sinkhorn Mixer + Vector SFU Top (gc_hc_sfu.sv)

`include "gc_pkg.sv"

module gc_hc_sfu import gc_pkg::*; #(
  parameter int unsigned MODEL_DIM      = TINY_MODEL_DIM,
  parameter int unsigned SINKHORN_ITERS = 4
) (
  input  logic                     clk,
  input  logic                     rst_n,
  input  logic                     hw_bank_swap_i,
  // Stationary 4-stream Highway SRAM port (strictly 1-cycle read latency)
  input  logic                     hw_wr_en_i,
  input  logic [3:0]               hw_wr_row_i,
  input  logic [1:0]               hw_wr_stream_i,
  input  logic [15:0]              hw_wr_col_i,
  input  bf16_t                    hw_wr_data_i,
  input  logic                     hw_rd_en_i,
  input  logic [3:0]               hw_rd_row_i,
  input  logic [1:0]               hw_rd_stream_i,
  input  logic [15:0]              hw_rd_col_i,
  output bf16_t                    hw_rd_data_o,
  output logic                     hw_rd_valid_o,
  // Iterative 4x4 Sinkhorn-Knopp Doubly-Stochastic Mixer
  input  logic                     sink_valid_i,
  output logic                     sink_ready_o,
  input  logic [3:0][3:0][31:0]    sink_logits_i,
  output logic                     sink_out_valid_o,
  output logic [3:0][3:0][31:0]    sink_mat_o,
  // Vector SFU streaming datapath
  input  sfu_op_e                  sfu_op_i,
  input  logic                     sfu_valid_i,
  output logic                     sfu_ready_o,
  input  bf16_t                    sfu_in_a_i,
  input  bf16_t                    sfu_in_b_i,
  input  fp32_t                    sfu_aux_f32_i,
  output logic                     sfu_out_valid_o,
  output bf16_t                    sfu_out_bf16_o
);

  gc_highway_sram #(
    .MODEL_DIM (MODEL_DIM)
  ) u_highway_sram (
    .clk            (clk),
    .rst_n          (rst_n),
    .hw_bank_swap_i (hw_bank_swap_i),
    .hw_wr_en_i     (hw_wr_en_i),
    .hw_wr_row_i    (hw_wr_row_i),
    .hw_wr_stream_i (hw_wr_stream_i),
    .hw_wr_col_i    (hw_wr_col_i),
    .hw_wr_data_i   (hw_wr_data_i),
    .hw_rd_en_i     (hw_rd_en_i),
    .hw_rd_row_i    (hw_rd_row_i),
    .hw_rd_stream_i (hw_rd_stream_i),
    .hw_rd_col_i    (hw_rd_col_i),
    .hw_rd_data_o   (hw_rd_data_o),
    .hw_rd_valid_o  (hw_rd_valid_o)
  );

  gc_sinkhorn_mix #(
    .SINKHORN_ITERS (SINKHORN_ITERS)
  ) u_sinkhorn_mix (
    .clk              (clk),
    .rst_n            (rst_n),
    .sink_valid_i     (sink_valid_i),
    .sink_ready_o     (sink_ready_o),
    .sink_logits_i    (sink_logits_i),
    .sink_out_valid_o (sink_out_valid_o),
    .sink_mat_o       (sink_mat_o)
  );

  gc_vector_sfu u_vector_sfu (
    .clk             (clk),
    .rst_n           (rst_n),
    .sfu_op_i        (sfu_op_i),
    .sfu_valid_i     (sfu_valid_i),
    .sfu_ready_o     (sfu_ready_o),
    .sfu_in_a_i      (sfu_in_a_i),
    .sfu_in_b_i      (sfu_in_b_i),
    .sfu_aux_f32_i   (sfu_aux_f32_i),
    .sfu_out_valid_o (sfu_out_valid_o),
    .sfu_out_bf16_o  (sfu_out_bf16_o)
  );

endmodule : gc_hc_sfu
