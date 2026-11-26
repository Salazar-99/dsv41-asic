// SPDX-License-Identifier: Apache-2.0
// gc_mem_route.sv — Top-Level Modality-Aware MoE Router, 64-bit Prime-Hash
// Engram Gather AGU, 3x3 Vision Unfold DMA AGU, and gbox HBM Token-Bucket Throttle.

`timescale 1ns/1ps
`include "gc_pkg.sv"

module gc_mem_route import gc_pkg::*; #(
  parameter int unsigned N_EXPERTS = TINY_N_ROUTED_EXP,
  parameter int unsigned TOP_K     = TINY_TOP_K_EXP
) (
  input  logic                         clk,
  input  logic                         rst_n,
  input  pwr_mode_e                    pwr_mode_i,
  input  logic [7:0]                   custom_credits_i,
  // Modality-aware Top-K MoE Router (SRAM-pinned bias / bias_vl)
  input  logic                         route_valid_i,
  output logic                         route_ready_o,
  input  logic [31:0]                  token_pos_i,
  input  logic                         img_span_en_i,
  input  logic [31:0]                  img_span_start_i,
  input  logic [31:0]                  img_span_end_i,
  input  logic [N_EXPERTS-1:0][31:0]   gate_scores_i,
  input  logic [N_EXPERTS-1:0][31:0]   bias_text_i,
  input  logic [N_EXPERTS-1:0][31:0]   bias_vl_i,
  output logic                         route_out_valid_o,
  output logic [TOP_K-1:0][15:0]       topk_expert_ids_o,
  output logic [TOP_K-1:0][31:0]       topk_expert_weights_o,
  // 64-bit Prime-Hash Engram Gather AGU
  input  logic                         eng_valid_i,
  output logic                         eng_ready_o,
  input  logic [3:0][31:0]             ngram_tokens_i,
  input  logic [3:0][63:0]             hash_mults_i,
  input  logic [63:0]                  prime_mod_i,
  input  logic [HBM_ADDR_W-1:0]        table_base_addr_i,
  input  logic [15:0]                  row_stride_bytes_i,
  output logic                         eng_addr_valid_o,
  output logic [HBM_ADDR_W-1:0]        eng_hbm_addr_o,
  // HBM Token-Bucket Throttle & 3x3 Vision Unfold Address Generator
  input  logic                         hbm_req_valid_i,
  output logic                         hbm_req_grant_o,
  input  logic [15:0]                  vit_h_i,
  input  logic [15:0]                  vit_w_i,
  input  logic [31:0]                  unfold_linear_idx_i,
  output logic [31:0]                  unfold_src_patch_idx_o,
  output logic                         unfold_zero_pad_o
);

  gc_moe_vl_router #(
    .N_EXPERTS (N_EXPERTS),
    .TOP_K     (TOP_K)
  ) u_moe_vl_router (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .route_valid_i         (route_valid_i),
    .route_ready_o         (route_ready_o),
    .token_pos_i           (token_pos_i),
    .img_span_en_i         (img_span_en_i),
    .img_span_start_i      (img_span_start_i),
    .img_span_end_i        (img_span_end_i),
    .gate_scores_i         (gate_scores_i),
    .bias_text_i           (bias_text_i),
    .bias_vl_i             (bias_vl_i),
    .route_out_valid_o     (route_out_valid_o),
    .topk_expert_ids_o     (topk_expert_ids_o),
    .topk_expert_weights_o (topk_expert_weights_o)
  );

  gc_engram_hash_agu u_engram_hash_agu (
    .clk                (clk),
    .rst_n              (rst_n),
    .eng_valid_i        (eng_valid_i),
    .eng_ready_o        (eng_ready_o),
    .ngram_tokens_i     (ngram_tokens_i),
    .hash_mults_i       (hash_mults_i),
    .prime_mod_i        (prime_mod_i),
    .table_base_addr_i  (table_base_addr_i),
    .row_stride_bytes_i (row_stride_bytes_i),
    .eng_addr_valid_o   (eng_addr_valid_o),
    .eng_hbm_addr_o     (eng_hbm_addr_o)
  );

  gc_vision_unfold_throttle u_vision_unfold_throttle (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .pwr_mode_i             (pwr_mode_i),
    .custom_credits_i       (custom_credits_i),
    .hbm_req_valid_i        (hbm_req_valid_i),
    .hbm_req_grant_o        (hbm_req_grant_o),
    .vit_h_i                (vit_h_i),
    .vit_w_i                (vit_w_i),
    .unfold_linear_idx_i    (unfold_linear_idx_i),
    .unfold_src_patch_idx_o (unfold_src_patch_idx_o),
    .unfold_zero_pad_o      (unfold_zero_pad_o)
  );

endmodule : gc_mem_route
