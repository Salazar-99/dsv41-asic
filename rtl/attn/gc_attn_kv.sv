// SPDX-License-Identifier: Apache-2.0
// gc_attn_kv.sv — 1M-Context MLA, ReLU Sparse Indexer + Top-K Selector,
// Inline KV-FP4 Streaming Codec, Online Sink-Softmax & ViT Dense SDPA Unit.

`include "gc_pkg.sv"

module gc_attn_kv import gc_pkg::*; #(
  parameter int unsigned HEAD_DIM = 32,
  parameter int unsigned IDX_TOPK = 4
) (
  input  logic                        clk,
  input  logic                        rst_n,
  input  kv_fp4_mode_e                kv_mode_i,
  input  logic                        vit_dense_mode_i,
  input  fp32_t                       attn_sink_i,
  // KV-FP4 streaming compressor (BF16x32 -> FP4x32 + scale)
  input  logic                        kv_pack_valid_i,
  output logic                        kv_pack_ready_o,
  input  block32_bf16_t               kv_bf16_in_i,
  output logic                        kv_pack_out_valid_o,
  output block32_fp4_t                kv_fp4_out_o,
  // KV-FP4 streaming decompressor (FP4x32 + scale -> BF16x32)
  input  logic                        kv_unpack_valid_i,
  output logic                        kv_unpack_ready_o,
  input  block32_fp4_t                kv_fp4_in_i,
  output logic                        kv_unpack_out_valid_o,
  output block32_bf16_t               kv_bf16_out_o,
  // ReLU Sparse Indexer + Streaming Top-K Selector
  input  logic                        idx_valid_i,
  output logic                        idx_ready_o,
  input  logic                        idx_first_i,
  input  logic                        idx_last_i,
  input  fp32_t                       idx_raw_dot_i,
  input  fp32_t                       idx_head_weight_i,
  input  logic [15:0]                 idx_block_id_i,
  output logic                        topk_valid_o,
  output logic [IDX_TOPK-1:0][15:0]   topk_block_ids_o,
  // Online Softmax w/ Learned Sink (causal MLA or dense ViT SDPA)
  input  logic                        smax_valid_i,
  output logic                        smax_ready_o,
  input  logic                        smax_first_i,
  input  logic                        smax_last_i,
  input  fp32_t                       smax_logit_i,
  input  bf16_t                       smax_val_i,
  output logic                        smax_out_valid_o,
  output bf16_t                       smax_out_bf16_o
);

  // 1. Inline KV-FP4 Streaming Compressor & Decompressor
  gc_kv_fp4_codec #(
    .HEAD_DIM (HEAD_DIM)
  ) u_kv_fp4_codec (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .kv_mode_i             (kv_mode_i),
    .kv_pack_valid_i       (kv_pack_valid_i),
    .kv_pack_ready_o       (kv_pack_ready_o),
    .kv_bf16_in_i          (kv_bf16_in_i),
    .kv_pack_out_valid_o   (kv_pack_out_valid_o),
    .kv_fp4_out_o          (kv_fp4_out_o),
    .kv_unpack_valid_i     (kv_unpack_valid_i),
    .kv_unpack_ready_o     (kv_unpack_ready_o),
    .kv_fp4_in_i           (kv_fp4_in_i),
    .kv_unpack_out_valid_o (kv_unpack_out_valid_o),
    .kv_bf16_out_o         (kv_bf16_out_o)
  );

  // 2. ReLU Sparse Indexer + Streaming Top-K Selector
  gc_sparse_indexer_topk #(
    .IDX_TOPK (IDX_TOPK)
  ) u_sparse_indexer_topk (
    .clk               (clk),
    .rst_n             (rst_n),
    .idx_valid_i       (idx_valid_i),
    .idx_ready_o       (idx_ready_o),
    .idx_first_i       (idx_first_i),
    .idx_last_i        (idx_last_i),
    .idx_raw_dot_i     (idx_raw_dot_i),
    .idx_head_weight_i (idx_head_weight_i),
    .idx_block_id_i    (idx_block_id_i),
    .topk_valid_o      (topk_valid_o),
    .topk_block_ids_o  (topk_block_ids_o)
  );

  // 3. Single-Pass Online Softmax with Learned Sink / ViT Dense SDPA
  gc_online_softmax_sink #(
    .HEAD_DIM (HEAD_DIM)
  ) u_online_softmax_sink (
    .clk              (clk),
    .rst_n            (rst_n),
    .vit_dense_mode_i (vit_dense_mode_i),
    .attn_sink_i      (attn_sink_i),
    .smax_valid_i     (smax_valid_i),
    .smax_ready_o     (smax_ready_o),
    .smax_first_i     (smax_first_i),
    .smax_last_i      (smax_last_i),
    .smax_logit_i     (smax_logit_i),
    .smax_val_i       (smax_val_i),
    .smax_out_valid_o (smax_out_valid_o),
    .smax_out_bf16_o  (smax_out_bf16_o)
  );

endmodule : gc_attn_kv
