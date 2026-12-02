// SPDX-License-Identifier: Apache-2.0
// Zero-ISA Hardwired 4-Phase Layer Sequencer (SPEC.md Section 7)
// Sequences:
//   FSM_IDLE -> FSM_NVME_BOOT_LOAD -> FSM_HOST_INGRESS_DMA ->
//   (if n_image_spans > 0) FSM_VISION_PREFILL ->
//   FSM_BACKBONE_PREFILL ->
//   autonomous decode loop [FSM_DSPARK_DRAFT -> FSM_BACKBONE_VERIFY -> FSM_VERIFY_ACCEPT] ->
//   FSM_REQ_COMPLETE

`ifndef GC_LAYER_FSM_SV
`define GC_LAYER_FSM_SV

`include "gc_pkg.sv"

module gc_layer_fsm import gc_pkg::*; #(
  parameter int unsigned N_LAYERS       = FULL_N_LAYERS,
  parameter int unsigned N_MTP_LAYERS   = FULL_N_MTP_LAYERS,
  parameter int unsigned DSPARK_BLK     = DSPARK_BLK_DEFAULT,
  parameter int unsigned VOCAB_SIZE     = FULL_VOCAB_SIZE,
  parameter int unsigned IMAGE_TOKEN_ID = FULL_IMAGE_TOKEN_ID,
  parameter int unsigned EOS_TOKEN_ID   = 32'd2,
  parameter int unsigned SHARD_LANES    = 4
) (
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic [1:0]            rank_id_i,

  // Boot & Power Interface
  input  logic                  boot_start_pulse_i,
  input  logic [63:0]           boot_src_addr_i,
  input  logic [15:0]           boot_shard_count_i,
  output logic                  boot_done_o,
  input  pwr_mode_e             pwr_mode_i,
  output pwr_mode_e             bcast_pwr_mode_o,

  // Host Request / Token Batch Streaming Interface (active on rank 0)
  input  logic                  req_valid_i,
  output logic                  req_ready_o,
  input  gc_host_req_desc_t     req_desc_i,

  output logic                  tok_batch_valid_o,
  input  logic                  tok_batch_ready_i,
  output gc_host_tok_batch_t    tok_batch_o,

  // gcore Compute Tile Array Command / Completion Interface
  output logic                  tile_cmd_valid_o,
  input  logic                  tile_cmd_ready_i,
  output logic [2:0]            tile_cmd_op_o,
  output mxu_mode_e             tile_mxu_mode_o,
  output sfu_op_e               tile_sfu_op_o,
  output kv_fp4_mode_e          tile_kv_mode_o,
  output logic [5:0]            tile_layer_id_o,
  output logic [7:0]            tile_active_m_o,
  output logic [31:0]           tile_token_pos_o,
  output logic [31:0]           tile_step_seed_o,
  output logic [3:0]            tile_slot_idx_o,
  output logic                  tile_is_draft_o,
  output logic [63:0]           tile_in_vec_o,
  input  logic                  tile_done_valid_i,
  output logic                  tile_done_ready_o,
  input  logic [63:0]           tile_out_vec_i,
  input  bf16_t                 tile_max_logit_i,
  input  logic [31:0]           tile_best_tok_i,

  // SRAM-Pinned MoE Router, Engram Prefetch AGU, & Vision Unfold Triggers
  output logic                  moe_route_valid_o,
  input  logic                  moe_route_ready_i,
  input  logic                  moe_route_done_i,
  output logic                  moe_img_span_en_o,
  output logic [31:0]           moe_img_span_start_o,
  output logic [31:0]           moe_img_span_end_o,

  output logic                  eng_prefetch_valid_o,
  input  logic                  eng_prefetch_ready_i,
  input  logic                  eng_prefetch_done_i,
  output logic                  eng_table_idx_o,

  output logic                  vis_unfold_trig_o,
  output logic [15:0]           vis_grid_h_o,
  output logic [15:0]           vis_grid_w_o,

  // Local HBM4 Transfer Request Interface
  output logic                  hbm_op_valid_o,
  output logic                  hbm_op_wr_o,
  output logic [HBM_ADDR_W-1:0] hbm_op_addr_o,
  output logic [HBM_DATA_W-1:0] hbm_op_wdata_o,
  input  logic                  hbm_op_ready_i,
  input  logic                  hbm_op_done_i,

  // UCIe 2x2 Mesh Collective Engine Interface
  output logic                  coll_valid_o,
  input  logic                  coll_ready_i,
  output ucie_op_e              coll_op_o,
  output logic [7:0]            coll_tag_o,
  output logic [255:0]          coll_shards_o,
  output bf16_t                 coll_logit_o,
  output logic [31:0]           coll_tok_id_o,
  output logic [15:0]           coll_bcast_idx_o,
  output logic [223:0]          coll_bcast_payload_o,

  input  logic                  coll_done_valid_i,
  output logic                  coll_done_ready_o,
  input  logic [7:0]            coll_done_tag_i,
  input  logic [63:0]           coll_reduced_shard_i,
  input  logic [255:0]          coll_gathered_shards_i,
  input  bf16_t                 coll_best_logit_i,
  input  logic [31:0]           coll_best_tok_id_i,
  input  logic [15:0]           coll_bcast_idx_i,
  input  logic [223:0]          coll_bcast_payload_i,

  // Status, KV Cache Commit/Rollback & Layer ROM Observability
  output fsm_phase_e            fsm_phase_o,
  output logic [7:0]            active_m_o,
  output logic [31:0]           kv_commit_pos_o,
  output logic                  kv_rollback_pulse_o,
  output logic [7:0]            kv_rollback_count_o,
  output layer_attr_t           cur_layer_attr_o
);

  localparam logic [2:0] OP_MXU_TILE    = 3'd0;
  localparam logic [2:0] OP_ATTN_MLA    = 3'd1;
  localparam logic [2:0] OP_ATTN_VIT    = 3'd2;
  localparam logic [2:0] OP_HC_SINKHORN = 3'd3;
  localparam logic [2:0] OP_SFU_VEC     = 3'd4;
  localparam logic [2:0] OP_KV_PACK     = 3'd5;
  localparam logic [2:0] OP_LM_LOGIT    = 3'd6;

  localparam logic [7:0] BCAST_TAG_BOOT = 8'hB0;
  localparam logic [7:0] BCAST_TAG_REQ  = 8'hA0;

  localparam int unsigned EFF_DSPARK_BLK = (DSPARK_BLK > 8) ? 8 : ((DSPARK_BLK < 1) ? 1 : DSPARK_BLK);

  // ===========================================================================
  // 1. Static layer_attr_t ROM (SPEC.md Sections 2, 6, 7)
  // ===========================================================================
  function automatic layer_attr_t get_layer_attr(input logic [5:0] lid);
    layer_attr_t attr;
    begin
      attr = '0;
      if (N_LAYERS <= 4) begin
        case (lid[1:0])
          2'd0: begin
            attr.is_kv_source    = 1'b1;
            attr.is_index_source = 1'b1;
            attr.compress_ratio  = 4'd2;
            attr.kv_src_layer_id = 6'd0;
          end
          2'd1: begin
            attr.has_engram       = 1'b1;
            attr.engram_table_idx = 1'b0;
            attr.compress_ratio   = 4'd2;
            attr.kv_src_layer_id  = 6'd0;
          end
          2'd2: begin
            attr.is_cand_source  = 1'b1;
            attr.compress_ratio  = 4'd4;
            attr.kv_src_layer_id = 6'd0;
          end
          default: begin
            attr.compress_ratio  = 4'd1;
            attr.kv_src_layer_id = 6'd0;
          end
        endcase
      end else begin
        attr.has_engram       = (lid == 6'd1) || (lid == 6'd14);
        attr.engram_table_idx = (lid == 6'd14);
        attr.is_kv_source     = (lid[1:0] == 2'd0);
        attr.is_index_source  = (lid[2:0] == 3'd0);
        attr.is_cand_source   = (lid[1:0] == 2'd2);
        attr.compress_ratio   = (lid[1:0] == 2'd0) ? 4'd2 : 4'd1;
        attr.kv_src_layer_id  = {lid[5:2], 2'b00};
      end
      get_layer_attr = attr;
    end
  endfunction

  // ===========================================================================
  // 2. Sequencer State & Internal Sub-State Definitions
  // ===========================================================================
  typedef enum logic [4:0] {
    S_IDLE_WAIT      = 5'd0,
    S_BCAST_LAUNCH   = 5'd1,
    S_BCAST_WAIT     = 5'd2,
    S_BOOT_HBM       = 5'd3,
    S_BOOT_BARRIER   = 5'd4,
    S_INGRESS_HBM    = 5'd5,
    S_INGRESS_BARR   = 5'd6,
    S_VIS_PATCH      = 5'd7,
    S_VIS_SDPA       = 5'd8,
    S_VIS_UNFOLD     = 5'd9,
    S_VIS_ALLGATHER  = 5'd10,
    S_BB_ATTN_ENG    = 5'd11,
    S_BB_ATTN_RS     = 5'd12,
    S_BB_MOE_ROUTE   = 5'd13,
    S_BB_MOE_HBM     = 5'd14,
    S_BB_MOE_MXU     = 5'd15,
    S_BB_MOE_RS      = 5'd16,
    S_BB_LM_LOGIT    = 5'd17,
    S_BB_LM_TOPK     = 5'd18,
    S_DR_MTP_MXU     = 5'd19,
    S_DR_MTP_RS      = 5'd20,
    S_DR_LOGIT       = 5'd21,
    S_DR_TOPK        = 5'd22,
    S_VER_COMPARE    = 5'd23,
    S_VER_EMIT_TOK   = 5'd24,
    S_VER_BARRIER    = 5'd25,
    S_COMPLETE_BARR  = 5'd26
  } sub_state_e;

  fsm_phase_e  phase_r;
  sub_state_e  sub_r;

  logic        boot_done_r;
  logic        bcast_is_boot_r;
  pwr_mode_e   bcast_pwr_r;
  logic [15:0] boot_shards_rem_r;
  logic [63:0] boot_src_addr_r;

  logic [31:0] req_seq_id_r;
  logic [31:0] req_start_pos_r;
  logic [31:0] req_prompt_len_r;
  logic [31:0] req_max_new_r;
  logic [15:0] req_n_img_spans_r;
  logic [15:0] req_img_h_r;
  logic [15:0] req_img_w_r;
  logic [31:0] req_seed_r;

  logic [5:0]  layer_idx_r;
  logic [3:0]  mtp_idx_r;
  logic [3:0]  slot_idx_r;
  logic [3:0]  k_draft_r;
  logic [7:0]  active_m_r;
  logic        in_verify_r;

  logic [31:0] cur_pos_r;
  logic [31:0] kv_commit_pos_r;
  logic        kv_rollback_pulse_r;
  logic [7:0]  kv_rollback_cnt_r;
  logic [31:0] tokens_emitted_r;
  logic [31:0] step_idx_r;
  logic [31:0] cycle_cnt_r;
  logic [31:0] step_start_cyc_r;
  logic [31:0] anchor_tok_r;

  // Unpacked token buffers (100% Icarus/Yosys/Verilator safe for dynamic indexing)
  logic [31:0]        draft_toks_r  [0:7];
  logic [31:0]        target_toks_r [0:8];
  gc_host_tok_batch_t tok_batch_r;
  logic               next_is_eos_r;
  logic [31:0]        next_tokens_emitted_r;

  logic [63:0] hidden_vec_r;

  logic        cmd_issued_r;
  logic        tile_done_seen_r;
  logic        eng_issued_r;
  logic        eng_done_seen_r;
  logic        route_issued_r;
  logic        hbm_issued_r;
  logic        coll_issued_r;
  logic        tok_emit_sent_r;
  logic [7:0]  coll_tag_cnt_r;

  layer_attr_t cur_attr;
  assign cur_attr         = get_layer_attr(layer_idx_r);
  assign cur_layer_attr_o = cur_attr;

  assign fsm_phase_o         = phase_r;
  assign active_m_o          = active_m_r;
  assign boot_done_o         = boot_done_r;
  assign bcast_pwr_mode_o    = bcast_pwr_r;
  assign kv_commit_pos_o     = kv_commit_pos_r;
  assign kv_rollback_pulse_o = kv_rollback_pulse_r;
  assign kv_rollback_count_o = kv_rollback_cnt_r;

  assign moe_img_span_en_o    = (req_n_img_spans_r != 16'd0);
  assign moe_img_span_start_o = req_start_pos_r;
  assign moe_img_span_end_o   = req_start_pos_r + {16'd0, req_n_img_spans_r};
  assign eng_table_idx_o      = cur_attr.engram_table_idx;
  assign vis_grid_h_o         = req_img_h_r;
  assign vis_grid_w_o         = req_img_w_r;

  assign req_ready_o = (rank_id_i == 2'd0) && (phase_r == FSM_IDLE) &&
                       (sub_r == S_IDLE_WAIT) && !boot_start_pulse_i;

  // ===========================================================================
  // 3. Speculative Verification Comparator (Parallel Prefix Tree over 8 slots)
  // ===========================================================================
  logic [31:0] rem_tokens_r;
  logic [31:0] next_rem_tokens_r;
  logic [3:0]  rem_clamped_r;
  logic [7:0]  ver_n_acc_w;
  logic        ver_is_eos_w;
  logic [31:0] ver_acc_u [0:8];
  logic [31:0] ver_last_tok_w;

  // Parallel per-slot comparisons (breaks 8-deep serial comparator chain)
  logic [7:0]  slot_match_w;
  logic [8:0]  slot_eos_w;
  logic [8:0]  slot_acc_w;

  always @(*) begin
    for (int i = 0; i < 8; i = i + 1) begin
      slot_match_w[i] = (draft_toks_r[i] == target_toks_r[i]) &&
                        (i[3:0] < k_draft_r) &&
                        ((i[3:0] + 4'd1) < rem_clamped_r);
    end
    for (int i = 0; i < 9; i = i + 1) begin
      slot_eos_w[i] = (target_toks_r[i] == EOS_TOKEN_ID);
    end

    // Parallel prefix-AND for accepted slots (depth <= 4 gates)
    slot_acc_w[0] = 1'b1;
    slot_acc_w[1] = slot_match_w[0] & ~slot_eos_w[0];
    slot_acc_w[2] = slot_acc_w[1]   & slot_match_w[1] & ~slot_eos_w[1];
    slot_acc_w[3] = slot_acc_w[2]   & slot_match_w[2] & ~slot_eos_w[2];
    slot_acc_w[4] = slot_acc_w[3]   & slot_match_w[3] & ~slot_eos_w[3];
    slot_acc_w[5] = slot_acc_w[4]   & slot_match_w[4] & ~slot_eos_w[4];
    slot_acc_w[6] = slot_acc_w[5]   & slot_match_w[5] & ~slot_eos_w[5];
    slot_acc_w[7] = slot_acc_w[6]   & slot_match_w[6] & ~slot_eos_w[6];
    slot_acc_w[8] = slot_acc_w[7]   & slot_match_w[7] & ~slot_eos_w[7];

    for (int j = 0; j < 9; j = j + 1) begin
      ver_acc_u[j] = slot_acc_w[j] ? target_toks_r[j] : 32'd0;
    end

    // Priority encode highest accepted slot
    if      (slot_acc_w[8]) begin ver_n_acc_w = 8'd9; ver_last_tok_w = target_toks_r[8]; end
    else if (slot_acc_w[7]) begin ver_n_acc_w = 8'd8; ver_last_tok_w = target_toks_r[7]; end
    else if (slot_acc_w[6]) begin ver_n_acc_w = 8'd7; ver_last_tok_w = target_toks_r[6]; end
    else if (slot_acc_w[5]) begin ver_n_acc_w = 8'd6; ver_last_tok_w = target_toks_r[5]; end
    else if (slot_acc_w[4]) begin ver_n_acc_w = 8'd5; ver_last_tok_w = target_toks_r[4]; end
    else if (slot_acc_w[3]) begin ver_n_acc_w = 8'd4; ver_last_tok_w = target_toks_r[3]; end
    else if (slot_acc_w[2]) begin ver_n_acc_w = 8'd3; ver_last_tok_w = target_toks_r[2]; end
    else if (slot_acc_w[1]) begin ver_n_acc_w = 8'd2; ver_last_tok_w = target_toks_r[1]; end
    else                    begin ver_n_acc_w = 8'd1; ver_last_tok_w = target_toks_r[0]; end

    ver_is_eos_w = |(slot_acc_w & slot_eos_w) || ({4'd0, rem_clamped_r} <= ver_n_acc_w);
  end

  wire [287:0] ver_acc_packed = {
    ver_acc_u[8], ver_acc_u[7], ver_acc_u[6], ver_acc_u[5],
    ver_acc_u[4], ver_acc_u[3], ver_acc_u[2], ver_acc_u[1], ver_acc_u[0]
  };

  // Carry-select 8-bit add onto 32-bit counters (pre-computes [31:8]+1 in parallel with ver_n_acc_w)
  wire [8:0]  cur_pos_lo_sum   = {1'b0, cur_pos_r[7:0]}        + {1'b0, ver_n_acc_w};
  wire [23:0] cur_pos_hi_p1    = cur_pos_r[31:8]               + 24'd1;
  wire [31:0] cur_pos_next_w   = {cur_pos_lo_sum[8] ? cur_pos_hi_p1 : cur_pos_r[31:8], cur_pos_lo_sum[7:0]};

  wire [8:0]  kv_pos_lo_sum    = {1'b0, kv_commit_pos_r[7:0]}  + {1'b0, ver_n_acc_w};
  wire [23:0] kv_pos_hi_p1     = kv_commit_pos_r[31:8]         + 24'd1;
  wire [31:0] kv_pos_next_w    = {kv_pos_lo_sum[8] ? kv_pos_hi_p1 : kv_commit_pos_r[31:8], kv_pos_lo_sum[7:0]};

  wire [8:0]  tok_emit_lo_sum  = {1'b0, tokens_emitted_r[7:0]} + {1'b0, ver_n_acc_w};
  wire [23:0] tok_emit_hi_p1   = tokens_emitted_r[31:8]        + 24'd1;
  wire [31:0] tok_emit_next_w  = {tok_emit_lo_sum[8] ? tok_emit_hi_p1 : tokens_emitted_r[31:8], tok_emit_lo_sum[7:0]};

  wire [8:0]  rem_lo_diff      = {1'b0, rem_tokens_r[7:0]}     - {1'b0, ver_n_acc_w};
  wire [23:0] rem_hi_m1        = rem_tokens_r[31:8]            - 24'd1;
  wire [31:0] rem_next_w       = (rem_tokens_r[31:8] == 24'd0 && rem_lo_diff[8]) ? 32'd0 :
                                 {rem_lo_diff[8] ? rem_hi_m1 : rem_tokens_r[31:8], rem_lo_diff[7:0]};

  logic [3:0]  next_k_draft_w;
  always @(*) begin
    if (rem_clamped_r > EFF_DSPARK_BLK[3:0])
      next_k_draft_w = EFF_DSPARK_BLK[3:0];
    else if (rem_clamped_r > 4'd1)
      next_k_draft_w = rem_clamped_r - 4'd1;
    else
      next_k_draft_w = 4'd1;
  end

  // Helper to select this rank's 64-bit shard from 256-bit gathered vector
  logic [63:0] my_gathered_shard_w;
  always @(*) begin
    case (rank_id_i)
      2'd0: my_gathered_shard_w = coll_gathered_shards_i[63:0];
      2'd1: my_gathered_shard_w = coll_gathered_shards_i[127:64];
      2'd2: my_gathered_shard_w = coll_gathered_shards_i[191:128];
      2'd3: my_gathered_shard_w = coll_gathered_shards_i[255:192];
    endcase
  end

  // ===========================================================================
  // 4. Combinational Output Command Muxes (Zero combinational ready->valid loops)
  // ===========================================================================
  always @(*) begin
    tile_cmd_valid_o     = 1'b0;
    tile_cmd_op_o        = OP_MXU_TILE;
    tile_mxu_mode_o      = MXU_MODE_BF16_X_BF16;
    tile_sfu_op_o        = SFU_OP_RMSNORM;
    tile_kv_mode_o       = KV_FP4_GRP32_E8M0;
    tile_layer_id_o      = layer_idx_r;
    tile_active_m_o      = active_m_r;
    tile_token_pos_o     = cur_pos_r;
    tile_step_seed_o     = req_seed_r + step_idx_r;
    tile_slot_idx_o      = slot_idx_r;
    tile_is_draft_o      = 1'b0;
    tile_in_vec_o        = hidden_vec_r;
    tile_done_ready_o    = 1'b0;

    moe_route_valid_o    = 1'b0;
    eng_prefetch_valid_o = 1'b0;
    vis_unfold_trig_o    = 1'b0;

    hbm_op_valid_o       = 1'b0;
    hbm_op_wr_o          = 1'b0;
    hbm_op_addr_o        = '0;
    hbm_op_wdata_o       = '0;

    coll_valid_o         = 1'b0;
    coll_op_o            = UCIE_OP_BARRIER_SYNC;
    coll_tag_o           = coll_tag_cnt_r;
    coll_shards_o        = {hidden_vec_r, hidden_vec_r, hidden_vec_r, hidden_vec_r};
    coll_logit_o         = tile_max_logit_i;
    coll_tok_id_o        = tile_best_tok_i;
    coll_bcast_idx_o     = 16'd0;
    coll_bcast_payload_o = 224'd0;
    coll_done_ready_o    = 1'b0;

    tok_batch_valid_o    = 1'b0;
    tok_batch_o          = tok_batch_r;

    case (sub_r)
      S_BCAST_LAUNCH: begin
        coll_valid_o = !coll_issued_r;
        coll_op_o    = UCIE_OP_BOOT_BCAST;
        if (rank_id_i == 2'd0) begin
          if (bcast_is_boot_r) begin
            coll_tag_o           = BCAST_TAG_BOOT;
            coll_bcast_idx_o     = boot_shards_rem_r;
            coll_bcast_payload_o = {144'd0, boot_src_addr_r, 14'd0, bcast_pwr_r};
          end else begin
            coll_tag_o           = BCAST_TAG_REQ;
            coll_bcast_idx_o     = req_n_img_spans_r;
            coll_bcast_payload_o = {
              16'd0,
              14'd0, bcast_pwr_r,
              req_img_w_r,
              req_img_h_r,
              req_seed_r,
              req_max_new_r,
              req_prompt_len_r,
              req_start_pos_r,
              req_seq_id_r
            };
          end
        end
      end

      S_BCAST_WAIT: begin
        coll_done_ready_o = 1'b1;
      end

      S_BOOT_HBM: begin
        hbm_op_valid_o = !hbm_issued_r;
        hbm_op_wr_o    = 1'b1;
        hbm_op_addr_o  = {20'd0, boot_shards_rem_r, 4'd0};
        hbm_op_wdata_o = {8{16'h3F80, 16'h3F00, 16'h3E80, 16'h3F40}};
      end

      S_BOOT_BARRIER,
      S_INGRESS_BARR,
      S_VER_BARRIER,
      S_COMPLETE_BARR: begin
        coll_valid_o      = !coll_issued_r;
        coll_op_o         = UCIE_OP_BARRIER_SYNC;
        coll_done_ready_o = coll_issued_r;
      end

      S_INGRESS_HBM: begin
        hbm_op_valid_o = !hbm_issued_r;
        hbm_op_wr_o    = 1'b0;
        hbm_op_addr_o  = 40'h23_0000_0000 + {8'd0, req_start_pos_r};
      end

      S_VIS_PATCH: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_MXU_TILE;
        tile_mxu_mode_o   = MXU_MODE_BF16_X_BF16;
        tile_done_ready_o = cmd_issued_r;
      end

      S_VIS_SDPA: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_ATTN_VIT;
        tile_sfu_op_o     = SFU_OP_ROPE_2D_VIT;
        tile_done_ready_o = cmd_issued_r;
      end

      S_VIS_UNFOLD: begin
        vis_unfold_trig_o = !cmd_issued_r;
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_SFU_VEC;
        tile_sfu_op_o     = SFU_OP_GELU_ERF;
        tile_done_ready_o = cmd_issued_r;
      end

      S_VIS_ALLGATHER: begin
        coll_valid_o      = !coll_issued_r;
        coll_op_o         = UCIE_OP_ALL_GATHER_BF16;
        coll_done_ready_o = coll_issued_r;
      end

      S_BB_ATTN_ENG: begin
        tile_cmd_valid_o     = !cmd_issued_r;
        tile_cmd_op_o        = cur_attr.is_kv_source ? OP_KV_PACK : OP_ATTN_MLA;
        tile_mxu_mode_o      = MXU_MODE_FP8_X_FP8;
        tile_done_ready_o    = cmd_issued_r && !tile_done_seen_r;
        eng_prefetch_valid_o = cur_attr.has_engram && !eng_issued_r;
      end

      S_BB_ATTN_RS,
      S_BB_MOE_RS,
      S_DR_MTP_RS: begin
        coll_valid_o      = !coll_issued_r;
        coll_op_o         = UCIE_OP_REDUCE_SCATTER_BF16;
        coll_done_ready_o = coll_issued_r;
      end

      S_BB_MOE_ROUTE: begin
        moe_route_valid_o = !route_issued_r;
      end

      S_BB_MOE_HBM: begin
        hbm_op_valid_o = !hbm_issued_r;
        hbm_op_wr_o    = 1'b0;
        hbm_op_addr_o  = {26'd0, layer_idx_r, 8'h40};
      end

      S_BB_MOE_MXU: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_MXU_TILE;
        tile_mxu_mode_o   = MXU_MODE_MXFP4_X_FP8;
        tile_sfu_op_o     = SFU_OP_SWIGLU_CLAMP;
        tile_done_ready_o = cmd_issued_r;
      end

      S_BB_LM_LOGIT: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_LM_LOGIT;
        tile_mxu_mode_o   = MXU_MODE_FP8_X_FP8;
        tile_is_draft_o   = 1'b0;
        tile_done_ready_o = cmd_issued_r;
      end

      S_BB_LM_TOPK,
      S_DR_TOPK: begin
        coll_valid_o      = !coll_issued_r;
        coll_op_o         = UCIE_OP_TOPK_LOGIT_SYNC;
        coll_done_ready_o = coll_issued_r;
      end

      S_DR_MTP_MXU: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_MXU_TILE;
        tile_mxu_mode_o   = MXU_MODE_MXFP4_X_FP8;
        tile_layer_id_o   = {2'd0, mtp_idx_r};
        tile_is_draft_o   = 1'b1;
        tile_done_ready_o = cmd_issued_r;
      end

      S_DR_LOGIT: begin
        tile_cmd_valid_o  = !cmd_issued_r;
        tile_cmd_op_o     = OP_LM_LOGIT;
        tile_mxu_mode_o   = MXU_MODE_BF16_X_BF16;
        tile_is_draft_o   = 1'b1;
        tile_done_ready_o = cmd_issued_r;
      end

      S_VER_EMIT_TOK: begin
        tok_batch_valid_o = (rank_id_i == 2'd0) && !tok_emit_sent_r;
      end

      default: ;
    endcase
  end

  // ===========================================================================
  // 5. Main Sequential 4-Phase FSM
  // ===========================================================================
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      phase_r               <= FSM_IDLE;
      sub_r                 <= S_IDLE_WAIT;
      boot_done_r           <= 1'b0;
      bcast_is_boot_r       <= 1'b0;
      bcast_pwr_r           <= PWR_MODE_TURBO_770W;
      boot_shards_rem_r     <= 16'd0;
      boot_src_addr_r       <= 64'd0;

      req_seq_id_r          <= 32'd0;
      req_start_pos_r       <= 32'd0;
      req_prompt_len_r      <= 32'd0;
      req_max_new_r         <= 32'd0;
      req_n_img_spans_r     <= 16'd0;
      req_img_h_r           <= 16'd0;
      req_img_w_r           <= 16'd0;
      req_seed_r            <= 32'd0;

      layer_idx_r           <= 6'd0;
      mtp_idx_r             <= 4'd0;
      slot_idx_r            <= 4'd0;
      k_draft_r             <= 4'd1;
      active_m_r            <= 8'd0;
      in_verify_r           <= 1'b0;

      cur_pos_r             <= 32'd0;
      kv_commit_pos_r       <= 32'd0;
      kv_rollback_pulse_r   <= 1'b0;
      kv_rollback_cnt_r     <= 8'd0;
      tokens_emitted_r      <= 32'd0;
      step_idx_r            <= 32'd0;
      cycle_cnt_r           <= 32'd0;
      step_start_cyc_r      <= 32'd0;
      anchor_tok_r          <= 32'd4;

      for (int j = 0; j < 8; j = j + 1) draft_toks_r[j]  <= 32'd0;
      for (int j = 0; j < 9; j = j + 1) target_toks_r[j] <= 32'd0;
      tok_batch_r           <= '0;
      next_is_eos_r         <= 1'b0;
      next_tokens_emitted_r <= 32'd0;
      rem_tokens_r          <= 32'd0;
      next_rem_tokens_r     <= 32'd0;
      rem_clamped_r         <= 4'd0;
      hidden_vec_r          <= {16'h3F80, 16'h3F80, 16'h3F80, 16'h3F80};

      cmd_issued_r          <= 1'b0;
      tile_done_seen_r      <= 1'b0;
      eng_issued_r          <= 1'b0;
      eng_done_seen_r       <= 1'b0;
      route_issued_r        <= 1'b0;
      hbm_issued_r          <= 1'b0;
      coll_issued_r         <= 1'b0;
      tok_emit_sent_r       <= 1'b0;
      coll_tag_cnt_r        <= 8'd1;
    end else begin
      if (phase_r != FSM_IDLE) begin
        cycle_cnt_r <= cycle_cnt_r + 32'd1;
      end
      kv_rollback_pulse_r <= 1'b0;

      case (sub_r)
        S_IDLE_WAIT: begin
          phase_r       <= FSM_IDLE;
          active_m_r    <= 8'd0;
          coll_issued_r <= 1'b0;
          if (rank_id_i == 2'd0) begin
            if (boot_start_pulse_i) begin
              bcast_is_boot_r   <= 1'b1;
              bcast_pwr_r       <= pwr_mode_i;
              boot_shards_rem_r <= (boot_shard_count_i == 16'd0) ? 16'd1 :
                                   ((boot_shard_count_i > 16'd4) ? 16'd4 : boot_shard_count_i);
              boot_src_addr_r   <= boot_src_addr_i;
              phase_r           <= FSM_NVME_BOOT_LOAD;
              sub_r             <= S_BCAST_LAUNCH;
            end else if (req_valid_i) begin
              bcast_is_boot_r   <= 1'b0;
              bcast_pwr_r       <= pwr_mode_i;
              req_seq_id_r      <= req_desc_i.seq_id;
              req_start_pos_r   <= req_desc_i.start_pos;
              req_prompt_len_r  <= req_desc_i.prompt_len;
              req_max_new_r     <= req_desc_i.max_new_tokens;
              req_n_img_spans_r <= req_desc_i.n_image_spans;
              req_img_h_r       <= req_desc_i.img_grid_h;
              req_img_w_r       <= req_desc_i.img_grid_w;
              req_seed_r        <= req_desc_i.seed[31:0];
              phase_r           <= FSM_HOST_INGRESS_DMA;
              sub_r             <= S_BCAST_LAUNCH;
            end
          end else begin
            sub_r <= S_BCAST_LAUNCH;
          end
        end

        S_BCAST_LAUNCH: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
            sub_r         <= S_BCAST_WAIT;
          end
        end

        S_BCAST_WAIT: begin
          if (coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            hbm_issued_r   <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;

            if ((rank_id_i == 2'd0 && bcast_is_boot_r) ||
                (rank_id_i != 2'd0 && coll_done_tag_i == BCAST_TAG_BOOT)) begin
              if (rank_id_i != 2'd0) begin
                boot_shards_rem_r <= (coll_bcast_idx_i == 16'd0) ? 16'd1 : coll_bcast_idx_i;
                bcast_pwr_r       <= pwr_mode_e'(coll_bcast_payload_i[1:0]);
                boot_src_addr_r   <= coll_bcast_payload_i[79:16];
              end
              phase_r <= FSM_NVME_BOOT_LOAD;
              sub_r   <= S_BOOT_HBM;
            end else begin
              if (rank_id_i != 2'd0) begin
                req_n_img_spans_r <= coll_bcast_idx_i;
                req_seq_id_r      <= coll_bcast_payload_i[31:0];
                req_start_pos_r   <= coll_bcast_payload_i[63:32];
                req_prompt_len_r  <= coll_bcast_payload_i[95:64];
                req_max_new_r     <= coll_bcast_payload_i[127:96];
                req_seed_r        <= coll_bcast_payload_i[159:128];
                req_img_h_r       <= coll_bcast_payload_i[175:160];
                req_img_w_r       <= coll_bcast_payload_i[191:176];
                bcast_pwr_r       <= pwr_mode_e'(coll_bcast_payload_i[193:192]);
              end
              phase_r          <= FSM_HOST_INGRESS_DMA;
              cur_pos_r        <= (rank_id_i == 2'd0) ? req_start_pos_r : coll_bcast_payload_i[63:32];
              kv_commit_pos_r  <= (rank_id_i == 2'd0) ? req_start_pos_r : coll_bcast_payload_i[63:32];
              tokens_emitted_r <= 32'd0;
              rem_tokens_r     <= (rank_id_i == 2'd0) ? req_max_new_r : coll_bcast_payload_i[127:96];
              rem_clamped_r    <= (((rank_id_i == 2'd0) ? req_max_new_r : coll_bcast_payload_i[127:96]) >= 32'd15) ?
                                  4'd15 : ((rank_id_i == 2'd0) ? req_max_new_r[3:0] : coll_bcast_payload_i[99:96]);
              step_idx_r       <= 32'd0;
              step_start_cyc_r <= cycle_cnt_r;
              active_m_r       <= 8'd1;
              in_verify_r      <= 1'b0;
              hidden_vec_r     <= {16'h3F80, 16'h3F40, 16'h3F00, 16'h3FC0};
              sub_r            <= S_INGRESS_HBM;
            end
          end
        end

        S_BOOT_HBM: begin
          if (!hbm_issued_r && hbm_op_ready_i) begin
            hbm_issued_r <= 1'b1;
          end else if (hbm_issued_r && hbm_op_done_i) begin
            hbm_issued_r <= 1'b0;
            if (boot_shards_rem_r > 16'd1) begin
              boot_shards_rem_r <= boot_shards_rem_r - 16'd1;
            end else begin
              coll_issued_r <= 1'b0;
              sub_r         <= S_BOOT_BARRIER;
            end
          end
        end

        S_BOOT_BARRIER: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            boot_done_r    <= 1'b1;
            phase_r        <= FSM_IDLE;
            sub_r          <= S_IDLE_WAIT;
          end
        end

        S_INGRESS_HBM: begin
          if (!hbm_issued_r && hbm_op_ready_i) begin
            hbm_issued_r <= 1'b1;
          end else if (hbm_issued_r && hbm_op_done_i) begin
            hbm_issued_r  <= 1'b0;
            coll_issued_r <= 1'b0;
            sub_r         <= S_INGRESS_BARR;
          end
        end

        S_INGRESS_BARR: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            cmd_issued_r   <= 1'b0;
            layer_idx_r    <= 6'd0;
            slot_idx_r     <= 4'd0;
            if (req_n_img_spans_r > 16'd0) begin
              phase_r <= FSM_VISION_PREFILL;
              sub_r   <= S_VIS_PATCH;
            end else begin
              phase_r          <= FSM_BACKBONE_PREFILL;
              in_verify_r      <= 1'b0;
              eng_issued_r     <= 1'b0;
              eng_done_seen_r  <= 1'b0;
              tile_done_seen_r <= 1'b0;
              sub_r            <= S_BB_ATTN_ENG;
            end
          end
        end

        S_VIS_PATCH: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r <= 1'b0;
            hidden_vec_r <= tile_out_vec_i;
            sub_r        <= S_VIS_SDPA;
          end
        end

        S_VIS_SDPA: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r <= 1'b0;
            hidden_vec_r <= tile_out_vec_i;
            sub_r        <= S_VIS_UNFOLD;
          end
        end

        S_VIS_UNFOLD: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r  <= 1'b0;
            hidden_vec_r  <= tile_out_vec_i;
            coll_issued_r <= 1'b0;
            sub_r         <= S_VIS_ALLGATHER;
          end
        end

        S_VIS_ALLGATHER: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r    <= 1'b0;
            coll_tag_cnt_r   <= coll_tag_cnt_r + 8'd1;
            hidden_vec_r     <= my_gathered_shard_w;
            phase_r          <= FSM_BACKBONE_PREFILL;
            in_verify_r      <= 1'b0;
            layer_idx_r      <= 6'd0;
            cmd_issued_r     <= 1'b0;
            tile_done_seen_r <= 1'b0;
            eng_issued_r     <= 1'b0;
            eng_done_seen_r  <= 1'b0;
            sub_r            <= S_BB_ATTN_ENG;
          end
        end

        S_BB_ATTN_ENG: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end
          if (cmd_issued_r && !tile_done_seen_r && tile_done_valid_i) begin
            tile_done_seen_r <= 1'b1;
            hidden_vec_r     <= tile_out_vec_i;
          end
          if (cur_attr.has_engram) begin
            if (!eng_issued_r && eng_prefetch_ready_i) begin
              eng_issued_r <= 1'b1;
            end
            if (eng_issued_r && !eng_done_seen_r && eng_prefetch_done_i) begin
              eng_done_seen_r <= 1'b1;
            end
          end

          if ((tile_done_seen_r || (cmd_issued_r && tile_done_valid_i)) &&
              (!cur_attr.has_engram || eng_done_seen_r || (eng_issued_r && eng_prefetch_done_i))) begin
            cmd_issued_r     <= 1'b0;
            tile_done_seen_r <= 1'b0;
            eng_issued_r     <= 1'b0;
            eng_done_seen_r  <= 1'b0;
            coll_issued_r    <= 1'b0;
            sub_r            <= S_BB_ATTN_RS;
          end
        end

        S_BB_ATTN_RS: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            hidden_vec_r   <= coll_reduced_shard_i;
            route_issued_r <= 1'b0;
            sub_r          <= S_BB_MOE_ROUTE;
          end
        end

        S_BB_MOE_ROUTE: begin
          if (!route_issued_r && moe_route_ready_i) begin
            route_issued_r <= 1'b1;
          end else if (route_issued_r && moe_route_done_i) begin
            route_issued_r <= 1'b0;
            hbm_issued_r   <= 1'b0;
            sub_r          <= S_BB_MOE_HBM;
          end
        end

        S_BB_MOE_HBM: begin
          if (!hbm_issued_r && hbm_op_ready_i) begin
            hbm_issued_r <= 1'b1;
          end else if (hbm_issued_r && hbm_op_done_i) begin
            hbm_issued_r <= 1'b0;
            cmd_issued_r <= 1'b0;
            sub_r        <= S_BB_MOE_MXU;
          end
        end

        S_BB_MOE_MXU: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r  <= 1'b0;
            hidden_vec_r  <= tile_out_vec_i;
            coll_issued_r <= 1'b0;
            sub_r         <= S_BB_MOE_RS;
          end
        end

        S_BB_MOE_RS: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            hidden_vec_r   <= coll_reduced_shard_i;

            if (layer_idx_r + 6'd1 < N_LAYERS[5:0]) begin
              layer_idx_r      <= layer_idx_r + 6'd1;
              cmd_issued_r     <= 1'b0;
              tile_done_seen_r <= 1'b0;
              eng_issued_r     <= 1'b0;
              eng_done_seen_r  <= 1'b0;
              sub_r            <= S_BB_ATTN_ENG;
            end else begin
              slot_idx_r   <= 4'd0;
              cmd_issued_r <= 1'b0;
              sub_r        <= S_BB_LM_LOGIT;
            end
          end
        end

        S_BB_LM_LOGIT: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r  <= 1'b0;
            coll_issued_r <= 1'b0;
            sub_r         <= S_BB_LM_TOPK;
          end
        end

        S_BB_LM_TOPK: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r             <= 1'b0;
            coll_tag_cnt_r            <= coll_tag_cnt_r + 8'd1;
            target_toks_r[slot_idx_r] <= coll_best_tok_id_i;

            if (!in_verify_r) begin
              cur_pos_r        <= req_start_pos_r + req_prompt_len_r;
              kv_commit_pos_r  <= req_start_pos_r + req_prompt_len_r;
              anchor_tok_r     <= coll_best_tok_id_i;
              step_start_cyc_r <= cycle_cnt_r;

              if (req_max_new_r == 32'd0) begin
                phase_r <= FSM_REQ_COMPLETE;
                sub_r   <= S_COMPLETE_BARR;
              end else begin
                phase_r      <= FSM_DSPARK_DRAFT;
                k_draft_r    <= next_k_draft_w;
                mtp_idx_r    <= 4'd0;
                slot_idx_r   <= 4'd0;
                cmd_issued_r <= 1'b0;
                sub_r        <= S_DR_MTP_MXU;
              end
            end else begin
              if (slot_idx_r < k_draft_r) begin
                slot_idx_r   <= slot_idx_r + 4'd1;
                cmd_issued_r <= 1'b0;
                sub_r        <= S_BB_LM_LOGIT;
              end else begin
                phase_r <= FSM_VERIFY_ACCEPT;
                sub_r   <= S_VER_COMPARE;
              end
            end
          end
        end

        S_DR_MTP_MXU: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r  <= 1'b0;
            hidden_vec_r  <= tile_out_vec_i;
            coll_issued_r <= 1'b0;
            sub_r         <= S_DR_MTP_RS;
          end
        end

        S_DR_MTP_RS: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            hidden_vec_r   <= coll_reduced_shard_i;
            if (mtp_idx_r + 4'd1 < N_MTP_LAYERS[3:0]) begin
              mtp_idx_r    <= mtp_idx_r + 4'd1;
              cmd_issued_r <= 1'b0;
              sub_r        <= S_DR_MTP_MXU;
            end else begin
              slot_idx_r   <= 4'd0;
              cmd_issued_r <= 1'b0;
              sub_r        <= S_DR_LOGIT;
            end
          end
        end

        S_DR_LOGIT: begin
          if (!cmd_issued_r && tile_cmd_ready_i) begin
            cmd_issued_r <= 1'b1;
          end else if (cmd_issued_r && tile_done_valid_i) begin
            cmd_issued_r  <= 1'b0;
            coll_issued_r <= 1'b0;
            sub_r         <= S_DR_TOPK;
          end
        end

        S_DR_TOPK: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r            <= 1'b0;
            coll_tag_cnt_r           <= coll_tag_cnt_r + 8'd1;
            draft_toks_r[slot_idx_r] <= coll_best_tok_id_i;

            if (slot_idx_r + 4'd1 < k_draft_r) begin
              slot_idx_r   <= slot_idx_r + 4'd1;
              cmd_issued_r <= 1'b0;
              sub_r        <= S_DR_LOGIT;
            end else begin
              phase_r          <= FSM_BACKBONE_VERIFY;
              in_verify_r      <= 1'b1;
              active_m_r       <= {4'd0, k_draft_r} + 8'd1;
              layer_idx_r      <= 6'd0;
              slot_idx_r       <= 4'd0;
              cmd_issued_r     <= 1'b0;
              tile_done_seen_r <= 1'b0;
              eng_issued_r     <= 1'b0;
              eng_done_seen_r  <= 1'b0;
              sub_r            <= S_BB_ATTN_ENG;
            end
          end
        end

        S_VER_COMPARE: begin
          cur_pos_r             <= cur_pos_next_w;
          kv_commit_pos_r       <= kv_pos_next_w;
          if (ver_n_acc_w < ({4'd0, k_draft_r} + 8'd1)) begin
            kv_rollback_pulse_r <= 1'b1;
            kv_rollback_cnt_r   <= ({4'd0, k_draft_r} + 8'd1) - ver_n_acc_w;
          end else begin
            kv_rollback_pulse_r <= 1'b0;
            kv_rollback_cnt_r   <= 8'd0;
          end

          anchor_tok_r          <= ver_last_tok_w;
          next_is_eos_r         <= ver_is_eos_w;
          next_tokens_emitted_r <= tok_emit_next_w;
          next_rem_tokens_r     <= rem_next_w;

          tok_batch_r.seq_id      <= req_seq_id_r;
          tok_batch_r.step_idx    <= step_idx_r;
          tok_batch_r.new_pos     <= cur_pos_next_w;
          tok_batch_r.n_accepted  <= ver_n_acc_w;
          tok_batch_r.is_eos      <= ver_is_eos_w;
          tok_batch_r.step_cycles <= cycle_cnt_r[22:0] - step_start_cyc_r[22:0];
          tok_batch_r.token_ids   <= ver_acc_packed;
          tok_batch_r.reserved    <= 96'd0;

          tok_emit_sent_r <= 1'b0;
          sub_r           <= S_VER_EMIT_TOK;
        end

        S_VER_EMIT_TOK: begin
          if (rank_id_i == 2'd0) begin
            if (!tok_emit_sent_r && tok_batch_ready_i) begin
              tok_emit_sent_r <= 1'b1;
              coll_issued_r   <= 1'b0;
              sub_r           <= S_VER_BARRIER;
            end
          end else begin
            coll_issued_r <= 1'b0;
            sub_r         <= S_VER_BARRIER;
          end
        end

        S_VER_BARRIER: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r    <= 1'b0;
            coll_tag_cnt_r   <= coll_tag_cnt_r + 8'd1;
            tokens_emitted_r <= next_tokens_emitted_r;
            rem_tokens_r     <= next_rem_tokens_r;
            rem_clamped_r    <= (next_rem_tokens_r >= 32'd15) ? 4'd15 : next_rem_tokens_r[3:0];
            step_idx_r       <= step_idx_r + 32'd1;
            step_start_cyc_r <= cycle_cnt_r;

            if (next_is_eos_r || (next_rem_tokens_r == 32'd0)) begin
              phase_r <= FSM_REQ_COMPLETE;
              sub_r   <= S_COMPLETE_BARR;
            end else begin
              phase_r <= FSM_DSPARK_DRAFT;
              if (next_rem_tokens_r > EFF_DSPARK_BLK)
                k_draft_r <= EFF_DSPARK_BLK[3:0];
              else if (next_rem_tokens_r > 32'd1)
                k_draft_r <= next_rem_tokens_r[3:0] - 4'd1;
              else
                k_draft_r <= 4'd1;
              mtp_idx_r    <= 4'd0;
              slot_idx_r   <= 4'd0;
              cmd_issued_r <= 1'b0;
              sub_r        <= S_DR_MTP_MXU;
            end
          end
        end

        S_COMPLETE_BARR: begin
          if (!coll_issued_r && coll_ready_i) begin
            coll_issued_r <= 1'b1;
          end else if (coll_issued_r && coll_done_valid_i) begin
            coll_issued_r  <= 1'b0;
            coll_tag_cnt_r <= coll_tag_cnt_r + 8'd1;
            phase_r        <= FSM_IDLE;
            sub_r          <= S_IDLE_WAIT;
          end
        end

        default: begin
          phase_r <= FSM_FAULT;
          sub_r   <= S_IDLE_WAIT;
        end
      endcase
    end
  end

endmodule : gc_layer_fsm

`endif // GC_LAYER_FSM_SV
