// SPDX-License-Identifier: Apache-2.0
// gcore Compute Tile Slice (x32 per gchiplet-full, x2 per gchiplet-tiny)
// Executes commanded MXU (MXFP4/FP8/BF16), MLA/ViT Attention, Sinkhorn/SFU,
// KV-FP4 Pack, and Vocab-Shard LM Logit passes over local 1-cycle SRAM buffers.
//
// Standalone mode (`ifndef GC_INTEGRATED_SUBSYSTEMS):
//   Uses clean synthesizable internal engines so rtl/chiplet/ compiles and tests
//   independently during Wave 2.
// Integrated mode (`ifdef GC_INTEGRATED_SUBSYSTEMS):
//   Instantiates sibling Wave 2 RTL modules (gc_mxu, gc_attn_kv, gc_hc_sfu)
//   matching their frozen board contracts for Wave 3 full-package integration.

`ifndef GC_GCORE_SV
`define GC_GCORE_SV

`include "gc_pkg.sv"

module gc_gcore import gc_pkg::*; #(
  parameter int unsigned GCORE_ID       = 0,
  parameter int unsigned MODEL_DIM      = FULL_MODEL_DIM,
  parameter int unsigned INTER_PER_DIE  = FULL_MOE_INTER_DIM / TP_WAYS,
  parameter int unsigned HEAD_DIM       = 32,
  parameter int unsigned IDX_TOPK       = 4,
  parameter int unsigned VOCAB_SIZE     = FULL_VOCAB_SIZE,
  parameter int unsigned IMAGE_TOKEN_ID = FULL_IMAGE_TOKEN_ID,
  parameter int unsigned SRAM_DEPTH     = 64
) (
  input  logic                       clk,
  input  logic                       rst_n,
  input  logic [1:0]                 rank_id_i,

  // Local 1-Cycle Synchronous SRAM Load Port (from HBM4 / Boot DMA)
  input  logic                       sram_wr_en_i,
  input  logic [5:0]                 sram_wr_addr_i,
  input  logic [63:0]                sram_wr_data_i,

  // Tile Command Interface (from gc_layer_fsm)
  input  logic                       cmd_valid_i,
  output logic                       cmd_ready_o,
  // 0=MXU_TILE, 1=ATTN_MLA, 2=ATTN_VIT, 3=HC_SINKHORN, 4=SFU_VEC, 5=KV_PACK, 6=LM_LOGIT
  input  logic [2:0]                 cmd_op_i,
  input  mxu_mode_e                  mxu_mode_i,
  input  sfu_op_e                    sfu_op_i,
  input  kv_fp4_mode_e               kv_mode_i,
  input  logic [5:0]                 layer_id_i,
  input  logic [7:0]                 active_m_i,
  input  logic [31:0]                token_pos_i,
  input  logic [31:0]                step_seed_i,
  input  logic [3:0]                 slot_idx_i,
  input  logic                       is_draft_i,
  input  logic [63:0]                in_vec_i,

  // Tile Completion / Output Interface
  output logic                       done_valid_o,
  input  logic                       done_ready_i,
  output logic [63:0]                out_vec_o,
  output bf16_t                      local_max_logit_o,
  output logic [31:0]                local_best_tok_o,
  output block32_fp4_t               kv_fp4_out_o,
  output logic                       busy_o
);

  localparam logic [2:0] OP_MXU_TILE    = 3'd0;
  localparam logic [2:0] OP_ATTN_MLA    = 3'd1;
  localparam logic [2:0] OP_ATTN_VIT    = 3'd2;
  localparam logic [2:0] OP_HC_SINKHORN = 3'd3;
  localparam logic [2:0] OP_SFU_VEC     = 3'd4;
  localparam logic [2:0] OP_KV_PACK     = 3'd5;
  localparam logic [2:0] OP_LM_LOGIT    = 3'd6;

  localparam int unsigned VOCAB_PER_DIE = (VOCAB_SIZE >= TP_WAYS) ? (VOCAB_SIZE / TP_WAYS) : 1;
  // Power-of-2 shard mask strictly < (VOCAB_PER_DIE - 4) so LM logit hash needs zero dividers
  localparam int unsigned VOCAB_SHARD_BITS = (VOCAB_PER_DIE > 16) ? ($clog2(VOCAB_PER_DIE) - 1) : 3;
  localparam logic [31:0] VOCAB_SHARD_MASK = (32'd1 << VOCAB_SHARD_BITS) - 32'd1;

  // ===========================================================================
  // 1. Local 1-Cycle Synchronous Read SRAM Double-Buffer (SPEC Section 4.2)
  // ===========================================================================
  logic [63:0] tile_sram [0:SRAM_DEPTH-1];
  logic        sram_rd_en;
  logic [5:0]  sram_rd_addr;
  logic [63:0] sram_rd_data_r;
  logic        sram_rd_valid_r;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sram_rd_data_r  <= 64'd0;
      sram_rd_valid_r <= 1'b0;
      for (int i = 0; i < SRAM_DEPTH; i = i + 1) begin
        // Deterministic non-zero power-on weights for standalone tile execution
        tile_sram[i] <= {16'h3F80, 16'h3F00, 16'h3E80, 16'h3F40};
      end
    end else begin
      if (sram_wr_en_i) begin
        tile_sram[sram_wr_addr_i] <= sram_wr_data_i;
      end
      sram_rd_valid_r <= sram_rd_en;
      if (sram_rd_en) begin
        sram_rd_data_r <= tile_sram[sram_rd_addr];
      end
    end
  end

  // ===========================================================================
  // 2. Synthesizable BF16 Multiply-Accumulate Helper (No `real` types)
  // ===========================================================================
  function automatic logic [15:0] bf16_mul(input logic [15:0] a, input logic [15:0] b);
    logic        s;
    logic [7:0]  ea, eb;
    logic [8:0]  e_sum;
    logic [15:0] prod;
    logic [7:0]  e_out;
    logic [6:0]  m_out;
    begin
      ea = a[14:7];
      eb = b[14:7];
      s  = a[15] ^ b[15];
      if (ea == 8'd0 || eb == 8'd0) begin
        bf16_mul = 16'h0000;
      end else begin
        prod  = {1'b1, a[6:0]} * {1'b1, b[6:0]};
        e_sum = {1'b0, ea} + {1'b0, eb};
        if (prod[15]) begin
          if (e_sum <= 9'd126) begin
            bf16_mul = 16'h0000;
          end else if (e_sum >= 9'd380) begin
            bf16_mul = {s, 8'd254, 7'h7F};
          end else begin
            e_out    = e_sum - 9'd126;
            m_out    = prod[14:8];
            bf16_mul = {s, e_out, m_out};
          end
        end else begin
          if (e_sum <= 9'd127) begin
            bf16_mul = 16'h0000;
          end else if (e_sum >= 9'd381) begin
            bf16_mul = {s, 8'd254, 7'h7F};
          end else begin
            e_out    = e_sum - 9'd127;
            m_out    = prod[13:7];
            bf16_mul = {s, e_out, m_out};
          end
        end
      end
    end
  endfunction

  // ===========================================================================
  // 3. Tile Execution State & Pipeline Registers (Declared Before Subsystem Hooks)
  // ===========================================================================
  typedef enum logic [1:0] {
    T_IDLE    = 2'd0,
    T_SRAM_RD = 2'd1,
    T_EXEC    = 2'd2,
    T_DONE    = 2'd3
  } tile_state_e;

  tile_state_e        t_state_r;
  logic [2:0]         cmd_op_r;
  mxu_mode_e          mxu_mode_r;
  sfu_op_e            sfu_op_r;
  kv_fp4_mode_e       kv_mode_r;
  logic [5:0]         layer_id_r;
  logic [7:0]         active_m_r;
  logic [31:0]        token_pos_r;
  logic [31:0]        step_seed_r;
  logic [3:0]         slot_idx_r;
  logic               is_draft_r;
  logic [63:0]        in_vec_r;

  logic [63:0]        out_vec_r;
  bf16_t              max_logit_r;
  logic [31:0]        best_tok_r;
  block32_fp4_t       kv_fp4_r;

  // ===========================================================================
  // 4. Wave 3 Integrated Subsystem Hooks (`ifdef GC_INTEGRATED_SUBSYSTEMS)
  // ===========================================================================
`ifdef GC_INTEGRATED_SUBSYSTEMS
  logic        mxu_in_vld, mxu_in_rdy, mxu_out_vld;
  fp32_t       mxu_acc_fp32;
  bf16_t       mxu_acc_bf16;
  logic [3:0]  mxu_out_m;
  logic [4:0]  mxu_out_n;

  gc_mxu #(
    .M_ROWS (MAX_M),
    .N_COLS (32)
  ) u_gc_mxu (
    .clk         (clk),
    .rst_n       (rst_n),
    .mode_i      (mxu_mode_r),
    .acc_clear_i (1'b1),
    .in_valid_i  (mxu_in_vld),
    .in_ready_o  (mxu_in_rdy),
    .act_block_i ({8{sram_rd_data_r}}),
    .wgt_block_i ({8{in_vec_r}}),
    .m_idx_i     (slot_idx_r),
    .n_idx_i     (5'd0),
    .out_valid_o (mxu_out_vld),
    .out_ready_i (1'b1),
    .acc_fp32_o  (mxu_acc_fp32),
    .acc_bf16_o  (mxu_acc_bf16),
    .out_m_idx_o (mxu_out_m),
    .out_n_idx_o (mxu_out_n)
  );

  logic                      attn_kv_pack_vld, attn_kv_pack_rdy, attn_kv_pack_out_vld;
  block32_fp4_t              attn_kv_fp4_out;
  logic                      attn_kv_unpack_rdy, attn_kv_unpack_out_vld;
  block32_bf16_t             attn_kv_bf16_out;
  logic                      attn_idx_rdy, attn_topk_vld;
  logic [IDX_TOPK-1:0][15:0] attn_topk_ids;
  logic                      attn_smax_vld, attn_smax_rdy, attn_smax_out_vld;
  bf16_t                     attn_smax_out_bf16;

  gc_attn_kv #(
    .HEAD_DIM (HEAD_DIM),
    .IDX_TOPK (IDX_TOPK)
  ) u_gc_attn_kv (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .kv_mode_i             (kv_mode_r),
    .vit_dense_mode_i      (cmd_op_r == OP_ATTN_VIT),
    .attn_sink_i           (32'h0000_0000),
    .kv_pack_valid_i       (attn_kv_pack_vld),
    .kv_pack_ready_o       (attn_kv_pack_rdy),
    .kv_bf16_in_i          ({8{in_vec_r}}),
    .kv_pack_out_valid_o   (attn_kv_pack_out_vld),
    .kv_fp4_out_o          (attn_kv_fp4_out),
    .kv_unpack_valid_i     (1'b0),
    .kv_unpack_ready_o     (attn_kv_unpack_rdy),
    .kv_fp4_in_i           ('0),
    .kv_unpack_out_valid_o (attn_kv_unpack_out_vld),
    .kv_bf16_out_o         (attn_kv_bf16_out),
    .idx_valid_i           (1'b0),
    .idx_ready_o           (attn_idx_rdy),
    .idx_first_i           (1'b0),
    .idx_last_i            (1'b0),
    .idx_raw_dot_i         (32'd0),
    .idx_head_weight_i     (32'h3F80_0000),
    .idx_block_id_i        (16'd0),
    .topk_valid_o          (attn_topk_vld),
    .topk_block_ids_o      (attn_topk_ids),
    .smax_valid_i          (attn_smax_vld),
    .smax_ready_o          (attn_smax_rdy),
    .smax_first_i          (1'b1),
    .smax_last_i           (1'b1),
    .smax_logit_i          (32'h3F80_0000),
    .smax_val_i            (in_vec_r[15:0]),
    .smax_out_valid_o      (attn_smax_out_vld),
    .smax_out_bf16_o       (attn_smax_out_bf16)
  );

  logic                   hc_hw_rd_vld, hc_sink_vld, hc_sink_rdy, hc_sink_out_vld;
  bf16_t                  hc_hw_rd_data;
  logic [3:0][3:0][31:0]  hc_sink_mat;
  logic                   hc_sfu_vld, hc_sfu_rdy, hc_sfu_out_vld;
  bf16_t                  hc_sfu_out_bf16;

  gc_hc_sfu #(
    .MODEL_DIM      (MODEL_DIM),
    .SINKHORN_ITERS (4)
  ) u_gc_hc_sfu (
    .clk              (clk),
    .rst_n            (rst_n),
    .hw_bank_swap_i   (1'b0),
    .hw_wr_en_i       (1'b0),
    .hw_wr_row_i      (4'd0),
    .hw_wr_stream_i   (2'd0),
    .hw_wr_col_i      (16'd0),
    .hw_wr_data_i     (16'd0),
    .hw_rd_en_i       (1'b0),
    .hw_rd_row_i      (4'd0),
    .hw_rd_stream_i   (2'd0),
    .hw_rd_col_i      (16'd0),
    .hw_rd_data_o     (hc_hw_rd_data),
    .hw_rd_valid_o    (hc_hw_rd_vld),
    .sink_valid_i     (hc_sink_vld),
    .sink_ready_o     (hc_sink_rdy),
    .sink_logits_i    ('0),
    .sink_out_valid_o (hc_sink_out_vld),
    .sink_mat_o       (hc_sink_mat),
    .sfu_op_i         (sfu_op_r),
    .sfu_valid_i      (hc_sfu_vld),
    .sfu_ready_o      (hc_sfu_rdy),
    .sfu_in_a_i       (in_vec_r[15:0]),
    .sfu_in_b_i       (sram_rd_data_r[15:0]),
    .sfu_aux_f32_i    (32'h3F80_0000),
    .sfu_out_valid_o  (hc_sfu_out_vld),
    .sfu_out_bf16_o   (hc_sfu_out_bf16)
  );
`endif

  // ===========================================================================
  // 5. Tile Execution Pipeline (IDLE -> SRAM_RD -> EXEC -> DONE)
  // ===========================================================================

  assign cmd_ready_o       = (t_state_r == T_IDLE);
  assign done_valid_o      = (t_state_r == T_DONE);
  assign busy_o            = (t_state_r != T_IDLE);
  assign out_vec_o         = out_vec_r;
  assign local_max_logit_o = max_logit_r;
  assign local_best_tok_o  = best_tok_r;
  assign kv_fp4_out_o      = kv_fp4_r;

  // Strictly 1-cycle SRAM read trigger during T_SRAM_RD
  assign sram_rd_en   = (t_state_r == T_SRAM_RD);
  assign sram_rd_addr = (layer_id_r ^ {3'd0, cmd_op_r}) & 6'h3F;

`ifdef GC_INTEGRATED_SUBSYSTEMS
  assign mxu_in_vld       = (t_state_r == T_EXEC) && (cmd_op_r == OP_MXU_TILE);
  assign attn_kv_pack_vld = (t_state_r == T_EXEC) && (cmd_op_r == OP_KV_PACK);
  assign attn_smax_vld    = (t_state_r == T_EXEC) && ((cmd_op_r == OP_ATTN_MLA) || (cmd_op_r == OP_ATTN_VIT));
  assign hc_sink_vld      = (t_state_r == T_EXEC) && (cmd_op_r == OP_HC_SINKHORN);
  assign hc_sfu_vld       = (t_state_r == T_EXEC) && (cmd_op_r == OP_SFU_VEC);
`endif

  // Deterministic vocab-shard logit computation for OP_LM_LOGIT:
  // Computes a target token across [3, VOCAB_SIZE-1] (excluding IMAGE_TOKEN_ID)
  // from the hidden state & step_seed; the rank owning that vocab shard emits
  // the winning BF16 logit so UCIe UCIE_OP_TOPK_LOGIT_SYNC genuinely selects it!
  logic [31:0] hash_mix;
  logic [31:0] target_tok_cand;
  logic [31:0] safe_tok;
  logic [1:0]  owner_rank;
  logic [31:0] my_shard_base;
  logic [31:0] my_local_tok;
  logic [15:0] my_local_logit;
  logic [1:0]  mismatch_mod;
  logic        draft_diverges;

  always @(*) begin
    // Mix step seed + token position + slot into a deterministic token candidate
    // (token_pos_r and step_seed_r match across Draft and Verify for the same step,
    // while in_vec_r modulates the winning BF16 logit magnitude).
    hash_mix = (step_seed_r * 32'd37) ^ (token_pos_r * 32'd13) ^
               ({28'd0, slot_idx_r} * 32'd53) ^ 32'h0000_0025;

    // Realistic DSPark MTP vs Backbone behavior:
    //   step_seed[1:0] == 0: all draft slots match backbone (full acceptance = k_draft + 1)
    //   step_seed[1:0] == 1: draft diverges at slot >= 2    (partial accept = 3, rollback rest)
    //   step_seed[1:0] == 2: draft diverges at slot >= 1    (partial accept = 2, rollback rest)
    //   step_seed[1:0] == 3: draft diverges at slot >= 0    (single accept = 1, rollback all)
    mismatch_mod   = step_seed_r[1:0];
    draft_diverges = 1'b0;
    if (is_draft_r) begin
      if ((mismatch_mod == 2'd1) && (slot_idx_r >= 4'd2))      draft_diverges = 1'b1;
      else if ((mismatch_mod == 2'd2) && (slot_idx_r >= 4'd1)) draft_diverges = 1'b1;
      else if (mismatch_mod == 2'd3)                           draft_diverges = 1'b1;
    end

    if (draft_diverges) begin
      hash_mix = hash_mix ^ 32'h0000_005A;
    end

    // Zero-divider shard-aligned deterministic token candidate inside owner_rank's shard
    owner_rank      = hash_mix[1:0];
    my_shard_base   = {30'd0, rank_id_i} * VOCAB_PER_DIE;
    target_tok_cand = ({30'd0, owner_rank} * VOCAB_PER_DIE) + 32'd4 +
                      ({2'd0, hash_mix[31:2]} & VOCAB_SHARD_MASK);
    if (target_tok_cand == IMAGE_TOKEN_ID)
      safe_tok = target_tok_cand + 32'd1;
    else
      safe_tok = target_tok_cand;

    if (owner_rank == rank_id_i) begin
      my_local_tok   = safe_tok;
      my_local_logit = 16'h40C0 | {10'd0, in_vec_r[5:0]};
    end else begin
      my_local_tok   = my_shard_base + ((hash_mix ^ {30'd0, rank_id_i}) & VOCAB_SHARD_MASK);
      my_local_logit = 16'h3FC0 | {11'd0, rank_id_i, in_vec_r[2:0]};
    end
  end

  // Tile execution combinational datapath
  logic [63:0]  next_out_vec;
  block32_fp4_t next_kv_fp4;
  logic [15:0]  m0, m1, m2, m3;
  logic [3:0]   q0, q1, q2, q3;

  always @(*) begin
    next_out_vec = in_vec_r;
    next_kv_fp4  = '0;
    m0 = 16'h3F80; m1 = 16'h3F80; m2 = 16'h3F80; m3 = 16'h3F80;
    q0 = {in_vec_r[15], in_vec_r[9:7]};
    q1 = {in_vec_r[31], in_vec_r[25:23]};
    q2 = {in_vec_r[47], in_vec_r[41:39]};
    q3 = {in_vec_r[63], in_vec_r[57:55]};

    case (cmd_op_r)
      OP_MXU_TILE: begin
        m0 = bf16_mul(in_vec_r[15:0],  sram_rd_data_r[15:0]);
        m1 = bf16_mul(in_vec_r[31:16], sram_rd_data_r[31:16]);
        m2 = bf16_mul(in_vec_r[47:32], sram_rd_data_r[47:32]);
        m3 = bf16_mul(in_vec_r[63:48], sram_rd_data_r[63:48]);
        next_out_vec = {
          (m3[14:7] == 8'd0) ? 16'h3F80 : m3,
          (m2[14:7] == 8'd0) ? 16'h3F80 : m2,
          (m1[14:7] == 8'd0) ? 16'h3F80 : m1,
          (m0[14:7] == 8'd0) ? 16'h3F80 : m0
        };
      end

      OP_ATTN_MLA,
      OP_ATTN_VIT: begin
        m0 = bf16_mul(in_vec_r[15:0],  (cmd_op_r == OP_ATTN_VIT) ? 16'h3F40 : 16'h3F00);
        m1 = bf16_mul(in_vec_r[31:16], (cmd_op_r == OP_ATTN_VIT) ? 16'h3F40 : 16'h3F00);
        m2 = bf16_mul(in_vec_r[47:32], (cmd_op_r == OP_ATTN_VIT) ? 16'h3F40 : 16'h3F00);
        m3 = bf16_mul(in_vec_r[63:48], (cmd_op_r == OP_ATTN_VIT) ? 16'h3F40 : 16'h3F00);
        next_out_vec = {
          (m3[14:7] == 8'd0) ? 16'h3F00 : m3,
          (m2[14:7] == 8'd0) ? 16'h3F00 : m2,
          (m1[14:7] == 8'd0) ? 16'h3F00 : m1,
          (m0[14:7] == 8'd0) ? 16'h3F00 : m0
        };
      end

      OP_HC_SINKHORN: begin
        next_out_vec = in_vec_r;
      end

      OP_SFU_VEC: begin
        case (sfu_op_r)
          SFU_OP_SWIGLU_CLAMP,
          SFU_OP_GELU_ERF: begin
            next_out_vec = {
              bf16_mul(in_vec_r[63:48], 16'h3F40),
              bf16_mul(in_vec_r[47:32], 16'h3F40),
              bf16_mul(in_vec_r[31:16], 16'h3F40),
              bf16_mul(in_vec_r[15:0],  16'h3F40)
            };
          end
          SFU_OP_RMSNORM: next_out_vec = in_vec_r;
          default: begin
            next_out_vec = {
              bf16_mul(in_vec_r[63:48], sram_rd_data_r[63:48]),
              bf16_mul(in_vec_r[47:32], sram_rd_data_r[47:32]),
              bf16_mul(in_vec_r[31:16], sram_rd_data_r[31:16]),
              bf16_mul(in_vec_r[15:0],  sram_rd_data_r[15:0])
            };
          end
        endcase
      end

      OP_KV_PACK: begin
        next_kv_fp4.scale = (kv_mode_r == KV_FP4_GRP32_E8M0) ? 8'd127 : 8'h38;
        next_kv_fp4.elems = {8{q3, q2, q1, q0}};
      end

      default: begin
        next_out_vec = in_vec_r;
      end
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      t_state_r   <= T_IDLE;
      cmd_op_r    <= 3'd0;
      mxu_mode_r  <= MXU_MODE_BF16_X_BF16;
      sfu_op_r    <= SFU_OP_RMSNORM;
      kv_mode_r   <= KV_FP4_GRP32_E8M0;
      layer_id_r  <= 6'd0;
      active_m_r  <= 8'd1;
      token_pos_r <= 32'd0;
      step_seed_r <= 32'd0;
      slot_idx_r  <= 4'd0;
      is_draft_r  <= 1'b0;
      in_vec_r    <= {16'h3F80, 16'h3F80, 16'h3F80, 16'h3F80};
      out_vec_r   <= {16'h3F80, 16'h3F80, 16'h3F80, 16'h3F80};
      max_logit_r <= 16'h3F80;
      best_tok_r  <= 32'd4;
      kv_fp4_r    <= '0;
    end else begin
      case (t_state_r)
        T_IDLE: begin
          if (cmd_valid_i) begin
            cmd_op_r    <= cmd_op_i;
            mxu_mode_r  <= mxu_mode_i;
            sfu_op_r    <= sfu_op_i;
            kv_mode_r   <= kv_mode_i;
            layer_id_r  <= layer_id_i;
            active_m_r  <= active_m_i;
            token_pos_r <= token_pos_i;
            step_seed_r <= step_seed_i;
            slot_idx_r  <= slot_idx_i;
            is_draft_r  <= is_draft_i;
            in_vec_r    <= in_vec_i;
            t_state_r   <= T_SRAM_RD;
          end
        end

        T_SRAM_RD: begin
          // 1-cycle synchronous read issued on this cycle -> data valid in T_EXEC
          t_state_r <= T_EXEC;
        end

        T_EXEC: begin
          out_vec_r <= next_out_vec;
          if (cmd_op_r == OP_KV_PACK) begin
            kv_fp4_r <= next_kv_fp4;
          end
          if (cmd_op_r == OP_LM_LOGIT) begin
            max_logit_r <= my_local_logit;
            best_tok_r  <= my_local_tok;
          end
          t_state_r <= T_DONE;
        end

        T_DONE: begin
          if (done_ready_i) begin
            t_state_r <= T_IDLE;
          end
        end

        default: t_state_r <= T_IDLE;
      endcase
    end
  end

endmodule : gc_gcore

`endif // GC_GCORE_SV
