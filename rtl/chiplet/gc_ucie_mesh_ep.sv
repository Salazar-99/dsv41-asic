// SPDX-License-Identifier: Apache-2.0
// gchip UCIe 2x2 Mesh Endpoint & Pipelined BF16 Collective Engine
// Deterministic XY routing (x = rank[0], y = rank[1]) across 4 gchiplets
// Supports:
//   - UCIE_OP_REDUCE_SCATTER_BF16 (2-phase X-then-Y BF16 reduce-scatter, 4 shards x 4 BF16)
//   - UCIE_OP_ALL_GATHER_BF16     (2-phase X-then-Y all-gather, 4 shards x 4 BF16)
//   - UCIE_OP_TOPK_LOGIT_SYNC     (2-phase X-then-Y global BF16 argmax + token_id)
//   - UCIE_OP_BARRIER_SYNC        (2-phase X-then-Y 4-die barrier)
//   - UCIE_OP_BOOT_BCAST          (2-phase X-then-Y rank-0 broadcast to all 4 dies)
//   - UCIE_OP_ENGRAM_PEER_EXCH    (deadlock-free point-to-point XY flit routing)

`ifndef GC_UCIE_MESH_EP_SV
`define GC_UCIE_MESH_EP_SV

`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_ucie_mesh_ep import gc_pkg::*; #(
  parameter int unsigned SHARD_LANES = 4  // 4 BF16 lanes per shard (64b/shard)
) (
  input  logic                                    clk,
  input  logic                                    rst_n,
  input  logic [1:0]                              rank_id_i,       // 0..3: x=rank[0], y=rank[1]

  // -------------------------------------------------------------------------
  // Local Point-to-Point XY Flit Injection / Ejection (Engram peer exch, etc.)
  // -------------------------------------------------------------------------
  input  logic                                    loc_tx_valid_i,
  output logic                                    loc_tx_ready_o,
  input  ucie_flit_t                              loc_tx_flit_i,

  output logic                                    loc_rx_valid_o,
  input  logic                                    loc_rx_ready_i,
  output ucie_flit_t                              loc_rx_flit_o,

  // -------------------------------------------------------------------------
  // Hardware-Pipelined 2D Collective Command / Result Interface
  // -------------------------------------------------------------------------
  input  logic                                    coll_valid_i,
  output logic                                    coll_ready_o,
  input  ucie_op_e                                coll_op_i,
  input  logic [7:0]                              coll_tag_i,
  // 4 shards x 64 bits (each shard = 4 x BF16: [15:0]=lane0 .. [63:48]=lane3)
  input  logic [255:0]                            coll_shards_i,
  // For TOPK_LOGIT_SYNC: local best logit + token id
  input  bf16_t                                   coll_logit_i,
  input  logic [31:0]                             coll_tok_id_i,
  // For BOOT_BCAST (rank 0 source): 224-bit payload + 16-bit elem_idx
  input  logic [15:0]                             coll_bcast_idx_i,
  input  logic [223:0]                            coll_bcast_payload_i,

  output logic                                    coll_done_valid_o,
  input  logic                                    coll_done_ready_i,
  output logic [7:0]                              coll_done_tag_o,
  // REDUCE_SCATTER output: this rank's fully reduced 4xBF16 shard (64b)
  output logic [63:0]                             coll_reduced_shard_o,
  // ALL_GATHER output: all 4 ranks' gathered shards (256b = {s3, s2, s1, s0})
  output logic [255:0]                            coll_gathered_shards_o,
  // TOPK_LOGIT_SYNC output: global winning logit & token_id
  output bf16_t                                   coll_best_logit_o,
  output logic [31:0]                             coll_best_tok_id_o,
  // BOOT_BCAST output (valid on all 4 ranks)
  output logic [15:0]                             coll_bcast_idx_o,
  output logic [223:0]                            coll_bcast_payload_o,

  // -------------------------------------------------------------------------
  // X-Neighbor Die-to-Die Port (connects to rank_id_i ^ 2'b01)
  // -------------------------------------------------------------------------
  output logic                                    ucie_x_tx_valid_o,
  input  logic                                    ucie_x_tx_ready_i,
  output ucie_flit_t                              ucie_x_tx_flit_o,
  input  logic                                    ucie_x_rx_valid_i,
  output logic                                    ucie_x_rx_ready_o,
  input  ucie_flit_t                              ucie_x_rx_flit_i,

  // -------------------------------------------------------------------------
  // Y-Neighbor Die-to-Die Port (connects to rank_id_i ^ 2'b10)
  // -------------------------------------------------------------------------
  output logic                                    ucie_y_tx_valid_o,
  input  logic                                    ucie_y_tx_ready_i,
  output ucie_flit_t                              ucie_y_tx_flit_o,
  input  logic                                    ucie_y_rx_valid_i,
  output logic                                    ucie_y_rx_ready_o,
  input  ucie_flit_t                              ucie_y_rx_flit_i
);

  // ===========================================================================
  // 1. Synthesizable IEEE BF16 Arithmetic Helpers (Pure Combinational)
  // ===========================================================================
  function automatic logic [15:0] bf16_add(input logic [15:0] a, input logic [15:0] b);
    logic        sa, sb, s_big, s_sml, s_res;
    logic [7:0]  ea, eb, e_big, e_sml, e_diff;
    logic [6:0]  ma, mb;
    logic [7:0]  sig_a, sig_b, sig_big, sig_sml;
    logic        a_zero, b_zero, a_big;
    logic [11:0] ext_big, ext_sml, shifted_sml;
    logic        sticky;
    logic [12:0] sum_mag;
    logic [7:0]  e_norm;
    logic [11:0] m_norm;
    logic        guard_b, round_b, sticky_b, lsb_b, round_up;
    logic [7:0]  mant_rnd;
    logic [7:0]  exp_final;
    integer      sh;
    logic        found;
    begin
      sa = a[15]; ea = a[14:7]; ma = a[6:0];
      sb = b[15]; eb = b[14:7]; mb = b[6:0];

      a_zero = (ea == 8'd0);
      b_zero = (eb == 8'd0);

      if (a_zero && b_zero) begin
        bf16_add = {sa & sb, 15'd0};
      end else if (a_zero) begin
        bf16_add = b;
      end else if (b_zero) begin
        bf16_add = a;
      end else if (ea == 8'hFF) begin
        bf16_add = a;
      end else if (eb == 8'hFF) begin
        bf16_add = b;
      end else begin
        sig_a = {1'b1, ma};
        sig_b = {1'b1, mb};

        a_big = (ea > eb) || ((ea == eb) && (sig_a >= sig_b));
        if (a_big) begin
          s_big   = sa; e_big = ea; sig_big = sig_a;
          s_sml   = sb; e_sml = eb; sig_sml = sig_b;
        end else begin
          s_big   = sb; e_big = eb; sig_big = sig_b;
          s_sml   = sa; e_sml = ea; sig_sml = sig_a;
        end

        e_diff  = e_big - e_sml;
        ext_big = {sig_big, 4'b0000};
        ext_sml = {sig_sml, 4'b0000};

        if (e_diff >= 8'd12) begin
          shifted_sml = 12'd0;
          sticky      = (sig_sml != 8'd0);
        end else begin
          shifted_sml = ext_sml >> e_diff;
          sticky      = ((ext_sml & ((12'd1 << e_diff) - 12'd1)) != 12'd0);
        end

        if (sticky) shifted_sml[0] = 1'b1;

        s_res = s_big;
        if (s_big == s_sml) begin
          sum_mag = {1'b0, ext_big} + {1'b0, shifted_sml};
          if (sum_mag[12]) begin
            if (e_big >= 8'd254) begin
              bf16_add = {s_res, 8'd254, 7'h7F};
            end else begin
              e_norm   = e_big + 8'd1;
              m_norm   = {sum_mag[12:2], (sum_mag[1] | sum_mag[0])};
              lsb_b    = m_norm[4];
              guard_b  = m_norm[3];
              round_b  = m_norm[2];
              sticky_b = (m_norm[1:0] != 2'b00);
              round_up = guard_b && (round_b || sticky_b || lsb_b);
              mant_rnd = {1'b0, m_norm[10:4]} + {7'd0, round_up};
              if (mant_rnd[7]) begin
                exp_final = (e_norm >= 8'd254) ? 8'd254 : (e_norm + 8'd1);
                bf16_add  = {s_res, exp_final, (e_norm >= 8'd254) ? 7'h7F : 7'd0};
              end else begin
                bf16_add  = {s_res, e_norm, mant_rnd[6:0]};
              end
            end
          end else begin
            e_norm   = e_big;
            m_norm   = sum_mag[11:0];
            lsb_b    = m_norm[4];
            guard_b  = m_norm[3];
            round_b  = m_norm[2];
            sticky_b = (m_norm[1:0] != 2'b00);
            round_up = guard_b && (round_b || sticky_b || lsb_b);
            mant_rnd = {1'b0, m_norm[10:4]} + {7'd0, round_up};
            if (mant_rnd[7]) begin
              exp_final = (e_norm >= 8'd254) ? 8'd254 : (e_norm + 8'd1);
              bf16_add  = {s_res, exp_final, (e_norm >= 8'd254) ? 7'h7F : 7'd0};
            end else begin
              bf16_add  = {s_res, e_norm, mant_rnd[6:0]};
            end
          end
        end else begin
          sum_mag = {1'b0, ext_big} - {1'b0, shifted_sml};
          if (sum_mag == 13'd0) begin
            bf16_add = 16'h0000;
          end else begin
            m_norm = sum_mag[11:0];
            e_norm = e_big;
            found  = 1'b0;
            for (sh = 0; sh < 12; sh = sh + 1) begin
              if (!found) begin
                if (m_norm[11]) begin
                  found = 1'b1;
                end else begin
                  m_norm = {m_norm[10:0], 1'b0};
                  if (e_norm > 8'd0) e_norm = e_norm - 8'd1;
                end
              end
            end
            if (e_norm == 8'd0) begin
              bf16_add = 16'h0000;
            end else begin
              lsb_b    = m_norm[4];
              guard_b  = m_norm[3];
              round_b  = m_norm[2];
              sticky_b = (m_norm[1:0] != 2'b00);
              round_up = guard_b && (round_b || sticky_b || lsb_b);
              mant_rnd = {1'b0, m_norm[10:4]} + {7'd0, round_up};
              if (mant_rnd[7]) begin
                exp_final = (e_norm >= 8'd254) ? 8'd254 : (e_norm + 8'd1);
                bf16_add  = {s_res, exp_final, (e_norm >= 8'd254) ? 7'h7F : 7'd0};
              end else begin
                bf16_add  = {s_res, e_norm, mant_rnd[6:0]};
              end
            end
          end
        end
      end
    end
  endfunction

  function automatic logic [63:0] bf16x4_add(input logic [63:0] va, input logic [63:0] vb);
    begin
      bf16x4_add = {
        bf16_add(va[63:48], vb[63:48]),
        bf16_add(va[47:32], vb[47:32]),
        bf16_add(va[31:16], vb[31:16]),
        bf16_add(va[15:0],  vb[15:0])
      };
    end
  endfunction

  function automatic logic bf16_better(
    input logic [15:0] a,
    input logic [31:0] id_a,
    input logic [15:0] b,
    input logic [31:0] id_b
  );
    logic [15:0] ka, kb;
    logic        az, bz;
    begin
      az = (a[14:7] == 8'd0);
      bz = (b[14:7] == 8'd0);
      ka = az ? 16'h8000 : (a[15] ? ~a : {1'b1, a[14:0]});
      kb = bz ? 16'h8000 : (b[15] ? ~b : {1'b1, b[14:0]});
      if (ka > kb)      bf16_better = 1'b1;
      else if (ka < kb) bf16_better = 1'b0;
      else              bf16_better = (id_a < id_b);
    end
  endfunction

  function automatic logic is_coll_op(input ucie_op_e op);
    begin
      case (op)
        UCIE_OP_REDUCE_SCATTER_BF16,
        UCIE_OP_ALL_GATHER_BF16,
        UCIE_OP_TOPK_LOGIT_SYNC,
        UCIE_OP_BOOT_BCAST,
        UCIE_OP_BARRIER_SYNC: is_coll_op = 1'b1;
        default:              is_coll_op = 1'b0;
      endcase
    end
  endfunction

  // ===========================================================================
  // 2. Mesh Coordinates & Neighbor Ranks
  // ===========================================================================
  logic       my_x, my_y;
  logic [1:0] x_peer_rank, y_peer_rank;

  assign my_x        = rank_id_i[0];
  assign my_y        = rank_id_i[1];
  assign x_peer_rank = rank_id_i ^ 2'b01;
  assign y_peer_rank = rank_id_i ^ 2'b10;

  // ===========================================================================
  // 3. Dedicated 1-Entry Buffers for Incoming X/Y Collective vs P2P Flits
  // ===========================================================================
  logic       cx_rx_vld_r;
  ucie_flit_t cx_rx_flit_r;
  logic       cy_rx_vld_r;
  ucie_flit_t cy_rx_flit_r;

  logic       px_rx_vld_r;
  ucie_flit_t px_rx_flit_r;
  logic       py_rx_vld_r;
  ucie_flit_t py_rx_flit_r;

  logic       x_tx_vld_r;
  ucie_flit_t x_tx_flit_r;
  logic       y_tx_vld_r;
  ucie_flit_t y_tx_flit_r;
  logic       loc_rx_vld_r;
  ucie_flit_t loc_rx_flit_r;

  assign ucie_x_tx_valid_o = x_tx_vld_r;
  assign ucie_x_tx_flit_o  = x_tx_flit_r;
  assign ucie_y_tx_valid_o = y_tx_vld_r;
  assign ucie_y_tx_flit_o  = y_tx_flit_r;
  assign loc_rx_valid_o    = loc_rx_vld_r;
  assign loc_rx_flit_o     = loc_rx_flit_r;

  logic x_rx_is_coll, y_rx_is_coll;
  assign x_rx_is_coll = is_coll_op(ucie_x_rx_flit_i.op) && (ucie_x_rx_flit_i.dst_rank == rank_id_i);
  assign y_rx_is_coll = is_coll_op(ucie_y_rx_flit_i.op) && (ucie_y_rx_flit_i.dst_rank == rank_id_i);

  assign ucie_x_rx_ready_o = (!cx_rx_vld_r) && (!px_rx_vld_r);
  assign ucie_y_rx_ready_o = (!cy_rx_vld_r) && (!py_rx_vld_r);

  // ===========================================================================
  // 4. Hardware-Pipelined 2D Collective FSM (Phase X -> Phase Y -> Done)
  // ===========================================================================
  typedef enum logic [2:0] {
    C_IDLE    = 3'd0,
    C_PHASE_X = 3'd1,
    C_PHASE_Y = 3'd2,
    C_DONE    = 3'd3
  } coll_state_e;

  coll_state_e  c_state_r;
  ucie_op_e     c_op_r;
  logic [7:0]   c_tag_r;
  logic         c_tx_sent_r;
  logic         c_rx_got_r;

  logic [63:0]  c_shards_r [0:3];
  bf16_t        c_logit_r;
  logic [31:0]  c_tok_id_r;
  logic [15:0]  c_bcast_idx_r;
  logic [223:0] c_bcast_pay_r;

  logic       coll_x_req_vld;
  ucie_flit_t coll_x_req_flit;
  logic       coll_x_req_gnt;

  logic       coll_y_req_vld;
  ucie_flit_t coll_y_req_flit;
  logic       coll_y_req_gnt;

  logic [1:0] peer_col_lo, peer_col_hi;
  logic [1:0] my_col_lo, my_col_hi;
  logic [1:0] my_row_lo, my_row_hi;
  logic [1:0] peer_row_lo, peer_row_hi;

  assign peer_col_lo = {1'b0, ~my_x};
  assign peer_col_hi = {1'b1, ~my_x};
  assign my_col_lo   = {1'b0, my_x};
  assign my_col_hi   = {1'b1, my_x};
  assign my_row_lo   = {my_y, 1'b0};
  assign my_row_hi   = {my_y, 1'b1};
  assign peer_row_lo = {~my_y, 1'b0};
  assign peer_row_hi = {~my_y, 1'b1};

  always @(*) begin
    coll_x_req_vld  = 1'b0;
    coll_x_req_flit = '0;
    coll_y_req_vld  = 1'b0;
    coll_y_req_flit = '0;

    if (c_state_r == C_PHASE_X && !c_tx_sent_r) begin
      if (c_op_r != UCIE_OP_BOOT_BCAST || my_x == 1'b0) begin
        coll_x_req_vld           = 1'b1;
        coll_x_req_flit.op       = c_op_r;
        coll_x_req_flit.src_rank = rank_id_i;
        coll_x_req_flit.dst_rank = x_peer_rank;
        coll_x_req_flit.eop      = 1'b1;
        coll_x_req_flit.tag      = c_tag_r;
        coll_x_req_flit.elem_idx = (c_op_r == UCIE_OP_BOOT_BCAST) ? c_bcast_idx_r : 16'd0;
        case (c_op_r)
          UCIE_OP_REDUCE_SCATTER_BF16: begin
            coll_x_req_flit.payload = {96'd0, c_shards_r[peer_col_hi], c_shards_r[peer_col_lo]};
          end
          UCIE_OP_ALL_GATHER_BF16: begin
            coll_x_req_flit.payload = {160'd0, c_shards_r[rank_id_i]};
          end
          UCIE_OP_TOPK_LOGIT_SYNC: begin
            coll_x_req_flit.payload = {176'd0, c_tok_id_r, c_logit_r};
          end
          UCIE_OP_BOOT_BCAST: begin
            coll_x_req_flit.payload = c_bcast_pay_r;
          end
          default: begin
            coll_x_req_flit.payload = 224'd0;
          end
        endcase
      end
    end

    if (c_state_r == C_PHASE_Y && !c_tx_sent_r) begin
      if (c_op_r != UCIE_OP_BOOT_BCAST || my_y == 1'b0) begin
        coll_y_req_vld           = 1'b1;
        coll_y_req_flit.op       = c_op_r;
        coll_y_req_flit.src_rank = rank_id_i;
        coll_y_req_flit.dst_rank = y_peer_rank;
        coll_y_req_flit.eop      = 1'b1;
        coll_y_req_flit.tag      = c_tag_r;
        coll_y_req_flit.elem_idx = (c_op_r == UCIE_OP_BOOT_BCAST) ? c_bcast_idx_r : 16'd0;
        case (c_op_r)
          UCIE_OP_REDUCE_SCATTER_BF16: begin
            coll_y_req_flit.payload = {160'd0, c_shards_r[y_peer_rank]};
          end
          UCIE_OP_ALL_GATHER_BF16: begin
            coll_y_req_flit.payload = {96'd0, c_shards_r[my_row_hi], c_shards_r[my_row_lo]};
          end
          UCIE_OP_TOPK_LOGIT_SYNC: begin
            coll_y_req_flit.payload = {176'd0, c_tok_id_r, c_logit_r};
          end
          UCIE_OP_BOOT_BCAST: begin
            coll_y_req_flit.payload = c_bcast_pay_r;
          end
          default: begin
            coll_y_req_flit.payload = 224'd0;
          end
        endcase
      end
    end
  end

  // ===========================================================================
  // 5. Output Channel Arbiters (XY Router + Collective Engine)
  // ===========================================================================
  logic loc_tx_wants_x, loc_tx_wants_y, loc_tx_wants_loc;
  assign loc_tx_wants_x   = loc_tx_valid_i && (loc_tx_flit_i.dst_rank[0] != my_x);
  assign loc_tx_wants_y   = loc_tx_valid_i && (loc_tx_flit_i.dst_rank[0] == my_x) && (loc_tx_flit_i.dst_rank[1] != my_y);
  assign loc_tx_wants_loc = loc_tx_valid_i && (loc_tx_flit_i.dst_rank == rank_id_i);

  logic px_wants_y, px_wants_loc;
  assign px_wants_y   = px_rx_vld_r && (px_rx_flit_r.dst_rank[1] != my_y);
  assign px_wants_loc = px_rx_vld_r && (px_rx_flit_r.dst_rank[1] == my_y);

  logic x_tx_can_load, y_tx_can_load, loc_rx_can_load;
  assign x_tx_can_load   = (!x_tx_vld_r)   || ucie_x_tx_ready_i;
  assign y_tx_can_load   = (!y_tx_vld_r)   || ucie_y_tx_ready_i;
  assign loc_rx_can_load = (!loc_rx_vld_r) || loc_rx_ready_i;

  assign coll_x_req_gnt = coll_x_req_vld && x_tx_can_load;
  assign coll_y_req_gnt = coll_y_req_vld && y_tx_can_load;

  logic px_to_y_gnt, py_to_loc_gnt, px_to_loc_gnt;
  assign px_to_y_gnt   = (!coll_y_req_vld) && px_wants_y && y_tx_can_load;
  assign py_to_loc_gnt = py_rx_vld_r && loc_rx_can_load;
  assign px_to_loc_gnt = (!py_rx_vld_r) && px_wants_loc && loc_rx_can_load;

  logic loc_tx_x_gnt, loc_tx_y_gnt, loc_tx_l_gnt;
  assign loc_tx_x_gnt = (!coll_x_req_vld) && (!x_tx_vld_r);
  assign loc_tx_y_gnt = (!coll_y_req_vld) && (!px_wants_y) && (!y_tx_vld_r);
  assign loc_tx_l_gnt = (!py_rx_vld_r) && (!px_wants_loc) && (!loc_rx_vld_r);

  always @(*) begin
    if (loc_tx_flit_i.dst_rank[0] != my_x)
      loc_tx_ready_o = loc_tx_x_gnt;
    else if (loc_tx_flit_i.dst_rank[1] != my_y)
      loc_tx_ready_o = loc_tx_y_gnt;
    else
      loc_tx_ready_o = loc_tx_l_gnt;
  end

  assign coll_ready_o           = (c_state_r == C_IDLE);
  assign coll_done_valid_o      = (c_state_r == C_DONE);
  assign coll_done_tag_o        = c_tag_r;
  assign coll_reduced_shard_o   = c_shards_r[rank_id_i];
  assign coll_gathered_shards_o = {c_shards_r[3], c_shards_r[2], c_shards_r[1], c_shards_r[0]};
  assign coll_best_logit_o      = c_logit_r;
  assign coll_best_tok_id_o     = c_tok_id_r;
  assign coll_bcast_idx_o       = c_bcast_idx_r;
  assign coll_bcast_payload_o   = c_bcast_pay_r;

  // Flat views of incoming collective payloads (avoids 2D packed struct indexing quirks)
  wire [223:0] cx_pay_flat = cx_rx_flit_r.payload;
  wire [223:0] cy_pay_flat = cy_rx_flit_r.payload;

  // 2-Stage Pipelined BF16 Collective Reduction Engine (8 shared gc_bf16_add_pipe lanes)
  logic        c_red_busy_r;
  logic        x_rx_consume, y_rx_consume;
  wire         red_x_start_w = x_rx_consume && (c_op_r == UCIE_OP_REDUCE_SCATTER_BF16);
  wire         red_y_start_w = y_rx_consume && (c_op_r == UCIE_OP_REDUCE_SCATTER_BF16);
  wire         red_start_w   = red_x_start_w || red_y_start_w;

  wire [63:0]  red_lo_a_w    = red_y_start_w ? c_shards_r[rank_id_i] : c_shards_r[my_col_lo];
  wire [63:0]  red_lo_b_w    = red_y_start_w ? cy_pay_flat[63:0]     : cx_pay_flat[63:0];
  wire [63:0]  red_hi_a_w    = c_shards_r[my_col_hi];
  wire [63:0]  red_hi_b_w    = cx_pay_flat[127:64];

  logic [3:0]  red_lo_vld_w;
  logic [3:0]  red_hi_vld_w;
  logic [63:0] red_lo_sum_w;
  logic [63:0] red_hi_sum_w;

  genvar gl;
  generate
    for (gl = 0; gl < 4; gl = gl + 1) begin : gen_red_pipe
      gc_bf16_add_pipe u_add_lo (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid_i  (red_start_w),
        .a_i         (red_lo_a_w[gl*16 +: 16]),
        .b_i         (red_lo_b_w[gl*16 +: 16]),
        .out_valid_o (red_lo_vld_w[gl]),
        .sum_o       (red_lo_sum_w[gl*16 +: 16])
      );
      gc_bf16_add_pipe u_add_hi (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid_i  (red_x_start_w),
        .a_i         (red_hi_a_w[gl*16 +: 16]),
        .b_i         (red_hi_b_w[gl*16 +: 16]),
        .out_valid_o (red_hi_vld_w[gl]),
        .sum_o       (red_hi_sum_w[gl*16 +: 16])
      );
    end
  endgenerate

  wire red_done_w = red_lo_vld_w[0];

  wire [15:0] cx_peer_logit = cx_pay_flat[15:0];
  wire [31:0] cx_peer_tok   = cx_pay_flat[47:16];
  wire [15:0] cy_peer_logit = cy_pay_flat[15:0];
  wire [31:0] cy_peer_tok   = cy_pay_flat[47:16];

  wire cx_peer_wins = bf16_better(cx_peer_logit, cx_peer_tok, c_logit_r, c_tok_id_r);
  wire cy_peer_wins = bf16_better(cy_peer_logit, cy_peer_tok, c_logit_r, c_tok_id_r);

  logic next_tx_sent_x, next_rx_got_x;
  logic next_tx_sent_y, next_rx_got_y;

  assign x_rx_consume   = (c_state_r == C_PHASE_X) && !c_rx_got_r && !c_red_busy_r && cx_rx_vld_r &&
                          (cx_rx_flit_r.op == c_op_r);
  assign y_rx_consume   = (c_state_r == C_PHASE_Y) && !c_rx_got_r && !c_red_busy_r && cy_rx_vld_r &&
                          (cy_rx_flit_r.op == c_op_r);
  assign next_tx_sent_x = c_tx_sent_r || coll_x_req_gnt;
  assign next_rx_got_x  = c_rx_got_r  ||
                          (x_rx_consume && (c_op_r != UCIE_OP_REDUCE_SCATTER_BF16)) ||
                          ((c_state_r == C_PHASE_X) && c_red_busy_r && red_done_w);
  assign next_tx_sent_y = c_tx_sent_r || coll_y_req_gnt;
  assign next_rx_got_y  = c_rx_got_r  ||
                          (y_rx_consume && (c_op_r != UCIE_OP_REDUCE_SCATTER_BF16)) ||
                          ((c_state_r == C_PHASE_Y) && c_red_busy_r && red_done_w);

  // ===========================================================================
  // 6. Sequential Logic: RX Buffers, TX Buffers, and Collective State Machine
  // ===========================================================================
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cx_rx_vld_r   <= 1'b0;
      cx_rx_flit_r  <= '0;
      cy_rx_vld_r   <= 1'b0;
      cy_rx_flit_r  <= '0;
      px_rx_vld_r   <= 1'b0;
      px_rx_flit_r  <= '0;
      py_rx_vld_r   <= 1'b0;
      py_rx_flit_r  <= '0;
      x_tx_vld_r    <= 1'b0;
      x_tx_flit_r   <= '0;
      y_tx_vld_r    <= 1'b0;
      y_tx_flit_r   <= '0;
      loc_rx_vld_r  <= 1'b0;
      loc_rx_flit_r <= '0;

      c_state_r     <= C_IDLE;
      c_op_r        <= UCIE_OP_NOP;
      c_tag_r       <= 8'd0;
      c_tx_sent_r   <= 1'b0;
      c_rx_got_r    <= 1'b0;
      c_red_busy_r  <= 1'b0;
      c_shards_r[0] <= 64'd0;
      c_shards_r[1] <= 64'd0;
      c_shards_r[2] <= 64'd0;
      c_shards_r[3] <= 64'd0;
      c_logit_r     <= '0;
      c_tok_id_r    <= 32'd0;
      c_bcast_idx_r <= 16'd0;
      c_bcast_pay_r <= 224'd0;
    end else begin
      // A. Capture incoming X-RX and Y-RX flits
      if (x_rx_consume) begin
        cx_rx_vld_r <= 1'b0;
      end
      if (px_to_y_gnt || px_to_loc_gnt) begin
        px_rx_vld_r <= 1'b0;
      end
      if (ucie_x_rx_valid_i && ucie_x_rx_ready_o) begin
        if (x_rx_is_coll) begin
          cx_rx_vld_r  <= 1'b1;
          cx_rx_flit_r <= ucie_x_rx_flit_i;
        end else begin
          px_rx_vld_r  <= 1'b1;
          px_rx_flit_r <= ucie_x_rx_flit_i;
        end
      end

      if (y_rx_consume) begin
        cy_rx_vld_r <= 1'b0;
      end
      if (py_to_loc_gnt) begin
        py_rx_vld_r <= 1'b0;
      end
      if (ucie_y_rx_valid_i && ucie_y_rx_ready_o) begin
        if (y_rx_is_coll) begin
          cy_rx_vld_r  <= 1'b1;
          cy_rx_flit_r <= ucie_y_rx_flit_i;
        end else begin
          py_rx_vld_r  <= 1'b1;
          py_rx_flit_r <= ucie_y_rx_flit_i;
        end
      end

      // B. Drive registered X-TX, Y-TX, and Local-RX output channels
      if (coll_x_req_gnt) begin
        x_tx_vld_r  <= 1'b1;
        x_tx_flit_r <= coll_x_req_flit;
      end else if (loc_tx_wants_x && loc_tx_ready_o) begin
        x_tx_vld_r  <= 1'b1;
        x_tx_flit_r <= loc_tx_flit_i;
      end else if (x_tx_vld_r && ucie_x_tx_ready_i) begin
        x_tx_vld_r  <= 1'b0;
      end

      if (coll_y_req_gnt) begin
        y_tx_vld_r  <= 1'b1;
        y_tx_flit_r <= coll_y_req_flit;
      end else if (px_to_y_gnt) begin
        y_tx_vld_r  <= 1'b1;
        y_tx_flit_r <= px_rx_flit_r;
      end else if (loc_tx_wants_y && loc_tx_ready_o) begin
        y_tx_vld_r  <= 1'b1;
        y_tx_flit_r <= loc_tx_flit_i;
      end else if (y_tx_vld_r && ucie_y_tx_ready_i) begin
        y_tx_vld_r  <= 1'b0;
      end

      if (py_to_loc_gnt) begin
        loc_rx_vld_r  <= 1'b1;
        loc_rx_flit_r <= py_rx_flit_r;
      end else if (px_to_loc_gnt) begin
        loc_rx_vld_r  <= 1'b1;
        loc_rx_flit_r <= px_rx_flit_r;
      end else if (loc_tx_wants_loc && loc_tx_ready_o) begin
        loc_rx_vld_r  <= 1'b1;
        loc_rx_flit_r <= loc_tx_flit_i;
      end else if (loc_rx_vld_r && loc_rx_ready_i) begin
        loc_rx_vld_r  <= 1'b0;
      end

      // C. 2D Collective State Machine
      case (c_state_r)
        C_IDLE: begin
          if (coll_valid_i) begin
            c_op_r        <= coll_op_i;
            c_tag_r       <= coll_tag_i;
            c_shards_r[0] <= coll_shards_i[63:0];
            c_shards_r[1] <= coll_shards_i[127:64];
            c_shards_r[2] <= coll_shards_i[191:128];
            c_shards_r[3] <= coll_shards_i[255:192];
            c_logit_r     <= coll_logit_i;
            c_tok_id_r    <= coll_tok_id_i;
            c_bcast_idx_r <= coll_bcast_idx_i;
            c_bcast_pay_r <= coll_bcast_payload_i;

            if (coll_op_i == UCIE_OP_BOOT_BCAST) begin
              if (my_y == 1'b0) begin
                c_state_r   <= C_PHASE_X;
                c_tx_sent_r <= (my_x == 1'b1);
                c_rx_got_r  <= (my_x == 1'b0);
              end else begin
                c_state_r   <= C_PHASE_Y;
                c_tx_sent_r <= 1'b1;
                c_rx_got_r  <= 1'b0;
              end
            end else begin
              c_state_r   <= C_PHASE_X;
              c_tx_sent_r <= 1'b0;
              c_rx_got_r  <= 1'b0;
            end
          end
        end

        C_PHASE_X: begin
          if (x_rx_consume) begin
            case (c_op_r)
              UCIE_OP_REDUCE_SCATTER_BF16: begin
                c_red_busy_r <= 1'b1;
              end
              UCIE_OP_ALL_GATHER_BF16: begin
                c_shards_r[x_peer_rank] <= cx_pay_flat[63:0];
              end
              UCIE_OP_TOPK_LOGIT_SYNC: begin
                if (cx_peer_wins) begin
                  c_logit_r  <= cx_peer_logit;
                  c_tok_id_r <= cx_peer_tok;
                end
              end
              UCIE_OP_BOOT_BCAST: begin
                c_tag_r       <= cx_rx_flit_r.tag;
                c_bcast_idx_r <= cx_rx_flit_r.elem_idx;
                c_bcast_pay_r <= cx_pay_flat;
              end
              default: ;
            endcase
          end
          if (c_red_busy_r && red_done_w) begin
            c_shards_r[my_col_lo] <= red_lo_sum_w;
            c_shards_r[my_col_hi] <= red_hi_sum_w;
            c_red_busy_r          <= 1'b0;
          end

          if (next_tx_sent_x && next_rx_got_x) begin
            c_state_r <= C_PHASE_Y;
            if (c_op_r == UCIE_OP_BOOT_BCAST) begin
              c_tx_sent_r <= 1'b0;
              c_rx_got_r  <= 1'b1;
            end else begin
              c_tx_sent_r <= 1'b0;
              c_rx_got_r  <= 1'b0;
            end
          end else begin
            c_tx_sent_r <= next_tx_sent_x;
            c_rx_got_r  <= next_rx_got_x;
          end
        end

        C_PHASE_Y: begin
          if (y_rx_consume) begin
            case (c_op_r)
              UCIE_OP_REDUCE_SCATTER_BF16: begin
                c_red_busy_r <= 1'b1;
              end
              UCIE_OP_ALL_GATHER_BF16: begin
                c_shards_r[peer_row_lo] <= cy_pay_flat[63:0];
                c_shards_r[peer_row_hi] <= cy_pay_flat[127:64];
              end
              UCIE_OP_TOPK_LOGIT_SYNC: begin
                if (cy_peer_wins) begin
                  c_logit_r  <= cy_peer_logit;
                  c_tok_id_r <= cy_peer_tok;
                end
              end
              UCIE_OP_BOOT_BCAST: begin
                c_tag_r       <= cy_rx_flit_r.tag;
                c_bcast_idx_r <= cy_rx_flit_r.elem_idx;
                c_bcast_pay_r <= cy_pay_flat;
              end
              default: ;
            endcase
          end
          if (c_red_busy_r && red_done_w) begin
            c_shards_r[rank_id_i] <= red_lo_sum_w;
            c_red_busy_r          <= 1'b0;
          end

          if (next_tx_sent_y && next_rx_got_y) begin
            c_state_r   <= C_DONE;
            c_tx_sent_r <= 1'b0;
            c_rx_got_r  <= 1'b0;
          end else begin
            c_tx_sent_r <= next_tx_sent_y;
            c_rx_got_r  <= next_rx_got_y;
          end
        end

        C_DONE: begin
          if (coll_done_ready_i) begin
            c_state_r <= C_IDLE;
          end
        end

        default: c_state_r <= C_IDLE;
      endcase
    end
  end

endmodule : gc_ucie_mesh_ep

`endif // GC_UCIE_MESH_EP_SV
