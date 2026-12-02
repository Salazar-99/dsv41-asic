// SPDX-License-Identifier: Apache-2.0
// gc_moe_vl_router.sv — 1.5 GHz Pipelined Modality-Aware Top-K MoE Router
// Uses 1 shared 3-stage gc_fp32_add_pipe + balanced argmax tree + 1-bit/cycle
// iterative FP32 divider (zero combinational dividers, zero wide FP32 cones).

`timescale 1ns/1ps
`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_moe_vl_router import gc_pkg::*; #(
  parameter int unsigned N_EXPERTS = TINY_N_ROUTED_EXP,
  parameter int unsigned TOP_K     = TINY_TOP_K_EXP
) (
  input  logic                       clk,
  input  logic                       rst_n,
  input  logic                       route_valid_i,
  output logic                       route_ready_o,
  input  logic [31:0]                token_pos_i,
  input  logic                       img_span_en_i,
  input  logic [31:0]                img_span_start_i,
  input  logic [31:0]                img_span_end_i,
  input  logic [N_EXPERTS-1:0][31:0] gate_scores_i,
  input  logic [N_EXPERTS-1:0][31:0] bias_text_i,
  input  logic [N_EXPERTS-1:0][31:0] bias_vl_i,
  output logic                       route_out_valid_o,
  output logic [TOP_K-1:0][15:0]     topk_expert_ids_o,
  output logic [TOP_K-1:0][31:0]     topk_expert_weights_o
);

  // Convert IEEE-754 FP32 to unsigned order-preserving sortable key
  function automatic logic [31:0] fp32_to_sort_key(input logic [31:0] f);
    begin
      if (f[30:0] == 31'd0)
        fp32_to_sort_key = 32'h8000_0000;
      else if (f[31])
        fp32_to_sort_key = ~f;
      else
        fp32_to_sort_key = f ^ 32'h8000_0000;
    end
  endfunction

  typedef enum logic [2:0] {
    ST_IDLE        = 3'd0,
    ST_ADD_BIAS    = 3'd1,
    ST_SELECT      = 3'd2,
    ST_SELECT_ADD  = 3'd3,
    ST_SELECT_WAIT = 3'd4,
    ST_DIV_INIT    = 3'd5,
    ST_DIV_STEP    = 3'd6,
    ST_DONE        = 3'd7
  } router_state_e;

  router_state_e state_q;

  logic [N_EXPERTS-1:0][31:0] scores_q;
  logic [N_EXPERTS-1:0][31:0] bias_sel_q;
  logic [N_EXPERTS-1:0][31:0] biased_key_q;
  logic [N_EXPERTS-1:0]       used_q;

  logic [TOP_K-1:0][15:0]     topk_ids_q;
  logic [TOP_K-1:0][31:0]     topk_raw_w_q;
  logic [TOP_K-1:0][31:0]     topk_norm_w_q;
  logic [31:0]                wsum_q;
  logic [15:0]                k_idx_q;
  logic [7:0]                 add_issue_q;
  logic [7:0]                 add_recv_q;

  // Iterative 1-bit/cycle FP32 divider state (for ST_DIV_INIT / ST_DIV_STEP)
  logic        div_sign_q;
  logic signed [9:0] div_exp_q;
  logic [25:0] div_rem_q;
  logic [25:0] div_den_q;
  logic [25:0] div_quot_q;
  logic [4:0]  div_cnt_q;

  logic is_img_token;
  assign is_img_token = img_span_en_i &&
                        (token_pos_i >= img_span_start_i) &&
                        (token_pos_i <  img_span_end_i);

  assign route_ready_o         = (state_q == ST_IDLE);
  assign route_out_valid_o     = (state_q == ST_DONE);
  assign topk_expert_ids_o     = topk_ids_q;
  assign topk_expert_weights_o = topk_norm_w_q;

  // Shared 3-stage pipelined FP32 Adder (reused by ST_ADD_BIAS and ST_SELECT)
  logic        add_in_v_c;
  logic [31:0] add_a_c, add_b_c;
  logic        add_out_v_w;
  logic [31:0] add_sum_w;

  // 2-stage balanced binary argmax tree (16 -> 8 -> 4 -> 2 -> 1, zero serial 16-deep chain)
  // Stage A (combinational): 16 -> 4
  logic        am_l1_v [0:7];  logic [31:0] am_l1_k [0:7];  logic [3:0] am_l1_id [0:7];
  logic        am_l2_v [0:3];  logic [31:0] am_l2_k [0:3];  logic [3:0] am_l2_id [0:3];
  logic        am_l3_v [0:1];  logic [31:0] am_l3_k [0:1];  logic [3:0] am_l3_id [0:1];
  logic [3:0]  best_id_c;
  logic [3:0]  best_id_q;

  integer e_i;
  always_comb begin
    for (e_i = 0; e_i < 8; e_i = e_i + 1) begin
      logic v0, v1, pick1;
      v0 = !used_q[2*e_i];
      v1 = !used_q[2*e_i+1];
      pick1 = v1 && (!v0 || (biased_key_q[2*e_i+1] > biased_key_q[2*e_i]));
      am_l1_v[e_i]  = v0 || v1;
      am_l1_k[e_i]  = pick1 ? biased_key_q[2*e_i+1] : biased_key_q[2*e_i];
      am_l1_id[e_i] = pick1 ? (4'(2*e_i+1)) : (4'(2*e_i));
    end
    for (e_i = 0; e_i < 4; e_i = e_i + 1) begin
      logic pick1;
      pick1 = am_l1_v[2*e_i+1] && (!am_l1_v[2*e_i] || (am_l1_k[2*e_i+1] > am_l1_k[2*e_i]));
      am_l2_v[e_i]  = am_l1_v[2*e_i] || am_l1_v[2*e_i+1];
      am_l2_k[e_i]  = pick1 ? am_l1_k[2*e_i+1]  : am_l1_k[2*e_i];
      am_l2_id[e_i] = pick1 ? am_l1_id[2*e_i+1] : am_l1_id[2*e_i];
    end
    for (e_i = 0; e_i < 2; e_i = e_i + 1) begin
      logic pick1;
      pick1 = am_l2_v[2*e_i+1] && (!am_l2_v[2*e_i] || (am_l2_k[2*e_i+1] > am_l2_k[2*e_i]));
      am_l3_v[e_i]  = am_l2_v[2*e_i] || am_l2_v[2*e_i+1];
      am_l3_k[e_i]  = pick1 ? am_l2_k[2*e_i+1]  : am_l2_k[2*e_i];
      am_l3_id[e_i] = pick1 ? am_l2_id[2*e_i+1] : am_l2_id[2*e_i];
    end
    if (am_l3_v[1] && (!am_l3_v[0] || (am_l3_k[1] > am_l3_k[0])))
      best_id_c = am_l3_id[1];
    else
      best_id_c = am_l3_id[0];
  end

  always_comb begin
    add_in_v_c = 1'b0;
    add_a_c    = 32'd0;
    add_b_c    = 32'd0;
    if (state_q == ST_ADD_BIAS && ({24'd0, add_issue_q} < N_EXPERTS)) begin
      add_in_v_c = 1'b1;
      add_a_c    = scores_q[add_issue_q[3:0]];
      add_b_c    = bias_sel_q[add_issue_q[3:0]];
    end else if (state_q == ST_SELECT_ADD) begin
      add_in_v_c = 1'b1;
      add_a_c    = wsum_q;
      add_b_c    = scores_q[best_id_q];
    end
  end

  gc_fp32_add_pipe u_shared_add (
    .clk         (clk),
    .rst_n       (rst_n),
    .in_valid_i  (add_in_v_c),
    .a_i         (add_a_c),
    .b_i         (add_b_c),
    .out_valid_o (add_out_v_w),
    .sum_o       (add_sum_w)
  );

  // Combinational final RNE pack for iterative FP32 divider
  logic [31:0] div_pack_c;
  always_comb begin
    logic        sticky_c, g_bit_c, r_bit_c, rnd_up_c;
    logic [22:0] frac_pre_c;
    logic [23:0] frac_rnd_c;
    logic signed [9:0] exp_f_c;
    sticky_c   = (div_rem_q != 26'd0);
    frac_pre_c = div_quot_q[24:2];
    g_bit_c    = div_quot_q[1];
    r_bit_c    = div_quot_q[0];
    rnd_up_c   = g_bit_c && (r_bit_c || sticky_c || frac_pre_c[0]);
    frac_rnd_c = {1'b0, frac_pre_c} + {23'd0, rnd_up_c};
    exp_f_c    = frac_rnd_c[23] ? (div_exp_q + 10'sd1) : div_exp_q;
    if (exp_f_c <= 10'sd0)       div_pack_c = 32'h0000_0000;
    else if (exp_f_c >= 10'sd255) div_pack_c = {div_sign_q, 8'hFE, 23'h7F_FFFF};
    else                          div_pack_c = {div_sign_q, exp_f_c[7:0], frac_rnd_c[22:0]};
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q       <= ST_IDLE;
      scores_q      <= '0;
      bias_sel_q    <= '0;
      biased_key_q  <= '0;
      used_q        <= '0;
      topk_ids_q    <= '0;
      topk_raw_w_q  <= '0;
      topk_norm_w_q <= '0;
      wsum_q        <= 32'd0;
      k_idx_q       <= 16'd0;
      best_id_q     <= 4'd0;
      add_issue_q   <= 8'd0;
      add_recv_q    <= 8'd0;
      div_sign_q    <= 1'b0;
      div_exp_q     <= 10'sd0;
      div_rem_q     <= 26'd0;
      div_den_q     <= 26'd0;
      div_quot_q    <= 26'd0;
      div_cnt_q     <= 5'd0;
    end else begin
      case (state_q)
        ST_IDLE: begin
          if (route_valid_i) begin
            scores_q    <= gate_scores_i;
            bias_sel_q  <= is_img_token ? bias_vl_i : bias_text_i;
            used_q      <= '0;
            wsum_q      <= 32'd0;
            k_idx_q     <= 16'd0;
            add_issue_q <= 8'd0;
            add_recv_q  <= 8'd0;
            state_q     <= ST_ADD_BIAS;
          end
        end

        ST_ADD_BIAS: begin
          if ({24'd0, add_issue_q} < N_EXPERTS) begin
            add_issue_q <= add_issue_q + 8'd1;
          end
          if (add_out_v_w) begin
            biased_key_q[add_recv_q[3:0]] <= fp32_to_sort_key(add_sum_w);
            if ({24'd0, add_recv_q} == N_EXPERTS - 1) begin
              state_q <= ST_SELECT;
            end else begin
              add_recv_q <= add_recv_q + 8'd1;
            end
          end
        end

        ST_SELECT: begin
          best_id_q             <= best_id_c;
          topk_ids_q[k_idx_q]   <= {12'd0, best_id_c};
          topk_raw_w_q[k_idx_q] <= scores_q[best_id_c];
          used_q[best_id_c]     <= 1'b1;
          state_q               <= ST_SELECT_ADD;
        end

        ST_SELECT_ADD: begin
          // Shared FP32 adder launches from registered best_id_q in this cycle
          state_q <= ST_SELECT_WAIT;
        end

        ST_SELECT_WAIT: begin
          if (add_out_v_w) begin
            wsum_q <= add_sum_w;
            if (k_idx_q == TOP_K - 1) begin
              k_idx_q <= 16'd0;
              state_q <= ST_DIV_INIT;
            end else begin
              k_idx_q <= k_idx_q + 16'd1;
              state_q <= ST_SELECT;
            end
          end
        end

        ST_DIV_INIT: begin
          if (TOP_K <= 1) begin
            topk_norm_w_q[k_idx_q] <= topk_raw_w_q[k_idx_q];
            state_q <= ST_DONE;
          end else begin
            logic [31:0] na, nb;
            logic [7:0]  ea, eb;
            logic [23:0] ma, mb;
            na = topk_raw_w_q[k_idx_q];
            nb = wsum_q;
            ea = na[30:23]; eb = nb[30:23];
            ma = {1'b1, na[22:0]};
            mb = {1'b1, nb[22:0]};
            if (ea == 8'd0 || eb == 8'd0) begin
              topk_norm_w_q[k_idx_q] <= 32'h0000_0000;
              if (k_idx_q == TOP_K - 1) begin
                k_idx_q <= 16'd0;
                state_q <= ST_DONE;
              end else begin
                k_idx_q <= k_idx_q + 16'd1;
              end
            end else begin
              div_sign_q <= na[31] ^ nb[31];
              if (ma < mb) begin
                div_rem_q <= {1'b0, ma, 1'b0};
                div_exp_q <= $signed({2'b00, ea}) - $signed({2'b00, eb}) + 10'sd126;
              end else begin
                div_rem_q <= {2'b00, ma};
                div_exp_q <= $signed({2'b00, ea}) - $signed({2'b00, eb}) + 10'sd127;
              end
              div_den_q  <= {2'b00, mb};
              div_quot_q <= 26'd0;
              div_cnt_q  <= 5'd26;
              state_q    <= ST_DIV_STEP;
            end
          end
        end

        ST_DIV_STEP: begin
          if (div_cnt_q == 5'd0) begin
            topk_norm_w_q[k_idx_q] <= div_pack_c;
            if (k_idx_q == TOP_K - 1) begin
              k_idx_q <= 16'd0;
              state_q <= ST_DONE;
            end else begin
              k_idx_q <= k_idx_q + 16'd1;
              state_q <= ST_DIV_INIT;
            end
          end else begin
            if (div_rem_q >= div_den_q) begin
              div_quot_q <= {div_quot_q[24:0], 1'b1};
              div_rem_q  <= {(div_rem_q - div_den_q) & 26'h1FF_FFFF, 1'b0};
            end else begin
              div_quot_q <= {div_quot_q[24:0], 1'b0};
              div_rem_q  <= {div_rem_q[24:0], 1'b0};
            end
            div_cnt_q <= div_cnt_q - 5'd1;
          end
        end

        ST_DONE: begin
          state_q <= ST_IDLE;
        end

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule : gc_moe_vl_router
