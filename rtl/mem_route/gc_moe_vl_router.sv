// SPDX-License-Identifier: Apache-2.0
// gc_moe_vl_router.sv — Modality-Aware Top-K MoE Router (SRAM-pinned bias / bias_vl)
// Selects bias_vl_i when img_span_en_i && (token_pos_i >= img_span_start_i) &&
// (token_pos_i < img_span_end_i), otherwise bias_text_i. Adds selected bias to
// gate_scores_i in synthesizable IEEE-754 FP32, selects TOP_K highest biased
// experts (tie-breaking on lowest expert ID), and normalizes their unbiased
// gate_scores_i weights.

`timescale 1ns/1ps
`include "gc_pkg.sv"

module gc_moe_vl_router import gc_pkg::*; #(
  parameter int unsigned N_EXPERTS = TINY_N_ROUTED_EXP,
  parameter int unsigned TOP_K     = TINY_TOP_K_EXP
) (
  input  logic                         clk,
  input  logic                         rst_n,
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
  output logic [TOP_K-1:0][31:0]       topk_expert_weights_o
);

  // ===========================================================================
  // Synthesizable IEEE-754 FP32 Helpers (no real / shortreal in RTL)
  // ===========================================================================

  // Monotonic unsigned sort key for IEEE-754 FP32 comparison (matches route.cuh)
  function automatic logic [31:0] fp32_to_sort_key(input logic [31:0] f);
    begin
      if (f[30:0] == 31'd0) begin
        // Normalize -0.0 to +0.0 so -0.0 == +0.0 in comparisons
        fp32_to_sort_key = 32'h8000_0000;
      end else if (f[31]) begin
        fp32_to_sort_key = ~f;
      end else begin
        fp32_to_sort_key = f | 32'h8000_0000;
      end
    end
  endfunction

  // Synthesizable FP32 adder (finite normals & zero, RNE rounding, saturation on overflow)
  function automatic logic [31:0] fp32_add(input logic [31:0] a, input logic [31:0] b);
    logic        sa, sb, s_big, s_sml;
    logic [7:0]  ea, eb, e_big, e_sml;
    logic [22:0] fa, fb;
    logic [23:0] ma, mb, m_big, m_sml;
    logic        a_zero, b_zero, a_ge_b;
    logic [7:0]  ediff;
    logic [26:0] sig_big, sig_sml;
    logic        sticky;
    logic [27:0] sum_sig;
    logic [26:0] norm_sig;
    logic signed [9:0] exp_res;
    logic [4:0]  lzc;
    logic        found_one;
    logic [22:0] frac_pre;
    logic [23:0] frac_rnd;
    logic        g_bit, r_bit, s_bit, rnd_up;
    integer      i;
    begin
      sa = a[31]; ea = a[30:23]; fa = a[22:0];
      sb = b[31]; eb = b[30:23]; fb = b[22:0];
      a_zero = (ea == 8'd0);
      b_zero = (eb == 8'd0);

      if (a_zero && b_zero) begin
        fp32_add = 32'h0000_0000;
      end else if (a_zero) begin
        fp32_add = b;
      end else if (b_zero) begin
        fp32_add = a;
      end else begin
        ma = {1'b1, fa};
        mb = {1'b1, fb};
        a_ge_b = (ea > eb) || ((ea == eb) && (ma >= mb));

        if (a_ge_b) begin
          s_big = sa; e_big = ea; m_big = ma;
          s_sml = sb; e_sml = eb; m_sml = mb;
        end else begin
          s_big = sb; e_big = eb; m_big = mb;
          s_sml = sa; e_sml = ea; m_sml = ma;
        end

        ediff   = e_big - e_sml;
        sig_big = {m_big, 3'b000};
        sticky  = 1'b0;

        if (ediff >= 8'd27) begin
          sig_sml = 27'd0;
          sticky  = (m_sml != 24'd0);
        end else begin
          sig_sml = {m_sml, 3'b000} >> ediff;
          for (i = 0; i < 27; i = i + 1) begin
            if (i < ediff) begin
              if (i >= 3) sticky = sticky | m_sml[i - 3];
            end
          end
        end
        sig_sml[0] = sig_sml[0] | sticky;

        exp_res = {2'b00, e_big};

        if (s_big == s_sml) begin
          sum_sig = {1'b0, sig_big} + {1'b0, sig_sml};
          if (sum_sig[27]) begin
            norm_sig = {sum_sig[27:2], sum_sig[1] | sum_sig[0]};
            exp_res  = exp_res + 10'sd1;
          end else begin
            norm_sig = sum_sig[26:0];
          end
        end else begin
          sum_sig = {1'b0, sig_big} - {1'b0, sig_sml};
          if (sum_sig == 28'd0) begin
            norm_sig = 27'd0;
            exp_res  = 10'sd0;
          end else begin
            lzc       = 5'd0;
            found_one = 1'b0;
            for (i = 26; i >= 0; i = i - 1) begin
              if (!found_one) begin
                if (sum_sig[i]) found_one = 1'b1;
                else lzc = lzc + 5'd1;
              end
            end
            norm_sig = sum_sig[26:0] << lzc;
            exp_res  = exp_res - {5'd0, lzc};
          end
        end

        if (norm_sig == 27'd0 || exp_res <= 10'sd0) begin
          fp32_add = 32'h0000_0000;
        end else begin
          frac_pre = norm_sig[25:3];
          g_bit    = norm_sig[2];
          r_bit    = norm_sig[1];
          s_bit    = norm_sig[0];
          rnd_up   = g_bit && (r_bit || s_bit || frac_pre[0]);
          frac_rnd = {1'b0, frac_pre} + {23'd0, rnd_up};
          if (frac_rnd[23]) begin
            exp_res = exp_res + 10'sd1;
          end
          if (exp_res >= 10'sd255) begin
            fp32_add = {s_big, 8'hFE, 23'h7F_FFFF}; // Saturate to max finite
          end else begin
            fp32_add = {s_big, exp_res[7:0], frac_rnd[22:0]};
          end
        end
      end
    end
  endfunction

  // Synthesizable FP32 divider (exact 26-bit restoring mantissa division + RNE)
  function automatic logic [31:0] fp32_div(input logic [31:0] a, input logic [31:0] b);
    logic        sa, sb, sr;
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb;
    logic signed [9:0] exp_res;
    logic [25:0] rem;
    logic [25:0] mb_ext;
    logic [25:0] q;
    logic        sticky;
    logic [22:0] frac_pre;
    logic [23:0] frac_rnd;
    logic        g_bit, r_bit, rnd_up;
    integer      i;
    begin
      sa = a[31]; ea = a[30:23];
      sb = b[31]; eb = b[30:23];
      sr = sa ^ sb;

      if (ea == 8'd0 || eb == 8'd0) begin
        fp32_div = 32'h0000_0000;
      end else begin
        ma = {1'b1, a[22:0]};
        mb = {1'b1, b[22:0]};
        exp_res = {2'b00, ea} - {2'b00, eb} + 10'sd127;

        if (ma < mb) begin
          rem     = {1'b0, ma, 1'b0};
          exp_res = exp_res - 10'sd1;
        end else begin
          rem     = {2'b00, ma};
        end

        mb_ext = {2'b00, mb};
        q      = 26'd0;

        for (i = 25; i >= 0; i = i - 1) begin
          if (rem >= mb_ext) begin
            q[i] = 1'b1;
            rem  = rem - mb_ext;
          end else begin
            q[i] = 1'b0;
          end
          rem = {rem[24:0], 1'b0};
        end

        sticky   = (rem != 26'd0);
        frac_pre = q[24:2];
        g_bit    = q[1];
        r_bit    = q[0];
        rnd_up   = g_bit && (r_bit || sticky || frac_pre[0]);
        frac_rnd = {1'b0, frac_pre} + {23'd0, rnd_up};
        if (frac_rnd[23]) begin
          exp_res = exp_res + 10'sd1;
        end

        if (exp_res <= 10'sd0) begin
          fp32_div = 32'h0000_0000;
        end else if (exp_res >= 10'sd255) begin
          fp32_div = {sr, 8'hFE, 23'h7F_FFFF};
        end else begin
          fp32_div = {sr, exp_res[7:0], frac_rnd[22:0]};
        end
      end
    end
  endfunction

  // ===========================================================================
  // Router FSM & Storage
  // ===========================================================================
  typedef enum logic [2:0] {
    ST_IDLE     = 3'd0,
    ST_ADD_BIAS = 3'd1,
    ST_SELECT   = 3'd2,
    ST_NORM     = 3'd3,
    ST_DONE     = 3'd4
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

  logic is_img_token;
  assign is_img_token = img_span_en_i &&
                        (token_pos_i >= img_span_start_i) &&
                        (token_pos_i <  img_span_end_i);

  assign route_ready_o         = (state_q == ST_IDLE);
  assign route_out_valid_o     = (state_q == ST_DONE);
  assign topk_expert_ids_o     = topk_ids_q;
  assign topk_expert_weights_o = topk_norm_w_q;

  // Combinational argmax over unused experts (lowest ID wins ties)
  logic [31:0] best_key_c;
  logic [15:0] best_id_c;
  logic        best_valid_c;

  integer e_i;
  always_comb begin
    best_key_c   = 32'h0000_0000;
    best_id_c    = 16'd0;
    best_valid_c = 1'b0;
    for (e_i = 0; e_i < N_EXPERTS; e_i = e_i + 1) begin
      if (!used_q[e_i]) begin
        if (!best_valid_c || (biased_key_q[e_i] > best_key_c)) begin
          best_valid_c = 1'b1;
          best_key_c   = biased_key_q[e_i];
          best_id_c    = 16'(e_i);
        end
      end
    end
  end

  integer idx;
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
    end else begin
      case (state_q)
        ST_IDLE: begin
          if (route_valid_i) begin
            scores_q   <= gate_scores_i;
            bias_sel_q <= is_img_token ? bias_vl_i : bias_text_i;
            used_q     <= '0;
            wsum_q     <= 32'd0;
            k_idx_q    <= 16'd0;
            state_q    <= ST_ADD_BIAS;
          end
        end

        ST_ADD_BIAS: begin
          for (idx = 0; idx < N_EXPERTS; idx = idx + 1) begin
            biased_key_q[idx] <= fp32_to_sort_key(fp32_add(scores_q[idx], bias_sel_q[idx]));
          end
          state_q <= ST_SELECT;
        end

        ST_SELECT: begin
          topk_ids_q[k_idx_q]   <= best_id_c;
          topk_raw_w_q[k_idx_q] <= scores_q[best_id_c];
          used_q[best_id_c]     <= 1'b1;
          wsum_q                <= fp32_add(wsum_q, scores_q[best_id_c]);

          if (k_idx_q == TOP_K - 1) begin
            k_idx_q <= 16'd0;
            state_q <= ST_NORM;
          end else begin
            k_idx_q <= k_idx_q + 16'd1;
          end
        end

        ST_NORM: begin
          if (TOP_K > 1) begin
            topk_norm_w_q[k_idx_q] <= fp32_div(topk_raw_w_q[k_idx_q], wsum_q);
          end else begin
            topk_norm_w_q[k_idx_q] <= topk_raw_w_q[k_idx_q];
          end

          if (k_idx_q == TOP_K - 1) begin
            k_idx_q <= 16'd0;
            state_q <= ST_DONE;
          end else begin
            k_idx_q <= k_idx_q + 16'd1;
          end
        end

        ST_DONE: begin
          state_q <= ST_IDLE;
        end

        default: begin
          state_q <= ST_IDLE;
        end
      endcase
    end
  end

endmodule : gc_moe_vl_router
