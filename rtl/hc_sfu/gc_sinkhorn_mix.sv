// SPDX-License-Identifier: Apache-2.0
// gc_sinkhorn_mix.sv — 1.5 GHz Pipelined 4x4 Sinkhorn-Knopp Doubly-Stochastic Mixer
// Uses 1 shared gc_fp32_add_pipe, 1 shared gc_fp32_mul_pipe, and 1 shared
// 2-stage 26x24 fixed-point multiplier (4x 13x12 partial products) so every
// cycle stays <= 18 logic stages (< 550 ps on GT2N 2nm).

`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_sinkhorn_mix import gc_pkg::*; #(
  parameter int unsigned SINKHORN_ITERS = 4
) (
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic                  sink_valid_i,
  output logic                  sink_ready_o,
  input  logic [3:0][3:0][31:0] sink_logits_i,
  output logic                  sink_out_valid_o,
  output logic [3:0][3:0][31:0] sink_mat_o
);

  localparam logic [25:0] Q24_ONE    = 26'd16777216; // 1.0 in Q2.24
  localparam logic [25:0] Q24_EPS    = 26'd16;       // ~1e-6 floor
  localparam logic [31:0] FP32_ZERO  = 32'h0000_0000;
  localparam logic [31:0] FP32_LOG2E = 32'h3FB8_AA3B;

  // Flat 1D unpacking/packing for portable Icarus/Verilator/Yosys slicing
  logic [511:0] logits_in_flat;
  logic [31:0]  logits_in_unp [0:3][0:3];
  logic [511:0] out_flat;
  logic [31:0]  out_q         [0:3][0:3];

  assign logits_in_flat = sink_logits_i;
  genvar gr, gc;
  generate
    for (gr = 0; gr < 4; gr = gr + 1) begin : gen_in_r
      for (gc = 0; gc < 4; gc = gc + 1) begin : gen_in_c
        assign logits_in_unp[gr][gc] = logits_in_flat[((gr*4 + gc)*32) +: 32];
        assign out_flat[((gr*4 + gc)*32) +: 32] = out_q[gr][gc];
      end
    end
  endgenerate
  assign sink_mat_o = out_flat;

  // Helpers
  function automatic logic fp32_gt(input logic [31:0] a, input logic [31:0] b);
    logic [31:0] ka, kb;
    begin
      ka = (a[30:0] == 31'd0) ? 32'h8000_0000 : (a[31] ? ~a : (a | 32'h8000_0000));
      kb = (b[30:0] == 31'd0) ? 32'h8000_0000 : (b[31] ? ~b : (b | 32'h8000_0000));
      fp32_gt = (ka > kb);
    end
  endfunction

  // 64-entry LUT: round(2^(-i/64) * 2^23)
  function automatic logic [23:0] lut_exp2_q23(input logic [6:0] idx);
    begin
      case (idx)
        7'd0:  lut_exp2_q23 = 24'd8388608; 7'd1:  lut_exp2_q23 = 24'd8298249;
        7'd2:  lut_exp2_q23 = 24'd8208863; 7'd3:  lut_exp2_q23 = 24'd8120440;
        7'd4:  lut_exp2_q23 = 24'd8032970; 7'd5:  lut_exp2_q23 = 24'd7946442;
        7'd6:  lut_exp2_q23 = 24'd7860846; 7'd7:  lut_exp2_q23 = 24'd7776172;
        7'd8:  lut_exp2_q23 = 24'd7692409; 7'd9:  lut_exp2_q23 = 24'd7609549;
        7'd10: lut_exp2_q23 = 24'd7527582; 7'd11: lut_exp2_q23 = 24'd7446497;
        7'd12: lut_exp2_q23 = 24'd7366286; 7'd13: lut_exp2_q23 = 24'd7286939;
        7'd14: lut_exp2_q23 = 24'd7208447; 7'd15: lut_exp2_q23 = 24'd7130800;
        7'd16: lut_exp2_q23 = 24'd7053990; 7'd17: lut_exp2_q23 = 24'd6978006;
        7'd18: lut_exp2_q23 = 24'd6902842; 7'd19: lut_exp2_q23 = 24'd6828487;
        7'd20: lut_exp2_q23 = 24'd6754933; 7'd21: lut_exp2_q23 = 24'd6682171;
        7'd22: lut_exp2_q23 = 24'd6610193; 7'd23: lut_exp2_q23 = 24'd6538990;
        7'd24: lut_exp2_q23 = 24'd6468555; 7'd25: lut_exp2_q23 = 24'd6398878;
        7'd26: lut_exp2_q23 = 24'd6329951; 7'd27: lut_exp2_q23 = 24'd6261767;
        7'd28: lut_exp2_q23 = 24'd6194318; 7'd29: lut_exp2_q23 = 24'd6127595;
        7'd30: lut_exp2_q23 = 24'd6061591; 7'd31: lut_exp2_q23 = 24'd5996298;
        7'd32: lut_exp2_q23 = 24'd5931708; 7'd33: lut_exp2_q23 = 24'd5867814;
        7'd34: lut_exp2_q23 = 24'd5804608; 7'd35: lut_exp2_q23 = 24'd5742083;
        7'd36: lut_exp2_q23 = 24'd5680231; 7'd37: lut_exp2_q23 = 24'd5619046;
        7'd38: lut_exp2_q23 = 24'd5558520; 7'd39: lut_exp2_q23 = 24'd5498646;
        7'd40: lut_exp2_q23 = 24'd5439416; 7'd41: lut_exp2_q23 = 24'd5380825;
        7'd42: lut_exp2_q23 = 24'd5322864; 7'd43: lut_exp2_q23 = 24'd5265528;
        7'd44: lut_exp2_q23 = 24'd5208810; 7'd45: lut_exp2_q23 = 24'd5152703;
        7'd46: lut_exp2_q23 = 24'd5097199; 7'd47: lut_exp2_q23 = 24'd5042294;
        7'd48: lut_exp2_q23 = 24'd4987980; 7'd49: lut_exp2_q23 = 24'd4934251;
        7'd50: lut_exp2_q23 = 24'd4881101; 7'd51: lut_exp2_q23 = 24'd4828524;
        7'd52: lut_exp2_q23 = 24'd4776512; 7'd53: lut_exp2_q23 = 24'd4725061;
        7'd54: lut_exp2_q23 = 24'd4674164; 7'd55: lut_exp2_q23 = 24'd4623816;
        7'd56: lut_exp2_q23 = 24'd4574009; 7'd57: lut_exp2_q23 = 24'd4524740;
        7'd58: lut_exp2_q23 = 24'd4476001; 7'd59: lut_exp2_q23 = 24'd4427787;
        7'd60: lut_exp2_q23 = 24'd4380092; 7'd61: lut_exp2_q23 = 24'd4332912;
        7'd62: lut_exp2_q23 = 24'd4286239; 7'd63: lut_exp2_q23 = 24'd4240069;
        default: lut_exp2_q23 = 24'd4194304;
      endcase
    end
  endfunction

  // 64-entry LUT: round(1/(1 + (i+0.5)/64) * 2^23)
  function automatic logic [23:0] lut_rcp_q23(input logic [5:0] idx);
    begin
      case (idx)
        6'd0:  lut_rcp_q23 = 24'd8323580; 6'd1:  lut_rcp_q23 = 24'd8196548;
        6'd2:  lut_rcp_q23 = 24'd8073342; 6'd3:  lut_rcp_q23 = 24'd7953790;
        6'd4:  lut_rcp_q23 = 24'd7837733; 6'd5:  lut_rcp_q23 = 24'd7725015;
        6'd6:  lut_rcp_q23 = 24'd7615493; 6'd7:  lut_rcp_q23 = 24'd7509031;
        6'd8:  lut_rcp_q23 = 24'd7405497; 6'd9:  lut_rcp_q23 = 24'd7304771;
        6'd10: lut_rcp_q23 = 24'd7206739; 6'd11: lut_rcp_q23 = 24'd7111290;
        6'd12: lut_rcp_q23 = 24'd7018322; 6'd13: lut_rcp_q23 = 24'd6927739;
        6'd14: lut_rcp_q23 = 24'd6839448; 6'd15: lut_rcp_q23 = 24'd6753362;
        6'd16: lut_rcp_q23 = 24'd6669399; 6'd17: lut_rcp_q23 = 24'd6587481;
        6'd18: lut_rcp_q23 = 24'd6507532; 6'd19: lut_rcp_q23 = 24'd6429483;
        6'd20: lut_rcp_q23 = 24'd6353264; 6'd21: lut_rcp_q23 = 24'd6278812;
        6'd22: lut_rcp_q23 = 24'd6206064; 6'd23: lut_rcp_q23 = 24'd6134962;
        6'd24: lut_rcp_q23 = 24'd6065448; 6'd25: lut_rcp_q23 = 24'd5997468;
        6'd26: lut_rcp_q23 = 24'd5930970; 6'd27: lut_rcp_q23 = 24'd5865905;
        6'd28: lut_rcp_q23 = 24'd5802224; 6'd29: lut_rcp_q23 = 24'd5739883;
        6'd30: lut_rcp_q23 = 24'd5678837; 6'd31: lut_rcp_q23 = 24'd5619046;
        6'd32: lut_rcp_q23 = 24'd5560468; 6'd33: lut_rcp_q23 = 24'd5503066;
        6'd34: lut_rcp_q23 = 24'd5446803; 6'd35: lut_rcp_q23 = 24'd5391643;
        6'd36: lut_rcp_q23 = 24'd5337552; 6'd37: lut_rcp_q23 = 24'd5284498;
        6'd38: lut_rcp_q23 = 24'd5232450; 6'd39: lut_rcp_q23 = 24'd5181376;
        6'd40: lut_rcp_q23 = 24'd5131249; 6'd41: lut_rcp_q23 = 24'd5082040;
        6'd42: lut_rcp_q23 = 24'd5033722; 6'd43: lut_rcp_q23 = 24'd4986270;
        6'd44: lut_rcp_q23 = 24'd4939657; 6'd45: lut_rcp_q23 = 24'd4893860;
        6'd46: lut_rcp_q23 = 24'd4848854; 6'd47: lut_rcp_q23 = 24'd4804618;
        6'd48: lut_rcp_q23 = 24'd4761128; 6'd49: lut_rcp_q23 = 24'd4718364;
        6'd50: lut_rcp_q23 = 24'd4676305; 6'd51: lut_rcp_q23 = 24'd4634931;
        6'd52: lut_rcp_q23 = 24'd4594223; 6'd53: lut_rcp_q23 = 24'd4554161;
        6'd54: lut_rcp_q23 = 24'd4514728; 6'd55: lut_rcp_q23 = 24'd4475907;
        6'd56: lut_rcp_q23 = 24'd4437680; 6'd57: lut_rcp_q23 = 24'd4400031;
        6'd58: lut_rcp_q23 = 24'd4362944; 6'd59: lut_rcp_q23 = 24'd4326404;
        6'd60: lut_rcp_q23 = 24'd4290395; 6'd61: lut_rcp_q23 = 24'd4254904;
        6'd62: lut_rcp_q23 = 24'd4219915; default: lut_rcp_q23 = 24'd4185414;
      endcase
    end
  endfunction

  function automatic logic [31:0] q24_to_fp32(input logic [25:0] v);
    logic [4:0]  msb;
    logic [7:0]  exp_out;
    logic [25:0] sh_val;
    begin
      if (v == 26'd0) begin
        q24_to_fp32 = 32'h0000_0000;
      end else begin
        casez (v)
          26'b1?????????????????????????: msb = 5'd25;
          26'b01????????????????????????: msb = 5'd24;
          26'b001???????????????????????: msb = 5'd23;
          26'b0001??????????????????????: msb = 5'd22;
          26'b00001?????????????????????: msb = 5'd21;
          26'b000001????????????????????: msb = 5'd20;
          26'b0000001???????????????????: msb = 5'd19;
          26'b00000001??????????????????: msb = 5'd18;
          26'b000000001?????????????????: msb = 5'd17;
          26'b0000000001????????????????: msb = 5'd16;
          26'b00000000001???????????????: msb = 5'd15;
          26'b000000000001??????????????: msb = 5'd14;
          26'b0000000000001?????????????: msb = 5'd13;
          26'b00000000000001????????????: msb = 5'd12;
          26'b000000000000001???????????: msb = 5'd11;
          26'b0000000000000001??????????: msb = 5'd10;
          26'b00000000000000001?????????: msb = 5'd9;
          26'b000000000000000001????????: msb = 5'd8;
          26'b0000000000000000001???????: msb = 5'd7;
          26'b00000000000000000001??????: msb = 5'd6;
          26'b000000000000000000001?????: msb = 5'd5;
          26'b0000000000000000000001????: msb = 5'd4;
          26'b00000000000000000000001???: msb = 5'd3;
          26'b000000000000000000000001??: msb = 5'd2;
          26'b0000000000000000000000001?: msb = 5'd1;
          default:                        msb = 5'd0;
        endcase
        exp_out = 8'd103 + {3'd0, msb};
        sh_val  = (msb <= 5'd23) ? (v << (5'd23 - msb)) : (v >> (msb - 5'd23));
        q24_to_fp32 = {1'b0, exp_out, sh_val[22:0]};
      end
    end
  endfunction

  // ===========================================================================
  // FSM States & Storage
  // ===========================================================================
  typedef enum logic [4:0] {
    S_IDLE      = 5'd0,
    S_ROW_MAX   = 5'd1,
    S_EXP_SUB   = 5'd2,
    S_EXP_MUL   = 5'd3,
    S_EXP_LUT   = 5'd4,
    S_EXP_SHIFT = 5'd16,
    S_SUM       = 5'd5,
    S_SUM_NORM  = 5'd14,
    S_NR_A0     = 5'd6,
    S_NR_A1     = 5'd7,
    S_NR_B0     = 5'd8,
    S_NR_B1     = 5'd9,
    S_SCALE0    = 5'd10,
    S_SCALE1    = 5'd11,
    S_SCALE2    = 5'd15,
    S_CONVERT   = 5'd12,
    S_DONE      = 5'd13
  } sink_state_e;

  sink_state_e state_q;
  logic [31:0] logits_q  [0:3][0:3];
  logic [31:0] row_max_q [0:3];
  logic [25:0] mat_q     [0:3][0:3];

  logic [1:0]  rc_idx_q, el_idx_q;
  logic        col_pass_q;
  logic [3:0]  iter_q;
  logic        nr_step_q;
  logic [23:0] nr_m_q, nr_r_q, nr_2mmr_q;
  logic [4:0]  nr_msb_q;

  // Exp LUT intermediate registers
  logic [7:0]  exp_k_q;
  logic [23:0] exp_y0_q, exp_slope_q;
  logic [9:0]  exp_rem_q;
  logic        exp_uflow_q;

  // Shared 2-stage 26x24 fixed-point multiplier (4x 13x12 partial products -> sum)
  logic [25:0] pmul_a_c;
  logic [23:0] pmul_b_c;
  logic [24:0] pmul_ll_q, pmul_lh_q, pmul_hl_q, pmul_hh_q;

  wire [49:0] pmul_prod_w = {25'd0, pmul_ll_q} +
                            {13'd0, pmul_lh_q, 12'd0} +
                            {12'd0, pmul_hl_q, 13'd0} +
                            {pmul_hh_q, 25'd0};

  // Shared 3-stage FP32 Add & Mul (for S_EXP)
  logic        fp_add_v_c, fp_mul_v_c;
  logic [31:0] fp_add_a_c, fp_add_b_c, fp_mul_a_c, fp_mul_b_c;
  logic        fp_add_out_v_w, fp_mul_out_v_w;
  logic [31:0] fp_add_sum_w, fp_mul_prod_w;

  gc_fp32_add_pipe u_fp_add (
    .clk(clk), .rst_n(rst_n), .in_valid_i(fp_add_v_c),
    .a_i(fp_add_a_c), .b_i(fp_add_b_c), .out_valid_o(fp_add_out_v_w), .sum_o(fp_add_sum_w)
  );
  gc_fp32_mul_pipe u_fp_mul (
    .clk(clk), .rst_n(rst_n), .in_valid_i(fp_mul_v_c),
    .a_i(fp_mul_a_c), .b_i(fp_mul_b_c), .out_valid_o(fp_mul_out_v_w), .prod_o(fp_mul_prod_w)
  );

  assign sink_ready_o = (state_q == S_IDLE);

  // Combinational launch muxes
  logic [31:0] cur_logit_w;
  logic [25:0] cur_mat_w;
  assign cur_logit_w = logits_q[rc_idx_q][el_idx_q];
  assign cur_mat_w   = col_pass_q ? mat_q[el_idx_q][rc_idx_q] : mat_q[rc_idx_q][el_idx_q];

  always @(*) begin
    pmul_a_c   = 26'd0; pmul_b_c  = 24'd0;
    if (state_q == S_NR_A0) begin
      pmul_a_c = {2'b00, nr_m_q};
      pmul_b_c = nr_r_q;
    end else if (state_q == S_NR_B0) begin
      pmul_a_c = {2'b00, nr_r_q};
      pmul_b_c = nr_2mmr_q;
    end else if (state_q == S_SCALE0) begin
      pmul_a_c = cur_mat_w;
      pmul_b_c = nr_r_q;
    end
  end

  logic exp_launch_q;
  assign fp_add_v_c = (state_q == S_EXP_SUB) && exp_launch_q;
  assign fp_add_a_c = row_max_q[rc_idx_q];
  assign fp_add_b_c = {~cur_logit_w[31], cur_logit_w[30:0]};
  assign fp_mul_v_c = (state_q == S_EXP_SUB) && fp_add_out_v_w;
  assign fp_mul_a_c = {1'b0, fp_add_sum_w[30:0]};
  assign fp_mul_b_c = FP32_LOG2E;

  // Row max combinational (2-level tree)
  logic [31:0] m01_c, m23_c, rmax_c;
  always @(*) begin
    m01_c  = fp32_gt(logits_q[rc_idx_q][0], logits_q[rc_idx_q][1]) ? logits_q[rc_idx_q][0] : logits_q[rc_idx_q][1];
    m23_c  = fp32_gt(logits_q[rc_idx_q][2], logits_q[rc_idx_q][3]) ? logits_q[rc_idx_q][2] : logits_q[rc_idx_q][3];
    rmax_c = fp32_gt(m01_c, m23_c) ? m01_c : m23_c;
  end

  // Row/Col sum (Stage A) and LZD+Shift+LUT (Stage B) split across 2 cycles
  logic [27:0] sum_raw_c, sum_clamped_c, sum_clamped_q;
  logic [4:0]  sum_msb_c;
  logic [23:0] sum_norm_c;
  always @(*) begin
    if (!col_pass_q)
      sum_raw_c = ({2'b00, mat_q[rc_idx_q][0]} + {2'b00, mat_q[rc_idx_q][1]}) +
                  ({2'b00, mat_q[rc_idx_q][2]} + {2'b00, mat_q[rc_idx_q][3]});
    else
      sum_raw_c = ({2'b00, mat_q[0][rc_idx_q]} + {2'b00, mat_q[1][rc_idx_q]}) +
                  ({2'b00, mat_q[2][rc_idx_q]} + {2'b00, mat_q[3][rc_idx_q]});
    sum_clamped_c = (sum_raw_c < 28'd64) ? 28'd64 : sum_raw_c;
  end

  always @(*) begin
    casez (sum_clamped_q)
      28'b1???????????????????????????: sum_msb_c = 5'd27;
      28'b01??????????????????????????: sum_msb_c = 5'd26;
      28'b001?????????????????????????: sum_msb_c = 5'd25;
      28'b0001????????????????????????: sum_msb_c = 5'd24;
      28'b00001???????????????????????: sum_msb_c = 5'd23;
      28'b000001??????????????????????: sum_msb_c = 5'd22;
      28'b0000001?????????????????????: sum_msb_c = 5'd21;
      28'b00000001????????????????????: sum_msb_c = 5'd20;
      28'b000000001???????????????????: sum_msb_c = 5'd19;
      28'b0000000001??????????????????: sum_msb_c = 5'd18;
      28'b00000000001?????????????????: sum_msb_c = 5'd17;
      28'b000000000001????????????????: sum_msb_c = 5'd16;
      28'b0000000000001???????????????: sum_msb_c = 5'd15;
      28'b00000000000001??????????????: sum_msb_c = 5'd14;
      28'b000000000000001?????????????: sum_msb_c = 5'd13;
      28'b0000000000000001????????????: sum_msb_c = 5'd12;
      28'b00000000000000001???????????: sum_msb_c = 5'd11;
      28'b000000000000000001??????????: sum_msb_c = 5'd10;
      28'b0000000000000000001?????????: sum_msb_c = 5'd9;
      28'b00000000000000000001????????: sum_msb_c = 5'd8;
      28'b000000000000000000001???????: sum_msb_c = 5'd7;
      default:                          sum_msb_c = 5'd6;
    endcase
    sum_norm_c = (sum_msb_c >= 5'd23) ? (sum_clamped_q >> (sum_msb_c - 5'd23))
                                      : (sum_clamped_q << (5'd23 - sum_msb_c));
  end

  // Exp LUT Stage 2 interpolation -> registered Q1.23 -> Stage 3 shift/clamp -> Q2.24
  wire [27:0] exp_interp_w = exp_slope_q[17:0] * exp_rem_q;
  wire [23:0] exp_q23_w    = exp_y0_q - {6'd0, exp_interp_w[27:10]};
  logic [23:0] exp_q23_q;
  wire [25:0] exp_q24_c    = exp_uflow_q ? Q24_EPS :
                             ((({1'b0, exp_q23_q, 1'b0}) >> exp_k_q[4:0]) < Q24_EPS ?
                              Q24_EPS : (({1'b0, exp_q23_q, 1'b0}) >> exp_k_q[4:0]));

  // Scale shift & clamp from registered pmul_sum_q (pure barrel shift, no 50b add)
  logic [49:0] pmul_sum_q;
  logic [4:0]  sh_q;
  logic [25:0] scaled_q24_c;
  always @(*) begin
    logic [49:0] shifted_c;
    shifted_c = pmul_sum_q >> sh_q;
    if (shifted_c > {24'd0, Q24_ONE})      scaled_q24_c = Q24_ONE;
    else if (shifted_c < {24'd0, Q24_EPS}) scaled_q24_c = Q24_EPS;
    else                                   scaled_q24_c = shifted_c[25:0];
  end

  integer ri, ci;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q          <= S_IDLE;
      rc_idx_q         <= 2'd0;
      el_idx_q         <= 2'd0;
      col_pass_q       <= 1'b0;
      iter_q           <= 4'd0;
      nr_step_q        <= 1'b0;
      nr_m_q           <= 24'd0;
      nr_r_q           <= 24'd0;
      nr_2mmr_q        <= 24'd0;
      nr_msb_q         <= 5'd0;
      sh_q             <= 5'd0;
      sum_clamped_q    <= 28'd64;
      exp_launch_q     <= 1'b0;
      exp_k_q          <= 8'd0;
      exp_y0_q         <= 24'd0;
      exp_slope_q      <= 24'd0;
      exp_rem_q        <= 10'd0;
      exp_uflow_q      <= 1'b0;
      exp_q23_q        <= 24'd0;
      pmul_ll_q        <= 25'd0; pmul_lh_q <= 25'd0; pmul_hl_q <= 25'd0; pmul_hh_q <= 25'd0;
      pmul_sum_q       <= 50'd0;
      sink_out_valid_o <= 1'b0;
      for (ri = 0; ri < 4; ri = ri + 1) begin
        row_max_q[ri] <= 32'd0;
        for (ci = 0; ci < 4; ci = ci + 1) begin
          logits_q[ri][ci] <= 32'd0;
          mat_q[ri][ci]    <= 26'd0;
          out_q[ri][ci]    <= 32'd0;
        end
      end
    end else begin
      sink_out_valid_o <= 1'b0;
      exp_launch_q     <= 1'b0;

      // Always capture 4x 13x12 partial products of shared fixed-point multiplier
      pmul_ll_q <= pmul_a_c[12:0]  * pmul_b_c[11:0];
      pmul_lh_q <= pmul_a_c[12:0]  * pmul_b_c[23:12];
      pmul_hl_q <= pmul_a_c[25:13] * pmul_b_c[11:0];
      pmul_hh_q <= pmul_a_c[25:13] * pmul_b_c[23:12];

      case (state_q)
        S_IDLE: begin
          if (sink_valid_i) begin
            for (ri = 0; ri < 4; ri = ri + 1)
              for (ci = 0; ci < 4; ci = ci + 1)
                logits_q[ri][ci] <= logits_in_unp[ri][ci];
            rc_idx_q   <= 2'd0;
            el_idx_q   <= 2'd0;
            col_pass_q <= 1'b0;
            iter_q     <= 4'd0;
            state_q    <= S_ROW_MAX;
          end
        end

        S_ROW_MAX: begin
          row_max_q[rc_idx_q] <= rmax_c;
          if (rc_idx_q == 2'd3) begin
            rc_idx_q     <= 2'd0;
            el_idx_q     <= 2'd0;
            exp_launch_q <= 1'b1;
            state_q      <= S_EXP_SUB;
          end else begin
            rc_idx_q <= rc_idx_q + 2'd1;
          end
        end

        S_EXP_SUB: begin
          if (fp_add_out_v_w) begin
            state_q <= S_EXP_MUL;
          end
        end

        S_EXP_MUL: begin
          if (fp_mul_out_v_w) begin
            logic [7:0]  ez;
            logic [23:0] mz;
            logic [31:0] z_q16;
            ez = fp_mul_prod_w[30:23];
            mz = {1'b1, fp_mul_prod_w[22:0]};
            if (ez == 8'd0 || ez < 8'd111) begin
              exp_uflow_q <= 1'b0; exp_k_q <= 8'd0;
              exp_y0_q <= 24'd8388608; exp_slope_q <= 24'd0; exp_rem_q <= 10'd0;
            end else if (ez >= 8'd132) begin
              exp_uflow_q <= 1'b1; exp_k_q <= 8'd24;
              exp_y0_q <= 24'd0; exp_slope_q <= 24'd0; exp_rem_q <= 10'd0;
            end else begin
              z_q16 = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7)
                                     : ({8'd0, mz} >> (8'd134 - ez));
              if (z_q16[23:16] >= 8'd24) begin
                exp_uflow_q <= 1'b1; exp_k_q <= 8'd24;
                exp_y0_q <= 24'd0; exp_slope_q <= 24'd0; exp_rem_q <= 10'd0;
              end else begin
                exp_uflow_q <= 1'b0;
                exp_k_q     <= z_q16[23:16];
                exp_y0_q    <= lut_exp2_q23({1'b0, z_q16[15:10]});
                exp_slope_q <= lut_exp2_q23({1'b0, z_q16[15:10]}) -
                               lut_exp2_q23({1'b0, z_q16[15:10]} + 7'd1);
                exp_rem_q   <= z_q16[9:0];
              end
            end
            state_q <= S_EXP_LUT;
          end
        end

        S_EXP_LUT: begin
          exp_q23_q <= exp_q23_w;
          state_q   <= S_EXP_SHIFT;
        end

        S_EXP_SHIFT: begin
          mat_q[rc_idx_q][el_idx_q] <= exp_q24_c;
          if (el_idx_q == 2'd3 && rc_idx_q == 2'd3) begin
            rc_idx_q   <= 2'd0;
            el_idx_q   <= 2'd0;
            col_pass_q <= 1'b0;
            state_q    <= S_SUM;
          end else begin
            if (el_idx_q == 2'd3) begin
              el_idx_q <= 2'd0;
              rc_idx_q <= rc_idx_q + 2'd1;
            end else begin
              el_idx_q <= el_idx_q + 2'd1;
            end
            exp_launch_q <= 1'b1;
            state_q      <= S_EXP_SUB;
          end
        end

        S_SUM: begin
          sum_clamped_q <= sum_clamped_c;
          state_q       <= S_SUM_NORM;
        end

        S_SUM_NORM: begin
          nr_m_q    <= sum_norm_c;
          nr_msb_q  <= sum_msb_c;
          sh_q      <= (sum_msb_c > 5'd1) ? (sum_msb_c - 5'd1) : 5'd0;
          nr_r_q    <= lut_rcp_q23(sum_norm_c[22:17]);
          nr_step_q <= 1'b0;
          state_q   <= S_NR_A0;
        end

        S_NR_A0: state_q <= S_NR_A1;

        S_NR_A1: begin
          // 2.0 - m*r in Q1.23 (2.0 = 2^24 = 25'd16777216)
          logic [24:0] diff_nr;
          diff_nr   = 25'd16777216 - {1'b0, pmul_prod_w[46:23]};
          nr_2mmr_q <= (pmul_prod_w[46:23] >= 24'd16777215) ? 24'd1 : diff_nr[23:0];
          state_q   <= S_NR_B0;
        end

        S_NR_B0: state_q <= S_NR_B1;

        S_NR_B1: begin
          nr_r_q <= pmul_prod_w[46:23];
          if (!nr_step_q) begin
            nr_step_q <= 1'b1;
            state_q   <= S_NR_A0;
          end else begin
            el_idx_q <= 2'd0;
            state_q  <= S_SCALE0;
          end
        end

        S_SCALE0: state_q <= S_SCALE1;

        S_SCALE1: begin
          pmul_sum_q <= pmul_prod_w;
          state_q    <= S_SCALE2;
        end

        S_SCALE2: begin
          if (!col_pass_q) mat_q[rc_idx_q][el_idx_q] <= scaled_q24_c;
          else             mat_q[el_idx_q][rc_idx_q] <= scaled_q24_c;

          if (el_idx_q == 2'd3) begin
            el_idx_q <= 2'd0;
            if (rc_idx_q == 2'd3) begin
              rc_idx_q <= 2'd0;
              if (!col_pass_q) begin
                col_pass_q <= 1'b1;
                state_q    <= S_SUM;
              end else if ({28'd0, iter_q} + 32'd1 >= SINKHORN_ITERS) begin
                state_q <= S_CONVERT;
              end else begin
                iter_q     <= iter_q + 4'd1;
                col_pass_q <= 1'b0;
                state_q    <= S_SUM;
              end
            end else begin
              rc_idx_q <= rc_idx_q + 2'd1;
              state_q  <= S_SUM;
            end
          end else begin
            el_idx_q <= el_idx_q + 2'd1;
            state_q  <= S_SCALE0;
          end
        end

        S_CONVERT: begin
          out_q[rc_idx_q][el_idx_q] <= q24_to_fp32(mat_q[rc_idx_q][el_idx_q]);
          if (el_idx_q == 2'd3 && rc_idx_q == 2'd3) begin
            sink_out_valid_o <= 1'b1;
            state_q          <= S_DONE;
          end else if (el_idx_q == 2'd3) begin
            el_idx_q <= 2'd0;
            rc_idx_q <= rc_idx_q + 2'd1;
          end else begin
            el_idx_q <= el_idx_q + 2'd1;
          end
        end

        S_DONE: state_q <= S_IDLE;

        default: state_q <= S_IDLE;
      endcase
    end
  end

endmodule : gc_sinkhorn_mix
