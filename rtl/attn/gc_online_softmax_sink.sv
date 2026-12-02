// SPDX-License-Identifier: Apache-2.0
// gc_online_softmax_sink.sv — 1.5 GHz Pipelined Online Softmax w/ Learned Sink
// Uses shared 3-stage gc_fp32_add_pipe / gc_fp32_mul_pipe, 2-stage LUT exp2,
// and a 1-bit/cycle iterative FP32 divider on the final token (zero combinational
// FP32 dividers, <= 18 logic stages per clock).

`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_online_softmax_sink import gc_pkg::*; #(
  parameter int unsigned HEAD_DIM = 32
) (
  input  logic  clk,
  input  logic  rst_n,
  input  logic  vit_dense_mode_i,
  input  fp32_t attn_sink_i,
  input  logic  smax_valid_i,
  output logic  smax_ready_o,
  input  logic  smax_first_i,
  input  logic  smax_last_i,
  input  fp32_t smax_logit_i,
  input  bf16_t smax_val_i,
  output logic  smax_out_valid_o,
  output bf16_t smax_out_bf16_o
);

  localparam fp32_t FP32_ZERO    = 32'h0000_0000;
  localparam fp32_t FP32_ONE     = 32'h3F80_0000;
  localparam fp32_t FP32_NEG_INF = 32'hFF80_0000;
  localparam fp32_t FP32_LOG2E   = 32'h3FB8_AA3B; // 1.44269504

  function automatic logic fp32_is_neg_inf(input fp32_t x);
    begin
      fp32_is_neg_inf = (x[31] == 1'b1) && (x[30:23] == 8'hFF) && (x[22:0] == 23'd0);
    end
  endfunction

  function automatic logic fp32_gt(input fp32_t a, input fp32_t b);
    logic [31:0] ka, kb;
    begin
      ka = (a[30:0] == 31'd0) ? 32'h8000_0000 : (a[31] ? ~a : (a | 32'h8000_0000));
      kb = (b[30:0] == 31'd0) ? 32'h8000_0000 : (b[31] ? ~b : (b | 32'h8000_0000));
      fp32_gt = (ka > kb);
    end
  endfunction

  function automatic fp32_t bf16_to_fp32(input bf16_t x);
    begin
      if (x.exp == 8'h00)
        bf16_to_fp32 = 32'h0000_0000;
      else
        bf16_to_fp32 = {x.sign, x.exp, x.man, 16'd0};
    end
  endfunction

  function automatic bf16_t fp32_to_bf16_rne(input fp32_t x);
    logic [31:0] rounded;
    begin
      if ((x[30:23] == 8'hFF) && (x[22:0] != 23'd0))
        fp32_to_bf16_rne = 16'h0000;
      else begin
        rounded = x + 32'h0000_7FFF + {31'd0, x[16]};
        fp32_to_bf16_rne = rounded[31:16];
      end
    end
  endfunction

  // 64-entry LUT for 2^(-i/64) in Q1.19 (round(2^(-i/64) * 2^19))
  function automatic logic [19:0] lut_2pow_entry(input logic [6:0] idx);
    begin
      case (idx)
        7'd0:  lut_2pow_entry = 20'd524288; 7'd1:  lut_2pow_entry = 20'd518641;
        7'd2:  lut_2pow_entry = 20'd513054; 7'd3:  lut_2pow_entry = 20'd507528;
        7'd4:  lut_2pow_entry = 20'd502061; 7'd5:  lut_2pow_entry = 20'd496653;
        7'd6:  lut_2pow_entry = 20'd491303; 7'd7:  lut_2pow_entry = 20'd486011;
        7'd8:  lut_2pow_entry = 20'd480776; 7'd9:  lut_2pow_entry = 20'd475597;
        7'd10: lut_2pow_entry = 20'd470474; 7'd11: lut_2pow_entry = 20'd465407;
        7'd12: lut_2pow_entry = 20'd460394; 7'd13: lut_2pow_entry = 20'd455434;
        7'd14: lut_2pow_entry = 20'd450529; 7'd15: lut_2pow_entry = 20'd445676;
        7'd16: lut_2pow_entry = 20'd440875; 7'd17: lut_2pow_entry = 20'd436126;
        7'd18: lut_2pow_entry = 20'd431428; 7'd19: lut_2pow_entry = 20'd426781;
        7'd20: lut_2pow_entry = 20'd422184; 7'd21: lut_2pow_entry = 20'd417637;
        7'd22: lut_2pow_entry = 20'd413138; 7'd23: lut_2pow_entry = 20'd408688;
        7'd24: lut_2pow_entry = 20'd404286; 7'd25: lut_2pow_entry = 20'd399931;
        7'd26: lut_2pow_entry = 20'd395623; 7'd27: lut_2pow_entry = 20'd391362;
        7'd28: lut_2pow_entry = 20'd387146; 7'd29: lut_2pow_entry = 20'd382976;
        7'd30: lut_2pow_entry = 20'd378851; 7'd31: lut_2pow_entry = 20'd374770;
        7'd32: lut_2pow_entry = 20'd370733; 7'd33: lut_2pow_entry = 20'd366740;
        7'd34: lut_2pow_entry = 20'd362789; 7'd35: lut_2pow_entry = 20'd358882;
        7'd36: lut_2pow_entry = 20'd355016; 7'd37: lut_2pow_entry = 20'd351192;
        7'd38: lut_2pow_entry = 20'd347409; 7'd39: lut_2pow_entry = 20'd343667;
        7'd40: lut_2pow_entry = 20'd339965; 7'd41: lut_2pow_entry = 20'd336303;
        7'd42: lut_2pow_entry = 20'd332681; 7'd43: lut_2pow_entry = 20'd329097;
        7'd44: lut_2pow_entry = 20'd325552; 7'd45: lut_2pow_entry = 20'd322046;
        7'd46: lut_2pow_entry = 20'd318577; 7'd47: lut_2pow_entry = 20'd315145;
        7'd48: lut_2pow_entry = 20'd311751; 7'd49: lut_2pow_entry = 20'd308393;
        7'd50: lut_2pow_entry = 20'd305071; 7'd51: lut_2pow_entry = 20'd301785;
        7'd52: lut_2pow_entry = 20'd298534; 7'd53: lut_2pow_entry = 20'd295318;
        7'd54: lut_2pow_entry = 20'd292137; 7'd55: lut_2pow_entry = 20'd288990;
        7'd56: lut_2pow_entry = 20'd285877; 7'd57: lut_2pow_entry = 20'd282798;
        7'd58: lut_2pow_entry = 20'd279752; 7'd59: lut_2pow_entry = 20'd276739;
        7'd60: lut_2pow_entry = 20'd273758; 7'd61: lut_2pow_entry = 20'd270809;
        7'd62: lut_2pow_entry = 20'd267892; 7'd63: lut_2pow_entry = 20'd265006;
        default: lut_2pow_entry = 20'd262144;
      endcase
    end
  endfunction

  // ===========================================================================
  // Multi-Cycle Pipelined FSM (<= 18 logic stages/cycle, 1.5 GHz target)
  // ===========================================================================
  typedef enum logic [3:0] {
    ST_IDLE     = 4'd0,
    ST_DELTA    = 4'd1,
    ST_EXP_MUL  = 4'd2,
    ST_EXP_LUT1 = 4'd3,
    ST_EXP_LUT2 = 4'd4,
    ST_SCALE    = 4'd5,
    ST_ACC      = 4'd6,
    ST_DIV_INIT = 4'd7,
    ST_DIV_STEP = 4'd8
  } smax_state_e;

  smax_state_e state_q;
  fp32_t       m_reg, d_reg, acc_reg;
  fp32_t       logit_q, val_q;
  logic        last_q, new_max_q;

  // Exp pipeline intermediate registers
  logic [7:0]  exp_k_q;
  logic [19:0] exp_y0_q, exp_slope_q;
  logic [9:0]  exp_rem_q;
  logic        exp_uflow_q;
  fp32_t       weight_q;

  // Iterative 1-bit/cycle FP32 divider state (runs once per sequence on smax_last_i)
  logic        div_sign_q;
  logic signed [9:0] div_exp_q;
  logic [25:0] div_rem_q, div_den_q, div_quot_q;
  logic [4:0]  div_cnt_q;

  assign smax_ready_o = (state_q == ST_IDLE);

  // Shared 3-stage FP32 Adders (u_add0 for delta / d_acc, u_add1 for acc)
  logic  add0_v_c, add1_v_c;
  fp32_t add0_a_c, add0_b_c, add1_a_c, add1_b_c;
  logic  add0_out_v_w, add1_out_v_w;
  fp32_t add0_sum_w, add1_sum_w;

  // Shared 3-stage FP32 Multipliers (u_mul0 for log2e / d_scale, u_mul1 for acc/val scale)
  logic  mul0_v_c, mul1_v_c;
  fp32_t mul0_a_c, mul0_b_c, mul1_a_c, mul1_b_c;
  logic  mul0_out_v_w, mul1_out_v_w;
  fp32_t mul0_prod_w, mul1_prod_w;

  gc_fp32_add_pipe u_add0 (
    .clk(clk), .rst_n(rst_n), .in_valid_i(add0_v_c),
    .a_i(add0_a_c), .b_i(add0_b_c), .out_valid_o(add0_out_v_w), .sum_o(add0_sum_w)
  );
  gc_fp32_add_pipe u_add1 (
    .clk(clk), .rst_n(rst_n), .in_valid_i(add1_v_c),
    .a_i(add1_a_c), .b_i(add1_b_c), .out_valid_o(add1_out_v_w), .sum_o(add1_sum_w)
  );
  gc_fp32_mul_pipe u_mul0 (
    .clk(clk), .rst_n(rst_n), .in_valid_i(mul0_v_c),
    .a_i(mul0_a_c), .b_i(mul0_b_c), .out_valid_o(mul0_out_v_w), .prod_o(mul0_prod_w)
  );
  gc_fp32_mul_pipe u_mul1 (
    .clk(clk), .rst_n(rst_n), .in_valid_i(mul1_v_c),
    .a_i(mul1_a_c), .b_i(mul1_b_c), .out_valid_o(mul1_out_v_w), .prod_o(mul1_prod_w)
  );

  // Combinational launch muxes for shared FP32 units
  fp32_t m_seed_c, d_seed_c, acc_seed_c;
  logic  is_new_max_c;
  logic  need_calc_c;

  always @(*) begin
    if (smax_first_i) begin
      m_seed_c   = vit_dense_mode_i ? FP32_NEG_INF : attn_sink_i;
      d_seed_c   = vit_dense_mode_i ? FP32_ZERO    : FP32_ONE;
      acc_seed_c = FP32_ZERO;
    end else begin
      m_seed_c   = m_reg;
      d_seed_c   = d_reg;
      acc_seed_c = acc_reg;
    end
    is_new_max_c = fp32_gt(smax_logit_i, m_seed_c);
    need_calc_c  = smax_valid_i && !fp32_is_neg_inf(smax_logit_i) && !fp32_is_neg_inf(m_seed_c);

    add0_v_c = 1'b0; add0_a_c = FP32_ZERO; add0_b_c = FP32_ZERO;
    add1_v_c = 1'b0; add1_a_c = FP32_ZERO; add1_b_c = FP32_ZERO;
    mul0_v_c = 1'b0; mul0_a_c = FP32_ZERO; mul0_b_c = FP32_ZERO;
    mul1_v_c = 1'b0; mul1_a_c = FP32_ZERO; mul1_b_c = FP32_ZERO;

    if (state_q == ST_IDLE && need_calc_c) begin
      // Compute |logit - m_seed| = max - min >= 0
      add0_v_c = 1'b1;
      add0_a_c = is_new_max_c ? smax_logit_i : m_seed_c;
      add0_b_c = is_new_max_c ? {~m_seed_c[31], m_seed_c[30:0]} : {~smax_logit_i[31], smax_logit_i[30:0]};
    end else if (state_q == ST_DELTA && add0_out_v_w) begin
      // z = |delta| * log2(e)
      mul0_v_c = 1'b1;
      mul0_a_c = {1'b0, add0_sum_w[30:0]};
      mul0_b_c = FP32_LOG2E;
    end else if (state_q == ST_EXP_LUT2) begin
      // Launch scaling multiplies
      mul0_v_c = 1'b1;
      mul0_a_c = new_max_q ? d_reg : FP32_ONE;
      mul0_b_c = weight_q;
      mul1_v_c = 1'b1;
      mul1_a_c = new_max_q ? acc_reg : val_q;
      mul1_b_c = weight_q;
    end else if (state_q == ST_SCALE && mul0_out_v_w) begin
      // Launch running state additions
      add0_v_c = 1'b1;
      add0_a_c = new_max_q ? mul0_prod_w : d_reg;
      add0_b_c = new_max_q ? FP32_ONE    : weight_q;
      add1_v_c = 1'b1;
      add1_a_c = new_max_q ? mul1_prod_w : acc_reg;
      add1_b_c = new_max_q ? val_q       : mul1_prod_w;
    end
  end

  // Combinational final RNE pack for iterative FP32 divider
  fp32_t div_pack_c;
  always @(*) begin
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
    if (exp_f_c <= 10'sd0)        div_pack_c = FP32_ZERO;
    else if (exp_f_c >= 10'sd255) div_pack_c = {div_sign_q, 8'hFE, 23'h7F_FFFF};
    else                          div_pack_c = {div_sign_q, exp_f_c[7:0], frac_rnd_c[22:0]};
  end

  // Exp LUT Stage 2 combinational interpolation (single 14x10 multiply -> FP32)
  wire [23:0] exp_interp_w = exp_slope_q[13:0] * exp_rem_q;
  wire [19:0] exp_frac_w   = exp_y0_q - {6'd0, exp_interp_w[23:10]};
  fp32_t      exp_fp32_c;
  always @(*) begin
    if (exp_uflow_q) begin
      exp_fp32_c = FP32_ZERO;
    end else if (exp_frac_w[19]) begin
      exp_fp32_c = {1'b0, 8'd127 - exp_k_q, exp_frac_w[18:0], 4'd0};
    end else begin
      exp_fp32_c = {1'b0, 8'd126 - exp_k_q, exp_frac_w[17:0], 5'd0};
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q          <= ST_IDLE;
      m_reg            <= FP32_NEG_INF;
      d_reg            <= FP32_ZERO;
      acc_reg          <= FP32_ZERO;
      logit_q          <= FP32_ZERO;
      val_q            <= FP32_ZERO;
      last_q           <= 1'b0;
      new_max_q        <= 1'b0;
      exp_k_q          <= 8'd0;
      exp_y0_q         <= 20'd0;
      exp_slope_q      <= 20'd0;
      exp_rem_q        <= 10'd0;
      exp_uflow_q      <= 1'b0;
      weight_q         <= FP32_ZERO;
      div_sign_q       <= 1'b0;
      div_exp_q        <= 10'sd0;
      div_rem_q        <= 26'd0;
      div_den_q        <= 26'd0;
      div_quot_q       <= 26'd0;
      div_cnt_q        <= 5'd0;
      smax_out_valid_o <= 1'b0;
      smax_out_bf16_o  <= '0;
    end else begin
      smax_out_valid_o <= 1'b0;

      case (state_q)
        ST_IDLE: begin
          if (smax_valid_i) begin
            logit_q   <= smax_logit_i;
            val_q     <= bf16_to_fp32(smax_val_i);
            last_q    <= smax_last_i;
            new_max_q <= is_new_max_c;
            if (fp32_is_neg_inf(smax_logit_i)) begin
              m_reg   <= m_seed_c;
              d_reg   <= d_seed_c;
              acc_reg <= acc_seed_c;
              if (smax_last_i) state_q <= ST_DIV_INIT;
            end else if (fp32_is_neg_inf(m_seed_c)) begin
              m_reg   <= smax_logit_i;
              d_reg   <= FP32_ONE;
              acc_reg <= bf16_to_fp32(smax_val_i);
              if (smax_last_i) state_q <= ST_DIV_INIT;
            end else begin
              m_reg   <= m_seed_c;
              d_reg   <= d_seed_c;
              acc_reg <= acc_seed_c;
              state_q <= ST_DELTA;
            end
          end
        end

        ST_DELTA: begin
          if (add0_out_v_w) begin
            state_q <= ST_EXP_MUL;
          end
        end

        ST_EXP_MUL: begin
          if (mul0_out_v_w) begin
            // Split z = mul0_prod_w into k_int (8b) and frac16 (16b)
            logic [7:0]  ez;
            logic [23:0] mz;
            logic [31:0] z_q16;
            ez = mul0_prod_w[30:23];
            mz = {1'b1, mul0_prod_w[22:0]};
            if (ez == 8'd0 || ez < 8'd111) begin
              exp_uflow_q <= 1'b0;
              exp_k_q     <= 8'd0;
              exp_y0_q    <= 20'd524288;
              exp_slope_q <= 20'd0;
              exp_rem_q   <= 10'd0;
            end else if (ez >= 8'd134) begin
              exp_uflow_q <= 1'b1;
              exp_k_q     <= 8'd126;
              exp_y0_q    <= 20'd0;
              exp_slope_q <= 20'd0;
              exp_rem_q   <= 10'd0;
            end else begin
              if (ez >= 8'd134) z_q16 = 32'h00FF_0000;
              else if (ez >= 8'd127) z_q16 = ({8'd0, mz} << (ez - 8'd127)) >> 7;
              else                   z_q16 = {8'd0, mz} >> (8'd134 - ez);
              if (z_q16[23:16] >= 8'd126) begin
                exp_uflow_q <= 1'b1;
                exp_k_q     <= 8'd126;
                exp_y0_q    <= 20'd0;
                exp_slope_q <= 20'd0;
                exp_rem_q   <= 10'd0;
              end else begin
                exp_uflow_q <= 1'b0;
                exp_k_q     <= z_q16[23:16];
                exp_y0_q    <= lut_2pow_entry({1'b0, z_q16[15:10]});
                exp_slope_q <= lut_2pow_entry({1'b0, z_q16[15:10]}) -
                               lut_2pow_entry({1'b0, z_q16[15:10]} + 7'd1);
                exp_rem_q   <= z_q16[9:0];
              end
            end
            state_q <= ST_EXP_LUT1;
          end
        end

        ST_EXP_LUT1: begin
          weight_q <= exp_fp32_c;
          state_q  <= ST_EXP_LUT2;
        end

        ST_EXP_LUT2: begin
          // Multiplies launched combinationally in this cycle
          state_q <= ST_SCALE;
        end

        ST_SCALE: begin
          if (mul0_out_v_w) begin
            // Additions launched combinationally in this cycle
            state_q <= ST_ACC;
          end
        end

        ST_ACC: begin
          if (add0_out_v_w) begin
            if (new_max_q) m_reg <= logit_q;
            d_reg   <= add0_sum_w;
            acc_reg <= add1_sum_w;
            if (last_q) state_q <= ST_DIV_INIT;
            else        state_q <= ST_IDLE;
          end
        end

        ST_DIV_INIT: begin
          logic [7:0]  ea, eb;
          logic [23:0] ma, mb;
          ea = acc_reg[30:23]; eb = d_reg[30:23];
          ma = {1'b1, acc_reg[22:0]};
          mb = {1'b1, d_reg[22:0]};
          if (ea == 8'd0 || eb == 8'd0) begin
            smax_out_valid_o <= 1'b1;
            smax_out_bf16_o  <= 16'h0000;
            state_q          <= ST_IDLE;
          end else begin
            div_sign_q <= acc_reg[31] ^ d_reg[31];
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

        ST_DIV_STEP: begin
          if (div_cnt_q == 5'd0) begin
            smax_out_valid_o <= 1'b1;
            smax_out_bf16_o  <= fp32_to_bf16_rne(div_pack_c);
            state_q          <= ST_IDLE;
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

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule : gc_online_softmax_sink
