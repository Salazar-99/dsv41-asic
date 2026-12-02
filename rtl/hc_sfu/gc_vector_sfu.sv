// SPDX-License-Identifier: Apache-2.0
// gc_vector_sfu.sv — 1.5 GHz Pipelined Multi-Op Vector SFU
// Shares 1x gc_fp32_add_pipe, 1x gc_fp32_mul_pipe, 2-stage LUT exp2,
// quarter-wave sin/cos LUT, and 1-bit/cycle iterative FP32 rcp/sqrt so every
// stage stays <= 18 logic levels (< 550 ps on GT2N 2nm).

`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_vector_sfu import gc_pkg::*; (
  input  logic    clk,
  input  logic    rst_n,
  input  sfu_op_e sfu_op_i,
  input  logic    sfu_valid_i,
  output logic    sfu_ready_o,
  input  bf16_t   sfu_in_a_i,
  input  bf16_t   sfu_in_b_i,
  input  fp32_t   sfu_aux_f32_i,
  output logic    sfu_out_valid_o,
  output bf16_t   sfu_out_bf16_o
);

  localparam fp32_t FP32_ZERO           = 32'h0000_0000;
  localparam fp32_t FP32_HALF           = 32'h3F00_0000;
  localparam fp32_t FP32_ONE            = 32'h3F80_0000;
  localparam fp32_t FP32_TWO            = 32'h4000_0000;
  localparam fp32_t FP32_LOG2E          = 32'h3FB8_AA3B; // 1.44269504
  localparam fp32_t FP32_TWO_OVER_PI    = 32'h3F22_F983; // 0.63661977
  localparam fp32_t FP32_INV_SQRT2      = 32'h3F35_04F3; // 0.70710678
  localparam fp32_t FP32_SWIGLU_DEF_LIM = 32'h40E0_0000; // 7.0
  localparam fp32_t FP32_AS_P           = 32'h3EA7_BA05; // 0.3275911
  localparam fp32_t FP32_AS_A1          = 32'h3E82_7906; // 0.254829592
  localparam fp32_t FP32_AS_A2          = 32'hBE91_A98E; // -0.284496736
  localparam fp32_t FP32_AS_A3          = 32'h3FB6_00C4; // 1.421413741
  localparam fp32_t FP32_AS_A4          = 32'hBFBA_233C; // -1.453152027
  localparam fp32_t FP32_AS_A5          = 32'h3F87_DC22; // 1.061405429
  localparam fp32_t FP32_ONE_THIRD      = 32'h3EAA_AAAB;
  localparam fp32_t FP32_ONE_FIFTH      = 32'h3E4C_CCCD;
  localparam fp32_t FP32_SOFTPLUS_HI    = 32'h41A0_0000; //  20.0
  localparam fp32_t FP32_SOFTPLUS_LO    = 32'hC1A0_0000; // -20.0

  // Lightweight helpers
  function automatic fp32_t bf16_to_fp32(input bf16_t b);
    begin
      if (b.exp == 8'h00) bf16_to_fp32 = FP32_ZERO;
      else                bf16_to_fp32 = {b.sign, b.exp, b.man, 16'd0};
    end
  endfunction

  function automatic logic [15:0] fp32_to_bf16_rne(input fp32_t x);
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

  function automatic logic fp32_gt(input fp32_t a, input fp32_t b);
    logic [31:0] ka, kb;
    begin
      ka = (a[30:0] == 31'd0) ? 32'h8000_0000 : (a[31] ? ~a : (a | 32'h8000_0000));
      kb = (b[30:0] == 31'd0) ? 32'h8000_0000 : (b[31] ? ~b : (b | 32'h8000_0000));
      fp32_gt = (ka > kb);
    end
  endfunction

  function automatic fp32_t fp32_clamp_sym(input fp32_t x, input fp32_t lim_pos);
    begin
      if (fp32_gt({1'b0, x[30:0]}, lim_pos))
        fp32_clamp_sym = {x[31], lim_pos[30:0]};
      else
        fp32_clamp_sym = x;
    end
  endfunction

  // 64-entry LUT: round(2^(-i/64) * 2^19)
  function automatic logic [19:0] lut_exp2_q19(input logic [6:0] idx);
    begin
      case (idx)
        7'd0:  lut_exp2_q19 = 20'd524288; 7'd1:  lut_exp2_q19 = 20'd518641;
        7'd2:  lut_exp2_q19 = 20'd513054; 7'd3:  lut_exp2_q19 = 20'd507528;
        7'd4:  lut_exp2_q19 = 20'd502061; 7'd5:  lut_exp2_q19 = 20'd496653;
        7'd6:  lut_exp2_q19 = 20'd491303; 7'd7:  lut_exp2_q19 = 20'd486011;
        7'd8:  lut_exp2_q19 = 20'd480776; 7'd9:  lut_exp2_q19 = 20'd475597;
        7'd10: lut_exp2_q19 = 20'd470474; 7'd11: lut_exp2_q19 = 20'd465407;
        7'd12: lut_exp2_q19 = 20'd460394; 7'd13: lut_exp2_q19 = 20'd455434;
        7'd14: lut_exp2_q19 = 20'd450529; 7'd15: lut_exp2_q19 = 20'd445676;
        7'd16: lut_exp2_q19 = 20'd440875; 7'd17: lut_exp2_q19 = 20'd436126;
        7'd18: lut_exp2_q19 = 20'd431428; 7'd19: lut_exp2_q19 = 20'd426781;
        7'd20: lut_exp2_q19 = 20'd422184; 7'd21: lut_exp2_q19 = 20'd417637;
        7'd22: lut_exp2_q19 = 20'd413138; 7'd23: lut_exp2_q19 = 20'd408688;
        7'd24: lut_exp2_q19 = 20'd404286; 7'd25: lut_exp2_q19 = 20'd399931;
        7'd26: lut_exp2_q19 = 20'd395623; 7'd27: lut_exp2_q19 = 20'd391362;
        7'd28: lut_exp2_q19 = 20'd387146; 7'd29: lut_exp2_q19 = 20'd382976;
        7'd30: lut_exp2_q19 = 20'd378851; 7'd31: lut_exp2_q19 = 20'd374770;
        7'd32: lut_exp2_q19 = 20'd370733; 7'd33: lut_exp2_q19 = 20'd366740;
        7'd34: lut_exp2_q19 = 20'd362789; 7'd35: lut_exp2_q19 = 20'd358882;
        7'd36: lut_exp2_q19 = 20'd355016; 7'd37: lut_exp2_q19 = 20'd351192;
        7'd38: lut_exp2_q19 = 20'd347409; 7'd39: lut_exp2_q19 = 20'd343667;
        7'd40: lut_exp2_q19 = 20'd339965; 7'd41: lut_exp2_q19 = 20'd336303;
        7'd42: lut_exp2_q19 = 20'd332681; 7'd43: lut_exp2_q19 = 20'd329097;
        7'd44: lut_exp2_q19 = 20'd325552; 7'd45: lut_exp2_q19 = 20'd322046;
        7'd46: lut_exp2_q19 = 20'd318577; 7'd47: lut_exp2_q19 = 20'd315145;
        7'd48: lut_exp2_q19 = 20'd311751; 7'd49: lut_exp2_q19 = 20'd308393;
        7'd50: lut_exp2_q19 = 20'd305071; 7'd51: lut_exp2_q19 = 20'd301785;
        7'd52: lut_exp2_q19 = 20'd298534; 7'd53: lut_exp2_q19 = 20'd295318;
        7'd54: lut_exp2_q19 = 20'd292137; 7'd55: lut_exp2_q19 = 20'd288990;
        7'd56: lut_exp2_q19 = 20'd285877; 7'd57: lut_exp2_q19 = 20'd282798;
        7'd58: lut_exp2_q19 = 20'd279752; 7'd59: lut_exp2_q19 = 20'd276739;
        7'd60: lut_exp2_q19 = 20'd273758; 7'd61: lut_exp2_q19 = 20'd270809;
        7'd62: lut_exp2_q19 = 20'd267892; 7'd63: lut_exp2_q19 = 20'd265006;
        default: lut_exp2_q19 = 20'd262144;
      endcase
    end
  endfunction

  // 65-entry quarter-wave sine LUT: round(sin(i * pi / 128) * 2^19)
  function automatic logic [19:0] lut_sin_q19(input logic [6:0] idx);
    begin
      case (idx)
        7'd0:  lut_sin_q19 = 20'd0;      7'd1:  lut_sin_q19 = 20'd12867;
        7'd2:  lut_sin_q19 = 20'd25726;  7'd3:  lut_sin_q19 = 20'd38570;
        7'd4:  lut_sin_q19 = 20'd51390;  7'd5:  lut_sin_q19 = 20'd64180;
        7'd6:  lut_sin_q19 = 20'd76931;  7'd7:  lut_sin_q19 = 20'd89635;
        7'd8:  lut_sin_q19 = 20'd102286; 7'd9:  lut_sin_q19 = 20'd114875;
        7'd10: lut_sin_q19 = 20'd127394; 7'd11: lut_sin_q19 = 20'd139837;
        7'd12: lut_sin_q19 = 20'd152195; 7'd13: lut_sin_q19 = 20'd164462;
        7'd14: lut_sin_q19 = 20'd176630; 7'd15: lut_sin_q19 = 20'd188692;
        7'd16: lut_sin_q19 = 20'd200640; 7'd17: lut_sin_q19 = 20'd212468;
        7'd18: lut_sin_q19 = 20'd224168; 7'd19: lut_sin_q19 = 20'd235733;
        7'd20: lut_sin_q19 = 20'd247156; 7'd21: lut_sin_q19 = 20'd258431;
        7'd22: lut_sin_q19 = 20'd269550; 7'd23: lut_sin_q19 = 20'd280507;
        7'd24: lut_sin_q19 = 20'd291295; 7'd25: lut_sin_q19 = 20'd301908;
        7'd26: lut_sin_q19 = 20'd312339; 7'd27: lut_sin_q19 = 20'd322582;
        7'd28: lut_sin_q19 = 20'd332631; 7'd29: lut_sin_q19 = 20'd342480;
        7'd30: lut_sin_q19 = 20'd352122; 7'd31: lut_sin_q19 = 20'd361552;
        7'd32: lut_sin_q19 = 20'd370764; 7'd33: lut_sin_q19 = 20'd379753;
        7'd34: lut_sin_q19 = 20'd388513; 7'd35: lut_sin_q19 = 20'd397039;
        7'd36: lut_sin_q19 = 20'd405326; 7'd37: lut_sin_q19 = 20'd413369;
        7'd38: lut_sin_q19 = 20'd421162; 7'd39: lut_sin_q19 = 20'd428702;
        7'd40: lut_sin_q19 = 20'd435983; 7'd41: lut_sin_q19 = 20'd443002;
        7'd42: lut_sin_q19 = 20'd449753; 7'd43: lut_sin_q19 = 20'd456233;
        7'd44: lut_sin_q19 = 20'd462438; 7'd45: lut_sin_q19 = 20'd468364;
        7'd46: lut_sin_q19 = 20'd474007; 7'd47: lut_sin_q19 = 20'd479364;
        7'd48: lut_sin_q19 = 20'd484432; 7'd49: lut_sin_q19 = 20'd489208;
        7'd50: lut_sin_q19 = 20'd493688; 7'd51: lut_sin_q19 = 20'd497870;
        7'd52: lut_sin_q19 = 20'd501752; 7'd53: lut_sin_q19 = 20'd505331;
        7'd54: lut_sin_q19 = 20'd508606; 7'd55: lut_sin_q19 = 20'd511573;
        7'd56: lut_sin_q19 = 20'd514232; 7'd57: lut_sin_q19 = 20'd516581;
        7'd58: lut_sin_q19 = 20'd518619; 7'd59: lut_sin_q19 = 20'd520344;
        7'd60: lut_sin_q19 = 20'd521755; 7'd61: lut_sin_q19 = 20'd522852;
        7'd62: lut_sin_q19 = 20'd523634; 7'd63: lut_sin_q19 = 20'd524100;
        default: lut_sin_q19 = 20'd524288;
      endcase
    end
  endfunction

  function automatic fp32_t q19_to_fp32(input logic sgn, input logic [19:0] v);
    logic [4:0]  msb;
    logic [19:0] sh;
    begin
      if (v == 20'd0) begin
        q19_to_fp32 = FP32_ZERO;
      end else begin
        casez (v)
          20'b1???????????????????: msb = 5'd19;
          20'b01??????????????????: msb = 5'd18;
          20'b001?????????????????: msb = 5'd17;
          20'b0001????????????????: msb = 5'd16;
          20'b00001???????????????: msb = 5'd15;
          20'b000001??????????????: msb = 5'd14;
          20'b0000001?????????????: msb = 5'd13;
          20'b00000001????????????: msb = 5'd12;
          20'b000000001???????????: msb = 5'd11;
          20'b0000000001??????????: msb = 5'd10;
          20'b00000000001?????????: msb = 5'd9;
          20'b000000000001????????: msb = 5'd8;
          20'b0000000000001???????: msb = 5'd7;
          20'b00000000000001??????: msb = 5'd6;
          20'b000000000000001?????: msb = 5'd5;
          20'b0000000000000001????: msb = 5'd4;
          20'b00000000000000001???: msb = 5'd3;
          20'b000000000000000001??: msb = 5'd2;
          20'b0000000000000000001?: msb = 5'd1;
          default:                  msb = 5'd0;
        endcase
        sh = v << (5'd19 - msb);
        q19_to_fp32 = {sgn, 8'd108 + {3'd0, msb}, sh[18:0], 4'd0};
      end
    end
  endfunction

  // ===========================================================================
  // Shared 1.5 GHz Execution Units (1x Add, 1x Mul, 1x Iter Div/Sqrt, 1x LUT)
  // ===========================================================================
  logic  add_v_q, mul_v_q;
  fp32_t add_a_q, add_b_q, mul_a_q, mul_b_q;
  logic  add_done_w, mul_done_w;
  fp32_t add_res_w, mul_res_w;

  gc_fp32_add_pipe u_add (
    .clk(clk), .rst_n(rst_n), .in_valid_i(add_v_q),
    .a_i(add_a_q), .b_i(add_b_q), .out_valid_o(add_done_w), .sum_o(add_res_w)
  );
  gc_fp32_mul_pipe u_mul (
    .clk(clk), .rst_n(rst_n), .in_valid_i(mul_v_q),
    .a_i(mul_a_q), .b_i(mul_b_q), .out_valid_o(mul_done_w), .prod_o(mul_res_w)
  );

  // Micro-sequencer state & general-purpose FP32 registers
  typedef enum logic [4:0] {
    ST_IDLE     = 5'd0,
    ST_WAIT_ADD = 5'd1,
    ST_WAIT_MUL = 5'd2,
    ST_EXP_LUT  = 5'd3,
    ST_SC_LUT   = 5'd4,
    ST_SC_INTERP = 5'd9,
    ST_SC_PACK  = 5'd8,
    ST_DIV_STEP = 5'd5,
    ST_SQR_STEP = 5'd6,
    ST_STEP     = 5'd7
  } sfu_fsm_e;

  sfu_fsm_e state_q;
  sfu_op_e  op_q;
  logic [3:0] pc_q;
  fp32_t    ra_q, rb_q, raux_q;
  fp32_t    r0_q, r1_q, r2_q, r3_q;

  // LUT exp2 registers
  logic [7:0]  ek_q;
  logic [19:0] ey0_q, eslope_q;
  logic [9:0]  erem_q;
  logic        euflow_q;
  wire [23:0]  einterp_w = eslope_q[13:0] * erem_q;
  wire [19:0]  efrac_w   = ey0_q - {6'd0, einterp_w[23:10]};
  fp32_t       exp_fp32_c;
  always @(*) begin
    if (euflow_q)       exp_fp32_c = FP32_ZERO;
    else if (efrac_w[19]) exp_fp32_c = {1'b0, 8'd127 - ek_q, efrac_w[18:0], 4'd0};
    else                  exp_fp32_c = {1'b0, 8'd126 - ek_q, efrac_w[17:0], 5'd0};
  end

  // Quarter-wave sin/cos LUT registers
  logic        sc_tsgn_q;
  logic [1:0]  sc_quad_q;
  logic [19:0] sc_s0_q, sc_s1_q, sc_c0_q, sc_c1_q;
  logic [13:0] sc_ds_diff_q, sc_dc_diff_q;
  logic [9:0]  sc_rem_q;
  wire [19:0]  sc_ds_diff_w = sc_s1_q - sc_s0_q;
  wire [19:0]  sc_dc_diff_w = sc_c0_q - sc_c1_q;
  wire [23:0]  sc_ds_w   = sc_ds_diff_q * sc_rem_q;
  wire [23:0]  sc_dc_w   = sc_dc_diff_q * sc_rem_q;
  wire [19:0]  sc_sval_w = sc_s0_q + {6'd0, sc_ds_w[23:10]};
  wire [19:0]  sc_cval_w = sc_c0_q - {6'd0, sc_dc_w[23:10]};
  logic [19:0] sc_sval_q, sc_cval_q;
  fp32_t       sc_cos_c, sc_sin_c;
  always @(*) begin
    case (sc_quad_q)
      2'd0: begin sc_cos_c = q19_to_fp32(1'b0, sc_cval_q); sc_sin_c = q19_to_fp32(sc_tsgn_q, sc_sval_q); end
      2'd1: begin sc_cos_c = q19_to_fp32(1'b1, sc_sval_q); sc_sin_c = q19_to_fp32(sc_tsgn_q, sc_cval_q); end
      2'd2: begin sc_cos_c = q19_to_fp32(1'b1, sc_cval_q); sc_sin_c = q19_to_fp32(~sc_tsgn_q, sc_sval_q); end
      default: begin sc_cos_c = q19_to_fp32(1'b0, sc_sval_q); sc_sin_c = q19_to_fp32(~sc_tsgn_q, sc_cval_q); end
    endcase
  end

  // 1-bit/cycle iterative FP32 divider (num/den)
  logic        div_sgn_q;
  logic signed [9:0] div_exp_q;
  logic [25:0] div_rem_q, div_den_q, div_quot_q;
  logic [4:0]  div_cnt_q;
  fp32_t       div_pack_c;
  always @(*) begin
    logic [23:0] fr;
    logic signed [9:0] ef;
    fr = {1'b0, div_quot_q[24:2]} + {23'd0, div_quot_q[1]};
    ef = fr[23] ? (div_exp_q + 10'sd1) : div_exp_q;
    if (ef <= 10'sd0)        div_pack_c = FP32_ZERO;
    else if (ef >= 10'sd255) div_pack_c = {div_sgn_q, 8'hFE, 23'h7F_FFFF};
    else                     div_pack_c = {div_sgn_q, ef[7:0], fr[22:0]};
  end

  // 1-bit/cycle iterative FP32 sqrt (restoring digit-by-digit)
  logic [7:0]  sqr_exp_q;
  logic [49:0] sqr_rad_q;
  logic [25:0] sqr_rem_q;
  logic [24:0] sqr_root_q;
  logic [4:0]  sqr_cnt_q;
  wire [25:0]  sqr_rem_sh_w = {sqr_rem_q[23:0], sqr_rad_q[49:48]};
  wire [25:0]  sqr_trial_w  = {sqr_root_q[23:0], 2'b01};
  wire         sqr_ge_w     = (sqr_rem_sh_w >= sqr_trial_w);

  logic        out_valid_q;
  logic [15:0] out_bf16_q;
  assign sfu_ready_o         = (state_q == ST_IDLE);
  assign sfu_out_valid_o     = out_valid_q;
  assign sfu_out_bf16_o.sign = out_bf16_q[15];
  assign sfu_out_bf16_o.exp  = out_bf16_q[14:7];
  assign sfu_out_bf16_o.man  = out_bf16_q[6:0];

  // Helper task-like inline launch via state_q
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q     <= ST_IDLE;
      op_q        <= SFU_OP_RMSNORM;
      pc_q        <= 4'd0;
      ra_q        <= FP32_ZERO; rb_q <= FP32_ZERO; raux_q <= FP32_ZERO;
      r0_q        <= FP32_ZERO; r1_q <= FP32_ZERO; r2_q <= FP32_ZERO; r3_q <= FP32_ZERO;
      add_v_q     <= 1'b0; add_a_q <= FP32_ZERO; add_b_q <= FP32_ZERO;
      mul_v_q     <= 1'b0; mul_a_q <= FP32_ZERO; mul_b_q <= FP32_ZERO;
      ek_q        <= 8'd0; ey0_q <= 20'd0; eslope_q <= 20'd0; erem_q <= 10'd0; euflow_q <= 1'b0;
      sc_tsgn_q   <= 1'b0; sc_quad_q <= 2'd0; sc_s0_q <= 20'd0; sc_s1_q <= 20'd0;
      sc_c0_q     <= 20'd0; sc_c1_q <= 20'd0; sc_rem_q <= 10'd0;
      sc_ds_diff_q <= 14'd0; sc_dc_diff_q <= 14'd0;
      sc_sval_q   <= 20'd0; sc_cval_q <= 20'd0;
      div_sgn_q   <= 1'b0; div_exp_q <= 10'sd0; div_rem_q <= 26'd0; div_den_q <= 26'd0;
      div_quot_q  <= 26'd0; div_cnt_q <= 5'd0;
      sqr_exp_q   <= 8'd0; sqr_rad_q <= 50'd0; sqr_rem_q <= 26'd0; sqr_root_q <= 25'd0; sqr_cnt_q <= 5'd0;
      out_valid_q <= 1'b0;
      out_bf16_q  <= 16'd0;
    end else begin
      out_valid_q <= 1'b0;
      add_v_q     <= 1'b0;
      mul_v_q     <= 1'b0;

      case (state_q)
        ST_IDLE: begin
          if (sfu_valid_i) begin
            fp32_t a_f, b_f, lim_eff;
            a_f     = bf16_to_fp32(sfu_in_a_i);
            b_f     = bf16_to_fp32(sfu_in_b_i);
            lim_eff = (!sfu_aux_f32_i[31] && sfu_aux_f32_i[30:23] != 8'h00 && sfu_aux_f32_i[30:23] != 8'hFF)
                      ? sfu_aux_f32_i : FP32_SWIGLU_DEF_LIM;
            op_q    <= sfu_op_i;
            pc_q    <= 4'd0;
            raux_q  <= sfu_aux_f32_i;
            if (sfu_op_i == SFU_OP_SWIGLU_CLAMP) begin
              ra_q <= fp32_clamp_sym(a_f, lim_eff);
              rb_q <= fp32_clamp_sym(b_f, lim_eff);
            end else begin
              ra_q <= a_f;
              rb_q <= b_f;
            end
            state_q <= ST_STEP;
          end
        end

        ST_WAIT_ADD: begin
          if (add_done_w) begin
            r0_q    <= add_res_w;
            pc_q    <= pc_q + 4'd1;
            state_q <= ST_STEP;
          end
        end

        ST_WAIT_MUL: begin
          if (mul_done_w) begin
            r0_q    <= mul_res_w;
            pc_q    <= pc_q + 4'd1;
            state_q <= ST_STEP;
          end
        end

        ST_EXP_LUT: begin
          r0_q    <= exp_fp32_c;
          pc_q    <= pc_q + 4'd1;
          state_q <= ST_STEP;
        end

        ST_SC_LUT: begin
          sc_ds_diff_q <= sc_ds_diff_w[13:0];
          sc_dc_diff_q <= sc_dc_diff_w[13:0];
          state_q      <= ST_SC_INTERP;
        end

        ST_SC_INTERP: begin
          sc_sval_q <= sc_sval_w;
          sc_cval_q <= sc_cval_w;
          state_q   <= ST_SC_PACK;
        end

        ST_SC_PACK: begin
          r1_q    <= sc_cos_c;
          r2_q    <= sc_sin_c;
          pc_q    <= pc_q + 4'd1;
          state_q <= ST_STEP;
        end

        ST_DIV_STEP: begin
          if (div_cnt_q == 5'd0) begin
            r0_q    <= div_pack_c;
            pc_q    <= pc_q + 4'd1;
            state_q <= ST_STEP;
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

        ST_SQR_STEP: begin
          if (sqr_cnt_q == 5'd0) begin
            r0_q    <= {1'b0, sqr_exp_q, sqr_root_q[22:0]};
            pc_q    <= pc_q + 4'd1;
            state_q <= ST_STEP;
          end else begin
            sqr_rad_q <= {sqr_rad_q[47:0], 2'b00};
            if (sqr_ge_w) begin
              sqr_rem_q  <= sqr_rem_sh_w - sqr_trial_w;
              sqr_root_q <= {sqr_root_q[23:0], 1'b1};
            end else begin
              sqr_rem_q  <= sqr_rem_sh_w;
              sqr_root_q <= {sqr_root_q[23:0], 1'b0};
            end
            sqr_cnt_q <= sqr_cnt_q - 5'd1;
          end
        end

        ST_STEP: begin
          case (op_q)
            // -----------------------------------------------------------------
            // RMSNORM: bf16((a * aux) * b)
            // -----------------------------------------------------------------
            SFU_OP_RMSNORM: begin
              case (pc_q)
                4'd0: begin mul_v_q <= 1'b1; mul_a_q <= ra_q; mul_b_q <= raux_q; state_q <= ST_WAIT_MUL; end
                4'd1: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= rb_q;   state_q <= ST_WAIT_MUL; end
                default: begin out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE; end
              endcase
            end

            // -----------------------------------------------------------------
            // SWIGLU_CLAMP: bf16(a * sigmoid(a) * b)
            // -----------------------------------------------------------------
            SFU_OP_SWIGLU_CLAMP: begin
              case (pc_q)
                4'd0: begin mul_v_q <= 1'b1; mul_a_q <= {1'b0, ra_q[30:0]}; mul_b_q <= FP32_LOG2E; state_q <= ST_WAIT_MUL; end
                4'd1: begin // Setup exp(-|a|) LUT from r0_q
                  logic [7:0] ez; logic [23:0] mz; logic [31:0] zq;
                  ez = r0_q[30:23]; mz = {1'b1, r0_q[22:0]};
                  if (ez == 8'd0 || ez < 8'd111) begin
                    euflow_q <= 1'b0; ek_q <= 8'd0; ey0_q <= 20'd524288; eslope_q <= 20'd0; erem_q <= 10'd0;
                  end else if (ez >= 8'd134) begin
                    euflow_q <= 1'b1; ek_q <= 8'd126; ey0_q <= 20'd0; eslope_q <= 20'd0; erem_q <= 10'd0;
                  end else begin
                    zq = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7) : ({8'd0, mz} >> (8'd134 - ez));
                    euflow_q <= (zq[23:16] >= 8'd126);
                    ek_q     <= zq[23:16];
                    ey0_q    <= lut_exp2_q19({1'b0, zq[15:10]});
                    eslope_q <= lut_exp2_q19({1'b0, zq[15:10]}) - lut_exp2_q19({1'b0, zq[15:10]} + 7'd1);
                    erem_q   <= zq[9:0];
                  end
                  state_q <= ST_EXP_LUT;
                end
                4'd2: begin r1_q <= r0_q; add_v_q <= 1'b1; add_a_q <= FP32_ONE; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; end
                4'd3: begin // div: (ra_q[31] ? r1_q : 1.0) / r0_q
                  fp32_t na, nb; logic [23:0] ma, mb;
                  na = ra_q[31] ? r1_q : FP32_ONE; nb = r0_q;
                  ma = {1'b1, na[22:0]}; mb = {1'b1, nb[22:0]};
                  if (na[30:23] == 8'd0 || nb[30:23] == 8'd0) begin r0_q <= FP32_ZERO; pc_q <= 4'd4; end
                  else begin
                    div_sgn_q  <= 1'b0;
                    div_rem_q  <= (ma < mb) ? {1'b0, ma, 1'b0} : {2'b00, ma};
                    div_exp_q  <= $signed({2'b00, na[30:23]}) - $signed({2'b00, nb[30:23]}) + ((ma < mb) ? 10'sd126 : 10'sd127);
                    div_den_q  <= {2'b00, mb};
                    div_quot_q <= 26'd0; div_cnt_q <= 5'd26;
                    state_q    <= ST_DIV_STEP;
                  end
                end
                4'd4: begin mul_v_q <= 1'b1; mul_a_q <= ra_q; mul_b_q <= r0_q; state_q <= ST_WAIT_MUL; end
                4'd5: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= rb_q; state_q <= ST_WAIT_MUL; end
                default: begin out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE; end
              endcase
            end

            // -----------------------------------------------------------------
            // GELU_ERF: 0.5 * a * (1 + erf(a/sqrt(2))) via Abramowitz & Stegun
            // -----------------------------------------------------------------
            SFU_OP_GELU_ERF: begin
              case (pc_q)
                4'd0: begin mul_v_q <= 1'b1; mul_a_q <= {1'b0, ra_q[30:0]}; mul_b_q <= FP32_INV_SQRT2; state_q <= ST_WAIT_MUL; end
                4'd1: begin r1_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r0_q; state_q <= ST_WAIT_MUL; end // r1=z, r0=z^2
                4'd2: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= FP32_LOG2E; state_q <= ST_WAIT_MUL; end
                4'd3: begin // exp(-z^2)
                  logic [7:0] ez; logic [23:0] mz; logic [31:0] zq;
                  ez = r0_q[30:23]; mz = {1'b1, r0_q[22:0]};
                  if (ez == 8'd0 || ez < 8'd111) begin
                    euflow_q <= 1'b0; ek_q <= 8'd0; ey0_q <= 20'd524288; eslope_q <= 20'd0; erem_q <= 10'd0;
                  end else if (ez >= 8'd134) begin
                    euflow_q <= 1'b1; ek_q <= 8'd126; ey0_q <= 20'd0; eslope_q <= 20'd0; erem_q <= 10'd0;
                  end else begin
                    zq = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7) : ({8'd0, mz} >> (8'd134 - ez));
                    euflow_q <= (zq[23:16] >= 8'd126);
                    ek_q     <= zq[23:16];
                    ey0_q    <= lut_exp2_q19({1'b0, zq[15:10]});
                    eslope_q <= lut_exp2_q19({1'b0, zq[15:10]}) - lut_exp2_q19({1'b0, zq[15:10]} + 7'd1);
                    erem_q   <= zq[9:0];
                  end
                  state_q <= ST_EXP_LUT;
                end
                4'd4: begin r2_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= FP32_AS_P; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end // r2=exp(-z^2)
                4'd5: begin add_v_q <= 1'b1; add_a_q <= FP32_ONE; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; end // 1 + p*z
                4'd6: begin // t = 1 / (1 + p*z)
                  logic [23:0] mb;
                  mb = {1'b1, r0_q[22:0]};
                  div_sgn_q  <= 1'b0;
                  div_rem_q  <= (24'h800000 < mb) ? {1'b0, 24'h800000, 1'b0} : {2'b00, 24'h800000};
                  div_exp_q  <= 10'sd127 - $signed({2'b00, r0_q[30:23]}) + ((24'h800000 < mb) ? 10'sd126 : 10'sd127);
                  div_den_q  <= {2'b00, mb};
                  div_quot_q <= 26'd0; div_cnt_q <= 5'd26;
                  state_q    <= ST_DIV_STEP;
                end
                // Horner polynomial P(t) = ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t
                4'd7:  begin r1_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= FP32_AS_A5; mul_b_q <= r0_q; state_q <= ST_WAIT_MUL; end
                4'd8:  begin add_v_q <= 1'b1; add_a_q <= r0_q; add_b_q <= FP32_AS_A4; state_q <= ST_WAIT_ADD; end
                4'd9:  begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end
                4'd10: begin add_v_q <= 1'b1; add_a_q <= r0_q; add_b_q <= FP32_AS_A3; state_q <= ST_WAIT_ADD; end
                4'd11: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end
                4'd12: begin add_v_q <= 1'b1; add_a_q <= r0_q; add_b_q <= FP32_AS_A2; state_q <= ST_WAIT_ADD; end
                4'd13: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end
                4'd14: begin add_v_q <= 1'b1; add_a_q <= r0_q; add_b_q <= FP32_AS_A1; state_q <= ST_WAIT_ADD; end
                default: begin
                  // Finish erfc * 0.5*a in 4 more steps via r3_q flag (use pc_q 15 -> switch op_q? Simpler: r3_q tracks sub-step)
                  if (r3_q == 32'd0) begin r3_q <= 32'd1; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r1_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL; end
                  else if (r3_q == 32'd1) begin r3_q <= 32'd2; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r2_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL; end // erfc
                  else if (r3_q == 32'd2) begin
                    r3_q <= 32'd3;
                    if (ra_q[31]) begin mul_v_q <= 1'b1; mul_a_q <= FP32_HALF; mul_b_q <= ra_q; r2_q <= r0_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL; end
                    else          begin add_v_q <= 1'b1; add_a_q <= FP32_TWO; add_b_q <= {~r0_q[31], r0_q[30:0]}; pc_q <= 4'd14; state_q <= ST_WAIT_ADD; end
                  end else if (r3_q == 32'd3) begin
                    r3_q <= 32'd4;
                    if (ra_q[31]) begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r2_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL; end
                    else          begin r2_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= FP32_HALF; mul_b_q <= ra_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL; end
                  end else if (r3_q == 32'd4 && !ra_q[31]) begin
                    r3_q <= 32'd5; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r2_q; pc_q <= 4'd14; state_q <= ST_WAIT_MUL;
                  end else begin
                    r3_q <= 32'd0; out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE;
                  end
                end
              endcase
            end

            // -----------------------------------------------------------------
            // ROPE_1D_YARN / ROPE_2D_VIT: bf16(a*cos(theta) - b*sin(theta))
            // -----------------------------------------------------------------
            SFU_OP_ROPE_1D_YARN,
            SFU_OP_ROPE_2D_VIT: begin
              case (pc_q)
                4'd0: begin mul_v_q <= 1'b1; mul_a_q <= {1'b0, raux_q[30:0]}; mul_b_q <= FP32_TWO_OVER_PI; state_q <= ST_WAIT_MUL; end
                4'd1: begin // Range reduce q = |theta| * (2/pi) -> quad + 6b idx + 10b rem
                  logic [7:0] eq; logic [23:0] mq; logic [31:0] qq; logic [5:0] idx;
                  eq = r0_q[30:23]; mq = {1'b1, r0_q[22:0]};
                  sc_tsgn_q <= raux_q[31];
                  if (eq == 8'd0 || eq < 8'd111) begin
                    sc_quad_q <= 2'd0; idx = 6'd0; sc_rem_q <= 10'd0;
                  end else begin
                    qq = (eq >= 8'd127) ? (({8'd0, mq} << (eq - 8'd127)) >> 7) : ({8'd0, mq} >> (8'd134 - eq));
                    sc_quad_q <= qq[17:16];
                    idx       = qq[15:10];
                    sc_rem_q  <= qq[9:0];
                  end
                  sc_s0_q <= lut_sin_q19({1'b0, idx});
                  sc_s1_q <= lut_sin_q19({1'b0, idx} + 7'd1);
                  sc_c0_q <= lut_sin_q19(7'd64 - {1'b0, idx});
                  sc_c1_q <= lut_sin_q19(7'd63 - {1'b0, idx});
                  state_q <= ST_SC_LUT;
                end
                4'd2: begin mul_v_q <= 1'b1; mul_a_q <= ra_q; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end // a*cos
                4'd3: begin r3_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= rb_q; mul_b_q <= r2_q; state_q <= ST_WAIT_MUL; end // b*sin
                4'd4: begin add_v_q <= 1'b1; add_a_q <= r3_q; add_b_q <= {~r0_q[31], r0_q[30:0]}; state_q <= ST_WAIT_ADD; end
                default: begin r3_q <= 32'd0; out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE; end
              endcase
            end

            // -----------------------------------------------------------------
            // SQRT_SOFTPLUS: bf16(sqrt(log(1 + exp(a))))
            // -----------------------------------------------------------------
            SFU_OP_SQRT_SOFTPLUS: begin
              case (pc_q)
                4'd0: begin
                  if (fp32_gt(ra_q, FP32_SOFTPLUS_HI)) begin r0_q <= ra_q; pc_q <= 4'd10; end
                  else if (fp32_gt(FP32_SOFTPLUS_LO, ra_q)) begin
                    mul_v_q <= 1'b1; mul_a_q <= {1'b0, ra_q[30:0]}; mul_b_q <= FP32_HALF; state_q <= ST_WAIT_MUL;
                  end else begin
                    mul_v_q <= 1'b1; mul_a_q <= {1'b0, ra_q[30:0]}; mul_b_q <= FP32_LOG2E; state_q <= ST_WAIT_MUL;
                  end
                end
                4'd1: begin
                  if (fp32_gt(FP32_SOFTPLUS_LO, ra_q)) begin
                    mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= FP32_LOG2E; state_q <= ST_WAIT_MUL;
                  end else begin
                    // Setup exp(-|a|) LUT
                    logic [7:0] ez; logic [23:0] mz; logic [31:0] zq;
                    ez = r0_q[30:23]; mz = {1'b1, r0_q[22:0]};
                    if (ez == 8'd0 || ez < 8'd111) begin
                      euflow_q <= 1'b0; ek_q <= 8'd0; ey0_q <= 20'd524288; eslope_q <= 20'd0; erem_q <= 10'd0;
                    end else if (ez >= 8'd134) begin
                      euflow_q <= 1'b1; ek_q <= 8'd126; ey0_q <= 20'd0; eslope_q <= 20'd0; erem_q <= 10'd0;
                    end else begin
                      zq = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7) : ({8'd0, mz} >> (8'd134 - ez));
                      euflow_q <= (zq[23:16] >= 8'd126);
                      ek_q     <= zq[23:16];
                      ey0_q    <= lut_exp2_q19({1'b0, zq[15:10]});
                      eslope_q <= lut_exp2_q19({1'b0, zq[15:10]}) - lut_exp2_q19({1'b0, zq[15:10]} + 7'd1);
                      erem_q   <= zq[9:0];
                    end
                    state_q <= ST_EXP_LUT;
                  end
                end
                4'd2: begin
                  if (fp32_gt(FP32_SOFTPLUS_LO, ra_q)) begin
                    logic [7:0] ez; logic [23:0] mz; logic [31:0] zq;
                    ez = r0_q[30:23]; mz = {1'b1, r0_q[22:0]};
                    zq = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7) : ({8'd0, mz} >> (8'd134 - ez));
                    euflow_q <= (ez >= 8'd134) || (zq[23:16] >= 8'd126);
                    ek_q     <= zq[23:16];
                    ey0_q    <= lut_exp2_q19({1'b0, zq[15:10]});
                    eslope_q <= lut_exp2_q19({1'b0, zq[15:10]}) - lut_exp2_q19({1'b0, zq[15:10]} + 7'd1);
                    erem_q   <= zq[9:0];
                    pc_q     <= 4'd14; state_q <= ST_EXP_LUT;
                  end else begin
                    r1_q <= r0_q; add_v_q <= 1'b1; add_a_q <= FP32_TWO; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; // 2 + e
                  end
                end
                4'd3: begin // z = e / (2 + e)
                  logic [23:0] ma, mb;
                  ma = {1'b1, r1_q[22:0]}; mb = {1'b1, r0_q[22:0]};
                  if (r1_q[30:23] == 8'd0) begin r0_q <= FP32_ZERO; pc_q <= 4'd4; end
                  else begin
                    div_sgn_q  <= 1'b0;
                    div_rem_q  <= (ma < mb) ? {1'b0, ma, 1'b0} : {2'b00, ma};
                    div_exp_q  <= $signed({2'b00, r1_q[30:23]}) - $signed({2'b00, r0_q[30:23]}) + ((ma < mb) ? 10'sd126 : 10'sd127);
                    div_den_q  <= {2'b00, mb};
                    div_quot_q <= 26'd0; div_cnt_q <= 5'd26;
                    state_q    <= ST_DIV_STEP;
                  end
                end
                // ln(1+e) = 2*z*(1 + z^2*(1/3 + z^2/5))
                4'd4: begin r1_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r0_q; state_q <= ST_WAIT_MUL; end // r1=z, r0=z^2
                4'd5: begin r2_q <= r0_q; mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= FP32_ONE_FIFTH; state_q <= ST_WAIT_MUL; end
                4'd6: begin add_v_q <= 1'b1; add_a_q <= FP32_ONE_THIRD; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; end
                4'd7: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r2_q; state_q <= ST_WAIT_MUL; end
                4'd8: begin add_v_q <= 1'b1; add_a_q <= FP32_ONE; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; end
                4'd9: begin mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= r1_q; state_q <= ST_WAIT_MUL; end
                4'd10: begin
                  if (fp32_gt(ra_q, FP32_SOFTPLUS_HI)) begin
                    // Launch sqrt(r0_q)
                    logic [8:0] eu; logic [7:0] eout;
                    eu = {1'b0, r0_q[30:23]} - 9'd127;
                    eout = 8'd127 + (eu[8] ? {1'b1, eu[7:1]} : {1'b0, eu[7:1]});
                    sqr_exp_q  <= eout;
                    sqr_rad_q  <= eu[0] ? {1'b1, r0_q[22:0], 26'd0} : {1'b0, 1'b1, r0_q[22:0], 25'd0};
                    sqr_rem_q  <= 26'd0; sqr_root_q <= 25'd0; sqr_cnt_q <= 5'd24;
                    pc_q       <= 4'd14; state_q <= ST_SQR_STEP;
                  end else begin
                    // 2*z*poly
                    mul_v_q <= 1'b1; mul_a_q <= r0_q; mul_b_q <= FP32_TWO; state_q <= ST_WAIT_MUL;
                  end
                end
                4'd11: begin
                  if (ra_q[31]) begin pc_q <= 4'd12; end
                  else begin add_v_q <= 1'b1; add_a_q <= ra_q; add_b_q <= r0_q; state_q <= ST_WAIT_ADD; end
                end
                4'd12: begin
                  if (r0_q[30:23] == 8'd0 || r0_q[31]) begin
                    out_valid_q <= 1'b1; out_bf16_q <= 16'h0000; state_q <= ST_IDLE;
                  end else begin
                    logic signed [9:0] es; logic signed [9:0] eo;
                    es = $signed({2'b00, r0_q[30:23]}) - 10'sd127;
                    eo = 10'sd127 + (es >>> 1);
                    sqr_exp_q  <= eo[7:0];
                    sqr_rad_q  <= es[0] ? {1'b1, r0_q[22:0], 26'd0} : {1'b0, 1'b1, r0_q[22:0], 25'd0};
                    sqr_rem_q  <= 26'd0; sqr_root_q <= 25'd0; sqr_cnt_q <= 5'd24;
                    pc_q       <= 4'd14; state_q <= ST_SQR_STEP;
                  end
                end
                default: begin out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE; end
              endcase
            end

            // -----------------------------------------------------------------
            // ONLINE_SOFTMAX / default: exp(min(a - aux, 0))
            // -----------------------------------------------------------------
            default: begin
              case (pc_q)
                4'd0: begin add_v_q <= 1'b1; add_a_q <= ra_q; add_b_q <= {~raux_q[31], raux_q[30:0]}; state_q <= ST_WAIT_ADD; end
                4'd1: begin
                  if (!r0_q[31]) begin out_valid_q <= 1'b1; out_bf16_q <= 16'h3F80; state_q <= ST_IDLE; end
                  else begin mul_v_q <= 1'b1; mul_a_q <= {1'b0, r0_q[30:0]}; mul_b_q <= FP32_LOG2E; state_q <= ST_WAIT_MUL; end
                end
                4'd2: begin
                  logic [7:0] ez; logic [23:0] mz; logic [31:0] zq;
                  ez = r0_q[30:23]; mz = {1'b1, r0_q[22:0]};
                  zq = (ez >= 8'd127) ? (({8'd0, mz} << (ez - 8'd127)) >> 7) : ({8'd0, mz} >> (8'd134 - ez));
                  euflow_q <= (ez >= 8'd134) || (zq[23:16] >= 8'd126);
                  ek_q     <= zq[23:16];
                  ey0_q    <= lut_exp2_q19({1'b0, zq[15:10]});
                  eslope_q <= lut_exp2_q19({1'b0, zq[15:10]}) - lut_exp2_q19({1'b0, zq[15:10]} + 7'd1);
                  erem_q   <= zq[9:0];
                  state_q  <= ST_EXP_LUT;
                end
                default: begin out_valid_q <= 1'b1; out_bf16_q <= fp32_to_bf16_rne(r0_q); state_q <= ST_IDLE; end
              endcase
            end
          endcase
        end

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule : gc_vector_sfu
