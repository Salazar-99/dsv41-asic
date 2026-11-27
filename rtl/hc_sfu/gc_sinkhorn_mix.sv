// SPDX-License-Identifier: Apache-2.0
// gcore Iterative 4x4 Sinkhorn-Knopp Doubly-Stochastic Mixer (gc_sinkhorn_mix.sv)
// Synthesizable SV-2012 (no real, no combinational division).
// Exponentiates row-max-shifted FP32 logits into Q2.24 fixed-point via 64-entry LUT +
// quadratic interpolation, then executes SINKHORN_ITERS alternating row-sum and
// column-sum normalizations using LUT + 2-step Newton-Raphson reciprocals.

`include "gc_pkg.sv"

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

  localparam fp32_t       FP32_LOG2E   = 32'h3FB8AA3B; // log2(e) = 1.44269504
  localparam logic [25:0] Q24_ONE      = 26'h1000000; // 1.0 in Q2.24
  localparam logic [25:0] Q24_EPS      = 26'd16;      // ~9.5e-7 floor for strict positivity
  localparam logic [23:0] LN2_Q24      = 24'd11629080; // ln(2) * 2^24
  localparam logic [23:0] HLN2SQ_Q24   = 24'd4030332;  // (ln(2)^2 / 2) * 2^24
  localparam logic [24:0] Q23_TWO      = 25'h1000000; // 2.0 in Q2.23

  typedef enum logic [3:0] {
    S_IDLE    = 4'd0,
    S_EXP     = 4'd1,
    S_ROW_SUM = 4'd2,
    S_ROW_NR1 = 4'd3,
    S_ROW_NR2 = 4'd4,
    S_COL_SUM = 4'd5,
    S_COL_NR1 = 4'd6,
    S_COL_NR2 = 4'd7,
    S_PACK    = 4'd8,
    S_DONE    = 4'd9
  } sink_state_e;

  sink_state_e state_q;

  logic [31:0] logits_in_unp [0:3][0:3];
  logic [31:0] logits_q      [0:3][0:3];
  logic [25:0] mat_q         [0:3][0:3]; // Q2.24 unsigned entries in (0, 1.0]
  logic [31:0] out_q         [0:3][0:3];

  genvar gr, gc;
  generate
    for (gr = 0; gr < 4; gr = gr + 1) begin : gen_row
      for (gc = 0; gc < 4; gc = gc + 1) begin : gen_col
        assign logits_in_unp[gr][gc] = sink_logits_i[gr][gc];
        assign sink_mat_o[gr][gc]    = out_q[gr][gc];
      end
    end
  endgenerate

  logic [1:0]  rc_idx_q;
  logic [3:0]  iter_q;
  logic [23:0] nr_m_q;    // Normalized sum mantissa in Q1.23 [1.0, 2.0)
  logic [23:0] nr_r_q;    // Reciprocal estimate in Q1.23 (0.5, 1.0]
  logic [4:0]  nr_msb_q;  // MSB position of unnormalized sum (6..26)

  // ---------------------------------------------------------------------------
  // Pure Synthesizable Math Helpers (No real, no /)
  // ---------------------------------------------------------------------------

  // Order-preserving unsigned key for IEEE-754 FP32 comparison
  function automatic logic [31:0] fp32_sort_key(input logic [31:0] x);
    logic [31:0] clean;
    begin
      // Normalize -0.0 to +0.0
      clean = (x[30:0] == 31'd0) ? 32'd0 : x;
      fp32_sort_key = clean[31] ? ~clean : (clean | 32'h8000_0000);
    end
  endfunction

  function automatic logic fp32_gt(input logic [31:0] a, input logic [31:0] b);
    begin
      fp32_gt = (fp32_sort_key(a) > fp32_sort_key(b));
    end
  endfunction

  // Synthesizable IEEE-754 FP32 Add/Sub (RNE, flush subnormals to 0)
  function automatic logic [31:0] fp32_add(input logic [31:0] a, input logic [31:0] b);
    logic        sa, sb, s_big, s_sml, eff_sub;
    logic [7:0]  ea, eb, e_big, e_sml;
    logic [23:0] ma, mb, m_big, m_sml;
    logic [7:0]  ediff;
    logic [26:0] big_ext, sml_ext, sum_ext;
    logic [27:0] sum_add;
    logic        sticky;
    logic [23:0] shifted_lo;
    integer      lz, k;
    logic signed [9:0] e_res;
    logic [22:0] frac_res;
    logic        g_bit, r_bit, s_bit, round_up;
    logic [23:0] frac_inc;
    begin
      sa = a[31]; ea = a[30:23];
      sb = b[31]; eb = b[30:23];
      if (ea == 8'h00) begin
        fp32_add = (eb == 8'h00) ? 32'h0000_0000 : b;
      end else if (eb == 8'h00) begin
        fp32_add = a;
      end else begin
        ma = {1'b1, a[22:0]};
        mb = {1'b1, b[22:0]};
        if ({ea, ma} >= {eb, mb}) begin
          s_big = sa; e_big = ea; m_big = ma;
          s_sml = sb; e_sml = eb; m_sml = mb;
        end else begin
          s_big = sb; e_big = eb; m_big = mb;
          s_sml = sa; e_sml = ea; m_sml = ma;
        end

        ediff   = e_big - e_sml;
        eff_sub = (s_big != s_sml);

        if (ediff >= 8'd27) begin
          fp32_add = {s_big, e_big, m_big[22:0]};
        end else begin
          big_ext = {m_big, 3'b000};
          // Compute shifted smaller operand with sticky bit
          if (ediff == 8'd0) begin
            sml_ext = {m_sml, 3'b000};
          end else begin
            sticky = 1'b0;
            for (k = 0; k < 27; k = k + 1) begin
              if (k < ediff) begin
                if (k < 24 && m_sml[k]) sticky = 1'b1;
              end
            end
            shifted_lo = m_sml >> ediff;
            if (ediff <= 8'd3) begin
              sml_ext = ({m_sml, 3'b000} >> ediff) | {26'd0, sticky};
            end else begin
              sml_ext = ({m_sml, 3'b000} >> ediff) | {26'd0, sticky};
            end
          end

          if (!eff_sub) begin
            sum_add = {1'b0, big_ext} + {1'b0, sml_ext};
            if (sum_add[27]) begin
              e_res    = $signed({2'b00, e_big}) + 10'sd1;
              frac_res = sum_add[26:4];
              g_bit    = sum_add[3];
              r_bit    = sum_add[2];
              s_bit    = sum_add[1] | sum_add[0];
            end else begin
              e_res    = $signed({2'b00, e_big});
              frac_res = sum_add[25:3];
              g_bit    = sum_add[2];
              r_bit    = sum_add[1];
              s_bit    = sum_add[0];
            end
            round_up = g_bit && (r_bit || s_bit || frac_res[0]);
            frac_inc = {1'b0, frac_res} + {23'd0, round_up};
            if (frac_inc[23]) begin
              e_res    = e_res + 10'sd1;
              frac_res = 23'd0;
            end else begin
              frac_res = frac_inc[22:0];
            end
            if (e_res >= 10'sd255) begin
              fp32_add = {s_big, 8'hFE, 23'h7FFFFF};
            end else begin
              fp32_add = {s_big, e_res[7:0], frac_res};
            end
          end else begin
            sum_ext = big_ext - sml_ext;
            if (sum_ext == 27'd0) begin
              fp32_add = 32'h0000_0000;
            end else begin
              lz = 26;
              for (k = 0; k < 27; k = k + 1) begin
                if (sum_ext[k]) lz = 26 - k;
              end
              sum_ext  = sum_ext << lz;
              e_res    = $signed({2'b00, e_big}) - $signed(lz);
              frac_res = sum_ext[25:3];
              g_bit    = sum_ext[2];
              r_bit    = sum_ext[1];
              s_bit    = sum_ext[0];
              round_up = g_bit && (r_bit || s_bit || frac_res[0]);
              frac_inc = {1'b0, frac_res} + {23'd0, round_up};
              if (frac_inc[23]) begin
                e_res    = e_res + 10'sd1;
                frac_res = 23'd0;
              end else begin
                frac_res = frac_inc[22:0];
              end
              if (e_res <= 10'sd0) begin
                fp32_add = 32'h0000_0000;
              end else if (e_res >= 10'sd255) begin
                fp32_add = {s_big, 8'hFE, 23'h7FFFFF};
              end else begin
                fp32_add = {s_big, e_res[7:0], frac_res};
              end
            end
          end
        end
      end
    end
  endfunction

  function automatic logic [31:0] fp32_sub(input logic [31:0] a, input logic [31:0] b);
    begin
      fp32_sub = fp32_add(a, {~b[31], b[30:0]});
    end
  endfunction

  function automatic logic [31:0] fp32_mul(input logic [31:0] a, input logic [31:0] b);
    logic        s_out;
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb;
    logic [47:0] prod;
    logic signed [9:0] e_res;
    logic [22:0] frac_res;
    logic        g_bit, r_bit, s_bit, round_up;
    logic [23:0] frac_inc;
    begin
      s_out = a[31] ^ b[31];
      ea    = a[30:23];
      eb    = b[30:23];
      if (ea == 8'h00 || eb == 8'h00) begin
        fp32_mul = 32'h0000_0000;
      end else begin
        ma   = {1'b1, a[22:0]};
        mb   = {1'b1, b[22:0]};
        prod = ma * mb;
        if (prod[47]) begin
          e_res    = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd126;
          frac_res = prod[46:24];
          g_bit    = prod[23];
          r_bit    = prod[22];
          s_bit    = |prod[21:0];
        end else begin
          e_res    = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;
          frac_res = prod[45:23];
          g_bit    = prod[22];
          r_bit    = prod[21];
          s_bit    = |prod[20:0];
        end
        round_up = g_bit && (r_bit || s_bit || frac_res[0]);
        frac_inc = {1'b0, frac_res} + {23'd0, round_up};
        if (frac_inc[23]) begin
          e_res    = e_res + 10'sd1;
          frac_res = 23'd0;
        end else begin
          frac_res = frac_inc[22:0];
        end
        if (e_res <= 10'sd0) begin
          fp32_mul = 32'h0000_0000;
        end else if (e_res >= 10'sd255) begin
          fp32_mul = {s_out, 8'hFE, 23'h7FFFFF};
        end else begin
          fp32_mul = {s_out, e_res[7:0], frac_res};
        end
      end
    end
  endfunction

  // 64-entry LUT: round(2^(-i/64) * 2^23)
  function automatic logic [23:0] lut_exp2_q23(input logic [5:0] idx);
    begin
      case (idx)
        6'd0:  lut_exp2_q23 = 24'd8388608; 6'd1:  lut_exp2_q23 = 24'd8298246;
        6'd2:  lut_exp2_q23 = 24'd8208857; 6'd3:  lut_exp2_q23 = 24'd8120432;
        6'd4:  lut_exp2_q23 = 24'd8032959; 6'd5:  lut_exp2_q23 = 24'd7946428;
        6'd6:  lut_exp2_q23 = 24'd7860829; 6'd7:  lut_exp2_q23 = 24'd7776152;
        6'd8:  lut_exp2_q23 = 24'd7692387; 6'd9:  lut_exp2_q23 = 24'd7609525;
        6'd10: lut_exp2_q23 = 24'd7527555; 6'd11: lut_exp2_q23 = 24'd7446469;
        6'd12: lut_exp2_q23 = 24'd7366255; 6'd13: lut_exp2_q23 = 24'd7286906;
        6'd14: lut_exp2_q23 = 24'd7208412; 6'd15: lut_exp2_q23 = 24'd7130763;
        6'd16: lut_exp2_q23 = 24'd7053950; 6'd17: lut_exp2_q23 = 24'd6977965;
        6'd18: lut_exp2_q23 = 24'd6902799; 6'd19: lut_exp2_q23 = 24'd6828442;
        6'd20: lut_exp2_q23 = 24'd6754886; 6'd21: lut_exp2_q23 = 24'd6682122;
        6'd22: lut_exp2_q23 = 24'd6610143; 6'd23: lut_exp2_q23 = 24'd6538938;
        6'd24: lut_exp2_q23 = 24'd6468501; 6'd25: lut_exp2_q23 = 24'd6398822;
        6'd26: lut_exp2_q23 = 24'd6329894; 6'd27: lut_exp2_q23 = 24'd6261709;
        6'd28: lut_exp2_q23 = 24'd6194258; 6'd29: lut_exp2_q23 = 24'd6127533;
        6'd30: lut_exp2_q23 = 24'd6061528; 6'd31: lut_exp2_q23 = 24'd5996233;
        6'd32: lut_exp2_q23 = 24'd5931642; 6'd33: lut_exp2_q23 = 24'd5867746;
        6'd34: lut_exp2_q23 = 24'd5804539; 6'd35: lut_exp2_q23 = 24'd5742012;
        6'd36: lut_exp2_q23 = 24'd5680159; 6'd37: lut_exp2_q23 = 24'd5618973;
        6'd38: lut_exp2_q23 = 24'd5558445; 6'd39: lut_exp2_q23 = 24'd5498570;
        6'd40: lut_exp2_q23 = 24'd5439339; 6'd41: lut_exp2_q23 = 24'd5380747;
        6'd42: lut_exp2_q23 = 24'd5322786; 6'd43: lut_exp2_q23 = 24'd5265449;
        6'd44: lut_exp2_q23 = 24'd5208729; 6'd45: lut_exp2_q23 = 24'd5152621;
        6'd46: lut_exp2_q23 = 24'd5097117; 6'd47: lut_exp2_q23 = 24'd5042211;
        6'd48: lut_exp2_q23 = 24'd4987896; 6'd49: lut_exp2_q23 = 24'd4934167;
        6'd50: lut_exp2_q23 = 24'd4881016; 6'd51: lut_exp2_q23 = 24'd4828438;
        6'd52: lut_exp2_q23 = 24'd4776426; 6'd53: lut_exp2_q23 = 24'd4724974;
        6'd54: lut_exp2_q23 = 24'd4674077; 6'd55: lut_exp2_q23 = 24'd4623728;
        6'd56: lut_exp2_q23 = 24'd4573921; 6'd57: lut_exp2_q23 = 24'd4524651;
        6'd58: lut_exp2_q23 = 24'd4475911; 6'd59: lut_exp2_q23 = 24'd4427697;
        6'd60: lut_exp2_q23 = 24'd4380002; 6'd61: lut_exp2_q23 = 24'd4332820;
        6'd62: lut_exp2_q23 = 24'd4286147; 6'd63: lut_exp2_q23 = 24'd4239977;
        default: lut_exp2_q23 = 24'd8388608;
      endcase
    end
  endfunction

  // 64-entry LUT: round(1/(1 + (i+0.5)/64) * 2^23)
  function automatic logic [23:0] lut_rcp_q23(input logic [5:0] idx);
    begin
      case (idx)
        6'd0:  lut_rcp_q23 = 24'd8323580; 6'd1:  lut_rcp_q23 = 24'd8196502;
        6'd2:  lut_rcp_q23 = 24'd8073247; 6'd3:  lut_rcp_q23 = 24'd7953643;
        6'd4:  lut_rcp_q23 = 24'd7837532; 6'd5:  lut_rcp_q23 = 24'd7724761;
        6'd6:  lut_rcp_q23 = 24'd7615190; 6'd7:  lut_rcp_q23 = 24'd7508684;
        6'd8:  lut_rcp_q23 = 24'd7405116; 6'd9:  lut_rcp_q23 = 24'd7304366;
        6'd10: lut_rcp_q23 = 24'd7206321; 6'd11: lut_rcp_q23 = 24'd7110873;
        6'd12: lut_rcp_q23 = 24'd7017920; 6'd13: lut_rcp_q23 = 24'd6927367;
        6'd14: lut_rcp_q23 = 24'd6839120; 6'd15: lut_rcp_q23 = 24'd6753093;
        6'd16: lut_rcp_q23 = 24'd6669204; 6'd17: lut_rcp_q23 = 24'd6587373;
        6'd18: lut_rcp_q23 = 24'd6507526; 6'd19: lut_rcp_q23 = 24'd6429592;
        6'd20: lut_rcp_q23 = 24'd6353502; 6'd21: lut_rcp_q23 = 24'd6279192;
        6'd22: lut_rcp_q23 = 24'd6206600; 6'd23: lut_rcp_q23 = 24'd6135668;
        6'd24: lut_rcp_q23 = 24'd6066338; 6'd25: lut_rcp_q23 = 24'd5998558;
        6'd26: lut_rcp_q23 = 24'd5932275; 6'd27: lut_rcp_q23 = 24'd5867442;
        6'd28: lut_rcp_q23 = 24'd5804010; 6'd29: lut_rcp_q23 = 24'd5741935;
        6'd30: lut_rcp_q23 = 24'd5681174; 6'd31: lut_rcp_q23 = 24'd5621685;
        6'd32: lut_rcp_q23 = 24'd5563429; 6'd33: lut_rcp_q23 = 24'd5506368;
        6'd34: lut_rcp_q23 = 24'd5450466; 6'd35: lut_rcp_q23 = 24'd5395688;
        6'd36: lut_rcp_q23 = 24'd5341999; 6'd37: lut_rcp_q23 = 24'd5289369;
        6'd38: lut_rcp_q23 = 24'd5237765; 6'd39: lut_rcp_q23 = 24'd5187159;
        6'd40: lut_rcp_q23 = 24'd5137521; 6'd41: lut_rcp_q23 = 24'd5088824;
        6'd42: lut_rcp_q23 = 24'd5041041; 6'd43: lut_rcp_q23 = 24'd4994148;
        6'd44: lut_rcp_q23 = 24'd4948119; 6'd45: lut_rcp_q23 = 24'd4902931;
        6'd46: lut_rcp_q23 = 24'd4858560; 6'd47: lut_rcp_q23 = 24'd4814986;
        6'd48: lut_rcp_q23 = 24'd4772186; 6'd49: lut_rcp_q23 = 24'd4730140;
        6'd50: lut_rcp_q23 = 24'd4688829; 6'd51: lut_rcp_q23 = 24'd4648233;
        6'd52: lut_rcp_q23 = 24'd4608334; 6'd53: lut_rcp_q23 = 24'd4569114;
        6'd54: lut_rcp_q23 = 24'd4530556; 6'd55: lut_rcp_q23 = 24'd4492644;
        6'd56: lut_rcp_q23 = 24'd4455360; 6'd57: lut_rcp_q23 = 24'd4418691;
        6'd58: lut_rcp_q23 = 24'd4382620; 6'd59: lut_rcp_q23 = 24'd4347133;
        6'd60: lut_rcp_q23 = 24'd4312216; 6'd61: lut_rcp_q23 = 24'd4277856;
        6'd62: lut_rcp_q23 = 24'd4244039; 6'd63: lut_rcp_q23 = 24'd4210752;
        default: lut_rcp_q23 = 24'd8323580;
      endcase
    end
  endfunction

  // Compute exp(d) in Q2.24 unsigned fixed-point for d <= 0.0 (floor = Q24_EPS)
  function automatic logic [25:0] exp_neg_fp32_to_q24(input logic [31:0] d_f32);
    logic [31:0] u_f32, y_f32;
    logic [7:0]  ey;
    logic [23:0] my, f_q24;
    logic [47:0] wide;
    logic [7:0]  k_int;
    logic [5:0]  idx;
    logic [17:0] d_lo;
    logic [47:0] prod1, prod2, prod3, prod4;
    logic [24:0] poly_q24;
    logic [25:0] val_q24;
    begin
      if (!d_f32[31] || (d_f32[30:23] == 8'h00)) begin
        // d >= 0 -> exp(0) = 1.0
        exp_neg_fp32_to_q24 = Q24_ONE;
      end else begin
        u_f32 = {1'b0, d_f32[30:0]}; // |d| > 0
        y_f32 = fp32_mul(u_f32, FP32_LOG2E);
        ey    = y_f32[30:23];
        my    = {1'b1, y_f32[22:0]};
        if (ey == 8'h00) begin
          exp_neg_fp32_to_q24 = Q24_ONE;
        end else if (ey >= 8'd132) begin
          // y >= 32 -> 2^-y < 2^-32, clamp to epsilon
          exp_neg_fp32_to_q24 = Q24_EPS;
        end else begin
          if (ey < 8'd127) begin
            k_int = 8'd0;
            if ((8'd126 - ey) >= 8'd24) begin
              f_q24 = 24'd0;
            end else begin
              f_q24 = my >> (8'd126 - ey);
            end
          end else begin
            wide  = {24'd0, my} << (ey - 8'd126);
            k_int = wide[31:24];
            f_q24 = wide[23:0];
          end

          if (k_int >= 8'd24) begin
            exp_neg_fp32_to_q24 = Q24_EPS;
          end else begin
            idx      = f_q24[23:18];
            d_lo     = f_q24[17:0];
            prod1    = {30'd0, d_lo} * {24'd0, LN2_Q24};
            prod2    = {30'd0, d_lo} * {30'd0, d_lo};
            prod3    = {24'd0, prod2[47:24]} * {24'd0, HLN2SQ_Q24};
            poly_q24 = 25'd16777216 - prod1[47:24] + prod3[47:24];
            prod4    = {24'd0, lut_exp2_q23(idx)} * {23'd0, poly_q24};
            // prod4 >> 24 is in Q1.23; multiply by 2 (shift left 1) for Q2.24, then >> k_int
            val_q24  = {1'b0, prod4[47:24], 1'b0} >> k_int;
            exp_neg_fp32_to_q24 = (val_q24 < Q24_EPS) ? Q24_EPS :
                                  (val_q24 > Q24_ONE) ? Q24_ONE : val_q24;
          end
        end
      end
    end
  endfunction

  // One Newton-Raphson reciprocal iteration in Q1.23: r_next = r * (2 - m * r)
  function automatic logic [23:0] nr_step_q23(input logic [23:0] m_q23, input logic [23:0] r_q23);
    logic [47:0] mr, r_new;
    logic [24:0] two_minus_mr;
    begin
      mr           = {24'd0, m_q23} * {24'd0, r_q23};
      two_minus_mr = Q23_TWO - mr[47:23];
      r_new        = {24'd0, r_q23} * {23'd0, two_minus_mr};
      nr_step_q23  = r_new[46:23];
    end
  endfunction

  // Scale a Q2.24 entry by reciprocal (r_q23 / 2^(msb - 1)) with rounding & clamp
  function automatic logic [25:0] scale_q24(
    input logic [25:0] val_q24,
    input logic [23:0] r_q23,
    input logic [4:0]  sum_msb
  );
    logic [51:0] prod, rounded;
    logic [4:0]  sh;
    logic [51:0] shifted;
    begin
      prod = {26'd0, val_q24} * {28'd0, r_q23};
      sh   = (sum_msb > 5'd1) ? (sum_msb - 5'd1) : 5'd0;
      if (sh > 5'd0) begin
        rounded = prod + (52'd1 << (sh - 5'd1));
        shifted = rounded >> sh;
      end else begin
        shifted = prod;
      end
      if (shifted > {26'd0, Q24_ONE}) begin
        scale_q24 = Q24_ONE;
      end else if (shifted < {26'd0, Q24_EPS}) begin
        scale_q24 = Q24_EPS;
      end else begin
        scale_q24 = shifted[25:0];
      end
    end
  endfunction

  // Exact conversion from Q2.24 unsigned to IEEE-754 FP32
  function automatic logic [31:0] q24_to_fp32(input logic [25:0] v);
    integer      msb, k;
    logic [7:0]  exp_out;
    logic [22:0] mant_out;
    logic [25:0] sh_val;
    begin
      if (v == 26'd0) begin
        q24_to_fp32 = 32'h0000_0000;
      end else begin
        msb = 0;
        for (k = 0; k < 26; k = k + 1) begin
          if (v[k]) msb = k;
        end
        exp_out = 8'd103 + msb[7:0]; // 127 + msb - 24
        if (msb <= 23) begin
          sh_val   = v << (23 - msb);
          mant_out = sh_val[22:0];
        end else begin
          sh_val   = v >> (msb - 23);
          mant_out = sh_val[22:0];
        end
        q24_to_fp32 = {1'b0, exp_out, mant_out};
      end
    end
  endfunction

  // ---------------------------------------------------------------------------
  // Combinational Row/Col Helpers for Active FSM State
  // ---------------------------------------------------------------------------
  logic [31:0] row_max_f32;
  logic [25:0] exp_row_q24 [0:3];
  logic [27:0] cur_sum_q24;
  logic [4:0]  cur_sum_msb;
  logic [23:0] cur_sum_norm;
  logic [23:0] nr1_next_r;
  logic [23:0] nr2_next_r;

  logic [31:0] m01_c, m23_c;
  integer      c_comb, b_comb;

  always @(*) begin : sinkhorn_comb
    // Row max & exp for S_EXP
    m01_c = fp32_gt(logits_q[rc_idx_q][0], logits_q[rc_idx_q][1]) ? logits_q[rc_idx_q][0] : logits_q[rc_idx_q][1];
    m23_c = fp32_gt(logits_q[rc_idx_q][2], logits_q[rc_idx_q][3]) ? logits_q[rc_idx_q][2] : logits_q[rc_idx_q][3];
    row_max_f32 = fp32_gt(m01_c, m23_c) ? m01_c : m23_c;
    for (c_comb = 0; c_comb < 4; c_comb = c_comb + 1) begin
      exp_row_q24[c_comb] = exp_neg_fp32_to_q24(fp32_sub(logits_q[rc_idx_q][c_comb], row_max_f32));
    end

    // Row or column sum for S_ROW_SUM / S_COL_SUM
    if (state_q == S_ROW_SUM) begin
      cur_sum_q24 = {2'b00, mat_q[rc_idx_q][0]} + {2'b00, mat_q[rc_idx_q][1]} +
                    {2'b00, mat_q[rc_idx_q][2]} + {2'b00, mat_q[rc_idx_q][3]};
    end else begin
      cur_sum_q24 = {2'b00, mat_q[0][rc_idx_q]} + {2'b00, mat_q[1][rc_idx_q]} +
                    {2'b00, mat_q[2][rc_idx_q]} + {2'b00, mat_q[3][rc_idx_q]};
    end

    // Ensure non-zero sum
    if (cur_sum_q24 < 28'd64) begin
      cur_sum_q24 = 28'd64;
    end

    cur_sum_msb = 5'd6;
    for (b_comb = 0; b_comb < 28; b_comb = b_comb + 1) begin
      if (cur_sum_q24[b_comb]) cur_sum_msb = b_comb[4:0];
    end

    if (cur_sum_msb >= 5'd23) begin
      cur_sum_norm = cur_sum_q24 >> (cur_sum_msb - 5'd23);
    end else begin
      cur_sum_norm = cur_sum_q24 << (5'd23 - cur_sum_msb);
    end

    nr1_next_r = nr_step_q23(nr_m_q, nr_r_q);
    nr2_next_r = nr_step_q23(nr_m_q, nr_r_q);
  end

  // ---------------------------------------------------------------------------
  // Sequential FSM
  // ---------------------------------------------------------------------------
  integer r_i, c_i;

  always_ff @(posedge clk or negedge rst_n) begin : sinkhorn_fsm
    if (!rst_n) begin
      state_q          <= S_IDLE;
      rc_idx_q         <= 2'd0;
      iter_q           <= 4'd0;
      nr_m_q           <= 24'd0;
      nr_r_q           <= 24'd0;
      nr_msb_q         <= 5'd0;
      sink_out_valid_o <= 1'b0;
      for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
        for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
          logits_q[r_i][c_i] <= 32'd0;
          mat_q[r_i][c_i]    <= 26'd0;
          out_q[r_i][c_i]    <= 32'd0;
        end
      end
    end else begin
      sink_out_valid_o <= 1'b0;

      case (state_q)
        S_IDLE: begin
          if (sink_valid_i) begin
            for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
              for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
                logits_q[r_i][c_i] <= logits_in_unp[r_i][c_i];
              end
            end
            rc_idx_q <= 2'd0;
            iter_q   <= 4'd0;
            state_q  <= S_EXP;
          end
        end

        S_EXP: begin
          for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
            mat_q[rc_idx_q][c_i] <= exp_row_q24[c_i];
          end
          if (rc_idx_q == 2'd3) begin
            rc_idx_q <= 2'd0;
            state_q  <= S_ROW_SUM;
          end else begin
            rc_idx_q <= rc_idx_q + 2'd1;
          end
        end

        S_ROW_SUM: begin
          nr_m_q   <= cur_sum_norm;
          nr_r_q   <= lut_rcp_q23(cur_sum_norm[22:17]);
          nr_msb_q <= cur_sum_msb;
          state_q  <= S_ROW_NR1;
        end

        S_ROW_NR1: begin
          nr_r_q  <= nr1_next_r;
          state_q <= S_ROW_NR2;
        end

        S_ROW_NR2: begin
          for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
            mat_q[rc_idx_q][c_i] <= scale_q24(mat_q[rc_idx_q][c_i], nr2_next_r, nr_msb_q);
          end
          if (rc_idx_q == 2'd3) begin
            rc_idx_q <= 2'd0;
            state_q  <= S_COL_SUM;
          end else begin
            rc_idx_q <= rc_idx_q + 2'd1;
            state_q  <= S_ROW_SUM;
          end
        end

        S_COL_SUM: begin
          nr_m_q   <= cur_sum_norm;
          nr_r_q   <= lut_rcp_q23(cur_sum_norm[22:17]);
          nr_msb_q <= cur_sum_msb;
          state_q  <= S_COL_NR1;
        end

        S_COL_NR1: begin
          nr_r_q  <= nr1_next_r;
          state_q <= S_COL_NR2;
        end

        S_COL_NR2: begin
          for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
            mat_q[r_i][rc_idx_q] <= scale_q24(mat_q[r_i][rc_idx_q], nr2_next_r, nr_msb_q);
          end
          if (rc_idx_q == 2'd3) begin
            rc_idx_q <= 2'd0;
            if ({28'd0, iter_q} + 32'd1 >= SINKHORN_ITERS) begin
              state_q <= S_PACK;
            end else begin
              iter_q  <= iter_q + 4'd1;
              state_q <= S_ROW_SUM;
            end
          end else begin
            rc_idx_q <= rc_idx_q + 2'd1;
            state_q  <= S_COL_SUM;
          end
        end

        S_PACK: begin
          for (c_i = 0; c_i < 4; c_i = c_i + 1) begin
            out_q[rc_idx_q][c_i] <= q24_to_fp32(mat_q[rc_idx_q][c_i]);
          end
          if (rc_idx_q == 2'd3) begin
            rc_idx_q <= 2'd0;
            state_q  <= S_DONE;
          end else begin
            rc_idx_q <= rc_idx_q + 2'd1;
          end
        end

        S_DONE: begin
          sink_out_valid_o <= 1'b1;
          state_q          <= S_IDLE;
        end

        default: begin
          state_q <= S_IDLE;
        end
      endcase
    end
  end

  assign sink_ready_o = (state_q == S_IDLE);

endmodule : gc_sinkhorn_mix
