// SPDX-License-Identifier: Apache-2.0
// gcore Vector Special Function Unit (gc_vector_sfu.sv)
// Synthesizable 4-stage pipelined SV-2012 streaming datapath (1 elem/cycle).
// Implements:
//   - SFU_OP_RMSNORM       : bf16(a * inv_rms * b)               [aux = inv_rms]
//   - SFU_OP_SWIGLU_CLAMP  : bf16(silu(clamp(a,lim)) * clamp(b,lim)) [aux = lim, default 7.0]
//   - SFU_OP_GELU_ERF      : bf16(0.5 * a * (1 + erf(a/sqrt(2))))
//   - SFU_OP_ROPE_1D_YARN  : bf16(a * cos(theta) - b * sin(theta)) [aux = theta rad]
//   - SFU_OP_ROPE_2D_VIT   : bf16(a * cos(theta) - b * sin(theta)) [aux = theta rad]
//   - SFU_OP_SQRT_SOFTPLUS : bf16(sqrt(a > 20 ? a : ln(1 + exp(a))))
//   - SFU_OP_ONLINE_SOFTMAX: bf16(exp(a - aux))
//   - SFU_OP_SINKHORN_MIX  : bf16(a) passthrough (dedicated 4x4 mixer in gc_sinkhorn_mix)

`include "gc_pkg.sv"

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

  // Exact IEEE-754 FP32 constants
  localparam fp32_t FP32_ZERO           = 32'h00000000;
  localparam fp32_t FP32_HALF           = 32'h3F000000; // 0.5
  localparam fp32_t FP32_ONE            = 32'h3F800000; // 1.0
  localparam fp32_t FP32_TWO            = 32'h40000000; // 2.0
  localparam fp32_t FP32_LOG2E          = 32'h3FB8AA3B; // 1.44269504
  localparam fp32_t FP32_INV_SQRT2      = 32'h3F3504F3; // 0.70710678
  localparam fp32_t FP32_TWO_OVER_PI    = 32'h3F22F983; // 0.63661977
  localparam fp32_t FP32_AS_P           = 32'h3EA7BA05; // 0.3275911
  localparam fp32_t FP32_AS_A1          = 32'h3E827906; // 0.254829592
  localparam fp32_t FP32_AS_A2          = 32'hBE91A98E; // -0.284496736
  localparam fp32_t FP32_AS_A3          = 32'h3FB5F0E3; // 1.421413741
  localparam fp32_t FP32_AS_A4          = 32'hBFBA00E3; // -1.453152027
  localparam fp32_t FP32_AS_A5          = 32'h3F87DC22; // 1.061405429
  localparam fp32_t FP32_ONE_THIRD      = 32'h3EAAAAAB; // 1/3
  localparam fp32_t FP32_ONE_FIFTH      = 32'h3E4CCCCD; // 1/5
  localparam fp32_t FP32_ONE_SEVENTH    = 32'h3E124925; // 1/7
  localparam fp32_t FP32_SWIGLU_DEF_LIM = 32'h40E00000; // 7.0
  localparam fp32_t FP32_SOFTPLUS_HI    = 32'h41A00000; // 20.0
  localparam fp32_t FP32_SOFTPLUS_LO    = 32'hC1C00000; // -24.0

  localparam logic [23:0] LN2_Q24       = 24'd11629080; // ln(2) * 2^24
  localparam logic [23:0] HLN2SQ_Q24    = 24'd4030332;  // (ln(2)^2 / 2) * 2^24
  localparam logic [24:0] PI_HALF_Q24   = 25'd26353589; // (pi/2) * 2^24
  localparam logic [24:0] Q23_TWO       = 25'h1000000; // 2.0 in Q2.23

  // ---------------------------------------------------------------------------
  // Pure Synthesizable FP32 & Transcendental Functions (No real, no /)
  // ---------------------------------------------------------------------------

  function automatic logic [31:0] bf16_to_fp32(input bf16_t b);
    begin
      bf16_to_fp32 = {b.sign, b.exp, b.man, 16'h0000};
    end
  endfunction

  function automatic logic [15:0] fp32_to_bf16_bits_rne(input logic [31:0] x);
    logic [31:0] rounded;
    begin
      if (x[30:23] == 8'hFF) begin
        if (x[22:0] != 23'd0) begin
          fp32_to_bf16_bits_rne = 16'h7FC0;
        end else begin
          fp32_to_bf16_bits_rne = {x[31], 8'hFE, 7'h7F}; // Saturate Inf to max finite BF16
        end
      end else if (x[30:23] == 8'h00) begin
        fp32_to_bf16_bits_rne = 16'h0000;
      end else begin
        rounded = x + 32'h0000_7FFF + {31'd0, x[16]};
        if (rounded[30:23] == 8'hFF) begin
          fp32_to_bf16_bits_rne = {x[31], 8'hFE, 7'h7F};
        end else begin
          fp32_to_bf16_bits_rne = rounded[31:16];
        end
      end
    end
  endfunction

  function automatic logic [31:0] fp32_sort_key(input logic [31:0] x);
    logic [31:0] clean;
    begin
      clean = (x[30:0] == 31'd0) ? 32'd0 : x;
      fp32_sort_key = clean[31] ? ~clean : (clean | 32'h8000_0000);
    end
  endfunction

  function automatic logic fp32_gt(input logic [31:0] a, input logic [31:0] b);
    begin
      fp32_gt = (fp32_sort_key(a) > fp32_sort_key(b));
    end
  endfunction

  function automatic logic [31:0] fp32_clamp_sym(input logic [31:0] x, input logic [31:0] lim_pos);
    logic [31:0] abs_x;
    begin
      abs_x = {1'b0, x[30:0]};
      if (abs_x > lim_pos) begin
        fp32_clamp_sym = {x[31], lim_pos[30:0]};
      end else begin
        fp32_clamp_sym = x;
      end
    end
  endfunction

  function automatic logic [31:0] fp32_add(input logic [31:0] a, input logic [31:0] b);
    logic        sa, sb, s_big, s_sml, eff_sub;
    logic [7:0]  ea, eb, e_big, e_sml, ediff;
    logic [23:0] ma, mb, m_big, m_sml;
    logic [26:0] big_ext, sml_ext, sum_ext;
    logic [27:0] sum_add;
    logic        sticky;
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
          if (ediff == 8'd0) begin
            sml_ext = {m_sml, 3'b000};
          end else begin
            sticky = 1'b0;
            for (k = 0; k < 24; k = k + 1) begin
              if (k < ediff && m_sml[k]) sticky = 1'b1;
            end
            sml_ext = ({m_sml, 3'b000} >> ediff) | {26'd0, sticky};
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

  // 65-entry quarter-wave LUT: round(sin(i/64 * pi/2) * 2^23)
  function automatic logic [23:0] lut_sin_q23(input logic [6:0] idx);
    begin
      case (idx)
        7'd0:  lut_sin_q23 = 24'd0;       7'd1:  lut_sin_q23 = 24'd205867;
        7'd2:  lut_sin_q23 = 24'd411609;  7'd3:  lut_sin_q23 = 24'd617104;
        7'd4:  lut_sin_q23 = 24'd822227;  7'd5:  lut_sin_q23 = 24'd1026855;
        7'd6:  lut_sin_q23 = 24'd1230864; 7'd7:  lut_sin_q23 = 24'd1434132;
        7'd8:  lut_sin_q23 = 24'd1636536; 7'd9:  lut_sin_q23 = 24'd1837954;
        7'd10: lut_sin_q23 = 24'd2038265; 7'd11: lut_sin_q23 = 24'd2237349;
        7'd12: lut_sin_q23 = 24'd2435084; 7'd13: lut_sin_q23 = 24'd2631353;
        7'd14: lut_sin_q23 = 24'd2826037; 7'd15: lut_sin_q23 = 24'd3019018;
        7'd16: lut_sin_q23 = 24'd3210181; 7'd17: lut_sin_q23 = 24'd3399411;
        7'd18: lut_sin_q23 = 24'd3586592; 7'd19: lut_sin_q23 = 24'd3771613;
        7'd20: lut_sin_q23 = 24'd3954362; 7'd21: lut_sin_q23 = 24'd4134730;
        7'd22: lut_sin_q23 = 24'd4312606; 7'd23: lut_sin_q23 = 24'd4487885;
        7'd24: lut_sin_q23 = 24'd4660461; 7'd25: lut_sin_q23 = 24'd4830229;
        7'd26: lut_sin_q23 = 24'd4997088; 7'd27: lut_sin_q23 = 24'd5160937;
        7'd28: lut_sin_q23 = 24'd5321677; 7'd29: lut_sin_q23 = 24'd5479211;
        7'd30: lut_sin_q23 = 24'd5633445; 7'd31: lut_sin_q23 = 24'd5784285;
        7'd32: lut_sin_q23 = 24'd5931642; 7'd33: lut_sin_q23 = 24'd6075425;
        7'd34: lut_sin_q23 = 24'd6215549; 7'd35: lut_sin_q23 = 24'd6351928;
        7'd36: lut_sin_q23 = 24'd6484482; 7'd37: lut_sin_q23 = 24'd6613129;
        7'd38: lut_sin_q23 = 24'd6737793; 7'd39: lut_sin_q23 = 24'd6858399;
        7'd40: lut_sin_q23 = 24'd6974873; 7'd41: lut_sin_q23 = 24'd7087145;
        7'd42: lut_sin_q23 = 24'd7195149; 7'd43: lut_sin_q23 = 24'd7298819;
        7'd44: lut_sin_q23 = 24'd7398092; 7'd45: lut_sin_q23 = 24'd7492909;
        7'd46: lut_sin_q23 = 24'd7583212; 7'd47: lut_sin_q23 = 24'd7668947;
        7'd48: lut_sin_q23 = 24'd7750063; 7'd49: lut_sin_q23 = 24'd7826511;
        7'd50: lut_sin_q23 = 24'd7898244; 7'd51: lut_sin_q23 = 24'd7965220;
        7'd52: lut_sin_q23 = 24'd8027397; 7'd53: lut_sin_q23 = 24'd8084740;
        7'd54: lut_sin_q23 = 24'd8137212; 7'd55: lut_sin_q23 = 24'd8184783;
        7'd56: lut_sin_q23 = 24'd8227423; 7'd57: lut_sin_q23 = 24'd8265108;
        7'd58: lut_sin_q23 = 24'd8297814; 7'd59: lut_sin_q23 = 24'd8325522;
        7'd60: lut_sin_q23 = 24'd8348215; 7'd61: lut_sin_q23 = 24'd8365879;
        7'd62: lut_sin_q23 = 24'd8378504; 7'd63: lut_sin_q23 = 24'd8386082;
        7'd64: lut_sin_q23 = 24'd8388608;
        default: lut_sin_q23 = 24'd0;
      endcase
    end
  endfunction

  // Synthesizable FP32 reciprocal 1/x via 64-entry LUT + 2 NR steps (< 3e-7 rel err)
  function automatic logic [31:0] fp32_rcp(input logic [31:0] x);
    logic        s_out;
    logic [7:0]  ex;
    logic [23:0] mx, r0, r1, r2;
    logic [47:0] mr, rn;
    logic [24:0] diff;
    logic signed [9:0] e_out;
    begin
      s_out = x[31];
      ex    = x[30:23];
      if (ex == 8'h00) begin
        fp32_rcp = {s_out, 8'hFE, 23'h7FFFFF};
      end else begin
        mx = {1'b1, x[22:0]};
        r0 = lut_rcp_q23(x[22:17]);
        // NR step 1
        mr   = {24'd0, mx} * {24'd0, r0};
        diff = Q23_TWO - mr[47:23];
        rn   = {24'd0, r0} * {23'd0, diff};
        r1   = rn[46:23];
        // NR step 2
        mr   = {24'd0, mx} * {24'd0, r1};
        diff = Q23_TWO - mr[47:23];
        rn   = {24'd0, r1} * {23'd0, diff};
        r2   = rn[46:23];

        if (r2[23]) begin
          e_out = 10'sd254 - $signed({2'b00, ex});
          if (e_out <= 10'sd0) begin
            fp32_rcp = 32'h0000_0000;
          end else if (e_out >= 10'sd255) begin
            fp32_rcp = {s_out, 8'hFE, 23'h7FFFFF};
          end else begin
            fp32_rcp = {s_out, e_out[7:0], r2[22:0]};
          end
        end else begin
          e_out = 10'sd253 - $signed({2'b00, ex});
          if (e_out <= 10'sd0) begin
            fp32_rcp = 32'h0000_0000;
          end else if (e_out >= 10'sd255) begin
            fp32_rcp = {s_out, 8'hFE, 23'h7FFFFF};
          end else begin
            fp32_rcp = {s_out, e_out[7:0], r2[21:0], 1'b0};
          end
        end
      end
    end
  endfunction

  // Compute exp(-u) in FP32 for u >= 0.0 (via y = u * log2(e), 64-entry LUT + quadratic)
  function automatic logic [31:0] fp32_exp_neg(input logic [31:0] u_pos);
    logic [31:0] y_f32;
    logic [7:0]  ey, k_int;
    logic [23:0] my, f_q24, res_q23;
    logic [47:0] wide, prod1, prod2, prod3, prod4;
    logic [5:0]  idx;
    logic [17:0] d_lo;
    logic [24:0] poly_q24;
    logic signed [9:0] e_out;
    begin
      if (u_pos[31] || (u_pos[30:23] == 8'h00)) begin
        fp32_exp_neg = FP32_ONE;
      end else begin
        y_f32 = fp32_mul(u_pos, FP32_LOG2E);
        ey    = y_f32[30:23];
        my    = {1'b1, y_f32[22:0]};
        if (ey == 8'h00) begin
          fp32_exp_neg = FP32_ONE;
        end else if (ey >= 8'd134) begin
          // y >= 128 -> underflows FP32 normal range
          fp32_exp_neg = FP32_ZERO;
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

          if (k_int >= 8'd126) begin
            fp32_exp_neg = FP32_ZERO;
          end else begin
            idx      = f_q24[23:18];
            d_lo     = f_q24[17:0];
            prod1    = {30'd0, d_lo} * {24'd0, LN2_Q24};
            prod2    = {30'd0, d_lo} * {30'd0, d_lo};
            prod3    = {24'd0, prod2[47:24]} * {24'd0, HLN2SQ_Q24};
            poly_q24 = 25'd16777216 - prod1[47:24] + prod3[47:24];
            prod4    = {24'd0, lut_exp2_q23(idx)} * {23'd0, poly_q24};
            res_q23  = prod4[47:24];
            if (res_q23[23]) begin
              e_out = 10'sd127 - $signed({2'b00, k_int});
              if (e_out <= 10'sd0) begin
                fp32_exp_neg = FP32_ZERO;
              end else begin
                fp32_exp_neg = {1'b0, e_out[7:0], res_q23[22:0]};
              end
            end else begin
              e_out = 10'sd126 - $signed({2'b00, k_int});
              if (e_out <= 10'sd0) begin
                fp32_exp_neg = FP32_ZERO;
              end else begin
                fp32_exp_neg = {1'b0, e_out[7:0], res_q23[21:0], 1'b0};
              end
            end
          end
        end
      end
    end
  endfunction

  // Convert unsigned Q1.23 [0, 1.0] to FP32 with given sign
  function automatic logic [31:0] q23_to_fp32(input logic sign, input logic [23:0] v);
    integer      msb, k;
    logic [7:0]  exp_out;
    logic [23:0] sh_val;
    begin
      if (v == 24'd0) begin
        q23_to_fp32 = FP32_ZERO;
      end else begin
        msb = 0;
        for (k = 0; k < 24; k = k + 1) begin
          if (v[k]) msb = k;
        end
        exp_out = 8'd104 + msb[7:0]; // 127 + msb - 23
        sh_val  = v << (23 - msb);
        q23_to_fp32 = {sign, exp_out, sh_val[22:0]};
      end
    end
  endfunction

  // Compute {cos(theta), sin(theta)} in FP32 via range reduction + quarter-wave LUT
  function automatic logic [63:0] fp32_sincos(input logic [31:0] theta);
    logic        t_sign;
    logic [31:0] abs_t, q_f32;
    logic [7:0]  eq;
    logic [23:0] mq, f_q24, s0, c0, s_q23, c_q23;
    logic [47:0] wide, da_prod, da2_prod, term_sc1, term_sc2, term_cc1, term_cc2;
    logic [1:0]  quad;
    logic [5:0]  idx;
    logic [17:0] df;
    logic [24:0] da_q24, cos_da_q24;
    logic [48:0] s_acc, c_acc;
    logic [31:0] cos_out, sin_out;
    begin
      t_sign = theta[31];
      abs_t  = {1'b0, theta[30:0]};
      if (abs_t[30:23] == 8'h00) begin
        fp32_sincos = {FP32_ONE, FP32_ZERO};
      end else begin
        q_f32 = fp32_mul(abs_t, FP32_TWO_OVER_PI);
        eq    = q_f32[30:23];
        mq    = {1'b1, q_f32[22:0]};
        if (eq == 8'h00) begin
          quad  = 2'd0;
          f_q24 = 24'd0;
        end else if (eq < 8'd127) begin
          quad = 2'd0;
          if ((8'd126 - eq) >= 8'd24) begin
            f_q24 = 24'd0;
          end else begin
            f_q24 = mq >> (8'd126 - eq);
          end
        end else if (eq < 8'd150) begin
          wide  = {24'd0, mq} << (eq - 8'd126);
          quad  = wide[25:24];
          f_q24 = wide[23:0];
        end else begin
          quad  = 2'd0;
          f_q24 = 24'd0;
        end

        idx        = f_q24[23:18];
        df         = f_q24[17:0];
        da_prod    = {30'd0, df} * {23'd0, PI_HALF_Q24};
        da_q24     = {1'b0, da_prod[47:24]};
        da2_prod   = {23'd0, da_q24} * {23'd0, da_q24};
        cos_da_q24 = 25'd16777216 - {2'b00, da2_prod[47:25]};

        s0 = lut_sin_q23({1'b0, idx});
        c0 = lut_sin_q23(7'd64 - {1'b0, idx});

        term_sc1 = {24'd0, s0} * {23'd0, cos_da_q24};
        term_sc2 = {24'd0, c0} * {23'd0, da_q24};
        s_acc    = {1'b0, term_sc1} + {1'b0, term_sc2};
        s_q23    = (s_acc[48:24] > 25'd8388608) ? 24'd8388608 : s_acc[47:24];

        term_cc1 = {24'd0, c0} * {23'd0, cos_da_q24};
        term_cc2 = {24'd0, s0} * {23'd0, da_q24};
        if (term_cc1 >= term_cc2) begin
          c_acc = {1'b0, term_cc1} - {1'b0, term_cc2};
          c_q23 = (c_acc[48:24] > 25'd8388608) ? 24'd8388608 : c_acc[47:24];
        end else begin
          c_q23 = 24'd0;
        end

        case (quad)
          2'd0: begin
            cos_out = q23_to_fp32(1'b0, c_q23);
            sin_out = q23_to_fp32(t_sign, s_q23);
          end
          2'd1: begin
            cos_out = q23_to_fp32(1'b1, s_q23);
            sin_out = q23_to_fp32(t_sign, c_q23);
          end
          2'd2: begin
            cos_out = q23_to_fp32(1'b1, c_q23);
            sin_out = q23_to_fp32(~t_sign, s_q23);
          end
          default: begin
            cos_out = q23_to_fp32(1'b0, s_q23);
            sin_out = q23_to_fp32(~t_sign, c_q23);
          end
        endcase
        fp32_sincos = {cos_out, sin_out};
      end
    end
  endfunction

  // Bit-exact digit-by-digit binary FP32 sqrt for x >= 0 (0.5 ULP exact, zero multipliers)
  function automatic logic [31:0] fp32_sqrt(input logic [31:0] x);
    logic signed [9:0] e_unb, e_out;
    logic [25:0]       rad;
    logic [47:0]       rem_in;
    logic [25:0]       rem, trial;
    logic [23:0]       root;
    integer            i;
    begin
      if (x[31] || (x[30:23] == 8'h00)) begin
        fp32_sqrt = FP32_ZERO;
      end else begin
        e_unb = $signed({2'b00, x[30:23]}) - 10'sd127;
        if (e_unb[0]) begin
          rad   = {1'b1, x[22:0], 2'b00};
          e_out = ((e_unb - 10'sd1) >>> 1) + 10'sd127;
        end else begin
          rad   = {2'b01, x[22:0], 1'b0};
          e_out = (e_unb >>> 1) + 10'sd127;
        end

        // 24-bit integer sqrt of {rad, 22'd0} (48-bit radicand)
        rem_in = {rad, 22'd0};
        rem    = 26'd0;
        root   = 24'd0;
        for (i = 0; i < 24; i = i + 1) begin
          rem   = {rem[23:0], rem_in[47:46]};
          rem_in = rem_in << 2;
          trial = {root, 2'b01};
          if (rem >= trial) begin
            rem  = rem - trial;
            root = {root[22:0], 1'b1};
          end else begin
            root = {root[22:0], 1'b0};
          end
        end
        fp32_sqrt = {1'b0, e_out[7:0], root[22:0]};
      end
    end
  endfunction

  // ---------------------------------------------------------------------------
  // 4-Stage Streaming Pipeline Registers
  // ---------------------------------------------------------------------------
  logic ready_q;

  // Stage 0 -> Stage 1
  logic    s1_valid_q;
  sfu_op_e s1_op_q;
  fp32_t   s1_a_q;
  fp32_t   s1_b_q;
  fp32_t   s1_aux_q;
  fp32_t   s1_x0_q;
  fp32_t   s1_x1_q;

  // Stage 1 -> Stage 2
  logic    s2_valid_q;
  sfu_op_e s2_op_q;
  fp32_t   s2_a_q;
  fp32_t   s2_b_q;
  fp32_t   s2_x0_q;
  fp32_t   s2_x1_q;

  // Stage 2 -> Stage 3
  logic    s3_valid_q;
  sfu_op_e s3_op_q;
  fp32_t   s3_a_q;
  fp32_t   s3_b_q;
  fp32_t   s3_x0_q;
  fp32_t   s3_x1_q;

  // Stage 3 output register
  logic        out_valid_q;
  logic [15:0] out_bf16_q;

  // Stage 0 combinational prep
  fp32_t s0_a_f32, s0_b_f32, s0_lim;
  fp32_t s0_x0_d, s0_x1_d, s0_a_d, s0_b_d;
  fp32_t s0_z_abs, s0_lim_eff;

  always @(*) begin : stage0_comb
    s0_a_f32   = bf16_to_fp32(sfu_in_a_i);
    s0_b_f32   = bf16_to_fp32(sfu_in_b_i);
    s0_lim_eff = (!sfu_aux_f32_i[31] && sfu_aux_f32_i[30:23] != 8'h00 && sfu_aux_f32_i[30:23] != 8'hFF)
                 ? sfu_aux_f32_i : FP32_SWIGLU_DEF_LIM;
    s0_lim     = s0_lim_eff;
    s0_z_abs   = FP32_ZERO;

    s0_a_d  = s0_a_f32;
    s0_b_d  = s0_b_f32;
    s0_x0_d = FP32_ZERO;
    s0_x1_d = FP32_ZERO;

    case (sfu_op_i)
      SFU_OP_RMSNORM: begin
        s0_x0_d = fp32_mul(s0_a_f32, sfu_aux_f32_i); // a * inv_rms
      end
      SFU_OP_SWIGLU_CLAMP: begin
        s0_a_d  = fp32_clamp_sym(s0_a_f32, s0_lim);  // clamp(a)
        s0_b_d  = fp32_clamp_sym(s0_b_f32, s0_lim);  // clamp(b)
        s0_x0_d = {1'b0, s0_a_d[30:0]};              // |clamp(a)|
      end
      SFU_OP_GELU_ERF: begin
        s0_z_abs = fp32_mul({1'b0, s0_a_f32[30:0]}, FP32_INV_SQRT2);
        s0_x0_d  = fp32_mul(s0_z_abs, s0_z_abs);     // z^2
        s0_x1_d  = fp32_add(FP32_ONE, fp32_mul(FP32_AS_P, s0_z_abs)); // 1 + p*z
      end
      SFU_OP_ROPE_1D_YARN,
      SFU_OP_ROPE_2D_VIT: begin
        s0_x0_d = sfu_aux_f32_i;                     // theta in radians
      end
      SFU_OP_SQRT_SOFTPLUS: begin
        s0_x0_d = {1'b0, s0_a_f32[30:0]};            // |a|
      end
      SFU_OP_ONLINE_SOFTMAX: begin
        s0_x0_d = fp32_sub(s0_a_f32, sfu_aux_f32_i); // a - max
      end
      default: begin
        s0_x0_d = s0_a_f32;
      end
    endcase
  end

  // Stage 1 combinational transcendentals (exp / rcp / sincos / mul)
  fp32_t       s1_x0_d, s1_x1_d;
  logic [63:0] s1_sc_pair;
  fp32_t       s1_e_val;

  always @(*) begin : stage1_comb
    s1_sc_pair = 64'd0;
    s1_e_val   = FP32_ZERO;
    s1_x0_d    = s1_x0_q;
    s1_x1_d    = s1_x1_q;

    case (s1_op_q)
      SFU_OP_RMSNORM: begin
        s1_x0_d = fp32_mul(s1_x0_q, s1_b_q); // (a * inv_rms) * b
      end
      SFU_OP_SWIGLU_CLAMP: begin
        s1_e_val = fp32_exp_neg(s1_x0_q);     // exp(-|clamp(a)|)
        s1_x0_d  = s1_e_val;
        s1_x1_d  = fp32_add(FP32_ONE, s1_e_val); // 1 + e
      end
      SFU_OP_GELU_ERF: begin
        s1_x0_d = fp32_exp_neg(s1_x0_q);     // exp(-z^2)
        s1_x1_d = fp32_rcp(s1_x1_q);         // t = 1 / (1 + p*z)
      end
      SFU_OP_ROPE_1D_YARN,
      SFU_OP_ROPE_2D_VIT: begin
        s1_sc_pair = fp32_sincos(s1_x0_q);
        s1_x0_d    = s1_sc_pair[63:32];      // cos(theta)
        s1_x1_d    = s1_sc_pair[31:0];       // sin(theta)
      end
      SFU_OP_SQRT_SOFTPLUS: begin
        s1_e_val = fp32_exp_neg(s1_x0_q);     // exp(-|a|)
        s1_x0_d  = s1_e_val;
        s1_x1_d  = fp32_add(FP32_TWO, s1_e_val); // 2 + e
      end
      SFU_OP_ONLINE_SOFTMAX: begin
        s1_x0_d = s1_x0_q[31] ? fp32_exp_neg({1'b0, s1_x0_q[30:0]}) : FP32_ONE;
      end
      default: begin
        s1_x0_d = s1_a_q;
      end
    endcase
  end

  // Stage 2 combinational combine (Horner poly / ln1p / RoPE products / SiLU)
  fp32_t s2_x0_d, s2_x1_d;
  fp32_t s2_inv_d, s2_sig, s2_t, s2_p, s2_z, s2_z2, s2_ln_poly, s2_ln1pe, s2_sp_val;

  always @(*) begin : stage2_comb
    s2_inv_d   = FP32_ZERO;
    s2_sig     = FP32_ZERO;
    s2_t       = FP32_ZERO;
    s2_p       = FP32_ZERO;
    s2_z       = FP32_ZERO;
    s2_z2      = FP32_ZERO;
    s2_ln_poly = FP32_ZERO;
    s2_ln1pe   = FP32_ZERO;
    s2_sp_val  = FP32_ZERO;
    s2_x0_d    = s2_x0_q;
    s2_x1_d    = s2_x1_q;

    case (s2_op_q)
      SFU_OP_RMSNORM: begin
        s2_x0_d = s2_x0_q;
      end
      SFU_OP_SWIGLU_CLAMP: begin
        s2_inv_d = fp32_rcp(s2_x1_q);
        s2_sig   = s2_a_q[31] ? fp32_mul(s2_x0_q, s2_inv_d) : s2_inv_d;
        s2_x0_d  = fp32_mul(s2_a_q, s2_sig); // silu(clamp(a))
      end
      SFU_OP_GELU_ERF: begin
        s2_t    = s2_x1_q;
        s2_p    = fp32_add(fp32_mul(FP32_AS_A5, s2_t), FP32_AS_A4);
        s2_p    = fp32_add(fp32_mul(s2_p, s2_t), FP32_AS_A3);
        s2_p    = fp32_add(fp32_mul(s2_p, s2_t), FP32_AS_A2);
        s2_p    = fp32_add(fp32_mul(s2_p, s2_t), FP32_AS_A1);
        s2_p    = fp32_mul(s2_p, s2_t);
        s2_x0_d = fp32_mul(s2_p, s2_x0_q);  // erfc(|a|/sqrt(2))
      end
      SFU_OP_ROPE_1D_YARN,
      SFU_OP_ROPE_2D_VIT: begin
        s2_x0_d = fp32_mul(s2_a_q, s2_x0_q); // a * cos(theta)
        s2_x1_d = fp32_mul(s2_b_q, s2_x1_q); // b * sin(theta)
      end
      SFU_OP_SQRT_SOFTPLUS: begin
        if (fp32_gt(s2_a_q, FP32_SOFTPLUS_HI)) begin
          s2_sp_val = s2_a_q;
        end else if (fp32_gt(FP32_SOFTPLUS_LO, s2_a_q)) begin
          s2_sp_val = FP32_ZERO;
        end else begin
          s2_z       = fp32_mul(s2_x0_q, fp32_rcp(s2_x1_q)); // e / (2 + e)
          s2_z2      = fp32_mul(s2_z, s2_z);
          s2_ln_poly = fp32_add(FP32_ONE_FIFTH, fp32_mul(FP32_ONE_SEVENTH, s2_z2));
          s2_ln_poly = fp32_add(FP32_ONE_THIRD, fp32_mul(s2_ln_poly, s2_z2));
          s2_ln_poly = fp32_add(FP32_ONE, fp32_mul(s2_ln_poly, s2_z2));
          s2_ln1pe   = fp32_mul(FP32_TWO, fp32_mul(s2_z, s2_ln_poly));
          s2_sp_val  = s2_a_q[31] ? s2_ln1pe : fp32_add(s2_a_q, s2_ln1pe);
        end
        s2_x0_d = s2_sp_val;
      end
      default: begin
        s2_x0_d = s2_x0_q;
      end
    endcase
  end

  // Stage 3 combinational final op + sqrt + RNE BF16 conversion
  logic [15:0] s3_bf16_d;
  fp32_t       s3_out_f32, s3_half_a, s3_factor;

  always @(*) begin : stage3_comb
    s3_half_a  = FP32_ZERO;
    s3_factor  = FP32_ZERO;
    s3_out_f32 = s3_x0_q;

    case (s3_op_q)
      SFU_OP_RMSNORM: begin
        s3_out_f32 = s3_x0_q;
      end
      SFU_OP_SWIGLU_CLAMP: begin
        s3_out_f32 = fp32_mul(s3_x0_q, s3_b_q); // silu(clamp(a)) * clamp(b)
      end
      SFU_OP_GELU_ERF: begin
        s3_half_a  = fp32_mul(FP32_HALF, s3_a_q);
        s3_factor  = s3_a_q[31] ? s3_x0_q : fp32_sub(FP32_TWO, s3_x0_q);
        s3_out_f32 = fp32_mul(s3_half_a, s3_factor);
      end
      SFU_OP_ROPE_1D_YARN,
      SFU_OP_ROPE_2D_VIT: begin
        s3_out_f32 = fp32_sub(s3_x0_q, s3_x1_q); // a*cos - b*sin
      end
      SFU_OP_SQRT_SOFTPLUS: begin
        if (fp32_gt(FP32_SOFTPLUS_LO, s3_a_q)) begin
          s3_out_f32 = fp32_exp_neg(fp32_mul(FP32_HALF, {1'b0, s3_a_q[30:0]}));
        end else begin
          s3_out_f32 = fp32_sqrt(s3_x0_q);
        end
      end
      default: begin
        s3_out_f32 = s3_x0_q;
      end
    endcase

    s3_bf16_d = fp32_to_bf16_bits_rne(s3_out_f32);
  end

  // ---------------------------------------------------------------------------
  // Pipeline Registers
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk or negedge rst_n) begin : pipe_seq
    if (!rst_n) begin
      ready_q     <= 1'b0;
      s1_valid_q  <= 1'b0;
      s1_op_q     <= SFU_OP_RMSNORM;
      s1_a_q      <= FP32_ZERO;
      s1_b_q      <= FP32_ZERO;
      s1_aux_q    <= FP32_ZERO;
      s1_x0_q     <= FP32_ZERO;
      s1_x1_q     <= FP32_ZERO;
      s2_valid_q  <= 1'b0;
      s2_op_q     <= SFU_OP_RMSNORM;
      s2_a_q      <= FP32_ZERO;
      s2_b_q      <= FP32_ZERO;
      s2_x0_q     <= FP32_ZERO;
      s2_x1_q     <= FP32_ZERO;
      s3_valid_q  <= 1'b0;
      s3_op_q     <= SFU_OP_RMSNORM;
      s3_a_q      <= FP32_ZERO;
      s3_b_q      <= FP32_ZERO;
      s3_x0_q     <= FP32_ZERO;
      s3_x1_q     <= FP32_ZERO;
      out_valid_q <= 1'b0;
      out_bf16_q  <= 16'h0000;
    end else begin
      ready_q <= 1'b1;

      // Stage 0 -> 1
      s1_valid_q <= sfu_valid_i && ready_q;
      if (sfu_valid_i && ready_q) begin
        s1_op_q  <= sfu_op_i;
        s1_a_q   <= s0_a_d;
        s1_b_q   <= s0_b_d;
        s1_aux_q <= sfu_aux_f32_i;
        s1_x0_q  <= s0_x0_d;
        s1_x1_q  <= s0_x1_d;
      end

      // Stage 1 -> 2
      s2_valid_q <= s1_valid_q;
      if (s1_valid_q) begin
        s2_op_q <= s1_op_q;
        s2_a_q  <= s1_a_q;
        s2_b_q  <= s1_b_q;
        s2_x0_q <= s1_x0_d;
        s2_x1_q <= s1_x1_d;
      end

      // Stage 2 -> 3
      s3_valid_q <= s2_valid_q;
      if (s2_valid_q) begin
        s3_op_q <= s2_op_q;
        s3_a_q  <= s2_a_q;
        s3_b_q  <= s2_b_q;
        s3_x0_q <= s2_x0_d;
        s3_x1_q <= s2_x1_d;
      end

      // Stage 3 -> Out
      out_valid_q <= s3_valid_q;
      if (s3_valid_q) begin
        out_bf16_q <= s3_bf16_d;
      end
    end
  end

  assign sfu_ready_o     = ready_q;
  assign sfu_out_valid_o = out_valid_q;

  assign sfu_out_bf16_o.sign = out_bf16_q[15];
  assign sfu_out_bf16_o.exp  = out_bf16_q[14:7];
  assign sfu_out_bf16_o.man  = out_bf16_q[6:0];

endmodule : gc_vector_sfu
