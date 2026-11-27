// SPDX-License-Identifier: Apache-2.0
// gc_online_softmax_sink.sv — Single-Pass FlashAttention Online Softmax w/ Learned Sink
// Supports causal MLA mode (vit_dense_mode_i==0, denominator seeded with exp(attn_sink_i))
// and dense ViT SDPA mode (vit_dense_mode_i==1, no sink).
// Uses a synthesizable 64-entry piecewise-linear 2^x LUT + barrel shifter (max err ~1.5e-5)
// and exact restoring FP32 mantissa division normalized to BF16 (RNE) on smax_last_i.

`include "gc_pkg.sv"

module gc_online_softmax_sink import gc_pkg::*; #(
  parameter int unsigned HEAD_DIM = 32
) (
  input  logic    clk,
  input  logic    rst_n,
  input  logic    vit_dense_mode_i,
  input  fp32_t   attn_sink_i,
  input  logic    smax_valid_i,
  output logic    smax_ready_o,
  input  logic    smax_first_i,
  input  logic    smax_last_i,
  input  fp32_t   smax_logit_i,
  input  bf16_t   smax_val_i,
  output logic    smax_out_valid_o,
  output bf16_t   smax_out_bf16_o
);

  localparam int unsigned UNUSED_HD = HEAD_DIM;
  localparam fp32_t FP32_ZERO    = 32'h0000_0000;
  localparam fp32_t FP32_ONE     = 32'h3F80_0000;
  localparam fp32_t FP32_NEG_INF = 32'hFF80_0000;
  // log2(e) = 1.4426950408889634 in Q1.23 = 0xB8AA3B
  localparam logic [23:0] LOG2E_Q1_23 = 24'hB8AA3B;

  // Always ready (1 element/cycle streaming, zero bubbles between sequences)
  assign smax_ready_o = 1'b1;

  // ===========================================================================
  // Synthesizable FP32 & 2^x LUT Functions (Strictly No real Math)
  // ===========================================================================

  function automatic logic fp32_is_neg_inf(input fp32_t x);
    begin
      fp32_is_neg_inf = (x[31] == 1'b1) && (x[30:23] == 8'hFF) && (x[22:0] == 23'd0);
    end
  endfunction

  function automatic logic fp32_is_nan(input fp32_t x);
    begin
      fp32_is_nan = (x[30:23] == 8'hFF) && (x[22:0] != 23'd0);
    end
  endfunction

  // Monotonic signed FP32 greater-than (handles -Inf properly)
  function automatic logic fp32_gt(input fp32_t a, input fp32_t b);
    logic [31:0] ka, kb;
    logic [31:0] ca, cb;
    begin
      ca = (a[30:0] == 31'd0) ? 32'h0000_0000 : a;
      cb = (b[30:0] == 31'd0) ? 32'h0000_0000 : b;
      ka = ca[31] ? ~ca : (ca | 32'h8000_0000);
      kb = cb[31] ? ~cb : (cb | 32'h8000_0000);
      fp32_gt = (ka > kb);
    end
  endfunction

  // BF16 -> FP32 (flush subnormals & NaN to +0.0, clamp Inf)
  function automatic fp32_t bf16_to_fp32(input bf16_t x);
    begin
      if (x.exp == 8'h00)
        bf16_to_fp32 = FP32_ZERO;
      else if (x.exp == 8'hFF)
        bf16_to_fp32 = (x.man != 7'd0) ? FP32_ZERO : {x.sign, 8'hFE, 7'h7F, 16'h0000};
      else
        bf16_to_fp32 = {x.sign, x.exp, x.man, 16'h0000};
    end
  endfunction

  // FP32 -> BF16 (Round-to-Nearest-Even, matching gc-types::f32_to_bf16_rne)
  function automatic bf16_t fp32_to_bf16_rne(input fp32_t x);
    logic [31:0] rounded;
    logic        lsb;
    logic [15:0] out_bits;
    begin
      if (fp32_is_nan(x) || (x[30:23] == 8'h00)) begin
        out_bits = 16'h0000;
      end else if (x[30:23] == 8'hFF) begin
        out_bits = {x[31], 8'hFE, 7'h7F};
      end else begin
        lsb     = x[16];
        rounded = x + {16'd0, 15'h7FFF} + {31'd0, lsb};
        if (rounded[30:23] == 8'hFF)
          out_bits = {x[31], 8'hFE, 7'h7F};
        else
          out_bits = rounded[31:16];
      end
      fp32_to_bf16_rne = out_bits;
    end
  endfunction

  // Synthesizable IEEE-754 FP32 Add (RNE, finite clamping, flush subnormals)
  function automatic fp32_t fp32_add(input fp32_t a, input fp32_t b);
    logic        sa, sb, big_s, sml_s, eff_sub;
    logic [7:0]  ea, eb, big_e, sml_e;
    logic [22:0] ma, mb, big_m, sml_m, out_m;
    logic [7:0]  exp_diff;
    logic [27:0] mbig, msml_raw, msml_sh, msml, res_m, mask_v;
    logic        stk, grd, rnd, lsb, rup;
    logic [4:0]  lzc;
    logic [24:0] final_m;
    logic signed [10:0] res_e;
    integer      bi;
    logic        found;
    begin
      sa = a[31]; ea = a[30:23]; ma = a[22:0];
      sb = b[31]; eb = b[30:23]; mb = b[22:0];

      if (ea == 8'h00 || fp32_is_nan(a)) begin
        if (eb == 8'h00 || fp32_is_nan(b))
          fp32_add = FP32_ZERO;
        else
          fp32_add = b;
      end else if (eb == 8'h00 || fp32_is_nan(b)) begin
        fp32_add = a;
      end else begin
        if ({ea, ma} >= {eb, mb}) begin
          big_s = sa; big_e = ea; big_m = ma;
          sml_s = sb; sml_e = eb; sml_m = mb;
        end else begin
          big_s = sb; big_e = eb; big_m = mb;
          sml_s = sa; sml_e = ea; sml_m = ma;
        end

        exp_diff = big_e - sml_e;
        eff_sub  = big_s ^ sml_s;
        mbig     = {1'b0, 1'b1, big_m, 3'b000};
        msml_raw = {1'b0, 1'b1, sml_m, 3'b000};

        if (exp_diff >= 8'd27) begin
          msml = 28'd1; // Sticky bit only
        end else if (exp_diff == 8'd0) begin
          msml = msml_raw;
        end else begin
          msml_sh = msml_raw >> exp_diff;
          mask_v  = (28'd1 << exp_diff) - 28'd1;
          stk     = |(msml_raw & mask_v);
          msml    = {msml_sh[27:1], msml_sh[0] | stk};
        end

        if (!eff_sub)
          res_m = mbig + msml;
        else
          res_m = mbig - msml;

        if (res_m == 28'd0) begin
          fp32_add = FP32_ZERO;
        end else begin
          res_e = $signed({3'b000, big_e});
          if (res_m[27]) begin
            stk   = res_m[0];
            res_m = {1'b0, res_m[27:2], res_m[1] | stk};
            res_e = res_e + 11'sd1;
          end else begin
            lzc   = 5'd0;
            found = 1'b0;
            for (bi = 26; bi >= 0; bi = bi - 1) begin
              if (!found && res_m[bi]) begin
                lzc   = 5'd26 - bi[4:0];
                found = 1'b1;
              end
            end
            res_m = res_m << lzc;
            res_e = res_e - $signed({6'd0, lzc});
          end

          grd = res_m[2];
          rnd = res_m[1];
          stk = res_m[0];
          lsb = res_m[3];
          rup = grd & (rnd | stk | lsb);

          final_m = {1'b0, res_m[26:3]} + {24'd0, rup};
          if (final_m[24]) begin
            res_e = res_e + 11'sd1;
            out_m = final_m[23:1];
          end else begin
            out_m = final_m[22:0];
          end

          if (res_e <= 11'sd0)
            fp32_add = FP32_ZERO;
          else if (res_e >= 11'sd255)
            fp32_add = {big_s, 8'hFE, 23'h7FFFFF};
          else
            fp32_add = {big_s, res_e[7:0], out_m};
        end
      end
    end
  endfunction

  function automatic fp32_t fp32_sub(input fp32_t a, input fp32_t b);
    begin
      fp32_sub = fp32_add(a, {~b[31], b[30:0]});
    end
  endfunction

  // Synthesizable IEEE-754 FP32 Multiply (RNE)
  function automatic fp32_t fp32_mul(input fp32_t a, input fp32_t b);
    logic        sa, sb, sr;
    logic [7:0]  ea, eb;
    logic [22:0] ma, mb, mant;
    logic [47:0] prod;
    logic        grd, rnd, stk, rup;
    logic [23:0] mant_r;
    logic signed [10:0] er;
    begin
      sa = a[31]; ea = a[30:23]; ma = a[22:0];
      sb = b[31]; eb = b[30:23]; mb = b[22:0];
      sr = sa ^ sb;

      if ((ea == 8'h00) || (eb == 8'h00) || fp32_is_nan(a) || fp32_is_nan(b)) begin
        fp32_mul = FP32_ZERO;
      end else if ((ea == 8'hFF) || (eb == 8'hFF)) begin
        fp32_mul = {sr, 8'hFE, 23'h7FFFFF};
      end else begin
        prod = {24'd0, 1'b1, ma} * {24'd0, 1'b1, mb};
        if (prod[47]) begin
          mant = prod[46:24];
          grd  = prod[23];
          rnd  = prod[22];
          stk  = |prod[21:0];
          er   = $signed({3'b000, ea}) + $signed({3'b000, eb}) - 11'sd126;
        end else begin
          mant = prod[45:23];
          grd  = prod[22];
          rnd  = prod[21];
          stk  = |prod[20:0];
          er   = $signed({3'b000, ea}) + $signed({3'b000, eb}) - 11'sd127;
        end

        rup    = grd & (rnd | stk | mant[0]);
        mant_r = {1'b0, mant} + {23'd0, rup};
        if (mant_r[23]) begin
          er   = er + 11'sd1;
          mant = 23'd0;
        end else begin
          mant = mant_r[22:0];
        end

        if (er <= 11'sd0)
          fp32_mul = FP32_ZERO;
        else if (er >= 11'sd255)
          fp32_mul = {sr, 8'hFE, 23'h7FFFFF};
        else
          fp32_mul = {sr, er[7:0], mant};
      end
    end
  endfunction

  // Synthesizable IEEE-754 FP32 Division (26-bit restoring mantissa divider, RNE)
  function automatic fp32_t fp32_div(input fp32_t num, input fp32_t den);
    logic        sn, sd, sr;
    logic [7:0]  en, ed;
    logic [22:0] mn, md, mant;
    logic [25:0] rem, dvs;
    logic [25:0] quot;
    logic        grd, rnd, stk, rup;
    logic [23:0] mant_r;
    logic signed [10:0] er;
    integer      di;
    begin
      sn = num[31]; en = num[30:23]; mn = num[22:0];
      sd = den[31]; ed = den[30:23]; md = den[22:0];
      sr = sn ^ sd;

      if ((en == 8'h00) || (ed == 8'h00) || fp32_is_nan(num) || fp32_is_nan(den)) begin
        fp32_div = FP32_ZERO;
      end else begin
        rem  = {2'b00, 1'b1, mn};
        dvs  = {2'b00, 1'b1, md};
        quot = 26'd0;
        er   = $signed({3'b000, en}) - $signed({3'b000, ed}) + 11'sd127;

        // Pre-normalize so 1.0 <= rem/dvs < 2.0
        if (rem < dvs) begin
          rem = rem << 1;
          er  = er - 11'sd1;
        end

        // 26 iterations -> bit 25 is implicit 1, bits 24:2 are 23-bit mantissa, bits 1:0 are G,R
        for (di = 25; di >= 0; di = di - 1) begin
          if (rem >= dvs) begin
            rem      = rem - dvs;
            quot[di] = 1'b1;
          end else begin
            quot[di] = 1'b0;
          end
          rem = rem << 1;
        end

        mant = quot[24:2];
        grd  = quot[1];
        rnd  = quot[0];
        stk  = (rem != 26'd0);
        rup  = grd & (rnd | stk | mant[0]);

        mant_r = {1'b0, mant} + {23'd0, rup};
        if (mant_r[23]) begin
          er   = er + 11'sd1;
          mant = 23'd0;
        end else begin
          mant = mant_r[22:0];
        end

        if (er <= 11'sd0)
          fp32_div = FP32_ZERO;
        else if (er >= 11'sd255)
          fp32_div = {sr, 8'hFE, 23'h7FFFFF};
        else
          fp32_div = {sr, er[7:0], mant};
      end
    end
  endfunction

  // 64-entry piecewise-linear 2^g - 1 LUT for g in [0, 1) (16-bit g -> 20-bit fraction)
  // Max relative error = 1.514e-5 across [0, 1).
  function automatic logic [19:0] lut_2pow_frac(input logic [15:0] g);
    logic [5:0]  idx;
    logic [9:0]  rem;
    logic [19:0] base;
    logic [15:0] slope;
    logic [25:0] interp;
    begin
      idx = g[15:10];
      rem = g[9:0];
      case (idx)
        6'd 0: begin base = 20'h00000; slope = 16'h2C9A; end
        6'd 1: begin base = 20'h02C9A; slope = 16'h2D17; end
        6'd 2: begin base = 20'h059B1; slope = 16'h2D94; end
        6'd 3: begin base = 20'h08745; slope = 16'h2E13; end
        6'd 4: begin base = 20'h0B558; slope = 16'h2E94; end
        6'd 5: begin base = 20'h0E3EC; slope = 16'h2F16; end
        6'd 6: begin base = 20'h11302; slope = 16'h2F99; end
        6'd 7: begin base = 20'h1429B; slope = 16'h301E; end
        6'd 8: begin base = 20'h172B8; slope = 16'h30A4; end
        6'd 9: begin base = 20'h1A35C; slope = 16'h312B; end
        6'd10: begin base = 20'h1D487; slope = 16'h31B4; end
        6'd11: begin base = 20'h2063C; slope = 16'h323F; end
        6'd12: begin base = 20'h2387A; slope = 16'h32CB; end
        6'd13: begin base = 20'h26B45; slope = 16'h3359; end
        6'd14: begin base = 20'h29E9E; slope = 16'h33E8; end
        6'd15: begin base = 20'h2D286; slope = 16'h3478; end
        6'd16: begin base = 20'h306FE; slope = 16'h350B; end
        6'd17: begin base = 20'h33C09; slope = 16'h359F; end
        6'd18: begin base = 20'h371A7; slope = 16'h3634; end
        6'd19: begin base = 20'h3A7DB; slope = 16'h36CB; end
        6'd20: begin base = 20'h3DEA6; slope = 16'h3764; end
        6'd21: begin base = 20'h4160A; slope = 16'h37FE; end
        6'd22: begin base = 20'h44E08; slope = 16'h389A; end
        6'd23: begin base = 20'h486A3; slope = 16'h3938; end
        6'd24: begin base = 20'h4BFDB; slope = 16'h39D8; end
        6'd25: begin base = 20'h4F9B2; slope = 16'h3A79; end
        6'd26: begin base = 20'h5342B; slope = 16'h3B1C; end
        6'd27: begin base = 20'h56F47; slope = 16'h3BC1; end
        6'd28: begin base = 20'h5AB08; slope = 16'h3C67; end
        6'd29: begin base = 20'h5E76F; slope = 16'h3D10; end
        6'd30: begin base = 20'h6247F; slope = 16'h3DBA; end
        6'd31: begin base = 20'h66239; slope = 16'h3E66; end
        6'd32: begin base = 20'h6A09E; slope = 16'h3F14; end
        6'd33: begin base = 20'h6DFB2; slope = 16'h3FC4; end
        6'd34: begin base = 20'h71F76; slope = 16'h4075; end
        6'd35: begin base = 20'h75FEB; slope = 16'h4129; end
        6'd36: begin base = 20'h7A114; slope = 16'h41DF; end
        6'd37: begin base = 20'h7E2F3; slope = 16'h4296; end
        6'd38: begin base = 20'h8258A; slope = 16'h4350; end
        6'd39: begin base = 20'h868DA; slope = 16'h440C; end
        6'd40: begin base = 20'h8ACE5; slope = 16'h44C9; end
        6'd41: begin base = 20'h8F1AF; slope = 16'h4589; end
        6'd42: begin base = 20'h93738; slope = 16'h464B; end
        6'd43: begin base = 20'h97D83; slope = 16'h470F; end
        6'd44: begin base = 20'h9C492; slope = 16'h47D5; end
        6'd45: begin base = 20'hA0C66; slope = 16'h489D; end
        6'd46: begin base = 20'hA5504; slope = 16'h4968; end
        6'd47: begin base = 20'hA9E6B; slope = 16'h4A34; end
        6'd48: begin base = 20'hAE8A0; slope = 16'h4B03; end
        6'd49: begin base = 20'hB33A3; slope = 16'h4BD4; end
        6'd50: begin base = 20'hB7F77; slope = 16'h4CA8; end
        6'd51: begin base = 20'hBCC1F; slope = 16'h4D7D; end
        6'd52: begin base = 20'hC199C; slope = 16'h4E55; end
        6'd53: begin base = 20'hC67F1; slope = 16'h4F30; end
        6'd54: begin base = 20'hCB721; slope = 16'h500C; end
        6'd55: begin base = 20'hD072D; slope = 16'h50EC; end
        6'd56: begin base = 20'hD5819; slope = 16'h51CD; end
        6'd57: begin base = 20'hDA9E6; slope = 16'h52B1; end
        6'd58: begin base = 20'hDFC97; slope = 16'h5398; end
        6'd59: begin base = 20'hE502F; slope = 16'h5481; end
        6'd60: begin base = 20'hEA4B0; slope = 16'h556C; end
        6'd61: begin base = 20'hEFA1C; slope = 16'h565A; end
        6'd62: begin base = 20'hF5076; slope = 16'h574B; end
        default: begin base = 20'hFA7C2; slope = 16'h583E; end
      endcase
      interp        = {10'd0, slope} * {16'd0, rem};
      lut_2pow_frac = base + {4'd0, interp[25:10]};
    end
  endfunction

  // Synthesizable exp(-|x|) = 2^(-|x| * log2(e)) for x <= 0 -> FP32 in [0, 1]
  function automatic fp32_t fp32_exp_nonpos(input fp32_t x);
    logic [7:0]  ex;
    logic [22:0] mx;
    logic [47:0] prod_u;
    logic [47:0] u_shifted;
    logic [23:0] u_q8_16;
    logic [7:0]  k_int;
    logic [15:0] f_frac;
    logic [16:0] g_comp;
    logic [19:0] mant20;
    logic [7:0]  rshift;
    logic [7:0]  out_exp;
    begin
      ex = x[30:23];
      mx = x[22:0];

      if (fp32_is_neg_inf(x)) begin
        fp32_exp_nonpos = FP32_ZERO;
      end else if (fp32_is_nan(x) || (ex == 8'h00) || (x[31] == 1'b0)) begin
        // Non-positive domain: 0 (or slightly positive from rounding) -> 1.0
        fp32_exp_nonpos = FP32_ONE;
      end else if (ex >= 8'd134) begin
        // |x| >= 128.0 -> exp(-128) < 2^-184 -> underflow to 0
        fp32_exp_nonpos = FP32_ZERO;
      end else if (ex < 8'd103) begin
        // |x| < 2^-24 -> exp(x) = 1.0 within FP32
        fp32_exp_nonpos = FP32_ONE;
      end else begin
        // prod_u = (1.mx) * log2(e) in Q2.46; shift right by (157 - ex) to get Q8.16
        prod_u    = {24'd0, 1'b1, mx} * {24'd0, LOG2E_Q1_23};
        rshift    = 8'd157 - ex;
        u_shifted = prod_u >> rshift;
        u_q8_16   = u_shifted[23:0];
        k_int     = u_q8_16[23:16];
        f_frac    = u_q8_16[15:0];

        if (k_int >= 8'd126) begin
          fp32_exp_nonpos = FP32_ZERO;
        end else if (f_frac == 16'd0) begin
          out_exp         = 8'd127 - k_int;
          fp32_exp_nonpos = {1'b0, out_exp, 23'd0};
        end else begin
          // 2^(-(k+f)) = 2^(1-f) * 2^(-(k+1)), where 1-f in (0, 1)
          g_comp          = 17'h10000 - {1'b0, f_frac};
          mant20          = lut_2pow_frac(g_comp[15:0]);
          out_exp         = 8'd126 - k_int;
          fp32_exp_nonpos = {1'b0, out_exp, mant20, 3'b000};
        end
      end
    end
  endfunction

  // ===========================================================================
  // Online Softmax Running State & Single-Pass Update Datapath
  // ===========================================================================
  fp32_t m_reg;
  fp32_t d_reg;
  fp32_t acc_reg;

  fp32_t m_prev_c, d_prev_c, acc_prev_c;
  fp32_t val_fp32_c;
  fp32_t delta_c, weight_c;
  fp32_t m_nxt_c, d_nxt_c, acc_nxt_c;
  fp32_t norm_fp32_c;
  bf16_t norm_bf16_c;

  always @* begin
    val_fp32_c = bf16_to_fp32(smax_val_i);

    // Seed running state on smax_first_i:
    // - Causal MLA (!vit_dense_mode_i): m=attn_sink_i, d=1.0 (exp(sink-sink)), acc=0.0
    // - ViT Dense  ( vit_dense_mode_i): m=-Inf,        d=0.0,                   acc=0.0
    if (smax_first_i) begin
      if (!vit_dense_mode_i) begin
        m_prev_c   = attn_sink_i;
        d_prev_c   = FP32_ONE;
        acc_prev_c = FP32_ZERO;
      end else begin
        m_prev_c   = FP32_NEG_INF;
        d_prev_c   = FP32_ZERO;
        acc_prev_c = FP32_ZERO;
      end
    end else begin
      m_prev_c   = m_reg;
      d_prev_c   = d_reg;
      acc_prev_c = acc_reg;
    end

    delta_c  = FP32_ZERO;
    weight_c = FP32_ZERO;

    if (fp32_is_neg_inf(smax_logit_i)) begin
      // Masked token (-Inf): zero probability weight, running state unchanged
      m_nxt_c   = m_prev_c;
      d_nxt_c   = d_prev_c;
      acc_nxt_c = acc_prev_c;
    end else if (fp32_is_neg_inf(m_prev_c)) begin
      // First finite token in ViT dense mode
      m_nxt_c   = smax_logit_i;
      d_nxt_c   = FP32_ONE;
      acc_nxt_c = val_fp32_c;
    end else if (fp32_gt(smax_logit_i, m_prev_c)) begin
      // New maximum: rescale prior (d, acc) by alpha = exp(m_prev - logit), add (1.0, val)
      delta_c   = fp32_sub(m_prev_c, smax_logit_i); // < 0
      weight_c  = fp32_exp_nonpos(delta_c);
      m_nxt_c   = smax_logit_i;
      d_nxt_c   = fp32_add(fp32_mul(d_prev_c, weight_c), FP32_ONE);
      acc_nxt_c = fp32_add(fp32_mul(acc_prev_c, weight_c), val_fp32_c);
    end else begin
      // Keep running maximum: scale new element by p = exp(logit - m_prev)
      delta_c   = fp32_sub(smax_logit_i, m_prev_c); // <= 0
      weight_c  = fp32_exp_nonpos(delta_c);
      m_nxt_c   = m_prev_c;
      d_nxt_c   = fp32_add(d_prev_c, weight_c);
      acc_nxt_c = fp32_add(acc_prev_c, fp32_mul(weight_c, val_fp32_c));
    end

    norm_fp32_c = smax_last_i ? fp32_div(acc_nxt_c, d_nxt_c) : FP32_ZERO;
    norm_bf16_c = fp32_to_bf16_rne(norm_fp32_c);
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      m_reg            <= FP32_NEG_INF;
      d_reg            <= FP32_ZERO;
      acc_reg          <= FP32_ZERO;
      smax_out_valid_o <= 1'b0;
      smax_out_bf16_o  <= '0;
    end else begin
      smax_out_valid_o <= smax_valid_i && smax_last_i;
      if (smax_valid_i) begin
        m_reg   <= m_nxt_c;
        d_reg   <= d_nxt_c;
        acc_reg <= acc_nxt_c;
        if (smax_last_i) begin
          smax_out_bf16_o <= norm_bf16_c;
        end
      end
    end
  end

endmodule : gc_online_softmax_sink
