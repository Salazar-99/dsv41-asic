// SPDX-License-Identifier: Apache-2.0
// Synthesizable IEEE-754 FP32 / BF16 arithmetic primitives for gc_mxu.
// Compatible with Icarus Verilog (-g2012), Verilator, and Yosys.

`ifndef GC_MXU_FP_OPS_SV
`define GC_MXU_FP_OPS_SV

`include "gc_pkg.sv"

// =============================================================================
// 1. IEEE-754 FP32 -> BF16 Round-to-Nearest-Even (RNE)
//    Bit-exact with gc_types::f32_to_bf16_rne.
// =============================================================================
module gc_fp32_to_bf16_rne import gc_pkg::*; (
  input  fp32_t in_i,
  output bf16_t out_o
);
  logic        is_nan;
  logic [31:0] rounded;

  always @(*) begin
    is_nan  = (in_i[30:23] == 8'hFF) && (in_i[22:0] != 23'd0);
    rounded = in_i + 32'h0000_7FFF + {31'd0, in_i[16]};
    if (is_nan) begin
      out_o = 16'h7FC0;
    end else begin
      out_o = rounded[31:16];
    end
  end
endmodule

// =============================================================================
// 2. IEEE-754 Single-Precision (FP32) Adder with Round-to-Nearest-Even (RNE)
//    Handles normal, subnormal, zero, cancellation, Inf, and NaN bit-exactly.
// =============================================================================
module gc_fp32_add import gc_pkg::*; (
  input  fp32_t a_i,
  input  fp32_t b_i,
  output fp32_t sum_o
);
  logic        sa, sb;
  logic [7:0]  ea, eb;
  logic [22:0] fa, fb;

  logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
  logic [7:0]  ea_eff, eb_eff;
  logic [23:0] ma, mb;

  logic        a_ge_b;
  logic        big_s, sml_s;
  logic [7:0]  big_e, sml_e;
  logic [23:0] big_m, sml_m;

  logic [7:0]  exp_diff;
  logic [26:0] sml_pre;
  logic [26:0] sml_raw;
  logic [26:0] shift_mask;
  logic        sticky_shift;
  logic [27:0] big_ext, sml_ext;
  logic        eff_sub;
  logic [27:0] res_m;

  logic [4:0]  lz;
  logic        lz_found;
  logic [26:0] norm_m;
  logic [9:0]  norm_e;
  logic [7:0]  max_lshift;

  logic        guard_b, round_b, sticky_b, lsb_b, round_up;
  logic [24:0] mant_rnd;
  logic [9:0]  final_e_ext;
  logic [22:0] final_f;

  integer      i;

  always @(*) begin
    sa = a_i[31];
    ea = a_i[30:23];
    fa = a_i[22:0];

    sb = b_i[31];
    eb = b_i[30:23];
    fb = b_i[22:0];

    a_nan  = (ea == 8'hFF) && (fa != 23'd0);
    b_nan  = (eb == 8'hFF) && (fb != 23'd0);
    a_inf  = (ea == 8'hFF) && (fa == 23'd0);
    b_inf  = (eb == 8'hFF) && (fb == 23'd0);
    a_zero = (ea == 8'd0)  && (fa == 23'd0);
    b_zero = (eb == 8'd0)  && (fb == 23'd0);

    ea_eff = (ea == 8'd0) ? 8'd1 : ea;
    eb_eff = (eb == 8'd0) ? 8'd1 : eb;
    ma     = (ea == 8'd0) ? {1'b0, fa} : {1'b1, fa};
    mb     = (eb == 8'd0) ? {1'b0, fb} : {1'b1, fb};

    a_ge_b = ({ea_eff, ma} >= {eb_eff, mb});
    if (a_ge_b) begin
      big_s = sa; big_e = ea_eff; big_m = ma;
      sml_s = sb; sml_e = eb_eff; sml_m = mb;
    end else begin
      big_s = sb; big_e = eb_eff; big_m = mb;
      sml_s = sa; sml_e = ea_eff; sml_m = ma;
    end

    exp_diff = big_e - sml_e;
    sml_pre  = {sml_m, 3'b000};
    big_ext  = {1'b0, big_m, 3'b000};

    if (exp_diff >= 8'd27) begin
      sml_raw      = 27'd0;
      shift_mask   = 27'h7FF_FFFF;
      sticky_shift = |sml_m;
    end else begin
      sml_raw      = sml_pre >> exp_diff;
      shift_mask   = (27'd1 << exp_diff) - 27'd1;
      sticky_shift = |(sml_pre & shift_mask);
    end
    sml_ext = {1'b0, sml_raw[26:1], sml_raw[0] | sticky_shift};

    eff_sub = (big_s != sml_s);
    if (eff_sub) begin
      res_m = big_ext - sml_ext;
    end else begin
      res_m = big_ext + sml_ext;
    end

    // Leading-zero count of res_m[26:0]
    lz       = 5'd27;
    lz_found = 1'b0;
    for (i = 26; i >= 0; i = i - 1) begin
      if (!lz_found && res_m[i]) begin
        lz       = 5'd26 - i[4:0];
        lz_found = 1'b1;
      end
    end

    max_lshift = big_e - 8'd1;

    if (res_m[27]) begin
      norm_m = {res_m[27:2], res_m[1] | res_m[0]};
      norm_e = {2'b00, big_e} + 10'd1;
    end else if ({3'b000, lz} <= max_lshift) begin
      norm_m = res_m[26:0] << lz;
      norm_e = {2'b00, big_e} - {5'd0, lz};
    end else begin
      norm_m = res_m[26:0] << max_lshift;
      norm_e = 10'd0;
    end

    lsb_b    = norm_m[3];
    guard_b  = norm_m[2];
    round_b  = norm_m[1];
    sticky_b = norm_m[0];
    round_up = guard_b && (round_b || sticky_b || lsb_b);

    mant_rnd = {1'b0, norm_m[26:3]} + {24'd0, round_up};

    if (norm_e == 10'd0) begin
      if (mant_rnd[23]) begin
        final_e_ext = 10'd1;
        final_f     = mant_rnd[22:0];
      end else begin
        final_e_ext = 10'd0;
        final_f     = mant_rnd[22:0];
      end
    end else begin
      if (mant_rnd[24]) begin
        final_e_ext = norm_e + 10'd1;
        final_f     = mant_rnd[23:1];
      end else begin
        final_e_ext = norm_e;
        final_f     = mant_rnd[22:0];
      end
    end

    // Final mux with IEEE-754 special cases
    if (a_nan || b_nan) begin
      sum_o = 32'h7FC0_0000;
    end else if (a_inf && b_inf) begin
      sum_o = (sa == sb) ? {sa, 8'hFF, 23'd0} : 32'h7FC0_0000;
    end else if (a_inf) begin
      sum_o = a_i;
    end else if (b_inf) begin
      sum_o = b_i;
    end else if (a_zero && b_zero) begin
      sum_o = {sa & sb, 31'd0};
    end else if (a_zero) begin
      sum_o = b_i;
    end else if (b_zero) begin
      sum_o = a_i;
    end else if (res_m == 28'd0) begin
      sum_o = 32'h0000_0000; // Exact cancellation -> +0.0 under RNE
    end else if (final_e_ext >= 10'd255) begin
      sum_o = {big_s, 8'hFF, 23'd0};
    end else begin
      sum_o = {big_s, final_e_ext[7:0], final_f};
    end
  end
endmodule

// =============================================================================
// 3. Exact BF16 x BF16 -> FP32 Multiplier (with RNE for subnormal underflow)
// =============================================================================
module gc_bf16_mul_fp32 import gc_pkg::*; (
  input  bf16_t a_i,
  input  bf16_t b_i,
  output fp32_t prod_o
);
  logic               sa, sb, ps;
  logic [7:0]         ea, eb;
  logic [6:0]         ma, mb;
  logic               a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;

  logic [2:0]         lza, lzb;
  logic               fnda, fndb;
  logic [7:0]         sig_a, sig_b;
  logic signed [10:0] ea_eff, eb_eff, p_exp;

  logic [15:0]        p_man;
  logic [22:0]        norm_frac;

  // Subnormal rounding path
  logic signed [10:0] sub_sh;
  logic [26:0]        sub_pre, sub_raw, sub_mask;
  logic               sub_sticky, sub_rup;
  logic [24:0]        sub_rnd;

  integer             k;

  always @(*) begin
    sa = a_i[15]; ea = a_i[14:7]; ma = a_i[6:0];
    sb = b_i[15]; eb = b_i[14:7]; mb = b_i[6:0];
    ps = sa ^ sb;

    a_nan  = (ea == 8'hFF) && (ma != 7'd0);
    b_nan  = (eb == 8'hFF) && (mb != 7'd0);
    a_inf  = (ea == 8'hFF) && (ma == 7'd0);
    b_inf  = (eb == 8'hFF) && (mb == 7'd0);
    a_zero = (ea == 8'd0)  && (ma == 7'd0);
    b_zero = (eb == 8'd0)  && (mb == 7'd0);

    // Normalize subnormal BF16 inputs if any
    lza  = 3'd0;
    fnda = 1'b0;
    for (k = 6; k >= 0; k = k - 1) begin
      if (!fnda && ma[k]) begin
        lza  = 3'd6 - k[2:0];
        fnda = 1'b1;
      end
    end

    lzb  = 3'd0;
    fndb = 1'b0;
    for (k = 6; k >= 0; k = k - 1) begin
      if (!fndb && mb[k]) begin
        lzb  = 3'd6 - k[2:0];
        fndb = 1'b1;
      end
    end

    if (ea == 8'd0) begin
      sig_a  = {1'b0, ma} << (lza + 3'd1);
      ea_eff = -$signed({8'd0, lza});
    end else begin
      sig_a  = {1'b1, ma};
      ea_eff = $signed({3'b000, ea});
    end

    if (eb == 8'd0) begin
      sig_b  = {1'b0, mb} << (lzb + 3'd1);
      eb_eff = -$signed({8'd0, lzb});
    end else begin
      sig_b  = {1'b1, mb};
      eb_eff = $signed({3'b000, eb});
    end

    p_man = sig_a * sig_b;
    if (p_man[15]) begin
      norm_frac = {p_man[14:0], 8'd0};
      p_exp     = ea_eff + eb_eff - 11'sd126;
    end else begin
      norm_frac = {p_man[13:0], 9'd0};
      p_exp     = ea_eff + eb_eff - 11'sd127;
    end

    // Subnormal shift/RNE if p_exp <= 0
    sub_sh     = 11'sd1 - p_exp;
    sub_pre    = {1'b1, norm_frac, 3'b000};
    sub_raw    = 27'd0;
    sub_mask   = 27'd0;
    sub_sticky = 1'b0;
    sub_rup    = 1'b0;
    sub_rnd    = 25'd0;

    if (sub_sh > 11'sd0 && sub_sh < 11'sd26) begin
      sub_raw    = sub_pre >> sub_sh[4:0];
      sub_mask   = (27'd1 << sub_sh[4:0]) - 27'd1;
      sub_sticky = |(sub_pre & sub_mask);
      sub_rup    = sub_raw[2] && (sub_raw[1] || sub_raw[0] || sub_sticky || sub_raw[3]);
      sub_rnd    = {1'b0, sub_raw[26:3]} + {24'd0, sub_rup};
    end

    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) begin
      prod_o = 32'h7FC0_0000;
    end else if (a_inf || b_inf) begin
      prod_o = {ps, 8'hFF, 23'd0};
    end else if (a_zero || b_zero) begin
      prod_o = {ps, 31'd0};
    end else if (p_exp >= 11'sd255) begin
      prod_o = {ps, 8'hFF, 23'd0};
    end else if (p_exp >= 11'sd1) begin
      prod_o = {ps, p_exp[7:0], norm_frac};
    end else if (sub_sh < 11'sd26) begin
      if (sub_rnd[23]) begin
        prod_o = {ps, 8'd1, sub_rnd[22:0]};
      end else begin
        prod_o = {ps, 8'd0, sub_rnd[22:0]};
      end
    end else begin
      prod_o = {ps, 31'd0};
    end
  end
endmodule

// =============================================================================
// 4. Exact Signed 42-bit Integer * 2^(exp_i) -> IEEE-754 FP32 (RNE)
//    Used by MXFP4 x FP8 and FP8 x FP8 exact block-32 dot-product path.
// =============================================================================
module gc_int42_scale_to_fp32_rne import gc_pkg::*; (
  input  logic signed [41:0] sum_i,
  input  logic signed [10:0] exp_i,
  output fp32_t              out_o
);
  logic               sign;
  logic [41:0]        mag;
  logic [5:0]         msb;
  logic               msb_found;
  logic [41:0]        aligned;
  logic signed [10:0] fp_exp;

  logic               lsb_b, guard_b, round_b, sticky_b, round_up;
  logic [24:0]        mant_rnd;
  logic signed [10:0] final_e;
  logic [22:0]        final_f;

  // Subnormal shift path
  logic signed [10:0] sub_sh;
  logic [41:0]        sub_raw, sub_mask;
  logic               sub_sticky_lo, sub_rup;
  logic [24:0]        sub_rnd;

  integer             j;

  always @(*) begin
    sign = sum_i[41];
    mag  = sign ? (~sum_i + 42'd1) : sum_i;

    msb       = 6'd0;
    msb_found = 1'b0;
    for (j = 41; j >= 0; j = j - 1) begin
      if (!msb_found && mag[j]) begin
        msb       = j[5:0];
        msb_found = 1'b1;
      end
    end

    aligned = mag << (6'd41 - msb);
    fp_exp  = exp_i + $signed({5'd0, msb}) + 11'sd127;

    // Normal RNE path (aligned[41] == 1, [40:18] == 23-bit frac)
    lsb_b    = aligned[18];
    guard_b  = aligned[17];
    round_b  = aligned[16];
    sticky_b = |aligned[15:0];
    round_up = guard_b && (round_b || sticky_b || lsb_b);
    mant_rnd = {1'b0, aligned[41:18]} + {24'd0, round_up};

    if (mant_rnd[24]) begin
      final_e = fp_exp + 11'sd1;
      final_f = mant_rnd[23:1];
    end else begin
      final_e = fp_exp;
      final_f = mant_rnd[22:0];
    end

    // Subnormal RNE path (fp_exp <= 0)
    sub_sh        = 11'sd1 - fp_exp;
    sub_raw       = 42'd0;
    sub_mask      = 42'd0;
    sub_sticky_lo = 1'b0;
    sub_rup       = 1'b0;
    sub_rnd       = 25'd0;

    if (sub_sh > 11'sd0 && sub_sh < 11'sd26) begin
      sub_raw       = aligned >> sub_sh[4:0];
      sub_mask      = (42'd1 << sub_sh[4:0]) - 42'd1;
      sub_sticky_lo = |(aligned & sub_mask);
      sub_rup       = sub_raw[17] && (sub_raw[16] || (|sub_raw[15:0]) || sub_sticky_lo || sub_raw[18]);
      sub_rnd       = {1'b0, sub_raw[41:18]} + {24'd0, sub_rup};
    end

    if (sum_i == 42'sd0) begin
      out_o = 32'h0000_0000;
    end else if (fp_exp >= 11'sd1) begin
      if (final_e >= 11'sd255) begin
        out_o = {sign, 8'hFF, 23'd0};
      end else begin
        out_o = {sign, final_e[7:0], final_f};
      end
    end else if (sub_sh < 11'sd26) begin
      if (sub_rnd[23]) begin
        out_o = {sign, 8'd1, sub_rnd[22:0]};
      end else begin
        out_o = {sign, 8'd0, sub_rnd[22:0]};
      end
    end else begin
      out_o = {sign, 31'd0};
    end
  end
endmodule

// =============================================================================
// 5. 2-Stage Pipelined Signed 42-bit Integer * 2^(exp_i) -> IEEE-754 FP32 (RNE)
//    Breaks the 42-bit abs + LZD + barrel-shift + RNE path for 1.5 GHz closure.
// =============================================================================
module gc_int42_scale_to_fp32_pipe import gc_pkg::*; (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               en_i,
  input  logic signed [41:0] sum_i,
  input  logic signed [10:0] exp_i,
  output fp32_t              out_o
);
  // Stage 0: abs(sum_i) + 42-bit MSB priority encoder
  logic               s0_zero_q, s0_sign_q;
  logic [41:0]        s0_mag_q;
  logic [5:0]         s0_msb_q;
  logic signed [10:0] s0_exp_q;

  logic        sign_c;
  logic [41:0] mag_c;
  logic [5:0]  msb_c;
  logic        msb_found_c;
  integer      j;

  always @(*) begin
    sign_c = sum_i[41];
    mag_c  = sign_c ? (~sum_i + 42'd1) : sum_i;
    msb_c       = 6'd0;
    msb_found_c = 1'b0;
    for (j = 41; j >= 0; j = j - 1) begin
      if (!msb_found_c && mag_c[j]) begin
        msb_c       = j[5:0];
        msb_found_c = 1'b1;
      end
    end
  end

  // Stage 1: Normalize shift + Normal/Subnormal RNE round & pack
  logic [41:0]        aligned;
  logic signed [10:0] fp_exp;
  logic               lsb_b, guard_b, round_b, sticky_b, round_up;
  logic [24:0]        mant_rnd;
  logic signed [10:0] final_e;
  logic [22:0]        final_f;
  logic signed [10:0] sub_sh;
  logic [41:0]        sub_raw, sub_mask;
  logic               sub_sticky_lo, sub_rup;
  logic [24:0]        sub_rnd;
  fp32_t              out_s1_c;

  always @(*) begin
    aligned  = s0_mag_q << (6'd41 - s0_msb_q);
    fp_exp   = s0_exp_q + $signed({5'd0, s0_msb_q}) + 11'sd127;

    lsb_b    = aligned[18];
    guard_b  = aligned[17];
    round_b  = aligned[16];
    sticky_b = |aligned[15:0];
    round_up = guard_b && (round_b || sticky_b || lsb_b);
    mant_rnd = {1'b0, aligned[41:18]} + {24'd0, round_up};

    if (mant_rnd[24]) begin
      final_e = fp_exp + 11'sd1;
      final_f = mant_rnd[23:1];
    end else begin
      final_e = fp_exp;
      final_f = mant_rnd[22:0];
    end

    sub_sh        = 11'sd1 - fp_exp;
    sub_raw       = 42'd0;
    sub_mask      = 42'd0;
    sub_sticky_lo = 1'b0;
    sub_rup       = 1'b0;
    sub_rnd       = 25'd0;

    if (sub_sh > 11'sd0 && sub_sh < 11'sd26) begin
      sub_raw       = aligned >> sub_sh[4:0];
      sub_mask      = (42'd1 << sub_sh[4:0]) - 42'd1;
      sub_sticky_lo = |(aligned & sub_mask);
      sub_rup       = sub_raw[17] && (sub_raw[16] || (|sub_raw[15:0]) || sub_sticky_lo || sub_raw[18]);
      sub_rnd       = {1'b0, sub_raw[41:18]} + {24'd0, sub_rup};
    end

    if (s0_zero_q) begin
      out_s1_c = 32'h0000_0000;
    end else if (fp_exp >= 11'sd1) begin
      if (final_e >= 11'sd255)
        out_s1_c = {s0_sign_q, 8'hFF, 23'd0};
      else
        out_s1_c = {s0_sign_q, final_e[7:0], final_f};
    end else if (sub_sh < 11'sd26) begin
      if (sub_rnd[23])
        out_s1_c = {s0_sign_q, 8'd1, sub_rnd[22:0]};
      else
        out_s1_c = {s0_sign_q, 8'd0, sub_rnd[22:0]};
    end else begin
      out_s1_c = {s0_sign_q, 31'd0};
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_zero_q <= 1'b1;
      s0_sign_q <= 1'b0;
      s0_mag_q  <= 42'd0;
      s0_msb_q  <= 6'd0;
      s0_exp_q  <= 11'sd0;
      out_o     <= 32'd0;
    end else if (en_i) begin
      s0_zero_q <= (sum_i == 42'sd0);
      s0_sign_q <= sign_c;
      s0_mag_q  <= mag_c;
      s0_msb_q  <= msb_c;
      s0_exp_q  <= exp_i;
      out_o     <= out_s1_c;
    end
  end
endmodule

// =============================================================================
// 6. 2-Stage Pipelined BF16 x BF16 -> FP32 Multiplier (1.5 GHz)
// =============================================================================
module gc_bf16_mul_fp32_pipe import gc_pkg::*; (
  input  logic  clk,
  input  logic  rst_n,
  input  logic  en_i,
  input  bf16_t a_i,
  input  bf16_t b_i,
  output fp32_t prod_o
);
  logic               s0_ps_q, s0_nan_q, s0_inf_q, s0_zero_q;
  logic [15:0]        s0_pman_q;
  logic signed [10:0] s0_esum_q;

  logic sa, sb, a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
  logic [7:0] ea, eb;
  logic [6:0] ma, mb;
  logic [2:0] lza, lzb;
  logic fnda, fndb;
  logic [7:0] sig_a, sig_b;
  logic signed [10:0] ea_eff, eb_eff;
  integer k;

  always @(*) begin
    sa = a_i[15]; ea = a_i[14:7]; ma = a_i[6:0];
    sb = b_i[15]; eb = b_i[14:7]; mb = b_i[6:0];
    a_nan  = (ea == 8'hFF) && (ma != 7'd0);
    b_nan  = (eb == 8'hFF) && (mb != 7'd0);
    a_inf  = (ea == 8'hFF) && (ma == 7'd0);
    b_inf  = (eb == 8'hFF) && (mb == 7'd0);
    a_zero = (ea == 8'd0)  && (ma == 7'd0);
    b_zero = (eb == 8'd0)  && (mb == 7'd0);
    lza = 3'd0; fnda = 1'b0;
    for (k = 6; k >= 0; k = k - 1) if (!fnda && ma[k]) begin lza = 3'd6 - k[2:0]; fnda = 1'b1; end
    lzb = 3'd0; fndb = 1'b0;
    for (k = 6; k >= 0; k = k - 1) if (!fndb && mb[k]) begin lzb = 3'd6 - k[2:0]; fndb = 1'b1; end
    sig_a  = (ea == 8'd0) ? ({1'b0, ma} << (lza + 3'd1)) : {1'b1, ma};
    ea_eff = (ea == 8'd0) ? -$signed({8'd0, lza}) : $signed({3'b000, ea});
    sig_b  = (eb == 8'd0) ? ({1'b0, mb} << (lzb + 3'd1)) : {1'b1, mb};
    eb_eff = (eb == 8'd0) ? -$signed({8'd0, lzb}) : $signed({3'b000, eb});
  end

  logic [22:0] norm_frac;
  logic signed [10:0] p_exp, sub_sh;
  logic [26:0] sub_pre, sub_raw, sub_mask;
  logic sub_sticky, sub_rup;
  logic [24:0] sub_rnd;
  fp32_t prod_s1_c;

  always @(*) begin
    if (s0_pman_q[15]) begin
      norm_frac = {s0_pman_q[14:0], 8'd0};
      p_exp     = s0_esum_q - 11'sd126;
    end else begin
      norm_frac = {s0_pman_q[13:0], 9'd0};
      p_exp     = s0_esum_q - 11'sd127;
    end
    sub_sh = 11'sd1 - p_exp;
    sub_pre = {1'b1, norm_frac, 3'b000};
    sub_raw = 27'd0; sub_mask = 27'd0; sub_sticky = 1'b0; sub_rup = 1'b0; sub_rnd = 25'd0;
    if (sub_sh > 11'sd0 && sub_sh < 11'sd26) begin
      sub_raw    = sub_pre >> sub_sh[4:0];
      sub_mask   = (27'd1 << sub_sh[4:0]) - 27'd1;
      sub_sticky = |(sub_pre & sub_mask);
      sub_rup    = sub_raw[2] && (sub_raw[1] || sub_raw[0] || sub_sticky || sub_raw[3]);
      sub_rnd    = {1'b0, sub_raw[26:3]} + {24'd0, sub_rup};
    end
    if (s0_nan_q)                   prod_s1_c = 32'h7FC0_0000;
    else if (s0_inf_q)              prod_s1_c = {s0_ps_q, 8'hFF, 23'd0};
    else if (s0_zero_q)             prod_s1_c = {s0_ps_q, 31'd0};
    else if (p_exp >= 11'sd255)     prod_s1_c = {s0_ps_q, 8'hFF, 23'd0};
    else if (p_exp >= 11'sd1)       prod_s1_c = {s0_ps_q, p_exp[7:0], norm_frac};
    else if (sub_sh < 11'sd26)      prod_s1_c = sub_rnd[23] ? {s0_ps_q, 8'd1, sub_rnd[22:0]} : {s0_ps_q, 8'd0, sub_rnd[22:0]};
    else                            prod_s1_c = {s0_ps_q, 31'd0};
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_ps_q <= 1'b0; s0_nan_q <= 1'b0; s0_inf_q <= 1'b0; s0_zero_q <= 1'b1;
      s0_pman_q <= 16'd0; s0_esum_q <= 11'sd0;
      prod_o <= 32'd0;
    end else if (en_i) begin
      s0_ps_q   <= sa ^ sb;
      s0_nan_q  <= a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero);
      s0_inf_q  <= a_inf || b_inf;
      s0_zero_q <= a_zero || b_zero;
      s0_pman_q <= sig_a * sig_b;
      s0_esum_q <= ea_eff + eb_eff;
      prod_o    <= prod_s1_c;
    end
  end
endmodule

`endif // GC_MXU_FP_OPS_SV
