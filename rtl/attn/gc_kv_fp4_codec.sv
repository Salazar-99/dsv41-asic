// SPDX-License-Identifier: Apache-2.0
// gc_kv_fp4_codec.sv — Inline Streaming KV-FP4 Compressor & Decompressor
// Supports KV_FP4_GRP32_E8M0 (power-of-2 E8M0 scale) and KV_FP4_GRP16_E4M3 (E4M3 scale).
// Strictly synthesizable SystemVerilog-2012 (0 ULP bit-exact unpack & RNE E2M1 pack).

`include "gc_pkg.sv"

module gc_kv_fp4_codec import gc_pkg::*; #(
  parameter int unsigned HEAD_DIM = 32
) (
  input  logic            clk,
  input  logic            rst_n,
  input  kv_fp4_mode_e    kv_mode_i,
  // Pack path: BF16x32 -> FP4x32 + scale
  input  logic            kv_pack_valid_i,
  output logic            kv_pack_ready_o,
  input  block32_bf16_t   kv_bf16_in_i,
  output logic            kv_pack_out_valid_o,
  output block32_fp4_t    kv_fp4_out_o,
  // Unpack path: FP4x32 + scale -> BF16x32
  input  logic            kv_unpack_valid_i,
  output logic            kv_unpack_ready_o,
  input  block32_fp4_t    kv_fp4_in_i,
  output logic            kv_unpack_out_valid_o,
  output block32_bf16_t   kv_bf16_out_o
);

  // Unused parameter tie-off for clean lint
  localparam int unsigned UNUSED_HD = HEAD_DIM;

  // Always ready (1-cycle registered pipeline, no combinational valid->ready loop)
  assign kv_pack_ready_o   = 1'b1;
  assign kv_unpack_ready_o = 1'b1;

  // ===========================================================================
  // Helper Functions (Pure Combinational, Synthesizable SV-2012)
  // ===========================================================================

  // Sanitize BF16 magnitude: flush subnormals (exp==0) and NaN/Inf (exp==255)
  function automatic logic [14:0] bf16_clean_mag(input logic [15:0] x);
    logic [7:0] exp_v;
    logic [6:0] man_v;
    begin
      exp_v = x[14:7];
      man_v = x[6:0];
      if (exp_v == 8'h00) begin
        bf16_clean_mag = 15'd0;
      end else if (exp_v == 8'hFF) begin
        // NaN -> 0, Inf -> max finite BF16
        bf16_clean_mag = (man_v != 7'd0) ? 15'd0 : 15'h7F7F;
      end else begin
        bf16_clean_mag = x[14:0];
      end
    end
  endfunction

  // Compute E8M0 scale = ceil_pow2(max(amax, 1e-30) / 6.0), matching gc-types::round_scale_e8m0
  function automatic e8m0_t compute_e8m0_scale(input logic [14:0] amax_mag);
    logic [7:0] e_v;
    logic [6:0] m_v;
    logic [8:0] sc_v;
    begin
      e_v = amax_mag[14:7];
      m_v = amax_mag[6:0];
      // 1e-30 / 6 -> 2^-102 -> biased 25; BF16 E <= 27 is < 1e-30
      if (e_v <= 8'd27) begin
        compute_e8m0_scale = 8'd25;
      end else begin
        // 1.M <= 1.5 (m_v <= 64) -> ceil_pow2(1.M * 2^e / 6) = 2^(e-2)
        // 1.M >  1.5 (m_v >  64) -> ceil_pow2(1.M * 2^e / 6) = 2^(e-1)
        if (m_v <= 7'd64)
          sc_v = {1'b0, e_v} - 9'd2;
        else
          sc_v = {1'b0, e_v} - 9'd1;
        if (sc_v > 9'd254)
          compute_e8m0_scale = 8'd254;
        else
          compute_e8m0_scale = sc_v[7:0];
      end
    end
  endfunction

  // Compute E4M3 scale = ceil_e4m3(amax / 6.0) clamped to [0x01, 0x7E], matching kv_fp4.cu
  function automatic logic [7:0] compute_e4m3_scale(input logic [14:0] amax_mag);
    logic [7:0]  e_v;
    logic [6:0]  m_v;
    logic [7:0]  mant_full; // 128 + m_v
    logic signed [9:0] e4_exp;
    logic [2:0]  e4_man;
    begin
      e_v       = amax_mag[14:7];
      m_v       = amax_mag[6:0];
      mant_full = {1'b1, m_v};

      // Exact subnormal & boundary thresholds: 6 * s * 2^-9 for s = 1..8
      if (amax_mag <= 15'h3C40) begin        // <= 1.5    * 2^-7 (s=1)
        compute_e4m3_scale = 8'h01;
      end else if (amax_mag <= 15'h3CC0) begin // <= 1.5    * 2^-6 (s=2)
        compute_e4m3_scale = 8'h02;
      end else if (amax_mag <= 15'h3D10) begin // <= 1.125  * 2^-5 (s=3)
        compute_e4m3_scale = 8'h03;
      end else if (amax_mag <= 15'h3D40) begin // <= 1.5    * 2^-5 (s=4)
        compute_e4m3_scale = 8'h04;
      end else if (amax_mag <= 15'h3D70) begin // <= 1.875  * 2^-5 (s=5)
        compute_e4m3_scale = 8'h05;
      end else if (amax_mag <= 15'h3D90) begin // <= 1.125  * 2^-4 (s=6)
        compute_e4m3_scale = 8'h06;
      end else if (amax_mag <= 15'h3DA8) begin // <= 1.3125 * 2^-4 (s=7)
        compute_e4m3_scale = 8'h07;
      end else if (amax_mag <= 15'h3DC0) begin // <= 1.5    * 2^-4 (s=8 -> e=1,m=0)
        compute_e4m3_scale = 8'h08;
      end else begin
        // Normal E4M3 range: compare 128+m_v against 12*(8+m) and 24*(8+m)
        if (mant_full <= 8'd132) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd123;
          e4_man = 3'd3;
        end else if (mant_full <= 8'd144) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd123;
          e4_man = 3'd4;
        end else if (mant_full <= 8'd156) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd123;
          e4_man = 3'd5;
        end else if (mant_full <= 8'd168) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd123;
          e4_man = 3'd6;
        end else if (mant_full <= 8'd180) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd123;
          e4_man = 3'd7;
        end else if (mant_full <= 8'd192) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd122;
          e4_man = 3'd0;
        end else if (mant_full <= 8'd216) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd122;
          e4_man = 3'd1;
        end else if (mant_full <= 8'd240) begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd122;
          e4_man = 3'd2;
        end else begin
          e4_exp = $signed({2'b00, e_v}) - 10'sd122;
          e4_man = 3'd3;
        end

        if ((e4_exp > 10'sd15) || ((e4_exp == 10'sd15) && (e4_man == 3'd7)))
          compute_e4m3_scale = 8'h7E; // Saturate at max normal E4M3 (448.0)
        else
          compute_e4m3_scale = {1'b0, e4_exp[3:0], e4_man};
      end
    end
  endfunction

  // Decode scale byte into unified exact integer form: scale = s_man * 2^s_exp
  // E8M0: s_man = 8, s_exp = scale - 130  (so 8 * 2^(scale-130) = 2^(scale-127))
  // E4M3: if e==0: s_man = m, s_exp = -9; else: s_man = 8+m, s_exp = e - 10
  function automatic logic [3:0] decode_scale_man(
    input kv_fp4_mode_e mode,
    input logic [7:0]   sc_byte
  );
    begin
      if (mode == KV_FP4_GRP32_E8M0) begin
        decode_scale_man = 4'd8;
      end else begin
        if (sc_byte[6:0] == 7'h7F) begin
          decode_scale_man = 4'd0; // Guard E4M3 NaN -> 0
        end else if (sc_byte[6:3] == 4'd0) begin
          decode_scale_man = {1'b0, sc_byte[2:0]};
        end else begin
          decode_scale_man = {1'b1, sc_byte[2:0]};
        end
      end
    end
  endfunction

  function automatic logic signed [9:0] decode_scale_exp(
    input kv_fp4_mode_e mode,
    input logic [7:0]   sc_byte
  );
    logic [7:0] sc_clamped;
    begin
      if (mode == KV_FP4_GRP32_E8M0) begin
        sc_clamped       = (sc_byte == 8'hFF) ? 8'hFE : sc_byte;
        decode_scale_exp = $signed({2'b00, sc_clamped}) - 10'sd130;
      end else begin
        if (sc_byte[6:3] == 4'd0)
          decode_scale_exp = -10'sd9;
        else
          decode_scale_exp = $signed({6'b000000, sc_byte[6:3]}) - 10'sd10;
      end
    end
  endfunction

  // Exact RNE quantization of a single BF16 value to E2M1 given scale = s_man * 2^s_exp
  function automatic logic [3:0] quantize_bf16_to_e2m1(
    input logic [15:0]       x_bf16,
    input logic [3:0]        s_man,
    input logic signed [9:0] s_exp
  );
    logic        sgn;
    logic [14:0] mag;
    logic [7:0]  ex;
    logic [6:0]  mx;
    logic signed [10:0] sh;
    logic [17:0] lhs;
    logic [17:0] rhs_1, rhs_3, rhs_5, rhs_7, rhs_10, rhs_14, rhs_20;
    logic [2:0]  code;
    logic [3:0]  sh_u;
    begin
      sgn = x_bf16[15];
      mag = bf16_clean_mag(x_bf16);
      ex  = mag[14:7];
      mx  = mag[6:0];

      if ((mag == 15'd0) || (s_man == 4'd0)) begin
        code = 3'd0;
      end else begin
        // Compare |x| = (128+mx)*2^(ex-134) vs (T4 * s_man) * 2^(s_exp-2)
        // sh = (ex - 134) - (s_exp - 2) = ex - s_exp - 132
        sh = $signed({3'b000, ex}) - $signed({s_exp[9], s_exp}) - 11'sd132;
        if (sh >= 11'sd4) begin
          code = 3'd7;
        end else if (sh <= -11'sd8) begin
          code = 3'd0;
        end else begin
          sh_u   = sh[3:0] + 4'd7; // in [0, 10]
          lhs    = {10'd0, 1'b1, mx} << sh_u;
          rhs_1  = ({14'd0, s_man} * 18'd1)  << 7;
          rhs_3  = ({14'd0, s_man} * 18'd3)  << 7;
          rhs_5  = ({14'd0, s_man} * 18'd5)  << 7;
          rhs_7  = ({14'd0, s_man} * 18'd7)  << 7;
          rhs_10 = ({14'd0, s_man} * 18'd10) << 7;
          rhs_14 = ({14'd0, s_man} * 18'd14) << 7;
          rhs_20 = ({14'd0, s_man} * 18'd20) << 7;

          // RNE ties-to-even midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
          if (lhs <= rhs_1)       code = 3'd0;
          else if (lhs <  rhs_3)  code = 3'd1;
          else if (lhs <= rhs_5)  code = 3'd2;
          else if (lhs <  rhs_7)  code = 3'd3;
          else if (lhs <= rhs_10) code = 3'd4;
          else if (lhs <  rhs_14) code = 3'd5;
          else if (lhs <= rhs_20) code = 3'd6;
          else                    code = 3'd7;
        end
      end
      quantize_bf16_to_e2m1 = {sgn, code};
    end
  endfunction

  // Bit-exact 0 ULP unpack of E2M1 * (s_man * 2^s_exp) -> BF16
  function automatic logic [15:0] dequantize_e2m1_to_bf16(
    input logic [3:0]        nib,
    input logic [3:0]        s_man,
    input logic signed [9:0] s_exp
  );
    logic        sgn;
    logic [2:0]  mag;
    logic [3:0]  e_mag2; // 2 * E2M1_MAG: {0,1,2,3,4,6,8,12}
    logic [7:0]  prod;   // max 12 * 15 = 180 (fits in 8 bits -> 0 rounding loss in BF16!)
    logic [2:0]  msb;
    logic [7:0]  norm_p;
    logic signed [10:0] bf_exp;
    begin
      sgn = nib[3];
      mag = nib[2:0];
      case (mag)
        3'd0:    e_mag2 = 4'd0;
        3'd1:    e_mag2 = 4'd1;
        3'd2:    e_mag2 = 4'd2;
        3'd3:    e_mag2 = 4'd3;
        3'd4:    e_mag2 = 4'd4;
        3'd5:    e_mag2 = 4'd6;
        3'd6:    e_mag2 = 4'd8;
        default: e_mag2 = 4'd12;
      endcase

      prod = {4'd0, e_mag2} * {4'd0, s_man};
      if (prod == 8'd0) begin
        dequantize_e2m1_to_bf16 = {sgn, 15'd0};
      end else begin
        if      (prod[7]) msb = 3'd7;
        else if (prod[6]) msb = 3'd6;
        else if (prod[5]) msb = 3'd5;
        else if (prod[4]) msb = 3'd4;
        else if (prod[3]) msb = 3'd3;
        else if (prod[2]) msb = 3'd2;
        else if (prod[1]) msb = 3'd1;
        else              msb = 3'd0;

        norm_p = prod << (3'd7 - msb);
        // |val| = prod * 2^(s_exp - 1) = (1.norm_p[6:0]) * 2^(s_exp - 1 + msb)
        bf_exp = 11'sd126 + $signed({s_exp[9], s_exp}) + $signed({8'd0, msb});
        if (bf_exp <= 11'sd0) begin
          dequantize_e2m1_to_bf16 = {sgn, 15'd0};
        end else if (bf_exp >= 11'sd255) begin
          dequantize_e2m1_to_bf16 = {sgn, 8'hFE, 7'h7F}; // Clamp max finite
        end else begin
          dequantize_e2m1_to_bf16 = {sgn, bf_exp[7:0], norm_p[6:0]};
        end
      end
    end
  endfunction

  // ===========================================================================
  // 3-Stage Pipelined Pack Datapath (Balanced Binary Tree + Scale + Quant)
  // Stage 0: 32 -> 8 binary max-abs tree (2 levels)
  // Stage 1:  8 -> 1 binary max-abs tree (3 levels) + scale compute/decode
  // Stage 2: 32-lane parallel E2M1 quantization -> registered output
  // ===========================================================================
  logic [511:0]       in_bf16_flat;
  logic [14:0]        lane_mag_c [0:31];
  logic [14:0]        max_l1_c   [0:15];
  logic [14:0]        max_l2_c   [0:7];

  // Stage 0 registers
  logic               p0_valid_q;
  kv_fp4_mode_e       p0_mode_q;
  logic [511:0]       p0_bf16_q;
  logic [14:0]        p0_max8_q  [0:7];

  // Stage 1 combinational (8 -> 1 tree + scale) & registers
  logic [14:0]        max_l3_c   [0:3];
  logic [14:0]        max_l4_c   [0:1];
  logic [14:0]        pack_amax_c;
  logic [7:0]         pack_scale_byte_c;
  logic [3:0]         pack_s_man_c;
  logic signed [9:0]  pack_s_exp_c;

  logic               p1_valid_q;
  logic [511:0]       p1_bf16_q;
  logic [7:0]         p1_scale_byte_q;
  logic [3:0]         p1_s_man_q;
  logic signed [9:0]  p1_s_exp_q;

  // Stage 2 combinational (32-lane quant)
  logic [127:0]       pack_elems_flat;
  block32_fp4_t       pack_out_c;

  assign in_bf16_flat = kv_bf16_in_i;

  genvar gi;
  generate
    for (gi = 0; gi < 32; gi = gi + 1) begin : gen_pack_mag
      assign lane_mag_c[gi] = bf16_clean_mag(in_bf16_flat[gi*16 +: 16]);
    end
    for (gi = 0; gi < 16; gi = gi + 1) begin : gen_max_l1
      assign max_l1_c[gi] = (lane_mag_c[2*gi] >= lane_mag_c[2*gi+1]) ? lane_mag_c[2*gi] : lane_mag_c[2*gi+1];
    end
    for (gi = 0; gi < 8; gi = gi + 1) begin : gen_max_l2
      assign max_l2_c[gi] = (max_l1_c[2*gi] >= max_l1_c[2*gi+1]) ? max_l1_c[2*gi] : max_l1_c[2*gi+1];
    end
    for (gi = 0; gi < 4; gi = gi + 1) begin : gen_max_l3
      assign max_l3_c[gi] = (p0_max8_q[2*gi] >= p0_max8_q[2*gi+1]) ? p0_max8_q[2*gi] : p0_max8_q[2*gi+1];
    end
    for (gi = 0; gi < 2; gi = gi + 1) begin : gen_max_l4
      assign max_l4_c[gi] = (max_l3_c[2*gi] >= max_l3_c[2*gi+1]) ? max_l3_c[2*gi] : max_l3_c[2*gi+1];
    end
  endgenerate

  always @* begin
    pack_amax_c = (max_l4_c[0] >= max_l4_c[1]) ? max_l4_c[0] : max_l4_c[1];

    if (p0_mode_q == KV_FP4_GRP32_E8M0)
      pack_scale_byte_c = compute_e8m0_scale(pack_amax_c);
    else
      pack_scale_byte_c = compute_e4m3_scale(pack_amax_c);

    pack_s_man_c = decode_scale_man(p0_mode_q, pack_scale_byte_c);
    pack_s_exp_c = decode_scale_exp(p0_mode_q, pack_scale_byte_c);
  end

  generate
    for (gi = 0; gi < 32; gi = gi + 1) begin : gen_pack_quant
      assign pack_elems_flat[gi*4 +: 4] = quantize_bf16_to_e2m1(
        p1_bf16_q[gi*16 +: 16], p1_s_man_q, p1_s_exp_q
      );
    end
  endgenerate

  assign pack_out_c = {p1_scale_byte_q, pack_elems_flat};

  // ===========================================================================
  // Combinational Unpack Datapath (Flat Bit-Slices)
  // ===========================================================================
  logic [127:0]       in_elems_flat;
  logic [3:0]         unpack_s_man_c;
  logic signed [9:0]  unpack_s_exp_c;
  logic [511:0]       unpack_bf16_flat;
  block32_bf16_t      unpack_out_c;

  assign in_elems_flat = kv_fp4_in_i.elems;

  always @* begin
    unpack_s_man_c = decode_scale_man(kv_mode_i, kv_fp4_in_i.scale);
    unpack_s_exp_c = decode_scale_exp(kv_mode_i, kv_fp4_in_i.scale);
  end

  generate
    for (gi = 0; gi < 32; gi = gi + 1) begin : gen_unpack_dequant
      assign unpack_bf16_flat[gi*16 +: 16] = dequantize_e2m1_to_bf16(
        in_elems_flat[gi*4 +: 4], unpack_s_man_c, unpack_s_exp_c
      );
    end
  endgenerate

  assign unpack_out_c = unpack_bf16_flat;

  // ===========================================================================
  // Pipeline Registers (Pack: 3-cycle latency II=1; Unpack: 1-cycle latency II=1)
  // ===========================================================================
  always_ff @(posedge clk or negedge rst_n) begin
    integer k;
    if (!rst_n) begin
      p0_valid_q            <= 1'b0;
      p0_mode_q             <= KV_FP4_GRP32_E8M0;
      p0_bf16_q             <= 512'd0;
      for (k = 0; k < 8; k = k + 1) p0_max8_q[k] <= 15'd0;

      p1_valid_q            <= 1'b0;
      p1_bf16_q             <= 512'd0;
      p1_scale_byte_q       <= 8'd0;
      p1_s_man_q            <= 4'd0;
      p1_s_exp_q            <= 10'sd0;

      kv_pack_out_valid_o   <= 1'b0;
      kv_fp4_out_o          <= '0;
      kv_unpack_out_valid_o <= 1'b0;
      kv_bf16_out_o         <= '0;
    end else begin
      // Pack Stage 0
      p0_valid_q <= kv_pack_valid_i;
      if (kv_pack_valid_i) begin
        p0_mode_q <= kv_mode_i;
        p0_bf16_q <= in_bf16_flat;
        for (k = 0; k < 8; k = k + 1) p0_max8_q[k] <= max_l2_c[k];
      end

      // Pack Stage 1
      p1_valid_q <= p0_valid_q;
      if (p0_valid_q) begin
        p1_bf16_q       <= p0_bf16_q;
        p1_scale_byte_q <= pack_scale_byte_c;
        p1_s_man_q      <= pack_s_man_c;
        p1_s_exp_q      <= pack_s_exp_c;
      end

      // Pack Stage 2 (Output)
      kv_pack_out_valid_o <= p1_valid_q;
      if (p1_valid_q) begin
        kv_fp4_out_o <= pack_out_c;
      end

      // Unpack Stage 0 (Output)
      kv_unpack_out_valid_o <= kv_unpack_valid_i;
      if (kv_unpack_valid_i) begin
        kv_bf16_out_o <= unpack_out_c;
      end
    end
  end

endmodule : gc_kv_fp4_codec
