// SPDX-License-Identifier: Apache-2.0
// gc_quant_fp8_b32 — Hardware Block-32 Dynamic BF16 -> FP8 (E4M3 + E8M0) Quantizer.
// Computes max-abs across 32 BF16 lanes, exact power-of-2 E8M0 scale (ceil(amax/448)),
// and 32x E4M3 Round-to-Nearest-Even elements with zero multipliers/dividers.
// Bit-exact with gc_types::round_scale_e8m0 and gc_types::f32_to_e4m3_rne.

`ifndef GC_QUANT_FP8_B32_SV
`define GC_QUANT_FP8_B32_SV

`include "gc_pkg.sv"

module gc_quant_fp8_lane import gc_pkg::*; (
  input  bf16_t in_bf16_i,
  input  e8m0_t scale_i,
  output e4m3_t out_e4m3_o
);
  logic               s;
  logic [7:0]         ea;
  logic [6:0]         ma;
  logic [2:0]         lz;
  logic               fnd;
  logic [7:0]         sig8;
  logic signed [10:0] ea_eff;
  logic signed [10:0] e4_exp;

  logic               lsb_b, guard_b, rs_b, rup_b;
  logic [6:0]         res7;

  logic signed [10:0] sh;
  logic [11:0]        ext12;
  logic [3:0]         f4, m_sub;
  logic               s_lsb, s_guard, s_sticky, s_rup;

  integer             k;

  always @(*) begin
    s  = in_bf16_i[15];
    ea = in_bf16_i[14:7];
    ma = in_bf16_i[6:0];

    lz  = 3'd0;
    fnd = 1'b0;
    for (k = 6; k >= 0; k = k - 1) begin
      if (!fnd && ma[k]) begin
        lz  = 3'd6 - k[2:0];
        fnd = 1'b1;
      end
    end

    if (ea == 8'd0) begin
      sig8   = {1'b0, ma} << (lz + 3'd1);
      ea_eff = -$signed({8'd0, lz});
    end else begin
      sig8   = {1'b1, ma};
      ea_eff = $signed({3'b000, ea});
    end

    e4_exp = ea_eff - $signed({3'b000, scale_i}) + 11'sd7;

    // Normal E4M3 RNE path
    lsb_b   = sig8[4];
    guard_b = sig8[3];
    rs_b    = |sig8[2:0];
    rup_b   = guard_b && (rs_b || lsb_b);
    res7    = {e4_exp[3:0], sig8[6:4]} + {6'd0, rup_b};

    // Subnormal E4M3 RNE path (sh in 1..4)
    sh       = 11'sd1 - e4_exp;
    ext12    = {sig8, 4'b0000} >> sh[2:0];
    f4       = ext12[11:8];
    s_lsb    = f4[0];
    s_guard  = ext12[7];
    s_sticky = |ext12[6:0];
    s_rup    = s_guard && (s_sticky || s_lsb);
    m_sub    = f4 + {3'd0, s_rup};

    if (ea == 8'd0 && ma == 7'd0) begin
      out_e4m3_o = {s, 7'd0};
    end else if (ea == 8'hFF) begin
      // Guard against non-finite input: saturate Inf, flush NaN to 0 to avoid spurious NaN
      out_e4m3_o = (ma != 7'd0) ? 8'h00 : {s, 7'h7E};
    end else if (e4_exp > 11'sd15 || (e4_exp == 11'sd15 && sig8[6:0] >= 7'h60)) begin
      out_e4m3_o = {s, 7'h7E}; // Saturate to +/- 448.0
    end else if (e4_exp >= 11'sd1) begin
      out_e4m3_o = {s, res7};
    end else if (sh <= 11'sd4) begin
      out_e4m3_o = {s, 3'b000, m_sub};
    end else begin
      out_e4m3_o = {s, 7'd0};
    end
  end
endmodule

module gc_quant_fp8_b32 import gc_pkg::*; (
  input  logic          clk,
  input  logic          rst_n,
  input  logic          in_valid_i,
  output logic          in_ready_o,
  input  block32_bf16_t in_block_i,
  output logic          out_valid_o,
  input  logic          out_ready_i,
  output block32_fp8_t  out_block_o
);
  // ---------------------------------------------------------------------------
  // Stage 0: 32 -> 8 Max-Abs Reduction Tree (2 levels)
  // ---------------------------------------------------------------------------
  logic [14:0] abs_l0 [0:31];
  logic [14:0] abs_l1 [0:15];
  logic [14:0] abs_l2 [0:7];

  logic          s0_valid_q;
  logic [511:0]  s0_block_q;
  logic [14:0]   s0_max8_q [0:7];

  // ---------------------------------------------------------------------------
  // Stage 1: 8 -> 1 Max-Abs Reduction Tree (3 levels) + E8M0 Scale
  // ---------------------------------------------------------------------------
  logic [14:0] abs_l3 [0:3];
  logic [14:0] abs_l4 [0:1];
  logic [14:0] amax_bf16;
  e8m0_t       scale_c;

  logic [7:0]  amax_exp;
  logic [6:0]  amax_man;
  logic [8:0]  scale_raw;

  integer      i;

  // Flatten 2D packed block32_bf16_t for portable 1D slicing across Icarus/Verilator/Yosys
  logic [511:0] in_block_flat;
  assign in_block_flat = in_block_i;

  always @(*) begin
    for (i = 0; i < 32; i = i + 1) begin
      if (in_block_flat[i*16 + 7 +: 8] == 8'hFF) begin
        abs_l0[i] = (in_block_flat[i*16 +: 7] != 7'd0) ? 15'd0 : 15'h7F7F;
      end else begin
        abs_l0[i] = in_block_flat[i*16 +: 15];
      end
    end
    for (i = 0; i < 16; i = i + 1) begin
      abs_l1[i] = (abs_l0[2*i] >= abs_l0[2*i+1]) ? abs_l0[2*i] : abs_l0[2*i+1];
    end
    for (i = 0; i < 8; i = i + 1) begin
      abs_l2[i] = (abs_l1[2*i] >= abs_l1[2*i+1]) ? abs_l1[2*i] : abs_l1[2*i+1];
    end
  end

  always @(*) begin
    for (i = 0; i < 4; i = i + 1) begin
      abs_l3[i] = (s0_max8_q[2*i] >= s0_max8_q[2*i+1]) ? s0_max8_q[2*i] : s0_max8_q[2*i+1];
    end
    for (i = 0; i < 2; i = i + 1) begin
      abs_l4[i] = (abs_l3[2*i] >= abs_l3[2*i+1]) ? abs_l3[2*i] : abs_l3[2*i+1];
    end
    amax_bf16 = (abs_l4[0] >= abs_l4[1]) ? abs_l4[0] : abs_l4[1];

    // Exact E8M0 scale = round_scale_e8m0(amax, 1/448)
    amax_exp = amax_bf16[14:7];
    amax_man = amax_bf16[6:0];
    if (amax_bf16 <= 15'h0DA2) begin
      scale_c = 8'd19;
    end else begin
      scale_raw = (amax_man <= 7'd96) ? ({1'b0, amax_exp} - 9'd8) : ({1'b0, amax_exp} - 9'd7);
      scale_c   = (scale_raw > 9'd254) ? 8'd254 : scale_raw[7:0];
    end
  end

  // Pipeline registers
  logic          s1_valid_q;
  logic [511:0]  s1_block_q;
  e8m0_t         s1_scale_q;

  logic          s2_valid_q;
  logic [263:0]  s2_block_q;

  logic          s0_ready, s1_ready, s2_ready;

  assign s2_ready    = !s2_valid_q || out_ready_i;
  assign s1_ready    = !s1_valid_q || s2_ready;
  assign s0_ready    = !s0_valid_q || s1_ready;
  assign in_ready_o  = s0_ready;
  assign out_valid_o = s2_valid_q;
  assign out_block_o = s2_block_q;

  // ---------------------------------------------------------------------------
  // Stage 2: 32x Parallel BF16 -> E4M3 RNE Lane Quantizers
  // ---------------------------------------------------------------------------
  logic [255:0] q_elems_c;

  genvar g;
  generate
    for (g = 0; g < 32; g = g + 1) begin : gen_quant_lane
      gc_quant_fp8_lane u_lane (
        .in_bf16_i (s1_block_q[g*16 +: 16]),
        .scale_i   (s1_scale_q),
        .out_e4m3_o(q_elems_c[g*8 +: 8])
      );
    end
  endgenerate

  always_ff @(posedge clk or negedge rst_n) begin
    integer k;
    if (!rst_n) begin
      s0_valid_q <= 1'b0;
      s0_block_q <= 512'd0;
      for (k = 0; k < 8; k = k + 1) s0_max8_q[k] <= 15'd0;
      s1_valid_q <= 1'b0;
      s1_block_q <= 512'd0;
      s1_scale_q <= 8'd127;
      s2_valid_q <= 1'b0;
      s2_block_q <= 264'd0;
    end else begin
      if (s2_ready) begin
        s2_valid_q <= s1_valid_q;
        if (s1_valid_q) begin
          s2_block_q <= {s1_scale_q, q_elems_c};
        end
      end

      if (s1_ready) begin
        s1_valid_q <= s0_valid_q;
        if (s0_valid_q) begin
          s1_block_q <= s0_block_q;
          s1_scale_q <= scale_c;
        end
      end

      if (s0_ready) begin
        s0_valid_q <= in_valid_i;
        if (in_valid_i) begin
          s0_block_q <= in_block_flat;
          for (k = 0; k < 8; k = k + 1) s0_max8_q[k] <= abs_l2[k];
        end
      end
    end
  end
endmodule

`endif // GC_QUANT_FP8_B32_SV
