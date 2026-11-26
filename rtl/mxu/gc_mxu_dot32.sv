// SPDX-License-Identifier: Apache-2.0
// gc_mxu_dot32 — Pipelined 3-Stage Tri-Mode K=32 Dot-Product Engine.
// Modes:
//   - MXU_MODE_MXFP4_X_FP8 : 32x (E2M1 weight x E4M3 act) exact int sum + E8M0 scales -> FP32/BF16
//   - MXU_MODE_FP8_X_FP8   : 32x (E4M3 weight x E4M3 act) exact int sum + E8M0 scales -> FP32/BF16
//   - MXU_MODE_BF16_X_BF16 : 32x (BF16 weight x BF16 act) exact FP32 binary adder tree -> FP32/BF16
// Strictly synthesizable SV-2012, 1 block/cycle throughput, registered out_valid_o.

`ifndef GC_MXU_DOT32_SV
`define GC_MXU_DOT32_SV

`include "gc_pkg.sv"

module gc_mxu_dot32 import gc_pkg::*; #(
  parameter int unsigned TAG_W = 10
) (
  input  logic             clk,
  input  logic             rst_n,
  input  mxu_mode_e        mode_i,
  input  logic [TAG_W-1:0] tag_i,
  input  logic             in_valid_i,
  output logic             in_ready_o,
  input  logic [511:0]     act_block_i,
  input  logic [511:0]     wgt_block_i,
  output logic             out_valid_o,
  input  logic             out_ready_i,
  output fp32_t            dot_fp32_o,
  output bf16_t            dot_bf16_o,
  output logic [TAG_W-1:0] tag_o
);

  // ===========================================================================
  // Pipeline Control (Bubble-collapsing elastic valid/ready, registered output)
  // ===========================================================================
  logic s1_valid_q, s2_valid_q, s3_valid_q;
  logic s1_ready, s2_ready, s3_ready;

  assign s3_ready    = !s3_valid_q || out_ready_i;
  assign s2_ready    = !s2_valid_q || s3_ready;
  assign s1_ready    = !s1_valid_q || s2_ready;
  assign in_ready_o  = s1_ready;
  assign out_valid_o = s3_valid_q;

  // ===========================================================================
  // Stage 0 -> Stage 1: Lane Products + Tree Level 1 (32 -> 16)
  // ===========================================================================
  // Fixed-point path (shared by MXFP4 x FP8 and FP8 x FP8)
  logic signed [37:0] lane_prod_s38 [0:31];
  logic signed [38:0] int_l1_c      [0:15];
  logic signed [10:0] scale_exp_c;

  logic [7:0]         act_scale_c, wgt_scale_c;
  logic signed [10:0] exp_bias_c;

  integer k;
  always @(*) begin : comb_int_s0
    logic [7:0]  xb, wb;
    logic [3:0]  wn;
    logic        xs, ws, ps, x_nan, w_nan;
    logic [3:0]  xe, we, x_sig4, w_sig4, x_sh, w_sh;
    logic [2:0]  xm, wm;
    logic [7:0]  pmag8;
    logic [4:0]  psh5;
    logic [36:0] pu37;

    act_scale_c = act_block_i[263:256];
    wgt_scale_c = (mode_i == MXU_MODE_MXFP4_X_FP8) ? wgt_block_i[135:128] : wgt_block_i[263:256];
    // MXFP4: 2^-1 * 2^-9 * 2^(sw+sx-254) = 2^(sw+sx-264)
    // FP8:   2^-9 * 2^-9 * 2^(sw+sx-254) = 2^(sw+sx-272)
    exp_bias_c  = (mode_i == MXU_MODE_MXFP4_X_FP8) ? 11'sd264 : 11'sd272;
    scale_exp_c = $signed({3'b000, act_scale_c}) + $signed({3'b000, wgt_scale_c}) - exp_bias_c;

    for (k = 0; k < 32; k = k + 1) begin
      xb    = act_block_i[k*8 +: 8];
      xs    = xb[7];
      xe    = xb[6:3];
      xm    = xb[2:0];
      x_nan = (xe == 4'hF) && (xm == 3'h7);
      x_sig4 = x_nan ? 4'd0 : ((xe == 4'd0) ? {1'b0, xm} : {1'b1, xm});
      x_sh   = (xe == 4'd0) ? 4'd0 : (xe - 4'd1);

      if (mode_i == MXU_MODE_MXFP4_X_FP8) begin
        wn    = wgt_block_i[k*4 +: 4];
        ws    = wn[3];
        w_sh  = 4'd0;
        case (wn[2:0])
          3'd0: w_sig4 = 4'd0;
          3'd1: w_sig4 = 4'd1;
          3'd2: w_sig4 = 4'd2;
          3'd3: w_sig4 = 4'd3;
          3'd4: w_sig4 = 4'd4;
          3'd5: w_sig4 = 4'd6;
          3'd6: w_sig4 = 4'd8;
          3'd7: w_sig4 = 4'd12;
          default: w_sig4 = 4'd0;
        endcase
      end else begin
        wb    = wgt_block_i[k*8 +: 8];
        ws    = wb[7];
        we    = wb[6:3];
        wm    = wb[2:0];
        w_nan = (we == 4'hF) && (wm == 3'h7);
        w_sig4 = w_nan ? 4'd0 : ((we == 4'd0) ? {1'b0, wm} : {1'b1, wm});
        w_sh   = (we == 4'd0) ? 4'd0 : (we - 4'd1);
      end

      ps    = xs ^ ws;
      pmag8 = x_sig4 * w_sig4;
      psh5  = {1'b0, x_sh} + {1'b0, w_sh};
      pu37  = {29'd0, pmag8} << psh5;
      lane_prod_s38[k] = ps ? -$signed({1'b0, pu37}) : $signed({1'b0, pu37});
    end

    for (k = 0; k < 16; k = k + 1) begin
      int_l1_c[k] = $signed({lane_prod_s38[2*k][37], lane_prod_s38[2*k]}) +
                    $signed({lane_prod_s38[2*k+1][37], lane_prod_s38[2*k+1]});
    end
  end

  // BF16 x BF16 -> FP32 lane products + Tree Level 1 (32 -> 16)
  fp32_t bf16_prod_l0 [0:31];
  fp32_t bf16_sum_l1  [0:15];

  genvar g;
  generate
    for (g = 0; g < 32; g = g + 1) begin : gen_bf16_mul
      gc_bf16_mul_fp32 u_mul (
        .a_i   (act_block_i[g*16 +: 16]),
        .b_i   (wgt_block_i[g*16 +: 16]),
        .prod_o(bf16_prod_l0[g])
      );
    end
    for (g = 0; g < 16; g = g + 1) begin : gen_bf16_add_l1
      gc_fp32_add u_add_l1 (
        .a_i  (bf16_prod_l0[2*g]),
        .b_i  (bf16_prod_l0[2*g+1]),
        .sum_o(bf16_sum_l1[g])
      );
    end
  endgenerate

  // Stage 1 Registers
  mxu_mode_e          s1_mode_q;
  logic [TAG_W-1:0]   s1_tag_q;
  logic signed [10:0] s1_scale_exp_q;
  logic signed [38:0] s1_int_sum_q  [0:15];
  fp32_t              s1_fp32_sum_q [0:15];

  // ===========================================================================
  // Stage 1 -> Stage 2: Reduction Tree Levels 2 & 3 (16 -> 8 -> 4)
  // ===========================================================================
  logic signed [39:0] int_l2_c [0:7];
  logic signed [40:0] int_l3_c [0:3];

  integer m;
  always @(*) begin
    for (m = 0; m < 8; m = m + 1) begin
      int_l2_c[m] = $signed({s1_int_sum_q[2*m][38], s1_int_sum_q[2*m]}) +
                    $signed({s1_int_sum_q[2*m+1][38], s1_int_sum_q[2*m+1]});
    end
    for (m = 0; m < 4; m = m + 1) begin
      int_l3_c[m] = $signed({int_l2_c[2*m][39], int_l2_c[2*m]}) +
                    $signed({int_l2_c[2*m+1][39], int_l2_c[2*m+1]});
    end
  end

  fp32_t bf16_sum_l2 [0:7];
  fp32_t bf16_sum_l3 [0:3];

  generate
    for (g = 0; g < 8; g = g + 1) begin : gen_bf16_add_l2
      gc_fp32_add u_add_l2 (
        .a_i  (s1_fp32_sum_q[2*g]),
        .b_i  (s1_fp32_sum_q[2*g+1]),
        .sum_o(bf16_sum_l2[g])
      );
    end
    for (g = 0; g < 4; g = g + 1) begin : gen_bf16_add_l3
      gc_fp32_add u_add_l3 (
        .a_i  (bf16_sum_l2[2*g]),
        .b_i  (bf16_sum_l2[2*g+1]),
        .sum_o(bf16_sum_l3[g])
      );
    end
  endgenerate

  // Stage 2 Registers
  mxu_mode_e          s2_mode_q;
  logic [TAG_W-1:0]   s2_tag_q;
  logic signed [10:0] s2_scale_exp_q;
  logic signed [40:0] s2_int_sum_q  [0:3];
  fp32_t              s2_fp32_sum_q [0:3];

  // ===========================================================================
  // Stage 2 -> Stage 3: Final Reduction (4 -> 2 -> 1) + FP32 Scale + BF16 RNE
  // ===========================================================================
  logic signed [41:0] int_l4_0, int_l4_1;
  logic signed [41:0] int_total_s42;
  fp32_t              int_dot_fp32;

  always @(*) begin
    int_l4_0      = $signed({s2_int_sum_q[0][40], s2_int_sum_q[0]}) +
                    $signed({s2_int_sum_q[1][40], s2_int_sum_q[1]});
    int_l4_1      = $signed({s2_int_sum_q[2][40], s2_int_sum_q[2]}) +
                    $signed({s2_int_sum_q[3][40], s2_int_sum_q[3]});
    // Max possible sum across 32 lanes is 32 * 196 * 2^28 < 2^41, fits signed 42-bit cleanly
    int_total_s42 = int_l4_0 + int_l4_1;
  end

  gc_int42_scale_to_fp32_rne u_int_to_fp32 (
    .sum_i(int_total_s42),
    .exp_i(s2_scale_exp_q),
    .out_o(int_dot_fp32)
  );

  fp32_t bf16_sum_l4_0, bf16_sum_l4_1, bf16_dot_fp32;

  gc_fp32_add u_add_l4_0 (
    .a_i  (s2_fp32_sum_q[0]),
    .b_i  (s2_fp32_sum_q[1]),
    .sum_o(bf16_sum_l4_0)
  );
  gc_fp32_add u_add_l4_1 (
    .a_i  (s2_fp32_sum_q[2]),
    .b_i  (s2_fp32_sum_q[3]),
    .sum_o(bf16_sum_l4_1)
  );
  gc_fp32_add u_add_l5 (
    .a_i  (bf16_sum_l4_0),
    .b_i  (bf16_sum_l4_1),
    .sum_o(bf16_dot_fp32)
  );

  fp32_t dot_fp32_c;
  bf16_t dot_bf16_c;

  always @(*) begin
    case (s2_mode_q)
      MXU_MODE_MXFP4_X_FP8,
      MXU_MODE_FP8_X_FP8:   dot_fp32_c = int_dot_fp32;
      MXU_MODE_BF16_X_BF16: dot_fp32_c = bf16_dot_fp32;
      default:              dot_fp32_c = 32'h0000_0000;
    endcase
  end

  gc_fp32_to_bf16_rne u_dot_to_bf16 (
    .in_i (dot_fp32_c),
    .out_o(dot_bf16_c)
  );

  // Stage 3 Registers (Output Stage)
  fp32_t            s3_dot_fp32_q;
  bf16_t            s3_dot_bf16_q;
  logic [TAG_W-1:0] s3_tag_q;

  assign dot_fp32_o = s3_dot_fp32_q;
  assign dot_bf16_o = s3_dot_bf16_q;
  assign tag_o      = s3_tag_q;

  integer r;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s1_valid_q     <= 1'b0;
      s1_mode_q      <= MXU_MODE_MXFP4_X_FP8;
      s1_tag_q       <= '0;
      s1_scale_exp_q <= 11'sd0;
      for (r = 0; r < 16; r = r + 1) begin
        s1_int_sum_q[r]  <= 39'sd0;
        s1_fp32_sum_q[r] <= 32'd0;
      end

      s2_valid_q     <= 1'b0;
      s2_mode_q      <= MXU_MODE_MXFP4_X_FP8;
      s2_tag_q       <= '0;
      s2_scale_exp_q <= 11'sd0;
      for (r = 0; r < 4; r = r + 1) begin
        s2_int_sum_q[r]  <= 41'sd0;
        s2_fp32_sum_q[r] <= 32'd0;
      end

      s3_valid_q    <= 1'b0;
      s3_dot_fp32_q <= 32'd0;
      s3_dot_bf16_q <= 16'd0;
      s3_tag_q      <= '0;
    end else begin
      if (s1_ready) begin
        s1_valid_q <= in_valid_i;
        if (in_valid_i) begin
          s1_mode_q      <= mode_i;
          s1_tag_q       <= tag_i;
          s1_scale_exp_q <= scale_exp_c;
          for (r = 0; r < 16; r = r + 1) begin
            s1_int_sum_q[r]  <= int_l1_c[r];
            s1_fp32_sum_q[r] <= bf16_sum_l1[r];
          end
        end
      end

      if (s2_ready) begin
        s2_valid_q <= s1_valid_q;
        if (s1_valid_q) begin
          s2_mode_q      <= s1_mode_q;
          s2_tag_q       <= s1_tag_q;
          s2_scale_exp_q <= s1_scale_exp_q;
          for (r = 0; r < 4; r = r + 1) begin
            s2_int_sum_q[r]  <= int_l3_c[r];
            s2_fp32_sum_q[r] <= bf16_sum_l3[r];
          end
        end
      end

      if (s3_ready) begin
        s3_valid_q <= s2_valid_q;
        if (s2_valid_q) begin
          s3_dot_fp32_q <= dot_fp32_c;
          s3_dot_bf16_q <= dot_bf16_c;
          s3_tag_q      <= s2_tag_q;
        end
      end
    end
  end
endmodule

`endif // GC_MXU_DOT32_SV
