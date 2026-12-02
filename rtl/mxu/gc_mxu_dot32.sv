// SPDX-License-Identifier: Apache-2.0
// gc_mxu_dot32.sv — 1.5 GHz Pipelined Tri-Mode 32-Lane Dot-Product Engine
// Modes:
//   MXU_MODE_MXFP4_X_FP8 : 32x E2M1 weight x 32x E4M3 act + E8M0 shared scales -> FP32/BF16
//   MXU_MODE_FP8_X_FP8   : 32x E4M3 weight x 32x E4M3 act + E8M0 shared scales -> FP32/BF16
//   MXU_MODE_BF16_X_BF16 : 32x BF16 weight x 32x BF16 act -> 5-level pipelined FP32 tree -> FP32/BF16
//
// Free-running 18-stage datapath (zero global stall fanout!) with a 32-entry credit-based
// elastic output FIFO that absorbs arbitrary out_ready_i backpressure at II=1.

`ifndef GC_MXU_DOT32_SV
`define GC_MXU_DOT32_SV

`timescale 1ns/1ps
`include "gc_pkg.sv"
`include "gc_fp_pipe.sv"

module gc_mxu_dot32 import gc_pkg::*; #(
  parameter int unsigned TAG_W = 8
) (
  input  logic             clk,
  input  logic             rst_n,
  input  logic             in_valid_i,
  output logic             in_ready_o,
  input  mxu_mode_e        mode_i,
  input  logic [TAG_W-1:0] tag_i,
  input  logic [511:0]     act_block_i,
  input  logic [511:0]     wgt_block_i,
  output logic             out_valid_o,
  input  logic             out_ready_i,
  output fp32_t            dot_fp32_o,
  output bf16_t            dot_bf16_o,
  output logic [TAG_W-1:0] tag_o
);

  // ===========================================================================
  // Free-Running 18-Stage Pipeline + 32-Entry Credit-Based Elastic Output FIFO
  //   Eliminates global pipe_en stall fanout across 2,000+ datapath flip-flops.
  // ===========================================================================
  localparam int unsigned PIPE_DEPTH = 18;
  localparam int unsigned FIFO_DEPTH = 32;

  logic [5:0]  credits_q;   // 0..32 free slots in output FIFO (minus in-flight ops)
  wire         in_fire  = in_valid_i && in_ready_o;
  wire         out_fire = out_valid_o && out_ready_i;
  assign in_ready_o = (credits_q != 6'd0);

  logic             v_sr   [0:PIPE_DEPTH-1];
  mxu_mode_e        m_sr   [0:PIPE_DEPTH-1];
  logic [TAG_W-1:0] t_sr   [0:PIPE_DEPTH-1];

  // Input isolation registers
  mxu_mode_e        in_mode_q;
  logic [511:0]     in_act_q;
  logic [511:0]     in_wgt_q;

  // ===========================================================================
  // Stage 0: Lane Products (MXFP4/FP8 fixed-point + 2-stage BF16xBF16->FP32)
  // ===========================================================================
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

    act_scale_c = in_act_q[263:256];
    wgt_scale_c = (in_mode_q == MXU_MODE_MXFP4_X_FP8) ? in_wgt_q[135:128] : in_wgt_q[263:256];
    exp_bias_c  = (in_mode_q == MXU_MODE_MXFP4_X_FP8) ? 11'sd264 : 11'sd272;
    scale_exp_c = $signed({3'b000, act_scale_c}) + $signed({3'b000, wgt_scale_c}) - exp_bias_c;

    for (k = 0; k < 32; k = k + 1) begin
      xb    = in_act_q[k*8 +: 8];
      xs    = xb[7];
      xe    = xb[6:3];
      xm    = xb[2:0];
      x_nan = (xe == 4'hF) && (xm == 3'h7);
      x_sig4 = x_nan ? 4'd0 : ((xe == 4'd0) ? {1'b0, xm} : {1'b1, xm});
      x_sh   = (xe == 4'd0) ? 4'd0 : (xe - 4'd1);

      if (in_mode_q == MXU_MODE_MXFP4_X_FP8) begin
        wn    = in_wgt_q[k*4 +: 4];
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
        wb    = in_wgt_q[k*8 +: 8];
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
  end

  // 32x 2-Stage Pipelined BF16 x BF16 -> FP32 lane products (free-running: en_i = 1'b1)
  fp32_t s0_bf16_w [0:31];

  genvar g;
  generate
    for (g = 0; g < 32; g = g + 1) begin : gen_bf16_mul
      gc_bf16_mul_fp32_pipe u_mul (
        .clk   (clk),
        .rst_n (rst_n),
        .en_i  (1'b1),
        .a_i   (in_act_q[g*16 +: 16]),
        .b_i   (in_wgt_q[g*16 +: 16]),
        .prod_o(s0_bf16_w[g])
      );
    end
  endgenerate

  // ===========================================================================
  // Stages 1..15: 5-Level Pipelined FP32 Binary Adder Tree (free-running: en_i = 1'b1)
  // ===========================================================================
  fp32_t bf16_l1_w [0:15];
  fp32_t bf16_l2_w [0:7];
  fp32_t bf16_l3_w [0:3];
  fp32_t bf16_l4_w [0:1];
  fp32_t bf16_l5_w;

  generate
    for (g = 0; g < 16; g = g + 1) begin : gen_l1
      gc_fp32_add_en_pipe u_add (
        .clk(clk), .rst_n(rst_n), .en_i(1'b1),
        .a_i(s0_bf16_w[2*g]), .b_i(s0_bf16_w[2*g+1]), .sum_o(bf16_l1_w[g])
      );
    end
    for (g = 0; g < 8; g = g + 1) begin : gen_l2
      gc_fp32_add_en_pipe u_add (
        .clk(clk), .rst_n(rst_n), .en_i(1'b1),
        .a_i(bf16_l1_w[2*g]), .b_i(bf16_l1_w[2*g+1]), .sum_o(bf16_l2_w[g])
      );
    end
    for (g = 0; g < 4; g = g + 1) begin : gen_l3
      gc_fp32_add_en_pipe u_add (
        .clk(clk), .rst_n(rst_n), .en_i(1'b1),
        .a_i(bf16_l2_w[2*g]), .b_i(bf16_l2_w[2*g+1]), .sum_o(bf16_l3_w[g])
      );
    end
    for (g = 0; g < 2; g = g + 1) begin : gen_l4
      gc_fp32_add_en_pipe u_add (
        .clk(clk), .rst_n(rst_n), .en_i(1'b1),
        .a_i(bf16_l3_w[2*g]), .b_i(bf16_l3_w[2*g+1]), .sum_o(bf16_l4_w[g])
      );
    end
  endgenerate

  gc_fp32_add_en_pipe u_add_l5 (
    .clk(clk), .rst_n(rst_n), .en_i(1'b1),
    .a_i(bf16_l4_w[0]), .b_i(bf16_l4_w[1]), .sum_o(bf16_l5_w)
  );

  // ===========================================================================
  // Latency-Matched Integer Reduction Tree + 2-Stage Int42->FP32 Converter
  // ===========================================================================
  logic signed [37:0] int_p0_q [0:31];
  logic signed [38:0] int_s0_q [0:15];
  logic signed [39:0] int_s1_q [0:7];
  logic signed [40:0] int_s2_q [0:3];
  logic signed [41:0] int_s3_q [0:1];
  logic signed [41:0] int_s4_q;

  logic signed [10:0] exp_sr [0:5];
  fp32_t              int_dot_fp32_w;
  fp32_t              int_fp32_sr [0:8];

  gc_int42_scale_to_fp32_pipe u_int_cvt (
    .clk   (clk),
    .rst_n (rst_n),
    .en_i  (1'b1),
    .sum_i (int_s4_q),
    .exp_i (exp_sr[5]),
    .out_o (int_dot_fp32_w)
  );

  // ===========================================================================
  // Pipeline Output -> 32-Entry Elastic Output FIFO
  // ===========================================================================
  fp32_t dot_fp32_c;
  bf16_t dot_bf16_c;

  always @(*) begin
    if (m_sr[PIPE_DEPTH-1] == MXU_MODE_BF16_X_BF16)
      dot_fp32_c = bf16_l5_w;
    else
      dot_fp32_c = int_fp32_sr[8];
  end

  gc_fp32_to_bf16_rne u_fp32_to_bf16 (
    .in_i  (dot_fp32_c),
    .out_o (dot_bf16_c)
  );

  localparam int unsigned ENTRY_W = 32 + 16 + TAG_W;
  logic [ENTRY_W-1:0] fifo_mem_q [0:FIFO_DEPTH-1];
  logic [4:0]         fifo_wptr_q, fifo_rptr_q;
  logic [5:0]         fifo_cnt_q;

  wire                pipe_push = v_sr[PIPE_DEPTH-1];
  wire [ENTRY_W-1:0]  fifo_head = fifo_mem_q[fifo_rptr_q];

  assign out_valid_o = (fifo_cnt_q != 6'd0);
  assign dot_fp32_o  = fifo_head[ENTRY_W-1 -: 32];
  assign dot_bf16_o  = fifo_head[TAG_W +: 16];
  assign tag_o       = fifo_head[TAG_W-1:0];

  integer r;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      credits_q   <= 6'd32;
      fifo_wptr_q <= 5'd0;
      fifo_rptr_q <= 5'd0;
      fifo_cnt_q  <= 6'd0;
      for (r = 0; r < FIFO_DEPTH; r = r + 1) fifo_mem_q[r] <= '0;
      in_mode_q   <= MXU_MODE_MXFP4_X_FP8;
      in_act_q    <= 512'd0;
      in_wgt_q    <= 512'd0;
      for (r = 0; r < PIPE_DEPTH; r = r + 1) begin
        v_sr[r] <= 1'b0;
        m_sr[r] <= MXU_MODE_MXFP4_X_FP8;
        t_sr[r] <= '0;
      end
      for (r = 0; r < 32; r = r + 1) int_p0_q[r]  <= 38'sd0;
      for (r = 0; r < 16; r = r + 1) int_s0_q[r]  <= 39'sd0;
      for (r = 0; r < 8;  r = r + 1) int_s1_q[r]  <= 40'sd0;
      for (r = 0; r < 4;  r = r + 1) int_s2_q[r]  <= 41'sd0;
      for (r = 0; r < 2;  r = r + 1) int_s3_q[r]  <= 42'sd0;
      int_s4_q <= 42'sd0;
      for (r = 0; r < 6;  r = r + 1) exp_sr[r]      <= 11'sd0;
      for (r = 0; r < 9;  r = r + 1) int_fp32_sr[r] <= 32'd0;
    end else begin
      // Credit accounting (in_fire consumes 1 credit, out_fire returns 1 credit)
      case ({in_fire, out_fire})
        2'b10:   credits_q <= credits_q - 6'd1;
        2'b01:   credits_q <= credits_q + 6'd1;
        default: credits_q <= credits_q;
      endcase

      // Output FIFO push/pop
      if (pipe_push) begin
        fifo_mem_q[fifo_wptr_q] <= {dot_fp32_c, dot_bf16_c, t_sr[PIPE_DEPTH-1]};
        fifo_wptr_q <= fifo_wptr_q + 5'd1;
      end
      if (out_fire) begin
        fifo_rptr_q <= fifo_rptr_q + 5'd1;
      end
      case ({pipe_push, out_fire})
        2'b10:   fifo_cnt_q <= fifo_cnt_q + 6'd1;
        2'b01:   fifo_cnt_q <= fifo_cnt_q - 6'd1;
        default: fifo_cnt_q <= fifo_cnt_q;
      endcase

      // Free-running input isolation & control shift register
      in_mode_q <= mode_i;
      in_act_q  <= act_block_i;
      in_wgt_q  <= wgt_block_i;

      v_sr[0] <= in_fire;
      m_sr[0] <= mode_i;
      t_sr[0] <= tag_i;
      for (r = 1; r < PIPE_DEPTH; r = r + 1) begin
        v_sr[r] <= v_sr[r-1];
        m_sr[r] <= m_sr[r-1];
        t_sr[r] <= t_sr[r-1];
      end

      // Free-running integer reduction tree (lane products registered before 32->16 add)
      for (r = 0; r < 32; r = r + 1) int_p0_q[r] <= lane_prod_s38[r];
      exp_sr[0] <= scale_exp_c;

      for (r = 0; r < 16; r = r + 1)
        int_s0_q[r] <= $signed({int_p0_q[2*r][37], int_p0_q[2*r]}) +
                       $signed({int_p0_q[2*r+1][37], int_p0_q[2*r+1]});
      for (r = 0; r < 8; r = r + 1)
        int_s1_q[r] <= $signed({int_s0_q[2*r][38], int_s0_q[2*r]}) +
                       $signed({int_s0_q[2*r+1][38], int_s0_q[2*r+1]});
      for (r = 0; r < 4; r = r + 1)
        int_s2_q[r] <= $signed({int_s1_q[2*r][39], int_s1_q[2*r]}) +
                       $signed({int_s1_q[2*r+1][39], int_s1_q[2*r+1]});
      for (r = 0; r < 2; r = r + 1)
        int_s3_q[r] <= $signed({int_s2_q[2*r][40], int_s2_q[2*r]}) +
                       $signed({int_s2_q[2*r+1][40], int_s2_q[2*r+1]});
      int_s4_q <= int_s3_q[0] + int_s3_q[1];

      for (r = 1; r < 6; r = r + 1) exp_sr[r] <= exp_sr[r-1];

      int_fp32_sr[0] <= int_dot_fp32_w;
      for (r = 1; r < 9; r = r + 1) int_fp32_sr[r] <= int_fp32_sr[r-1];
    end
  end
endmodule

`endif // GC_MXU_DOT32_SV
