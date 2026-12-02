// SPDX-License-Identifier: Apache-2.0
// gc_vision_unfold_throttle.sv — gbox HBM Token-Bucket Throttle & 3x3 Vision Unfold AGU
// (a) Token-bucket credit limiter:
//     PWR_MODE_SLEEP_48W  -> 0%   (0 / 256)
//     PWR_MODE_ECO_300W   -> ~40% (102 / 256 = 39.84%)
//     PWR_MODE_TURBO_770W -> 100% (256 / 256)
//     PWR_MODE_CUSTOM     -> custom_credits_i / 256
// (b) 3x3 vision_unfold coordinate mapper matching vision.cu:
//     nw = (vit_w_i + 2) / 3
//     tile = unfold_linear_idx_i / 9, pos = unfold_linear_idx_i % 9
//     yy = (tile / nw) * 3 + (pos / 3), xx = (tile % nw) * 3 + (pos % 3)
//     in-bounds (yy < vit_h_i && xx < vit_w_i) -> unfold_src_patch_idx_o = yy * vit_w_i + xx
//     out-of-bounds                            -> unfold_zero_pad_o = 1'b1

`timescale 1ns/1ps
`include "gc_pkg.sv"

module gc_vision_unfold_throttle import gc_pkg::*; (
  input  logic        clk,
  input  logic        rst_n,
  input  pwr_mode_e   pwr_mode_i,
  input  logic [7:0]  custom_credits_i,
  // HBM Token-Bucket Throttle
  input  logic        hbm_req_valid_i,
  output logic        hbm_req_grant_o,
  // 3x3 Vision Unfold Patch Coordinate Mapper
  input  logic [15:0] vit_h_i,
  input  logic [15:0] vit_w_i,
  input  logic [31:0] unfold_linear_idx_i,
  output logic [31:0] unfold_src_patch_idx_o,
  output logic        unfold_zero_pad_o
);

  // ===========================================================================
  // (a) gbox HBM Token-Bucket Credit Limiter (fixed-point /256)
  // ===========================================================================
  localparam logic [11:0] TOKEN_COST = 12'd256;
  localparam logic [11:0] BUCKET_CAP = 12'd256;
  localparam logic [8:0]  ECO_RATE   = 9'd102; // 102 / 256 = 39.84% (~40%)

  logic [11:0] bucket_q;
  logic [8:0]  credit_rate_c;
  logic [11:0] avail_c;
  logic [11:0] after_grant_c;
  logic [11:0] bucket_next_c;

  always_comb begin
    case (pwr_mode_i)
      PWR_MODE_SLEEP_48W:  credit_rate_c = 9'd0;
      PWR_MODE_ECO_300W:   credit_rate_c = ECO_RATE;
      PWR_MODE_TURBO_770W: credit_rate_c = 9'd256;
      PWR_MODE_CUSTOM:     credit_rate_c = {1'b0, custom_credits_i};
      default:             credit_rate_c = 9'd0;
    endcase

    if (pwr_mode_i == PWR_MODE_SLEEP_48W) begin
      avail_c         = 12'd0;
      hbm_req_grant_o = 1'b0;
      after_grant_c   = 12'd0;
      bucket_next_c   = 12'd0;
    end else begin
      avail_c         = bucket_q + {3'd0, credit_rate_c};
      hbm_req_grant_o = hbm_req_valid_i && (avail_c >= TOKEN_COST);
      after_grant_c   = hbm_req_grant_o ? (avail_c - TOKEN_COST) : avail_c;
      bucket_next_c   = (after_grant_c > BUCKET_CAP) ? BUCKET_CAP : after_grant_c;
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      bucket_q <= 12'd0;
    end else begin
      bucket_q <= bucket_next_c;
    end
  end

  // ===========================================================================
  // (b) 3x3 Vision Unfold Patch Coordinate Mapper (4-Stage Pipelined, Zero Dividers)
  // ===========================================================================
  // Pure combinational ROM for ceil(65536 / d), d in 1..64 (zero runtime dividers)
  function automatic logic [16:0] rcp_nw_lut(input logic [6:0] d);
    begin
      case (d)
        7'd1:  rcp_nw_lut = 17'd65536; 7'd2:  rcp_nw_lut = 17'd32768;
        7'd3:  rcp_nw_lut = 17'd21846; 7'd4:  rcp_nw_lut = 17'd16384;
        7'd5:  rcp_nw_lut = 17'd13108; 7'd6:  rcp_nw_lut = 17'd10923;
        7'd7:  rcp_nw_lut = 17'd9363;  7'd8:  rcp_nw_lut = 17'd8192;
        7'd9:  rcp_nw_lut = 17'd7282;  7'd10: rcp_nw_lut = 17'd6554;
        7'd11: rcp_nw_lut = 17'd5958;  7'd12: rcp_nw_lut = 17'd5462;
        7'd13: rcp_nw_lut = 17'd5042;  7'd14: rcp_nw_lut = 17'd4682;
        7'd15: rcp_nw_lut = 17'd4370;  7'd16: rcp_nw_lut = 17'd4096;
        7'd17: rcp_nw_lut = 17'd3856;  7'd18: rcp_nw_lut = 17'd3641;
        7'd19: rcp_nw_lut = 17'd3450;  7'd20: rcp_nw_lut = 17'd3277;
        7'd21: rcp_nw_lut = 17'd3121;  7'd22: rcp_nw_lut = 17'd2979;
        7'd23: rcp_nw_lut = 17'd2850;  7'd24: rcp_nw_lut = 17'd2731;
        7'd25: rcp_nw_lut = 17'd2622;  7'd26: rcp_nw_lut = 17'd2521;
        7'd27: rcp_nw_lut = 17'd2428;  7'd28: rcp_nw_lut = 17'd2341;
        7'd29: rcp_nw_lut = 17'd2260;  7'd30: rcp_nw_lut = 17'd2185;
        7'd31: rcp_nw_lut = 17'd2115;  7'd32: rcp_nw_lut = 17'd2048;
        7'd33: rcp_nw_lut = 17'd1986;  7'd34: rcp_nw_lut = 17'd1928;
        7'd35: rcp_nw_lut = 17'd1873;  7'd36: rcp_nw_lut = 17'd1821;
        7'd37: rcp_nw_lut = 17'd1772;  7'd38: rcp_nw_lut = 17'd1725;
        7'd39: rcp_nw_lut = 17'd1681;  7'd40: rcp_nw_lut = 17'd1639;
        7'd41: rcp_nw_lut = 17'd1599;  7'd42: rcp_nw_lut = 17'd1561;
        7'd43: rcp_nw_lut = 17'd1525;  7'd44: rcp_nw_lut = 17'd1490;
        7'd45: rcp_nw_lut = 17'd1457;  7'd46: rcp_nw_lut = 17'd1425;
        7'd47: rcp_nw_lut = 17'd1395;  7'd48: rcp_nw_lut = 17'd1366;
        7'd49: rcp_nw_lut = 17'd1338;  7'd50: rcp_nw_lut = 17'd1311;
        7'd51: rcp_nw_lut = 17'd1286;  7'd52: rcp_nw_lut = 17'd1261;
        7'd53: rcp_nw_lut = 17'd1237;  7'd54: rcp_nw_lut = 17'd1214;
        7'd55: rcp_nw_lut = 17'd1192;  7'd56: rcp_nw_lut = 17'd1171;
        7'd57: rcp_nw_lut = 17'd1150;  7'd58: rcp_nw_lut = 17'd1130;
        7'd59: rcp_nw_lut = 17'd1111;  7'd60: rcp_nw_lut = 17'd1093;
        7'd61: rcp_nw_lut = 17'd1075;  7'd62: rcp_nw_lut = 17'd1058;
        7'd63: rcp_nw_lut = 17'd1041;  7'd64: rcp_nw_lut = 17'd1024;
        default: rcp_nw_lut = 17'd0;
      endcase
    end
  endfunction

  // Stage 0 registers: nw, tile, pos_y, pos_x, vit_h, vit_w
  logic [15:0] s0_vit_h_q, s0_vit_w_q;
  logic [15:0] s0_nw_q;
  logic [15:0] s0_tile_q;
  logic [1:0]  s0_pos_y_q, s0_pos_x_q;
  logic        s0_invalid_q;

  // Stage 1 registers: ty_est = (tile * rcp_lut[nw]) >> 16
  logic [15:0] s1_vit_h_q, s1_vit_w_q;
  logic [15:0] s1_nw_q, s1_tile_q, s1_ty_est_q;
  logic [1:0]  s1_pos_y_q, s1_pos_x_q;
  logic        s1_invalid_q;

  // Stage 2a registers: ty_prod_nw = ty_est * nw (isolates 16x16 mul from correction)
  logic [15:0] s2a_vit_h_q, s2a_vit_w_q;
  logic [15:0] s2a_nw_q, s2a_tile_q, s2a_ty_est_q, s2a_prod_nw_q;
  logic [1:0]  s2a_pos_y_q, s2a_pos_x_q;
  logic        s2a_invalid_q;

  // Stage 2b registers: yy, xx
  logic [15:0] s2_vit_h_q, s2_vit_w_q;
  logic [15:0] s2_yy_q, s2_xx_q;
  logic        s2_invalid_q;

  // Stage 3a registers: yy * vit_w (isolates 16x16 mul from + xx add)
  logic [31:0] s3a_mul_q;
  logic [15:0] s3a_xx_q;
  logic        s3a_in_bounds_q;

  // Stage 3b registers (outputs)
  logic [31:0] s3_patch_idx_q;
  logic        s3_zero_pad_q;

  assign unfold_src_patch_idx_o = s3_patch_idx_q;
  assign unfold_zero_pad_o      = s3_zero_pad_q;

  // Stage 0 combinational: /3 and /9 via exact constant multiply-shift
  wire [16:0] vit_w_plus2_w = {1'b0, vit_w_i} + 17'd2;
  wire [34:0] nw_prod_w     = vit_w_plus2_w * 18'd43691;
  wire [15:0] nw_s0_w       = nw_prod_w[32:17];

  wire [35:0] tile_prod_w   = unfold_linear_idx_i[15:0] * 20'd116509; // ceil(2^20 / 9) = 116509
  wire [15:0] tile_s0_w     = tile_prod_w[35:20];
  wire [3:0]  tile_x9_lo_w  = {tile_s0_w[0], 3'b000} + tile_s0_w[3:0];
  wire [3:0]  pos_s0_w      = unfold_linear_idx_i[3:0] - tile_x9_lo_w;

  logic [1:0] pos_y_s0_c, pos_x_s0_c;
  always_comb begin
    case (pos_s0_w)
      4'd0: begin pos_y_s0_c = 2'd0; pos_x_s0_c = 2'd0; end
      4'd1: begin pos_y_s0_c = 2'd0; pos_x_s0_c = 2'd1; end
      4'd2: begin pos_y_s0_c = 2'd0; pos_x_s0_c = 2'd2; end
      4'd3: begin pos_y_s0_c = 2'd1; pos_x_s0_c = 2'd0; end
      4'd4: begin pos_y_s0_c = 2'd1; pos_x_s0_c = 2'd1; end
      4'd5: begin pos_y_s0_c = 2'd1; pos_x_s0_c = 2'd2; end
      4'd6: begin pos_y_s0_c = 2'd2; pos_x_s0_c = 2'd0; end
      4'd7: begin pos_y_s0_c = 2'd2; pos_x_s0_c = 2'd1; end
      default: begin pos_y_s0_c = 2'd2; pos_x_s0_c = 2'd2; end
    endcase
  end

  // Stage 1 combinational: single 16x17 multiply with ROM reciprocal
  wire [16:0] rcp_nw_s1_w   = rcp_nw_lut(s0_nw_q[6:0]);
  wire [32:0] ty_prod_s1_w  = {1'b0, s0_tile_q} * rcp_nw_s1_w;
  wire [15:0] ty_est_s1_w   = ty_prod_s1_w[31:16];

  // Stage 2a combinational: single 16x16 multiply
  wire [15:0] ty_prod_nw_w  = s1_ty_est_q * s1_nw_q;

  // Stage 2b combinational: exact 1-step correction + *3
  wire        ty_over_w     = (s2a_prod_nw_q > s2a_tile_q);
  wire [15:0] ty_s2_w       = ty_over_w ? (s2a_ty_est_q - 16'd1) : s2a_ty_est_q;
  wire [15:0] tx_s2_w       = ty_over_w ? (s2a_tile_q - (s2a_prod_nw_q - s2a_nw_q)) : (s2a_tile_q - s2a_prod_nw_q);

  // Stage 3a combinational: single 16x16 multiply + bounds check
  wire        in_bounds_s3a_w = !s2_invalid_q && (s2_yy_q < s2_vit_h_q) && (s2_xx_q < s2_vit_w_q);
  wire [31:0] mul_s3a_w       = {16'd0, s2_yy_q} * {16'd0, s2_vit_w_q};

  // Stage 3b combinational: final + xx add
  wire [31:0] patch_idx_s3b_w = s3a_mul_q + {16'd0, s3a_xx_q};

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_vit_h_q      <= 16'd0; s0_vit_w_q    <= 16'd0;
      s0_nw_q         <= 16'd0; s0_tile_q     <= 16'd0;
      s0_pos_y_q      <= 2'd0;  s0_pos_x_q    <= 2'd0;
      s0_invalid_q    <= 1'b1;

      s1_vit_h_q      <= 16'd0; s1_vit_w_q    <= 16'd0;
      s1_nw_q         <= 16'd0; s1_tile_q     <= 16'd0;
      s1_ty_est_q     <= 16'd0;
      s1_pos_y_q      <= 2'd0;  s1_pos_x_q    <= 2'd0;
      s1_invalid_q    <= 1'b1;

      s2a_vit_h_q     <= 16'd0; s2a_vit_w_q   <= 16'd0;
      s2a_nw_q        <= 16'd0; s2a_tile_q    <= 16'd0;
      s2a_ty_est_q    <= 16'd0; s2a_prod_nw_q <= 16'd0;
      s2a_pos_y_q     <= 2'd0;  s2a_pos_x_q   <= 2'd0;
      s2a_invalid_q   <= 1'b1;

      s2_vit_h_q      <= 16'd0; s2_vit_w_q    <= 16'd0;
      s2_yy_q         <= 16'd0; s2_xx_q       <= 16'd0;
      s2_invalid_q    <= 1'b1;

      s3a_mul_q       <= 32'd0;
      s3a_xx_q        <= 16'd0;
      s3a_in_bounds_q <= 1'b0;

      s3_patch_idx_q  <= 32'd0;
      s3_zero_pad_q   <= 1'b1;
    end else begin
      // Stage 0
      s0_vit_h_q      <= vit_h_i;
      s0_vit_w_q      <= vit_w_i;
      s0_nw_q         <= nw_s0_w;
      s0_tile_q       <= tile_s0_w;
      s0_pos_y_q      <= pos_y_s0_c;
      s0_pos_x_q      <= pos_x_s0_c;
      s0_invalid_q    <= (nw_s0_w == 16'd0) || (vit_h_i == 16'd0) || (vit_w_i == 16'd0);

      // Stage 1
      s1_vit_h_q      <= s0_vit_h_q;
      s1_vit_w_q      <= s0_vit_w_q;
      s1_nw_q         <= s0_nw_q;
      s1_tile_q       <= s0_tile_q;
      s1_ty_est_q     <= ty_est_s1_w;
      s1_pos_y_q      <= s0_pos_y_q;
      s1_pos_x_q      <= s0_pos_x_q;
      s1_invalid_q    <= s0_invalid_q;

      // Stage 2a
      s2a_vit_h_q     <= s1_vit_h_q;
      s2a_vit_w_q     <= s1_vit_w_q;
      s2a_nw_q        <= s1_nw_q;
      s2a_tile_q      <= s1_tile_q;
      s2a_ty_est_q    <= s1_ty_est_q;
      s2a_prod_nw_q   <= ty_prod_nw_w;
      s2a_pos_y_q     <= s1_pos_y_q;
      s2a_pos_x_q     <= s1_pos_x_q;
      s2a_invalid_q   <= s1_invalid_q;

      // Stage 2b
      s2_vit_h_q      <= s2a_vit_h_q;
      s2_vit_w_q      <= s2a_vit_w_q;
      s2_yy_q         <= ({ty_s2_w[14:0], 1'b0} + ty_s2_w) + {14'd0, s2a_pos_y_q};
      s2_xx_q         <= ({tx_s2_w[14:0], 1'b0} + tx_s2_w) + {14'd0, s2a_pos_x_q};
      s2_invalid_q    <= s2a_invalid_q;

      // Stage 3a
      s3a_mul_q       <= mul_s3a_w;
      s3a_xx_q        <= s2_xx_q;
      s3a_in_bounds_q <= in_bounds_s3a_w;

      // Stage 3b
      if (s3a_in_bounds_q) begin
        s3_zero_pad_q  <= 1'b0;
        s3_patch_idx_q <= patch_idx_s3b_w;
      end else begin
        s3_zero_pad_q  <= 1'b1;
        s3_patch_idx_q <= 32'd0;
      end
    end
  end

endmodule : gc_vision_unfold_throttle
