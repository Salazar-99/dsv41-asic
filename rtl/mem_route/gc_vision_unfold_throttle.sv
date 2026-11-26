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
  // (b) 3x3 Vision Unfold Patch Coordinate Mapper
  // ===========================================================================
  logic [31:0] nw_c;
  logic [31:0] tile_c;
  logic [31:0] pos_c;
  logic [31:0] tile_y_c;
  logic [31:0] tile_x_c;
  logic [31:0] yy_c;
  logic [31:0] xx_c;
  logic [31:0] vit_h_ext_c;
  logic [31:0] vit_w_ext_c;

  always_comb begin
    vit_h_ext_c = {16'd0, vit_h_i};
    vit_w_ext_c = {16'd0, vit_w_i};
    nw_c        = (vit_w_ext_c + 32'd2) / 32'd3;
    tile_c      = unfold_linear_idx_i / 32'd9;
    pos_c       = unfold_linear_idx_i % 32'd9;

    if (nw_c == 32'd0 || vit_h_i == 16'd0 || vit_w_i == 16'd0) begin
      tile_y_c               = 32'd0;
      tile_x_c               = 32'd0;
      yy_c                   = 32'd0;
      xx_c                   = 32'd0;
      unfold_zero_pad_o      = 1'b1;
      unfold_src_patch_idx_o = 32'd0;
    end else begin
      tile_y_c = tile_c / nw_c;
      tile_x_c = tile_c % nw_c;
      yy_c     = tile_y_c * 32'd3 + (pos_c / 32'd3);
      xx_c     = tile_x_c * 32'd3 + (pos_c % 32'd3);

      if ((yy_c < vit_h_ext_c) && (xx_c < vit_w_ext_c)) begin
        unfold_zero_pad_o      = 1'b0;
        unfold_src_patch_idx_o = yy_c * vit_w_ext_c + xx_c;
      end else begin
        unfold_zero_pad_o      = 1'b1;
        unfold_src_patch_idx_o = 32'd0;
      end
    end
  end

endmodule : gc_vision_unfold_throttle
