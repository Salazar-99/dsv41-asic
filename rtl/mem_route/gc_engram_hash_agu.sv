// SPDX-License-Identifier: Apache-2.0
// gc_engram_hash_agu.sv — Pipelined 64-bit Prime-Hash Engram Gather AGU
// Computes:
//   eng_hbm_addr_o = ((sum_{k=0..3} ngram_tokens_i[k] * hash_mults_i[k]) % prime_mod_i)
//                    * row_stride_bytes_i + table_base_addr_i
// Fully pipelined (II=1, 7-cycle latency), 100% synthesizable SV-2012.

`timescale 1ns/1ps
`include "gc_pkg.sv"

module gc_engram_hash_agu import gc_pkg::*; (
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic                  eng_valid_i,
  output logic                  eng_ready_o,
  input  logic [3:0][31:0]      ngram_tokens_i,
  input  logic [3:0][63:0]      hash_mults_i,
  input  logic [63:0]           prime_mod_i,
  input  logic [HBM_ADDR_W-1:0] table_base_addr_i,
  input  logic [15:0]           row_stride_bytes_i,
  output logic                  eng_addr_valid_o,
  output logic [HBM_ADDR_W-1:0] eng_hbm_addr_o
);

  // Fully pipelined, always ready to accept a new n-gram lookup
  assign eng_ready_o = 1'b1;

  // 16-bit restoring modulo step for 64-bit unsigned divisor
  function automatic logic [63:0] mod16_step(
    input logic [63:0] rem_in,
    input logic [15:0] slice_in,
    input logic [63:0] mod_in
  );
    logic [64:0] cur;
    integer b;
    begin
      if (mod_in == 64'd0) begin
        mod16_step = 64'd0;
      end else begin
        cur = {1'b0, rem_in};
        for (b = 15; b >= 0; b = b - 1) begin
          cur = {cur[63:0], slice_in[b]};
          if (cur >= {1'b0, mod_in}) begin
            cur = cur - {1'b0, mod_in};
          end
        end
        mod16_step = cur[63:0];
      end
    end
  endfunction

  // ---------------------------------------------------------------------------
  // Stage 0: 4x (32-bit x 64-bit -> 64-bit wrapping) multiplies
  // ---------------------------------------------------------------------------
  logic                  v_s0;
  logic [63:0]           p0_s0, p1_s0, p2_s0, p3_s0;
  logic [63:0]           mod_s0;
  logic [HBM_ADDR_W-1:0] base_s0;
  logic [15:0]           stride_s0;

  // ---------------------------------------------------------------------------
  // Stage 1: 4-way 64-bit hash sum
  // ---------------------------------------------------------------------------
  logic                  v_s1;
  logic [63:0]           sum_s1;
  logic [63:0]           mod_s1;
  logic [HBM_ADDR_W-1:0] base_s1;
  logic [15:0]           stride_s1;

  // ---------------------------------------------------------------------------
  // Stages 2..5: 4x 16-bit pipelined 64-bit prime modulo reduction
  // ---------------------------------------------------------------------------
  logic                  v_s2, v_s3, v_s4, v_s5;
  logic [63:0]           rem_s2, rem_s3, rem_s4, rem_s5;
  logic [47:0]           low_s2;
  logic [31:0]           low_s3;
  logic [15:0]           low_s4;
  logic [63:0]           mod_s2, mod_s3, mod_s4;
  logic [HBM_ADDR_W-1:0] base_s2, base_s3, base_s4, base_s5;
  logic [15:0]           stride_s2, stride_s3, stride_s4, stride_s5;

  // ---------------------------------------------------------------------------
  // Stage 6: Address generation (bucket * row_stride_bytes + table_base_addr)
  // ---------------------------------------------------------------------------
  logic                  v_s6;
  logic [HBM_ADDR_W-1:0] addr_s6;

  assign eng_addr_valid_o = v_s6;
  assign eng_hbm_addr_o   = addr_s6;

  wire [HBM_ADDR_W-1:0] bucket_low_s5 = rem_s5[HBM_ADDR_W-1:0];
  wire [HBM_ADDR_W-1:0] stride_ext_s5 = {{(HBM_ADDR_W-16){1'b0}}, stride_s5};

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v_s0      <= 1'b0;
      p0_s0     <= 64'd0;
      p1_s0     <= 64'd0;
      p2_s0     <= 64'd0;
      p3_s0     <= 64'd0;
      mod_s0    <= 64'd0;
      base_s0   <= '0;
      stride_s0 <= 16'd0;

      v_s1      <= 1'b0;
      sum_s1    <= 64'd0;
      mod_s1    <= 64'd0;
      base_s1   <= '0;
      stride_s1 <= 16'd0;

      v_s2      <= 1'b0;
      rem_s2    <= 64'd0;
      low_s2    <= 48'd0;
      mod_s2    <= 64'd0;
      base_s2   <= '0;
      stride_s2 <= 16'd0;

      v_s3      <= 1'b0;
      rem_s3    <= 64'd0;
      low_s3    <= 32'd0;
      mod_s3    <= 64'd0;
      base_s3   <= '0;
      stride_s3 <= 16'd0;

      v_s4      <= 1'b0;
      rem_s4    <= 64'd0;
      low_s4    <= 16'd0;
      mod_s4    <= 64'd0;
      base_s4   <= '0;
      stride_s4 <= 16'd0;

      v_s5      <= 1'b0;
      rem_s5    <= 64'd0;
      base_s5   <= '0;
      stride_s5 <= 16'd0;

      v_s6      <= 1'b0;
      addr_s6   <= '0;
    end else begin
      // Stage 0
      v_s0      <= eng_valid_i;
      p0_s0     <= {32'd0, ngram_tokens_i[0]} * hash_mults_i[0];
      p1_s0     <= {32'd0, ngram_tokens_i[1]} * hash_mults_i[1];
      p2_s0     <= {32'd0, ngram_tokens_i[2]} * hash_mults_i[2];
      p3_s0     <= {32'd0, ngram_tokens_i[3]} * hash_mults_i[3];
      mod_s0    <= prime_mod_i;
      base_s0   <= table_base_addr_i;
      stride_s0 <= row_stride_bytes_i;

      // Stage 1
      v_s1      <= v_s0;
      sum_s1    <= (p0_s0 + p1_s0) + (p2_s0 + p3_s0);
      mod_s1    <= mod_s0;
      base_s1   <= base_s0;
      stride_s1 <= stride_s0;

      // Stage 2: bits [63:48]
      v_s2      <= v_s1;
      rem_s2    <= mod16_step(64'd0, sum_s1[63:48], mod_s1);
      low_s2    <= sum_s1[47:0];
      mod_s2    <= mod_s1;
      base_s2   <= base_s1;
      stride_s2 <= stride_s1;

      // Stage 3: bits [47:32]
      v_s3      <= v_s2;
      rem_s3    <= mod16_step(rem_s2, low_s2[47:32], mod_s2);
      low_s3    <= low_s2[31:0];
      mod_s3    <= mod_s2;
      base_s3   <= base_s2;
      stride_s3 <= stride_s2;

      // Stage 4: bits [31:16]
      v_s4      <= v_s3;
      rem_s4    <= mod16_step(rem_s3, low_s3[31:16], mod_s3);
      low_s4    <= low_s3[15:0];
      mod_s4    <= mod_s3;
      base_s4   <= base_s3;
      stride_s4 <= stride_s3;

      // Stage 5: bits [15:0]
      v_s5      <= v_s4;
      rem_s5    <= mod16_step(rem_s4, low_s4[15:0], mod_s4);
      base_s5   <= base_s4;
      stride_s5 <= stride_s4;

      // Stage 6: Final HBM byte address
      v_s6      <= v_s5;
      addr_s6   <= base_s5 + (bucket_low_s5 * stride_ext_s5);
    end
  end

endmodule : gc_engram_hash_agu
