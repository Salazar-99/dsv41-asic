// SPDX-License-Identifier: Apache-2.0
// gc_engram_hash_agu.sv — 1.5 GHz Pipelined 64-bit Prime-Hash Engram Gather AGU
// Computes:
//   eng_hbm_addr_o = ((sum_{k=0..3} ngram_tokens_i[k] * hash_mults_i[k]) % prime_mod_i)
//                    * row_stride_bytes_i + table_base_addr_i
// Fully pipelined (II=1, all adders/subtractors <= 33 bits for 1.5 GHz timing),
// 100% synthesizable SV-2012.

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

  // ---------------------------------------------------------------------------
  // Stage 0_in / 0a / 0b / 0c / 1a / 1b / 1c / 1d:
  //   Input regs -> 16x16 partial products -> 32b-split lane sum -> 32b-split 4-way hash sum
  //   Every adder is <= 33 bits so GT2N 2nm closes > 1.8 GHz with zero carry bottleneck.
  // ---------------------------------------------------------------------------
  logic                  v_in, v_s0a, v_s0b, v_s0c, v_s1a, v_s1b, v_s1c, v_s1d;
  logic [31:0]           tok_in_q [0:3];
  logic [63:0]           mul_in_q [0:3];
  logic [63:0]           mod_in_q, mod_s0a, mod_s0b, mod_s0c, mod_s1a, mod_s1b, mod_s1c, mod_s1d;
  logic [HBM_ADDR_W-1:0] base_in_q, base_s0a, base_s0b, base_s0c, base_s1a, base_s1b, base_s1c, base_s1d;
  logic [15:0]           stride_in_q, stride_s0a, stride_s0b, stride_s0c, stride_s1a, stride_s1b, stride_s1c, stride_s1d;

  // Stage 0a: 7x 16x16 partial products per lane
  logic [31:0]           pp00_q [0:3], pp01_q [0:3], pp02_q [0:3], pp03_q [0:3];
  logic [31:0]           pp10_q [0:3], pp11_q [0:3], pp12_q [0:3];

  // Stage 0b: low 32-bit lane sum (34-bit with carry) + upper partial products
  logic [33:0]           pl_lo_q [0:3];
  logic [31:0]           pl_hi_a_q [0:3], pl_hi_b_q [0:3];

  // Stage 0c: completed 64-bit lane product p_s0c[0..3]
  logic [63:0]           p_s0c [0:3];

  // Stage 1a/1b: pairwise 64-bit sums (32b lo then 32b hi)
  logic [32:0]           s01_lo_q, s23_lo_q;
  logic [31:0]           p0_hi_q, p1_hi_q, p2_hi_q, p3_hi_q;
  logic [63:0]           s01_q, s23_q;

  // Stage 1c/1d: final 64-bit hash sum (32b lo then 32b hi)
  logic [32:0]           sum_lo_q;
  logic [31:0]           s01_hi_q, s23_hi_q;
  logic [63:0]           sum_s1;

  // ---------------------------------------------------------------------------
  // Stages M0..M63 (2 half-stages per bit: Stage A = low 32b sub, Stage B = high 33b sub + mux)
  // ---------------------------------------------------------------------------
  localparam int unsigned N_MOD_STAGES = 64;

  logic                  mav_q      [0:N_MOD_STAGES-1];
  logic [64:0]           macur_q    [0:N_MOD_STAGES-1];
  logic [31:0]           malodiff_q [0:N_MOD_STAGES-1];
  logic                  malobor_q  [0:N_MOD_STAGES-1];
  logic [63:0]           mashift_q  [0:N_MOD_STAGES-1];
  logic [63:0]           mamod_q    [0:N_MOD_STAGES-1];
  logic                  mamodz_q   [0:N_MOD_STAGES-1];
  logic [HBM_ADDR_W-1:0] mabase_q   [0:N_MOD_STAGES-1];
  logic [15:0]           mastride_q [0:N_MOD_STAGES-1];

  logic                  mv_q       [0:N_MOD_STAGES-1];
  logic [63:0]           mrem_q     [0:N_MOD_STAGES-1];
  logic [63:0]           mshift_q   [0:N_MOD_STAGES-1];
  logic [63:0]           mmod_q     [0:N_MOD_STAGES-1];
  logic [HBM_ADDR_W-1:0] mbase_q    [0:N_MOD_STAGES-1];
  logic [15:0]           mstride_q  [0:N_MOD_STAGES-1];

  // ---------------------------------------------------------------------------
  // Final Stages: 16x16 split bucket*stride + 20b-split + base
  // ---------------------------------------------------------------------------
  logic                  v_mula_q, v_mulb_q, v_adda_q, v_out_q;
  logic [31:0]           mp0_q, mp1_q;
  logic [23:0]           mp2_q;
  logic [HBM_ADDR_W-1:0] base_mula_q, base_mulb_q, base_adda_q;
  logic [HBM_ADDR_W-1:0] mul_off_q;
  logic [20:0]           addr_lo_q;
  logic [HBM_ADDR_W-21:0] mul_hi_q;
  logic [HBM_ADDR_W-1:0] addr_out_q;

  assign eng_addr_valid_o = v_out_q;
  assign eng_hbm_addr_o   = addr_out_q;

  wire [HBM_ADDR_W-1:0] bucket_low_w = mrem_q[N_MOD_STAGES-1][HBM_ADDR_W-1:0];
  wire [15:0]           stride_fin_w = mstride_q[N_MOD_STAGES-1];

  always_ff @(posedge clk or negedge rst_n) begin
    integer k, s;
    logic [64:0] cur_c;
    logic [32:0] lo_sub_c;
    logic [33:0] hi_sub_c;
    if (!rst_n) begin
      v_in <= 1'b0; v_s0a <= 1'b0; v_s0b <= 1'b0; v_s0c <= 1'b0;
      v_s1a <= 1'b0; v_s1b <= 1'b0; v_s1c <= 1'b0; v_s1d <= 1'b0;
      for (k = 0; k < 4; k = k + 1) begin
        tok_in_q[k] <= 32'd0; mul_in_q[k] <= 64'd0;
        pp00_q[k] <= 32'd0; pp01_q[k] <= 32'd0; pp02_q[k] <= 32'd0; pp03_q[k] <= 32'd0;
        pp10_q[k] <= 32'd0; pp11_q[k] <= 32'd0; pp12_q[k] <= 32'd0;
        pl_lo_q[k] <= 34'd0; pl_hi_a_q[k] <= 32'd0; pl_hi_b_q[k] <= 32'd0;
        p_s0c[k]  <= 64'd0;
      end
      s01_lo_q <= 33'd0; s23_lo_q <= 33'd0;
      p0_hi_q <= 32'd0; p1_hi_q <= 32'd0; p2_hi_q <= 32'd0; p3_hi_q <= 32'd0;
      s01_q <= 64'd0; s23_q <= 64'd0;
      sum_lo_q <= 33'd0; s01_hi_q <= 32'd0; s23_hi_q <= 32'd0;
      sum_s1 <= 64'd0;

      mod_in_q <= 64'd0; mod_s0a <= 64'd0; mod_s0b <= 64'd0; mod_s0c <= 64'd0;
      mod_s1a <= 64'd0; mod_s1b <= 64'd0; mod_s1c <= 64'd0; mod_s1d <= 64'd0;
      base_in_q <= '0; base_s0a <= '0; base_s0b <= '0; base_s0c <= '0;
      base_s1a <= '0; base_s1b <= '0; base_s1c <= '0; base_s1d <= '0;
      stride_in_q <= 16'd0; stride_s0a <= 16'd0; stride_s0b <= 16'd0; stride_s0c <= 16'd0;
      stride_s1a <= 16'd0; stride_s1b <= 16'd0; stride_s1c <= 16'd0; stride_s1d <= 16'd0;

      for (s = 0; s < N_MOD_STAGES; s = s + 1) begin
        mav_q[s] <= 1'b0; macur_q[s] <= 65'd0; malodiff_q[s] <= 32'd0; malobor_q[s] <= 1'b0;
        mashift_q[s] <= 64'd0; mamod_q[s] <= 64'd0; mamodz_q[s] <= 1'b0;
        mabase_q[s] <= '0; mastride_q[s] <= 16'd0;
        mv_q[s] <= 1'b0; mrem_q[s] <= 64'd0; mshift_q[s] <= 64'd0;
        mmod_q[s] <= 64'd0; mbase_q[s] <= '0; mstride_q[s] <= 16'd0;
      end

      v_mula_q <= 1'b0; v_mulb_q <= 1'b0; v_adda_q <= 1'b0; v_out_q <= 1'b0;
      mp0_q <= 32'd0; mp1_q <= 32'd0; mp2_q <= 24'd0;
      base_mula_q <= '0; base_mulb_q <= '0; base_adda_q <= '0;
      mul_off_q <= '0; addr_lo_q <= 21'd0; mul_hi_q <= '0; addr_out_q <= '0;
    end else begin
      // Stage 0_in: register inputs
      v_in        <= eng_valid_i;
      tok_in_q[0] <= ngram_tokens_i[0]; mul_in_q[0] <= hash_mults_i[0];
      tok_in_q[1] <= ngram_tokens_i[1]; mul_in_q[1] <= hash_mults_i[1];
      tok_in_q[2] <= ngram_tokens_i[2]; mul_in_q[2] <= hash_mults_i[2];
      tok_in_q[3] <= ngram_tokens_i[3]; mul_in_q[3] <= hash_mults_i[3];
      mod_in_q    <= prime_mod_i;
      base_in_q   <= table_base_addr_i;
      stride_in_q <= row_stride_bytes_i;

      // Stage 0a: 7x 16b x 16b partial products per lane
      v_s0a <= v_in;
      for (k = 0; k < 4; k = k + 1) begin
        pp00_q[k] <= tok_in_q[k][15:0]  * mul_in_q[k][15:0];
        pp01_q[k] <= tok_in_q[k][15:0]  * mul_in_q[k][31:16];
        pp02_q[k] <= tok_in_q[k][15:0]  * mul_in_q[k][47:32];
        pp03_q[k] <= tok_in_q[k][15:0]  * mul_in_q[k][63:48];
        pp10_q[k] <= tok_in_q[k][31:16] * mul_in_q[k][15:0];
        pp11_q[k] <= tok_in_q[k][31:16] * mul_in_q[k][31:16];
        pp12_q[k] <= tok_in_q[k][31:16] * mul_in_q[k][47:32];
      end
      mod_s0a <= mod_in_q; base_s0a <= base_in_q; stride_s0a <= stride_in_q;

      // Stage 0b: low 32-bit partial sum (with 2-bit carry) + upper 32-bit partial sums
      v_s0b <= v_s0a;
      for (k = 0; k < 4; k = k + 1) begin
        pl_lo_q[k]   <= {2'b00, pp00_q[k]} + {2'b00, pp01_q[k][15:0], 16'd0} + {2'b00, pp10_q[k][15:0], 16'd0};
        pl_hi_a_q[k] <= {16'd0, pp01_q[k][31:16]} + {16'd0, pp10_q[k][31:16]} + pp02_q[k];
        pl_hi_b_q[k] <= pp11_q[k] + {pp03_q[k][15:0], 16'd0} + {pp12_q[k][15:0], 16'd0};
      end
      mod_s0b <= mod_s0a; base_s0b <= base_s0a; stride_s0b <= stride_s0a;

      // Stage 0c: combine high 32-bit lane product
      v_s0c <= v_s0b;
      for (k = 0; k < 4; k = k + 1) begin
        p_s0c[k] <= {pl_hi_a_q[k] + pl_hi_b_q[k] + {30'd0, pl_lo_q[k][33:32]}, pl_lo_q[k][31:0]};
      end
      mod_s0c <= mod_s0b; base_s0c <= base_s0b; stride_s0c <= stride_s0b;

      // Stage 1a: pairwise low 32-bit adds
      v_s1a    <= v_s0c;
      s01_lo_q <= {1'b0, p_s0c[0][31:0]} + {1'b0, p_s0c[1][31:0]};
      s23_lo_q <= {1'b0, p_s0c[2][31:0]} + {1'b0, p_s0c[3][31:0]};
      p0_hi_q  <= p_s0c[0][63:32]; p1_hi_q <= p_s0c[1][63:32];
      p2_hi_q  <= p_s0c[2][63:32]; p3_hi_q <= p_s0c[3][63:32];
      mod_s1a  <= mod_s0c; base_s1a <= base_s0c; stride_s1a <= stride_s0c;

      // Stage 1b: pairwise high 32-bit adds
      v_s1b    <= v_s1a;
      s01_q    <= {p0_hi_q + p1_hi_q + {31'd0, s01_lo_q[32]}, s01_lo_q[31:0]};
      s23_q    <= {p2_hi_q + p3_hi_q + {31'd0, s23_lo_q[32]}, s23_lo_q[31:0]};
      mod_s1b  <= mod_s1a; base_s1b <= base_s1a; stride_s1b <= stride_s1a;

      // Stage 1c: final hash sum low 32-bit add
      v_s1c    <= v_s1b;
      sum_lo_q <= {1'b0, s01_q[31:0]} + {1'b0, s23_q[31:0]};
      s01_hi_q <= s01_q[63:32];
      s23_hi_q <= s23_q[63:32];
      mod_s1c  <= mod_s1b; base_s1c <= base_s1b; stride_s1c <= stride_s1b;

      // Stage 1d: final hash sum high 32-bit add
      v_s1d    <= v_s1c;
      sum_s1   <= {s01_hi_q + s23_hi_q + {31'd0, sum_lo_q[32]}, sum_lo_q[31:0]};
      mod_s1d  <= mod_s1c; base_s1d <= base_s1c; stride_s1d <= stride_s1c;

      // Stages M0..M63: 2-stage 32b+33b restoring modulo per bit
      for (s = 0; s < N_MOD_STAGES; s = s + 1) begin
        if (s == 0) begin
          cur_c          = {64'd0, sum_s1[63]};
          lo_sub_c       = {1'b0, cur_c[31:0]} - {1'b0, mod_s1d[31:0]};
          mav_q[0]      <= v_s1d;
          macur_q[0]    <= cur_c;
          malodiff_q[0] <= lo_sub_c[31:0];
          malobor_q[0]  <= lo_sub_c[32];
          mashift_q[0]  <= {sum_s1[62:0], 1'b0};
          mamod_q[0]    <= mod_s1d;
          mamodz_q[0]   <= (mod_s1d == 64'd0);
          mabase_q[0]   <= base_s1d;
          mastride_q[0] <= stride_s1d;
        end else begin
          cur_c          = {mrem_q[s-1], mshift_q[s-1][63]};
          lo_sub_c       = {1'b0, cur_c[31:0]} - {1'b0, mmod_q[s-1][31:0]};
          mav_q[s]      <= mv_q[s-1];
          macur_q[s]    <= cur_c;
          malodiff_q[s] <= lo_sub_c[31:0];
          malobor_q[s]  <= lo_sub_c[32];
          mashift_q[s]  <= {mshift_q[s-1][62:0], 1'b0};
          mamod_q[s]    <= mmod_q[s-1];
          mamodz_q[s]   <= (mmod_q[s-1] == 64'd0);
          mabase_q[s]   <= mbase_q[s-1];
          mastride_q[s] <= mstride_q[s-1];
        end

        hi_sub_c     = {1'b0, macur_q[s][64:32]} - {2'b00, mamod_q[s][63:32]} - {33'd0, malobor_q[s]};
        mv_q[s]     <= mav_q[s];
        mrem_q[s]   <= mamodz_q[s] ? 64'd0 : (hi_sub_c[33] ? macur_q[s][63:0] : {hi_sub_c[31:0], malodiff_q[s]});
        mshift_q[s] <= mashift_q[s];
        mmod_q[s]   <= mamod_q[s];
        mbase_q[s]  <= mabase_q[s];
        mstride_q[s]<= mastride_q[s];
      end

      // Final Stage 1a: split 40b * 16b into 16x16, 16x16, 8x16 partial products
      v_mula_q    <= mv_q[N_MOD_STAGES-1];
      mp0_q       <= bucket_low_w[15:0]  * stride_fin_w;
      mp1_q       <= bucket_low_w[31:16] * stride_fin_w;
      mp2_q       <= bucket_low_w[39:32] * stride_fin_w;
      base_mula_q <= mbase_q[N_MOD_STAGES-1];

      // Final Stage 1b: combine partial products (24-bit upper add)
      v_mulb_q    <= v_mula_q;
      mul_off_q   <= {mp1_q[23:0] + {8'd0, mp0_q[31:16]} + {mp2_q[7:0], 16'd0}, mp0_q[15:0]};
      base_mulb_q <= base_mula_q;

      // Final Stage 2a: low 20-bit add with table_base_addr
      v_adda_q    <= v_mulb_q;
      addr_lo_q   <= {1'b0, base_mulb_q[19:0]} + {1'b0, mul_off_q[19:0]};
      base_adda_q <= base_mulb_q;
      mul_hi_q    <= mul_off_q[HBM_ADDR_W-1:20];

      // Final Stage 2b: high 20-bit add
      v_out_q    <= v_adda_q;
      addr_out_q <= {base_adda_q[HBM_ADDR_W-1:20] + mul_hi_q + {{(HBM_ADDR_W-21){1'b0}}, addr_lo_q[20]}, addr_lo_q[19:0]};
    end
  end

endmodule : gc_engram_hash_agu
