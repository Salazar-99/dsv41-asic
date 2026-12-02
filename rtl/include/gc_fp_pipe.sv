// SPDX-License-Identifier: Apache-2.0
// gc_fp_pipe.sv — Shared 1.5 GHz Pipelined BF16 & FP32 Arithmetic Primitives
// Strictly synthesizable SV-2012, balanced to <= 18 logic stages per clock
// for GT2N 2nm (667 ps) and ASAP7 7nm (1000 ps) timing closure.

`ifndef GC_FP_PIPE_SV
`define GC_FP_PIPE_SV

// =============================================================================
// 1. 2-Stage Pipelined BF16 Adder (II=1, Latency=2 cycles)
// =============================================================================
module gc_bf16_add_pipe (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        in_valid_i,
  input  logic [15:0] a_i,
  input  logic [15:0] b_i,
  output logic        out_valid_o,
  output logic [15:0] sum_o
);
  // Stage 0: Unpack, swap so |big| >= |sml|, align, add/sub mantissas
  logic        s0_v_q;
  logic        s0_sign_q;
  logic [7:0]  s0_exp_q;
  logic [11:0] s0_mant_q; // 11-bit sum + carry bit (8b + 3 GRS bits)
  logic        s0_a_zero_q, s0_b_zero_q;
  logic [15:0] s0_bypass_q;

  logic        sa, sb;
  logic [7:0]  ea, eb;
  logic [6:0]  ma, mb;
  logic        a_ge_b;
  logic        s_big, s_sml;
  logic [7:0]  e_big, e_sml;
  logic [10:0] m_big, m_sml, m_sml_sh;
  logic [7:0]  ediff;
  logic [11:0] m_res;

  always @(*) begin
    sa = a_i[15]; ea = a_i[14:7]; ma = a_i[6:0];
    sb = b_i[15]; eb = b_i[14:7]; mb = b_i[6:0];
    a_ge_b = (ea > eb) || ((ea == eb) && (ma >= mb));
    s_big  = a_ge_b ? sa : sb;
    s_sml  = a_ge_b ? sb : sa;
    e_big  = a_ge_b ? ea : eb;
    e_sml  = a_ge_b ? eb : ea;
    m_big  = {1'b1, (a_ge_b ? ma : mb), 3'b000};
    m_sml  = {1'b1, (a_ge_b ? mb : ma), 3'b000};
    ediff  = e_big - e_sml;
    m_sml_sh = (ediff >= 8'd11) ? 11'd0 : (m_sml >> ediff[3:0]);
    if (s_big == s_sml)
      m_res = {1'b0, m_big} + {1'b0, m_sml_sh};
    else
      m_res = {1'b0, m_big} - {1'b0, m_sml_sh};
  end

  // Stage 1: LZD, normalize, RNE round & pack
  logic [3:0]  lzd_c;
  logic [11:0] m_norm_c;
  logic [9:0]  e_norm_c;
  logic [6:0]  m_rnd_c;
  logic        rnd_inc_c;
  logic [15:0] res_s1_c;

  always @(*) begin
    if (s0_a_zero_q || s0_b_zero_q) begin
      res_s1_c = s0_bypass_q;
    end else if (s0_mant_q == 12'd0) begin
      res_s1_c = 16'h0000;
    end else begin
      if (s0_mant_q[11]) begin
        m_norm_c = s0_mant_q >> 1;
        e_norm_c = {2'b00, s0_exp_q} + 10'd1;
      end else begin
        casez (s0_mant_q[10:0])
          11'b1??????????: lzd_c = 4'd0;
          11'b01?????????: lzd_c = 4'd1;
          11'b001????????: lzd_c = 4'd2;
          11'b0001???????: lzd_c = 4'd3;
          11'b00001??????: lzd_c = 4'd4;
          11'b000001?????: lzd_c = 4'd5;
          11'b0000001????: lzd_c = 4'd6;
          11'b00000001???: lzd_c = 4'd7;
          11'b000000001??: lzd_c = 4'd8;
          11'b0000000001?: lzd_c = 4'd9;
          default:         lzd_c = 4'd10;
        endcase
        m_norm_c = s0_mant_q << lzd_c;
        e_norm_c = ({2'b00, s0_exp_q} > {6'd0, lzd_c}) ? ({2'b00, s0_exp_q} - {6'd0, lzd_c}) : 10'd0;
      end
      rnd_inc_c = m_norm_c[2] && (m_norm_c[1] || m_norm_c[0] || m_norm_c[3]);
      if (e_norm_c == 10'd0) begin
        res_s1_c = 16'h0000;
      end else if (e_norm_c >= 10'd255) begin
        res_s1_c = {s0_sign_q, 8'hFE, 7'h7F};
      end else begin
        if (rnd_inc_c && (m_norm_c[9:3] == 7'h7F)) begin
          res_s1_c = (e_norm_c >= 10'd254) ? {s0_sign_q, 8'hFE, 7'h7F} : {s0_sign_q, e_norm_c[7:0] + 8'd1, 7'd0};
        end else begin
          m_rnd_c  = m_norm_c[9:3] + {6'd0, rnd_inc_c};
          res_s1_c = {s0_sign_q, e_norm_c[7:0], m_rnd_c};
        end
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_v_q      <= 1'b0;
      s0_sign_q   <= 1'b0;
      s0_exp_q    <= 8'd0;
      s0_mant_q   <= 12'd0;
      s0_a_zero_q <= 1'b0;
      s0_b_zero_q <= 1'b0;
      s0_bypass_q <= 16'd0;
      out_valid_o <= 1'b0;
      sum_o       <= 16'd0;
    end else begin
      s0_v_q      <= in_valid_i;
      s0_sign_q   <= s_big;
      s0_exp_q    <= e_big;
      s0_mant_q   <= m_res;
      s0_a_zero_q <= (ea == 8'd0);
      s0_b_zero_q <= (eb == 8'd0);
      s0_bypass_q <= (ea == 8'd0) ? b_i : a_i;

      out_valid_o <= s0_v_q;
      sum_o       <= res_s1_c;
    end
  end
endmodule

// =============================================================================
// 2. 3-Stage Pipelined FP32 Adder (II=1, Latency=3 cycles)
// =============================================================================
module gc_fp32_add_pipe (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        in_valid_i,
  input  logic [31:0] a_i,
  input  logic [31:0] b_i,
  output logic        out_valid_o,
  output logic [31:0] sum_o
);
  // Stage 0: Compare, swap, align shift
  logic        s0_v_q, s0_sign_q, s0_eff_sub_q, s0_bypass_en_q;
  logic [7:0]  s0_exp_q;
  logic [26:0] s0_mbig_q, s0_msml_q;
  logic [31:0] s0_bypass_q;

  logic        sa, sb, a_ge_b;
  logic [7:0]  ea, eb, e_big, e_sml, ediff;
  logic [22:0] ma, mb;
  logic [26:0] m_big_c, m_sml_c, m_sml_sh_c;

  always @(*) begin
    sa = a_i[31]; ea = a_i[30:23]; ma = a_i[22:0];
    sb = b_i[31]; eb = b_i[30:23]; mb = b_i[22:0];
    a_ge_b  = (ea > eb) || ((ea == eb) && (ma >= mb));
    e_big   = a_ge_b ? ea : eb;
    e_sml   = a_ge_b ? eb : ea;
    ediff   = e_big - e_sml;
    m_big_c = {1'b1, (a_ge_b ? ma : mb), 3'b000};
    m_sml_c = {1'b1, (a_ge_b ? mb : ma), 3'b000};
    m_sml_sh_c = (ediff >= 8'd27) ? 27'd0 : (m_sml_c >> ediff[4:0]);
  end

  // Stage 1: 27-bit add/sub + LZD
  logic        s1_v_q, s1_sign_q, s1_bypass_en_q;
  logic [7:0]  s1_exp_q;
  logic [27:0] s1_mant_q;
  logic [4:0]  s1_lzd_q;
  logic [31:0] s1_bypass_q;

  logic [27:0] m_sum_s1_c;
  logic [4:0]  lzd_s1_c;
  always @(*) begin
    m_sum_s1_c = s0_eff_sub_q ? ({1'b0, s0_mbig_q} - {1'b0, s0_msml_q})
                              : ({1'b0, s0_mbig_q} + {1'b0, s0_msml_q});
    casez (m_sum_s1_c[26:0])
      27'b1??????????????????????????: lzd_s1_c = 5'd0;
      27'b01?????????????????????????: lzd_s1_c = 5'd1;
      27'b001????????????????????????: lzd_s1_c = 5'd2;
      27'b0001???????????????????????: lzd_s1_c = 5'd3;
      27'b00001??????????????????????: lzd_s1_c = 5'd4;
      27'b000001?????????????????????: lzd_s1_c = 5'd5;
      27'b0000001????????????????????: lzd_s1_c = 5'd6;
      27'b00000001???????????????????: lzd_s1_c = 5'd7;
      27'b000000001??????????????????: lzd_s1_c = 5'd8;
      27'b0000000001?????????????????: lzd_s1_c = 5'd9;
      27'b00000000001????????????????: lzd_s1_c = 5'd10;
      27'b000000000001???????????????: lzd_s1_c = 5'd11;
      27'b0000000000001??????????????: lzd_s1_c = 5'd12;
      27'b00000000000001?????????????: lzd_s1_c = 5'd13;
      27'b000000000000001????????????: lzd_s1_c = 5'd14;
      27'b0000000000000001???????????: lzd_s1_c = 5'd15;
      27'b00000000000000001??????????: lzd_s1_c = 5'd16;
      27'b000000000000000001?????????: lzd_s1_c = 5'd17;
      27'b0000000000000000001????????: lzd_s1_c = 5'd18;
      27'b00000000000000000001???????: lzd_s1_c = 5'd19;
      27'b000000000000000000001??????: lzd_s1_c = 5'd20;
      27'b0000000000000000000001?????: lzd_s1_c = 5'd21;
      27'b00000000000000000000001????: lzd_s1_c = 5'd22;
      27'b000000000000000000000001???: lzd_s1_c = 5'd23;
      27'b0000000000000000000000001??: lzd_s1_c = 5'd24;
      27'b00000000000000000000000001?: lzd_s1_c = 5'd25;
      default:                         lzd_s1_c = 5'd26;
    endcase
  end

  // Stage 2: Normalize, round, pack
  logic [27:0] m_norm_s2_c;
  logic [9:0]  e_norm_s2_c;
  logic        rnd_s2_c;
  logic [31:0] res_s2_c;

  always @(*) begin
    if (s1_bypass_en_q) begin
      res_s2_c = s1_bypass_q;
    end else if (s1_mant_q == 28'd0) begin
      res_s2_c = 32'h0000_0000;
    end else begin
      if (s1_mant_q[27]) begin
        m_norm_s2_c = s1_mant_q >> 1;
        e_norm_s2_c = {2'b00, s1_exp_q} + 10'd1;
      end else begin
        m_norm_s2_c = s1_mant_q << s1_lzd_q;
        e_norm_s2_c = ({2'b00, s1_exp_q} > {5'd0, s1_lzd_q}) ? ({2'b00, s1_exp_q} - {5'd0, s1_lzd_q}) : 10'd0;
      end
      rnd_s2_c = m_norm_s2_c[2] && (m_norm_s2_c[1] || m_norm_s2_c[0] || m_norm_s2_c[3]);
      if (e_norm_s2_c == 10'd0) begin
        res_s2_c = 32'h0000_0000;
      end else if (e_norm_s2_c >= 10'd255) begin
        res_s2_c = {s1_sign_q, 8'hFE, 23'h7FFFFF};
      end else if (rnd_s2_c && (m_norm_s2_c[25:3] == 23'h7FFFFF)) begin
        res_s2_c = (e_norm_s2_c >= 10'd254) ? {s1_sign_q, 8'hFE, 23'h7FFFFF} : {s1_sign_q, e_norm_s2_c[7:0] + 8'd1, 23'd0};
      end else begin
        res_s2_c = {s1_sign_q, e_norm_s2_c[7:0], m_norm_s2_c[25:3] + {22'd0, rnd_s2_c}};
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_v_q <= 1'b0; s0_sign_q <= 1'b0; s0_eff_sub_q <= 1'b0; s0_bypass_en_q <= 1'b0;
      s0_exp_q <= 8'd0; s0_mbig_q <= 27'd0; s0_msml_q <= 27'd0; s0_bypass_q <= 32'd0;
      s1_v_q <= 1'b0; s1_sign_q <= 1'b0; s1_bypass_en_q <= 1'b0;
      s1_exp_q <= 8'd0; s1_mant_q <= 28'd0; s1_lzd_q <= 5'd0; s1_bypass_q <= 32'd0;
      out_valid_o <= 1'b0; sum_o <= 32'd0;
    end else begin
      s0_v_q         <= in_valid_i;
      s0_sign_q      <= a_ge_b ? sa : sb;
      s0_eff_sub_q   <= (sa != sb);
      s0_bypass_en_q <= (ea == 8'd0) || (eb == 8'd0);
      s0_bypass_q    <= (ea == 8'd0) ? b_i : a_i;
      s0_exp_q       <= e_big;
      s0_mbig_q      <= m_big_c;
      s0_msml_q      <= m_sml_sh_c;

      s1_v_q         <= s0_v_q;
      s1_sign_q      <= s0_sign_q;
      s1_bypass_en_q <= s0_bypass_en_q;
      s1_bypass_q    <= s0_bypass_q;
      s1_exp_q       <= s0_exp_q;
      s1_mant_q      <= m_sum_s1_c;
      s1_lzd_q       <= lzd_s1_c;

      out_valid_o    <= s1_v_q;
      sum_o          <= res_s2_c;
    end
  end
endmodule

// =============================================================================
// 3. 3-Stage Pipelined FP32 Multiplier (4x 12x12 partial products, II=1, Lat=3)
// =============================================================================
module gc_fp32_mul_pipe (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        in_valid_i,
  input  logic [31:0] a_i,
  input  logic [31:0] b_i,
  output logic        out_valid_o,
  output logic [31:0] prod_o
);
  // Stage 0: 4 parallel 12x12 multiplies
  logic        s0_v_q, s0_sign_q, s0_zero_q;
  logic [9:0]  s0_exp_q;
  logic [23:0] s0_pp_ll_q, s0_pp_lh_q, s0_pp_hl_q, s0_pp_hh_q;

  wire [23:0] ma_w = {1'b1, a_i[22:0]};
  wire [23:0] mb_w = {1'b1, b_i[22:0]};

  // Stage 1: Combine partial products into 48-bit product
  logic        s1_v_q, s1_sign_q, s1_zero_q;
  logic [9:0]  s1_exp_q;
  logic [47:0] s1_prod_q;

  wire [47:0] prod_sum_s1_w = ({24'd0, s0_pp_ll_q}) +
                              ({12'd0, s0_pp_lh_q, 12'd0}) +
                              ({12'd0, s0_pp_hl_q, 12'd0}) +
                              ({s0_pp_hh_q, 24'd0});

  // Stage 2: Normalize, round, pack
  logic [31:0] res_s2_c;
  logic [22:0] mant_s2_c;
  logic [9:0]  exp_s2_c;
  logic        rnd_s2_c;

  always @(*) begin
    if (s1_zero_q) begin
      res_s2_c = {s1_sign_q, 31'd0};
    end else begin
      if (s1_prod_q[47]) begin
        mant_s2_c = s1_prod_q[46:24];
        rnd_s2_c  = s1_prod_q[23];
        exp_s2_c  = s1_exp_q + 10'd1;
      end else begin
        mant_s2_c = s1_prod_q[45:23];
        rnd_s2_c  = s1_prod_q[22];
        exp_s2_c  = s1_exp_q;
      end
      if (exp_s2_c <= 10'd127) begin
        res_s2_c = {s1_sign_q, 31'd0};
      end else if (exp_s2_c >= 10'd382) begin
        res_s2_c = {s1_sign_q, 8'hFE, 23'h7FFFFF};
      end else if (rnd_s2_c && (mant_s2_c == 23'h7FFFFF)) begin
        res_s2_c = {s1_sign_q, exp_s2_c[7:0] - 8'd126, 23'd0};
      end else begin
        res_s2_c = {s1_sign_q, exp_s2_c[7:0] - 8'd127, mant_s2_c + {22'd0, rnd_s2_c}};
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_v_q <= 1'b0; s0_sign_q <= 1'b0; s0_zero_q <= 1'b1; s0_exp_q <= 10'd0;
      s0_pp_ll_q <= 24'd0; s0_pp_lh_q <= 24'd0; s0_pp_hl_q <= 24'd0; s0_pp_hh_q <= 24'd0;
      s1_v_q <= 1'b0; s1_sign_q <= 1'b0; s1_zero_q <= 1'b1; s1_exp_q <= 10'd0; s1_prod_q <= 48'd0;
      out_valid_o <= 1'b0; prod_o <= 32'd0;
    end else begin
      s0_v_q     <= in_valid_i;
      s0_sign_q  <= a_i[31] ^ b_i[31];
      s0_zero_q  <= (a_i[30:23] == 8'd0) || (b_i[30:23] == 8'd0);
      s0_exp_q   <= {2'b00, a_i[30:23]} + {2'b00, b_i[30:23]};
      s0_pp_ll_q <= ma_w[11:0]  * mb_w[11:0];
      s0_pp_lh_q <= ma_w[11:0]  * mb_w[23:12];
      s0_pp_hl_q <= ma_w[23:12] * mb_w[11:0];
      s0_pp_hh_q <= ma_w[23:12] * mb_w[23:12];

      s1_v_q     <= s0_v_q;
      s1_sign_q  <= s0_sign_q;
      s1_zero_q  <= s0_zero_q;
      s1_exp_q   <= s0_exp_q;
      s1_prod_q  <= prod_sum_s1_w;

      out_valid_o <= s1_v_q;
      prod_o      <= res_s2_c;
    end
  end
endmodule

// =============================================================================
// 2b. 3-Stage Pipelined FP32 Adder with Clock Enable (for elastic pipelines)
// =============================================================================
module gc_fp32_add_en_pipe (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        en_i,
  input  logic [31:0] a_i,
  input  logic [31:0] b_i,
  output logic [31:0] sum_o
);
  logic        s0_sign_q, s0_eff_sub_q, s0_bypass_en_q;
  logic [7:0]  s0_exp_q;
  logic [26:0] s0_mbig_q, s0_msml_q;
  logic [31:0] s0_bypass_q;

  logic        sa, sb, a_ge_b;
  logic [7:0]  ea, eb, e_big, e_sml, ediff;
  logic [22:0] ma, mb;
  logic [26:0] m_big_c, m_sml_c, m_sml_sh_c;

  always @(*) begin
    sa = a_i[31]; ea = a_i[30:23]; ma = a_i[22:0];
    sb = b_i[31]; eb = b_i[30:23]; mb = b_i[22:0];
    a_ge_b     = (ea > eb) || ((ea == eb) && (ma >= mb));
    e_big      = a_ge_b ? ea : eb;
    e_sml      = a_ge_b ? eb : ea;
    ediff      = e_big - e_sml;
    m_big_c    = {1'b1, (a_ge_b ? ma : mb), 3'b000};
    m_sml_c    = {1'b1, (a_ge_b ? mb : ma), 3'b000};
    m_sml_sh_c = (ediff >= 8'd27) ? 27'd0 : (m_sml_c >> ediff[4:0]);
  end

  logic        s1_sign_q, s1_bypass_en_q;
  logic [7:0]  s1_exp_q;
  logic [27:0] s1_mant_q;
  logic [4:0]  s1_lzd_q;
  logic [31:0] s1_bypass_q;

  logic [27:0] m_sum_s1_c;
  logic [4:0]  lzd_s1_c;
  always @(*) begin
    m_sum_s1_c = s0_eff_sub_q ? ({1'b0, s0_mbig_q} - {1'b0, s0_msml_q})
                              : ({1'b0, s0_mbig_q} + {1'b0, s0_msml_q});
    casez (m_sum_s1_c[26:0])
      27'b1??????????????????????????: lzd_s1_c = 5'd0;
      27'b01?????????????????????????: lzd_s1_c = 5'd1;
      27'b001????????????????????????: lzd_s1_c = 5'd2;
      27'b0001???????????????????????: lzd_s1_c = 5'd3;
      27'b00001??????????????????????: lzd_s1_c = 5'd4;
      27'b000001?????????????????????: lzd_s1_c = 5'd5;
      27'b0000001????????????????????: lzd_s1_c = 5'd6;
      27'b00000001???????????????????: lzd_s1_c = 5'd7;
      27'b000000001??????????????????: lzd_s1_c = 5'd8;
      27'b0000000001?????????????????: lzd_s1_c = 5'd9;
      27'b00000000001????????????????: lzd_s1_c = 5'd10;
      27'b000000000001???????????????: lzd_s1_c = 5'd11;
      27'b0000000000001??????????????: lzd_s1_c = 5'd12;
      27'b00000000000001?????????????: lzd_s1_c = 5'd13;
      27'b000000000000001????????????: lzd_s1_c = 5'd14;
      27'b0000000000000001???????????: lzd_s1_c = 5'd15;
      27'b00000000000000001??????????: lzd_s1_c = 5'd16;
      27'b000000000000000001?????????: lzd_s1_c = 5'd17;
      27'b0000000000000000001????????: lzd_s1_c = 5'd18;
      27'b00000000000000000001???????: lzd_s1_c = 5'd19;
      27'b000000000000000000001??????: lzd_s1_c = 5'd20;
      27'b0000000000000000000001?????: lzd_s1_c = 5'd21;
      27'b00000000000000000000001????: lzd_s1_c = 5'd22;
      27'b000000000000000000000001???: lzd_s1_c = 5'd23;
      27'b0000000000000000000000001??: lzd_s1_c = 5'd24;
      27'b00000000000000000000000001?: lzd_s1_c = 5'd25;
      default:                         lzd_s1_c = 5'd26;
    endcase
  end

  logic [27:0] m_norm_s2_c;
  logic [9:0]  e_norm_s2_c;
  logic        rnd_s2_c;
  logic [31:0] res_s2_c;

  always @(*) begin
    if (s1_bypass_en_q) begin
      res_s2_c = s1_bypass_q;
    end else if (s1_mant_q == 28'd0) begin
      res_s2_c = 32'h0000_0000;
    end else begin
      if (s1_mant_q[27]) begin
        m_norm_s2_c = s1_mant_q >> 1;
        e_norm_s2_c = {2'b00, s1_exp_q} + 10'd1;
      end else begin
        m_norm_s2_c = s1_mant_q << s1_lzd_q;
        e_norm_s2_c = ({2'b00, s1_exp_q} > {5'd0, s1_lzd_q}) ? ({2'b00, s1_exp_q} - {5'd0, s1_lzd_q}) : 10'd0;
      end
      rnd_s2_c = m_norm_s2_c[2] && (m_norm_s2_c[1] || m_norm_s2_c[0] || m_norm_s2_c[3]);
      if (e_norm_s2_c == 10'd0) begin
        res_s2_c = 32'h0000_0000;
      end else if (e_norm_s2_c >= 10'd255) begin
        res_s2_c = {s1_sign_q, 8'hFE, 23'h7FFFFF};
      end else if (rnd_s2_c && (m_norm_s2_c[25:3] == 23'h7FFFFF)) begin
        res_s2_c = (e_norm_s2_c >= 10'd254) ? {s1_sign_q, 8'hFE, 23'h7FFFFF} : {s1_sign_q, e_norm_s2_c[7:0] + 8'd1, 23'd0};
      end else begin
        res_s2_c = {s1_sign_q, e_norm_s2_c[7:0], m_norm_s2_c[25:3] + {22'd0, rnd_s2_c}};
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s0_sign_q <= 1'b0; s0_eff_sub_q <= 1'b0; s0_bypass_en_q <= 1'b0;
      s0_exp_q <= 8'd0; s0_mbig_q <= 27'd0; s0_msml_q <= 27'd0; s0_bypass_q <= 32'd0;
      s1_sign_q <= 1'b0; s1_bypass_en_q <= 1'b0;
      s1_exp_q <= 8'd0; s1_mant_q <= 28'd0; s1_lzd_q <= 5'd0; s1_bypass_q <= 32'd0;
      sum_o <= 32'd0;
    end else if (en_i) begin
      s0_sign_q      <= a_ge_b ? sa : sb;
      s0_eff_sub_q   <= (sa != sb);
      s0_bypass_en_q <= (ea == 8'd0) || (eb == 8'd0);
      s0_bypass_q    <= (ea == 8'd0) ? b_i : a_i;
      s0_exp_q       <= e_big;
      s0_mbig_q      <= m_big_c;
      s0_msml_q      <= m_sml_sh_c;

      s1_sign_q      <= s0_sign_q;
      s1_bypass_en_q <= s0_bypass_en_q;
      s1_bypass_q    <= s0_bypass_q;
      s1_exp_q       <= s0_exp_q;
      s1_mant_q      <= m_sum_s1_c;
      s1_lzd_q       <= lzd_s1_c;

      sum_o          <= res_s2_c;
    end
  end
endmodule

`endif
