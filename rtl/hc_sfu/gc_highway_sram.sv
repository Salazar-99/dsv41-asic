// SPDX-License-Identifier: Apache-2.0
// gcore Stationary 4-Stream Hyper-Connection Highway SRAM (gc_highway_sram.sv)
// Double-buffered (ping/pong via hw_bank_swap_i) SRAM storing MAX_M x 4 x MODEL_DIM
// BF16 elements per bank with strictly 1-cycle registered read latency.

`include "gc_pkg.sv"
`include "gc_sram_1rw_macro.sv"

module gc_highway_sram import gc_pkg::*; #(
  parameter int unsigned MODEL_DIM = TINY_MODEL_DIM
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        hw_bank_swap_i,
  input  logic        hw_wr_en_i,
  input  logic [3:0]  hw_wr_row_i,
  input  logic [1:0]  hw_wr_stream_i,
  input  logic [15:0] hw_wr_col_i,
  input  bf16_t       hw_wr_data_i,
  input  logic        hw_rd_en_i,
  input  logic [3:0]  hw_rd_row_i,
  input  logic [1:0]  hw_rd_stream_i,
  input  logic [15:0] hw_rd_col_i,
  output bf16_t       hw_rd_data_o,
  output logic        hw_rd_valid_o
);

  localparam int unsigned DEPTH  = MAX_M * HC_MULT * MODEL_DIM;
  localparam int unsigned ADDR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;
  localparam int unsigned COL_W  = (MODEL_DIM > 1) ? $clog2(MODEL_DIM) : 1;

  logic bank_sel_q;

  logic [ADDR_W-1:0] wr_addr;
  logic [ADDR_W-1:0] rd_addr;
  logic              wr_in_bounds;
  logic              rd_in_bounds;
  logic [15:0]       wr_data_bits;
  logic [15:0]       rd_data_q;

  always @(*) begin : addr_calc
    wr_in_bounds = ({16'd0, hw_wr_col_i} < MODEL_DIM);
    rd_in_bounds = ({16'd0, hw_rd_col_i} < MODEL_DIM);

    // Power-of-2 MODEL_DIM address concatenation (zero hardware multiplier)
    wr_addr      = {hw_wr_row_i, hw_wr_stream_i, hw_wr_col_i[COL_W-1:0]};
    rd_addr      = {hw_rd_row_i, hw_rd_stream_i, hw_rd_col_i[COL_W-1:0]};
    wr_data_bits = {hw_wr_data_i.sign, hw_wr_data_i.exp, hw_wr_data_i.man};
  end

`ifdef SYNTHESIS
  // Blackboxed dual-bank 1RW SRAM macros for physical synthesis / OpenSTA
  logic [15:0] bank0_dout_w;
  logic [15:0] bank1_dout_w;
  logic        bank_sel_d1_q;
  logic        rd_in_bounds_d1_q;

  gc_sram_1rw_16k_16b u_mem_bank0 (
    .clk    (clk),
    .ce_i   ((!bank_sel_q && hw_rd_en_i && rd_in_bounds) || (bank_sel_q && hw_wr_en_i && wr_in_bounds)),
    .we_i   (bank_sel_q && hw_wr_en_i && wr_in_bounds),
    .addr_i (14'(bank_sel_q ? wr_addr : rd_addr)),
    .din_i  (wr_data_bits),
    .dout_o (bank0_dout_w)
  );

  gc_sram_1rw_16k_16b u_mem_bank1 (
    .clk    (clk),
    .ce_i   ((bank_sel_q && hw_rd_en_i && rd_in_bounds) || (!bank_sel_q && hw_wr_en_i && wr_in_bounds)),
    .we_i   (!bank_sel_q && hw_wr_en_i && wr_in_bounds),
    .addr_i (14'(bank_sel_q ? rd_addr : wr_addr)),
    .din_i  (wr_data_bits),
    .dout_o (bank1_dout_w)
  );

  always_ff @(posedge clk or negedge rst_n) begin : sram_ctrl_seq
    if (!rst_n) begin
      bank_sel_q        <= 1'b0;
      bank_sel_d1_q     <= 1'b0;
      rd_in_bounds_d1_q <= 1'b0;
      hw_rd_valid_o     <= 1'b0;
    end else begin
      hw_rd_valid_o     <= hw_rd_en_i;
      bank_sel_d1_q     <= bank_sel_q;
      rd_in_bounds_d1_q <= rd_in_bounds;
      if (hw_bank_swap_i) begin
        bank_sel_q <= ~bank_sel_q;
      end
    end
  end

  assign rd_data_q = rd_in_bounds_d1_q ? (bank_sel_d1_q ? bank1_dout_w : bank0_dout_w) : 16'h0000;
`else
  // Dual physical SRAM banks: bank_sel_q selects active read bank,
  // ~bank_sel_q selects shadow write bank for hazard-free double buffering.
  logic [15:0] mem_bank0 [0:DEPTH-1];
  logic [15:0] mem_bank1 [0:DEPTH-1];

  always_ff @(posedge clk or negedge rst_n) begin : sram_seq
    if (!rst_n) begin
      bank_sel_q    <= 1'b0;
      hw_rd_valid_o <= 1'b0;
      rd_data_q     <= 16'h0000;
    end else begin
      // Strictly 1-cycle synchronous read latency from active read bank
      hw_rd_valid_o <= hw_rd_en_i;
      if (hw_rd_en_i) begin
        if (rd_in_bounds) begin
          rd_data_q <= bank_sel_q ? mem_bank1[rd_addr] : mem_bank0[rd_addr];
        end else begin
          rd_data_q <= 16'h0000;
        end
      end

      // Write into shadow bank (~bank_sel_q) without disturbing active reads
      if (hw_wr_en_i && wr_in_bounds) begin
        if (bank_sel_q) begin
          mem_bank0[wr_addr] <= wr_data_bits;
        end else begin
          mem_bank1[wr_addr] <= wr_data_bits;
        end
      end

      // Swap ping/pong banks at layer/sub-layer boundary
      if (hw_bank_swap_i) begin
        bank_sel_q <= ~bank_sel_q;
      end
    end
  end
`endif

  assign hw_rd_data_o.sign = rd_data_q[15];
  assign hw_rd_data_o.exp  = rd_data_q[14:7];
  assign hw_rd_data_o.man  = rd_data_q[6:0];

endmodule : gc_highway_sram
