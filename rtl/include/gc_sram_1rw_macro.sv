// SPDX-License-Identifier: Apache-2.0
// Blackbox 1RW SRAM Macro Stub for Physical Synthesis / OpenSTA
// Used only under `ifdef SYNTHESIS so Yosys maps large SRAM banks to compiled
// FakeRAM macros instead of inferring hundreds of thousands of flip-flops.

`ifndef GC_SRAM_1RW_MACRO_SV
`define GC_SRAM_1RW_MACRO_SV

`ifdef SYNTHESIS
(* blackbox *)
module gc_sram_1rw_16k_16b (
  input  logic        clk,
  input  logic        ce_i,
  input  logic        we_i,
  input  logic [13:0] addr_i,
  input  logic [15:0] din_i,
  output logic [15:0] dout_o
);
endmodule
`endif

`endif
