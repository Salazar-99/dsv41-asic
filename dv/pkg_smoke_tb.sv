// SPDX-License-Identifier: Apache-2.0
// Step-0 smoke testbench verifying gc_pkg.sv bit-widths match Rust gc-types.

`timescale 1ns/1ps
`include "gc_pkg.sv"

module pkg_smoke_tb;
  import gc_pkg::*;

  initial begin
    if ($bits(e2m1_t) !== 4)                $fatal(1, "e2m1_t width mismatch: %0d", $bits(e2m1_t));
    if ($bits(e4m3_t) !== 8)                $fatal(1, "e4m3_t width mismatch: %0d", $bits(e4m3_t));
    if ($bits(bf16_t) !== 16)               $fatal(1, "bf16_t width mismatch: %0d", $bits(bf16_t));
    if ($bits(block32_fp4_t) !== 136)       $fatal(1, "block32_fp4_t width mismatch: %0d", $bits(block32_fp4_t));
    if ($bits(block32_fp8_t) !== 264)       $fatal(1, "block32_fp8_t width mismatch: %0d", $bits(block32_fp8_t));
    if ($bits(block32_bf16_t) !== 512)      $fatal(1, "block32_bf16_t width mismatch: %0d", $bits(block32_bf16_t));
    if ($bits(ucie_flit_t) !== 256)         $fatal(1, "ucie_flit_t width mismatch: %0d", $bits(ucie_flit_t));
    if ($bits(gc_host_req_desc_t) !== 512)  $fatal(1, "gc_host_req_desc_t width mismatch: %0d", $bits(gc_host_req_desc_t));
    if ($bits(gc_host_tok_batch_t) !== 512) $fatal(1, "gc_host_tok_batch_t width mismatch: %0d", $bits(gc_host_tok_batch_t));

    $display("[PASS] gc_pkg.sv bit-widths verified (GC_DEV_ID=0x%08x)", GC_DEV_ID_MAGIC);
    $finish;
  end
endmodule
