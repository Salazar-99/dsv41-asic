// SPDX-License-Identifier: Apache-2.0
// gcore / gchiplet / gchip / gbox — Frozen Root Wire & Type Package (gc_pkg.sv)
// Compatible with Verilator (--lint-only / C++) and Yosys SystemVerilog synthesis.

`ifndef GC_PKG_SV
`define GC_PKG_SV

package gc_pkg;

  // ===========================================================================
  // 1. Fundamental Architectural Constants (gchip-full Defaults)
  // ===========================================================================
  localparam int unsigned TP_WAYS              = 4;    // 4x gchiplet dies per gchip
  localparam int unsigned BLOCK_K              = 32;   // Shared E8M0 scale group size
  localparam int unsigned MAX_M                = 16;   // Max speculative / microbatch rows
  localparam int unsigned DSPARK_BLK_DEFAULT   = 8;    // Default DSPark draft block length
  localparam int unsigned HC_MULT              = 4;    // 4-stream Hyper-Connection highway

  // Production gchip-full Geometry Defaults (overridable via module parameters for gchip-tiny)
  localparam int unsigned FULL_MODEL_DIM       = 5120;
  localparam int unsigned FULL_MOE_INTER_DIM   = 2304; // 576 per gchiplet
  localparam int unsigned FULL_N_LAYERS        = 40;
  localparam int unsigned FULL_N_MTP_LAYERS    = 3;
  localparam int unsigned FULL_N_ROUTED_EXP    = 384;
  localparam int unsigned FULL_TOP_K_EXP       = 6;
  localparam int unsigned FULL_MTP_ROUTED_EXP  = 128;
  localparam int unsigned FULL_MTP_TOP_K_EXP   = 3;
  localparam int unsigned FULL_VOCAB_SIZE      = 129280;
  localparam int unsigned FULL_IMAGE_TOKEN_ID  = 129264;
  localparam int unsigned FULL_VISION_DIM      = 1024;
  localparam int unsigned FULL_VISION_INTER    = 2816;
  localparam int unsigned FULL_GCORES_PER_DIE  = 32;

  // gchip-tiny Fast 4-gchiplet Regression Geometry
  localparam int unsigned TINY_MODEL_DIM       = 128;
  localparam int unsigned TINY_MOE_INTER_DIM   = 128;  // 32 per gchiplet
  localparam int unsigned TINY_N_LAYERS        = 4;
  localparam int unsigned TINY_N_MTP_LAYERS    = 1;
  localparam int unsigned TINY_N_ROUTED_EXP    = 16;
  localparam int unsigned TINY_TOP_K_EXP       = 2;
  localparam int unsigned TINY_MTP_ROUTED_EXP  = 8;
  localparam int unsigned TINY_MTP_TOP_K_EXP   = 2;
  localparam int unsigned TINY_VOCAB_SIZE      = 256;
  localparam int unsigned TINY_IMAGE_TOKEN_ID  = 240;
  localparam int unsigned TINY_VISION_DIM      = 64;
  localparam int unsigned TINY_VISION_INTER    = 128;
  localparam int unsigned TINY_GCORES_PER_DIE  = 2;

  // Bus & Address Widths
  localparam int unsigned HBM_ADDR_W           = 40;   // 1 TB per-gchiplet byte address space
  localparam int unsigned HBM_DATA_W           = 512;  // 64 bytes/beat per AXI channel
  localparam int unsigned SRAM_ADDR_W          = 28;   // 256 MB byte addressability (128 MB populated)
  localparam int unsigned HOST_MMIO_ADDR_W     = 12;   // 4 KB gbox BAR0 space
  localparam int unsigned UCIE_FLIT_W          = 256;  // 32-byte FDI gchiplet-to-gchiplet flit

  // ===========================================================================
  // 2. Scalar Numeric Types (Packed for Yosys + Verilator Synthesis)
  // ===========================================================================
  typedef struct packed {
    logic       sign;
    logic [1:0] exp;
    logic       man;
  } e2m1_t;

  typedef struct packed {
    logic       sign;
    logic [3:0] exp;
    logic [2:0] man;
  } e4m3_t;

  typedef logic [7:0] e8m0_t;

  typedef struct packed {
    logic       sign;
    logic [7:0] exp;
    logic [6:0] man;
  } bf16_t;

  typedef logic [31:0] fp32_t;

  typedef struct packed {
    e8m0_t              scale;         // 8 bits
    logic [31:0][3:0]   elems;         // 32 x E2M1 = 128 bits (total 136 bits)
  } block32_fp4_t;

  typedef struct packed {
    e8m0_t              scale;         // 8 bits
    logic [31:0][7:0]   elems;         // 32 x E4M3 = 256 bits (total 264 bits)
  } block32_fp8_t;

  typedef logic [31:0][15:0] block32_bf16_t; // 32 x BF16 = 512 bits

  // ===========================================================================
  // 3. Operating Modes, Op-Codes & FSM Enumerations
  // ===========================================================================
  typedef enum logic [1:0] {
    MXU_MODE_MXFP4_X_FP8 = 2'd0, // Routed MoE experts (E2M1 weight x E4M3 act + E8M0 scales)
    MXU_MODE_FP8_X_FP8   = 2'd1, // Dense MLA, Shared Experts, Engram WKV, LM Head
    MXU_MODE_BF16_X_BF16 = 2'd2, // Vision Tower, Compressor, Indexer Proj, Router Gate, Markov
    MXU_MODE_RESERVED    = 2'd3
  } mxu_mode_e;

  typedef enum logic [0:0] {
    KV_FP4_GRP32_E8M0 = 1'b0,
    KV_FP4_GRP16_E4M3 = 1'b1
  } kv_fp4_mode_e;

  typedef enum logic [2:0] {
    SFU_OP_RMSNORM        = 3'd0,
    SFU_OP_SINKHORN_MIX   = 3'd1,
    SFU_OP_SWIGLU_CLAMP   = 3'd2,
    SFU_OP_GELU_ERF       = 3'd3,
    SFU_OP_ROPE_1D_YARN   = 3'd4,
    SFU_OP_ROPE_2D_VIT    = 3'd5,
    SFU_OP_SQRT_SOFTPLUS  = 3'd6,
    SFU_OP_ONLINE_SOFTMAX = 3'd7
  } sfu_op_e;

  // gbox Power & HBM Bandwidth Throttle Mode (BAR0 PWR_MODE_CSR[1:0])
  typedef enum logic [1:0] {
    PWR_MODE_SLEEP_48W   = 2'd0,
    PWR_MODE_ECO_300W    = 2'd1,
    PWR_MODE_TURBO_770W  = 2'd2,
    PWR_MODE_CUSTOM      = 2'd3
  } pwr_mode_e;

  // Hardwired Top-Level 4-Phase Layer Sequencer States
  typedef enum logic [3:0] {
    FSM_IDLE             = 4'd0,
    FSM_NVME_BOOT_LOAD   = 4'd1,
    FSM_HOST_INGRESS_DMA = 4'd2,
    FSM_VISION_PREFILL   = 4'd3,
    FSM_BACKBONE_PREFILL = 4'd4,
    FSM_DSPARK_DRAFT     = 4'd5,
    FSM_BACKBONE_VERIFY  = 4'd6,
    FSM_VERIFY_ACCEPT    = 4'd7,
    FSM_REQ_COMPLETE     = 4'd8,
    FSM_FAULT            = 4'd15
  } fsm_phase_e;

  typedef struct packed {
    logic       has_engram;
    logic       engram_table_idx;
    logic       is_kv_source;
    logic       is_index_source;
    logic       is_cand_source;
    logic [3:0] compress_ratio;
    logic [5:0] kv_src_layer_id;
  } layer_attr_t;

  // ===========================================================================
  // 4. gchip UCIe 2x2 Mesh Flit Format (256 bits)
  // ===========================================================================
  typedef enum logic [2:0] {
    UCIE_OP_NOP                 = 3'd0,
    UCIE_OP_REDUCE_SCATTER_BF16 = 3'd1,
    UCIE_OP_ALL_GATHER_BF16     = 3'd2,
    UCIE_OP_TOPK_LOGIT_SYNC     = 3'd3,
    UCIE_OP_ENGRAM_PEER_EXCH    = 3'd4,
    UCIE_OP_BOOT_BCAST          = 3'd5,
    UCIE_OP_BARRIER_SYNC        = 3'd6
  } ucie_op_e;

  typedef struct packed {
    ucie_op_e           op;
    logic [1:0]         src_rank;   // Source gchiplet (0..3)
    logic [1:0]         dst_rank;   // Target gchiplet (0..3)
    logic               eop;
    logic [7:0]         tag;
    logic [15:0]        elem_idx;
    logic [13:0][15:0]  payload;    // 14 x BF16 words
  } ucie_flit_t;

  // ===========================================================================
  // 5. gchiplet 0 <-> gbox USB4 / PCIe BAR0 Register Offsets & Ring Descriptors
  // ===========================================================================
  localparam logic [11:0] CSR_DEV_ID_VERSION   = 12'h000; // RO: 32'h6763_0100 ("gc" v1.0)
  localparam logic [11:0] CSR_CHIP_STATUS      = 12'h004;
  localparam logic [11:0] CSR_PWR_MODE         = 12'h008;
  localparam logic [11:0] CSR_BOOT_DMA_CTRL    = 12'h00C;
  localparam logic [11:0] CSR_BOOT_SRC_LO      = 12'h010;
  localparam logic [11:0] CSR_BOOT_SRC_HI      = 12'h014;
  localparam logic [11:0] CSR_REQ_RING_LO      = 12'h020;
  localparam logic [11:0] CSR_REQ_RING_HI      = 12'h024;
  localparam logic [11:0] CSR_REQ_HEAD_TAIL    = 12'h028;
  localparam logic [11:0] CSR_TOK_RING_LO      = 12'h030;
  localparam logic [11:0] CSR_TOK_RING_HI      = 12'h034;
  localparam logic [11:0] CSR_TOK_HEAD_TAIL    = 12'h038;
  localparam logic [11:0] CSR_PERF_CYCLE_LO    = 12'h040;
  localparam logic [11:0] CSR_PERF_CYCLE_HI    = 12'h044;
  localparam logic [11:0] CSR_PERF_STEP_STATS  = 12'h048;
  localparam logic [11:0] CSR_THERM_MAX_DECIC  = 12'h050;

  localparam logic [31:0] GC_DEV_ID_MAGIC      = 32'h6763_0100; // ASCII "gc" v1.0

  // 64-byte (512-bit) gbox Host -> gchiplet 0 Inference Request Descriptor
  typedef struct packed {
    logic [63:0]  seed;
    logic [63:0]  prompt_dma_addr;
    logic [63:0]  image_dma_addr;
    logic [31:0]  seq_id;
    logic [31:0]  start_pos;
    logic [31:0]  prompt_len;
    logic [31:0]  max_new_tokens;
    logic [15:0]  n_image_spans;
    logic [15:0]  img_grid_h;
    logic [15:0]  img_grid_w;
    logic [15:0]  temperature_bf16;
    logic [127:0] reserved;
  } gc_host_req_desc_t;

  // 64-byte (512-bit) gchiplet 0 -> gbox Host Streaming Accepted Token Batch
  typedef struct packed {
    logic [31:0]        seq_id;
    logic [31:0]        step_idx;
    logic [31:0]        new_pos;
    logic [7:0]         n_accepted;
    logic               is_eos;
    logic [22:0]        step_cycles;
    logic [8:0][31:0]   token_ids;
    logic [95:0]        reserved;
  } gc_host_tok_batch_t;

endpackage : gc_pkg

`endif // GC_PKG_SV
