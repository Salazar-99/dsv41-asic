// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash ASIC & USB4 Desk Pod — Frozen Root Wire & Type Package
// Compatible with Verilator (--lint-only / C++) and Yosys SystemVerilog synthesis.

`ifndef DSV41_PKG_SV
`define DSV41_PKG_SV

package dsv41_pkg;

  // ===========================================================================
  // 1. Fundamental Architectural Constants (Full-TP4 Defaults)
  // ===========================================================================
  localparam int unsigned TP_WAYS              = 4;
  localparam int unsigned BLOCK_K              = 32;   // Shared E8M0 scale group size
  localparam int unsigned MAX_M                = 16;   // Max speculative / microbatch rows
  localparam int unsigned DSPARK_BLK_DEFAULT   = 8;    // Default DSPark draft block length
  localparam int unsigned HC_MULT              = 4;    // 4-stream Hyper-Connection highway

  // Production Full-TP4 Geometry Defaults (overridable via module parameters for Sim-Tiny)
  localparam int unsigned FULL_MODEL_DIM       = 5120;
  localparam int unsigned FULL_MOE_INTER_DIM   = 2304; // 576 per TP4 chiplet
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
  localparam int unsigned FULL_TILES_PER_DIE   = 32;

  // Sim-Tiny Fast 4-Chiplet Regression Geometry
  localparam int unsigned TINY_MODEL_DIM       = 128;
  localparam int unsigned TINY_MOE_INTER_DIM   = 128;  // 32 per TP4 chiplet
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
  localparam int unsigned TINY_TILES_PER_DIE   = 2;

  // Bus & Address Widths
  localparam int unsigned HBM_ADDR_W           = 40;   // 1 TB per-chiplet byte address space
  localparam int unsigned HBM_DATA_W           = 512;  // 64 bytes/beat per AXI channel
  localparam int unsigned SRAM_ADDR_W          = 28;   // 256 MB byte addressability (128 MB populated)
  localparam int unsigned HOST_MMIO_ADDR_W     = 12;   // 4 KB BAR0 space
  localparam int unsigned UCIE_FLIT_W          = 256;  // 32-byte FDI die-to-die flit

  // ===========================================================================
  // 2. Scalar Numeric Types (Packed for Yosys + Verilator Synthesis)
  // ===========================================================================
  // MXFP4 E2M1: [3]=sign, [2:1]=exp (bias 1), [0]=mantissa -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}
  typedef struct packed {
    logic       sign;
    logic [1:0] exp;
    logic       man;
  } e2m1_t;

  // OFP8 E4M3: [7]=sign, [6:3]=exp (bias 7), [2:0]=mantissa (max +-448.0, 0x7F/0xFF = NaN)
  typedef struct packed {
    logic       sign;
    logic [3:0] exp;
    logic [2:0] man;
  } e4m3_t;

  // Shared Block-32 Scale E8M0: pure power-of-2 exponent 2^(exp - 127)
  typedef logic [7:0] e8m0_t;

  // IEEE BFloat16: 1 sign, 8 exp (bias 127), 7 mantissa
  typedef struct packed {
    logic       sign;
    logic [7:0] exp;
    logic [6:0] man;
  } bf16_t;

  // IEEE FP32 Accumulator
  typedef logic [31:0] fp32_t;

  // Packed Block-32 Vectors (exact K=32 group transferred in 1 cycle)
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
  // Tri-Mode FlashCore MXU Precision Selector
  typedef enum logic [1:0] {
    MXU_MODE_MXFP4_X_FP8 = 2'd0, // Routed MoE experts (E2M1 weight x E4M3 act + E8M0 scales)
    MXU_MODE_FP8_X_FP8   = 2'd1, // Dense MLA, Shared Experts, Engram WKV, LM Head
    MXU_MODE_BF16_X_BF16 = 2'd2, // Vision Tower, Compressor, Indexer Proj, Router Gate, Markov
    MXU_MODE_RESERVED    = 2'd3
  } mxu_mode_e;

  // KV-FP4 Compression Group Mode (matches kv_fp4.cu)
  typedef enum logic [0:0] {
    KV_FP4_GRP32_E8M0 = 1'b0,
    KV_FP4_GRP16_E4M3 = 1'b1
  } kv_fp4_mode_e;

  // Vector SFU Operation Selector
  typedef enum logic [2:0] {
    SFU_OP_RMSNORM       = 3'd0,
    SFU_OP_SINKHORN_MIX  = 3'd1,
    SFU_OP_SWIGLU_CLAMP  = 3'd2, // LLM clamped SwiGLU (swiglu_limit) & Vision SwiGLU
    SFU_OP_GELU_ERF      = 3'd3, // Vision aligner1 GELU
    SFU_OP_ROPE_1D_YARN  = 3'd4, // Backbone / Compressor 1D YaRN RoPE
    SFU_OP_ROPE_2D_VIT   = 3'd5, // Vision 2D axial RoPE
    SFU_OP_SQRT_SOFTPLUS = 3'd6, // Router gate epilogue
    SFU_OP_ONLINE_SOFTMAX= 3'd7  // Attention online softmax w/ attn_sink
  } sfu_op_e;

  // Desk Pod Power & HBM Bandwidth Throttle Mode (BAR0 PWR_MODE_CSR[1:0])
  typedef enum logic [1:0] {
    PWR_MODE_SLEEP_48W   = 2'd0, // Clock-gated compute + HBM self-refresh (~48 W)
    PWR_MODE_ECO_300W    = 2'd1, // Throttled ~11 TB/s HBM4 (~2,000 tok/s, silent air)
    PWR_MODE_TURBO_770W  = 2'd2, // Unthrottled ~28 TB/s HBM4 (~4,600 tok/s)
    PWR_MODE_CUSTOM      = 2'd3  // Uses explicit token-bucket credit rate in CSR[15:8]
  } pwr_mode_e;

  // Hardwired Top-Level 4-Phase Layer Sequencer States
  typedef enum logic [3:0] {
    FSM_IDLE             = 4'd0,
    FSM_NVME_BOOT_LOAD   = 4'd1,
    FSM_HOST_INGRESS_DMA = 4'd2,
    FSM_VISION_PREFILL   = 4'd3, // Phase 1: ViT blocks + 3x3 unfold + GELU aligner
    FSM_BACKBONE_PREFILL = 4'd4, // Phase 2a: Prompt chunked prefill across N_LAYERS
    FSM_DSPARK_DRAFT     = 4'd5, // Phase 3: MTP layers + Markov rounds + Confidence head
    FSM_BACKBONE_VERIFY  = 4'd6, // Phase 2b: Verify [anchor + drafts] across N_LAYERS
    FSM_VERIFY_ACCEPT    = 4'd7, // Phase 4: Commit kv_fp4, emit TOKEN_OUT_RING, advance pos
    FSM_REQ_COMPLETE     = 4'd8,
    FSM_FAULT            = 4'd15
  } fsm_phase_e;

  // Per-Layer Static Attribute ROM Entry (40 entries in Full-TP4, 4 in Sim-Tiny)
  typedef struct packed {
    logic       has_engram;       // 1 on layers {1, 14} in Full-TP4
    logic       engram_table_idx; // 0 = table 0, 1 = table 1
    logic       is_kv_source;     // Layer writes compressed KV + Indexer keys
    logic       is_index_source;  // Layer runs ReLU Sparse Indexer + Top-K
    logic       is_cand_source;   // Layer narrows candidate_topk_blocks
    logic [3:0] compress_ratio;   // 0 = window-only, >=1 = KV compression stride
    logic [5:0] kv_src_layer_id;  // Source layer ID whose KV cache this layer shares
  } layer_attr_t;

  // ===========================================================================
  // 4. UCIe 2x2 Die-to-Die Mesh Flit Format (256 bits)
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
    ucie_op_e           op;         // [255:253] Collective / packet type
    logic [1:0]         src_rank;   // [252:251] Origin TP4 chiplet (0..3)
    logic [1:0]         dst_rank;   // [250:249] Target TP4 chiplet (0..3)
    logic               eop;        // [248]     End-of-packet marker
    logic [7:0]         tag;        // [247:240] Layer / token-row sequence tag
    logic [15:0]        elem_idx;   // [239:224] Base vector element / block index
    logic [13:0][15:0]  payload;    // [223:0]   14 x BF16 (or raw words) per 256b flit
  } ucie_flit_t;

  // ===========================================================================
  // 5. Chiplet 0 USB4 / PCIe BAR0 Register Offsets & Ring Descriptors
  // ===========================================================================
  localparam logic [11:0] CSR_DEV_ID_VERSION   = 12'h000; // RO: 32'hD541_0200
  localparam logic [11:0] CSR_CHIP_STATUS      = 12'h004; // RO: status & fsm_phase
  localparam logic [11:0] CSR_PWR_MODE         = 12'h008; // RW: Eco/Turbo + credit rate
  localparam logic [11:0] CSR_BOOT_DMA_CTRL    = 12'h00C; // RW: NVMe P2P cold-boot trigger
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

  localparam logic [31:0] DSV41_DEV_ID_MAGIC   = 32'hD541_0200;

  // 64-byte (512-bit) Host -> Chiplet 0 Inference Request Descriptor
  typedef struct packed {
    logic [63:0] seed;              // Sampling RNG seed
    logic [63:0] prompt_dma_addr;   // Host physical/BAR DMA address of int32 prompt tokens
    logic [63:0] image_dma_addr;    // Host physical/BAR DMA address of BF16 image patches
    logic [31:0] seq_id;            // Conversation KV slot ID
    logic [31:0] start_pos;         // Starting token position in 1M KV cache
    logic [31:0] prompt_len;        // Number of prompt tokens to prefill
    logic [31:0] max_new_tokens;    // Max completion tokens to emit
    logic [15:0] n_image_spans;     // Number of image spans (0 = text-only coding request)
    logic [15:0] img_grid_h;        // Vision patch grid height
    logic [15:0] img_grid_w;        // Vision patch grid width
    logic [15:0] temperature_bf16;  // Sampling temperature in BF16
    logic [127:0] reserved;         // Pad to exact 512 bits (64 bytes)
  } host_req_desc_t;

  // 64-byte (512-bit) Chiplet 0 -> Host Streaming Accepted Token Batch (1 per DSPark step)
  typedef struct packed {
    logic [31:0]        seq_id;       // Conversation ID
    logic [31:0]        step_idx;     // Speculative decode iteration index
    logic [31:0]        new_pos;      // Updated sequence position after commit
    logic [7:0]         n_accepted;   // Number of valid tokens in token_ids[0..8] (1..9)
    logic               is_eos;       // 1 if generation finished (EOS or max_new_tokens)
    logic [22:0]        step_cycles;  // Cycles elapsed in this speculative step
    logic [8:0][31:0]   token_ids;    // Up to 9 accepted tokens emitted in a single step
    logic [95:0]        reserved;     // Pad to exact 512 bits (64 bytes)
  } host_tok_batch_t;

endpackage : dsv41_pkg

`endif // DSV41_PKG_SV
