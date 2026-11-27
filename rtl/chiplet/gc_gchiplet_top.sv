// SPDX-License-Identifier: Apache-2.0
// Single-Die gchiplet Top-Level (x4 per gchip CoWoS Package)
// Parameterized for both gchip-full (production 2nm defaults) and gchip-tiny (fast DV).
//
// Interfaces:
//   - rank_id_i (0..3 -> x=rank[0], y=rank[1])
//   - Host BAR0 AXI4-Lite + 512-bit Host/NVMe DMA + MSI-X + therm_max_decic_i (active on rank 0)
//   - Local HBM4 512-bit AXI-style read/write port (throttled by Eco/Turbo token bucket)
//   - Bidirectional 256-bit UCIe X-neighbor (rank ^ 2'b01) & Y-neighbor (rank ^ 2'b10) ports
//
// Standalone mode (`ifndef GC_INTEGRATED_SUBSYSTEMS):
//   Clean synthesizable internal BAR0 Host IF + MoE/Engram/Throttle engines.
// Integrated mode (`ifdef GC_INTEGRATED_SUBSYSTEMS):
//   Instantiates sibling Wave 2 RTL modules (gc_gbox_host_if, gc_mem_route).

`ifndef GC_GCHIPLET_TOP_SV
`define GC_GCHIPLET_TOP_SV

`include "gc_pkg.sv"

module gc_gchiplet_top import gc_pkg::*; #(
  parameter int unsigned MODEL_DIM       = FULL_MODEL_DIM,
  parameter int unsigned MOE_INTER_DIM   = FULL_MOE_INTER_DIM,
  parameter int unsigned N_LAYERS        = FULL_N_LAYERS,
  parameter int unsigned N_MTP_LAYERS    = FULL_N_MTP_LAYERS,
  parameter int unsigned N_ROUTED_EXP    = FULL_N_ROUTED_EXP,
  parameter int unsigned TOP_K_EXP       = FULL_TOP_K_EXP,
  parameter int unsigned DSPARK_BLK      = DSPARK_BLK_DEFAULT,
  parameter int unsigned VOCAB_SIZE      = FULL_VOCAB_SIZE,
  parameter int unsigned IMAGE_TOKEN_ID  = FULL_IMAGE_TOKEN_ID,
  parameter int unsigned VISION_DIM      = FULL_VISION_DIM,
  parameter int unsigned GCORES_PER_DIE  = FULL_GCORES_PER_DIE,
  parameter int unsigned RING_DEPTH      = 16
) (
  input  logic                         clk,
  input  logic                         rst_n,
  input  logic [1:0]                   rank_id_i,

  // -------------------------------------------------------------------------
  // Host Interface (Active on rank_id_i == 2'd0; tied-off on ranks 1..3)
  // -------------------------------------------------------------------------
  input  logic                         s_axil_awvalid_i,
  output logic                         s_axil_awready_o,
  input  logic [HOST_MMIO_ADDR_W-1:0]  s_axil_awaddr_i,
  input  logic                         s_axil_wvalid_i,
  output logic                         s_axil_wready_o,
  input  logic [31:0]                  s_axil_wdata_i,
  output logic                         s_axil_bvalid_o,
  input  logic                         s_axil_bready_i,
  input  logic                         s_axil_arvalid_i,
  output logic                         s_axil_arready_o,
  input  logic [HOST_MMIO_ADDR_W-1:0]  s_axil_araddr_i,
  output logic                         s_axil_rvalid_o,
  input  logic                         s_axil_rready_i,
  output logic [31:0]                  s_axil_rdata_o,

  output logic                         m_dma_rd_valid_o,
  input  logic                         m_dma_rd_ready_i,
  output logic [63:0]                  m_dma_rd_addr_o,
  input  logic                         m_dma_rd_resp_valid_i,
  input  logic [511:0]                 m_dma_rd_data_i,
  output logic                         m_dma_wr_valid_o,
  input  logic                         m_dma_wr_ready_i,
  output logic [63:0]                  m_dma_wr_addr_o,
  output logic [511:0]                 m_dma_wr_data_o,

  output logic                         msi_x_irq_o,
  input  logic [15:0]                  therm_max_decic_i,

  // -------------------------------------------------------------------------
  // Local HBM4 512-bit Read/Write Port (4 Local HBM4 Stacks)
  // -------------------------------------------------------------------------
  output logic                         hbm_rd_valid_o,
  input  logic                         hbm_rd_ready_i,
  output logic [HBM_ADDR_W-1:0]        hbm_rd_addr_o,
  input  logic                         hbm_rd_resp_valid_i,
  input  logic [HBM_DATA_W-1:0]        hbm_rd_data_i,

  output logic                         hbm_wr_valid_o,
  input  logic                         hbm_wr_ready_i,
  output logic [HBM_ADDR_W-1:0]        hbm_wr_addr_o,
  output logic [HBM_DATA_W-1:0]        hbm_wr_data_o,

  // -------------------------------------------------------------------------
  // UCIe 2x2 Mesh Bidirectional 256-bit Flit Ports
  //   X-neighbor = rank_id_i ^ 2'b01
  //   Y-neighbor = rank_id_i ^ 2'b10
  // -------------------------------------------------------------------------
  output logic                         ucie_x_tx_valid_o,
  input  logic                         ucie_x_tx_ready_i,
  output ucie_flit_t                   ucie_x_tx_flit_o,
  input  logic                         ucie_x_rx_valid_i,
  output logic                         ucie_x_rx_ready_o,
  input  ucie_flit_t                   ucie_x_rx_flit_i,

  output logic                         ucie_y_tx_valid_o,
  input  logic                         ucie_y_tx_ready_i,
  output ucie_flit_t                   ucie_y_tx_flit_o,
  input  logic                         ucie_y_rx_valid_i,
  output logic                         ucie_y_rx_ready_o,
  input  ucie_flit_t                   ucie_y_rx_flit_i,

  // -------------------------------------------------------------------------
  // Observability / Status Outputs
  // -------------------------------------------------------------------------
  output fsm_phase_e                   fsm_phase_o,
  output pwr_mode_e                    pwr_mode_o,
  output logic [31:0]                  kv_commit_pos_o,
  output logic                         boot_done_o
);

  localparam int unsigned SHARD_LANES   = 4;
  localparam int unsigned INTER_PER_DIE = (MOE_INTER_DIM >= TP_WAYS) ? (MOE_INTER_DIM / TP_WAYS) : 1;

  // ===========================================================================
  // Internal Interconnect Wires
  // ===========================================================================
  fsm_phase_e  fsm_phase_w;
  logic [7:0]  active_m_w;
  pwr_mode_e   host_pwr_mode_w;
  pwr_mode_e   bcast_pwr_mode_w;
  pwr_mode_e   eff_pwr_mode_w;
  logic [7:0]  custom_credits_w;
  logic        boot_start_pulse_w;
  logic [63:0] boot_src_addr_w;
  logic [15:0] boot_shard_count_w;
  logic        boot_done_w;

  logic               req_valid_w, req_ready_w;
  gc_host_req_desc_t  req_desc_w;
  logic               tok_batch_valid_w, tok_batch_ready_w;
  gc_host_tok_batch_t tok_batch_w;

  logic [31:0] kv_commit_pos_w;
  logic        kv_rollback_pulse_w;
  logic [7:0]  kv_rollback_cnt_w;
  layer_attr_t cur_layer_attr_w;

  assign fsm_phase_o     = fsm_phase_w;
  assign kv_commit_pos_o = kv_commit_pos_w;
  assign boot_done_o     = boot_done_w;

  // Thermal Eco-throttle applies locally on every chiplet if >= 85.0 C (850 deci-C)
  pwr_mode_e base_pwr_mode_w;
  always @(*) begin
    if (rank_id_i == 2'd0)
      base_pwr_mode_w = host_pwr_mode_w;
    else
      base_pwr_mode_w = bcast_pwr_mode_w;
  end
  always @(*) begin
    if (therm_max_decic_i >= 16'd850 && base_pwr_mode_w == PWR_MODE_TURBO_770W)
      eff_pwr_mode_w = PWR_MODE_ECO_300W;
    else
      eff_pwr_mode_w = base_pwr_mode_w;
  end
  assign pwr_mode_o = eff_pwr_mode_w;

  // ===========================================================================
  // 1. Host Interface (gchiplet 0 BAR0 AXI4-Lite + REQ_RING/TOK_RING DMA + MSI-X)
  // ===========================================================================
  logic        hi_awready, hi_wready, hi_bvalid, hi_arready, hi_rvalid;
  logic [31:0] hi_rdata;
  logic        hi_dma_rd_vld, hi_dma_wr_vld, hi_msix;
  logic [63:0] hi_dma_rd_addr, hi_dma_wr_addr;
  logic [511:0] hi_dma_wr_data;

`ifdef GC_INTEGRATED_SUBSYSTEMS
  gc_gbox_host_if #(
    .RING_DEPTH (RING_DEPTH)
  ) u_host_if (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .s_axil_awvalid_i      ((rank_id_i == 2'd0) ? s_axil_awvalid_i : 1'b0),
    .s_axil_awready_o      (hi_awready),
    .s_axil_awaddr_i       (s_axil_awaddr_i),
    .s_axil_wvalid_i       ((rank_id_i == 2'd0) ? s_axil_wvalid_i : 1'b0),
    .s_axil_wready_o       (hi_wready),
    .s_axil_wdata_i        (s_axil_wdata_i),
    .s_axil_bvalid_o       (hi_bvalid),
    .s_axil_bready_i       (s_axil_bready_i),
    .s_axil_arvalid_i      ((rank_id_i == 2'd0) ? s_axil_arvalid_i : 1'b0),
    .s_axil_arready_o      (hi_arready),
    .s_axil_araddr_i       (s_axil_araddr_i),
    .s_axil_rvalid_o       (hi_rvalid),
    .s_axil_rready_i       (s_axil_rready_i),
    .s_axil_rdata_o        (hi_rdata),
    .m_dma_rd_valid_o      (hi_dma_rd_vld),
    .m_dma_rd_ready_i      (m_dma_rd_ready_i),
    .m_dma_rd_addr_o       (hi_dma_rd_addr),
    .m_dma_rd_resp_valid_i (m_dma_rd_resp_valid_i),
    .m_dma_rd_data_i       (m_dma_rd_data_i),
    .m_dma_wr_valid_o      (hi_dma_wr_vld),
    .m_dma_wr_ready_i      (m_dma_wr_ready_i),
    .m_dma_wr_addr_o       (hi_dma_wr_addr),
    .m_dma_wr_data_o       (hi_dma_wr_data),
    .msi_x_irq_o           (hi_msix),
    .fsm_phase_i           (fsm_phase_w),
    .active_m_i            (active_m_w),
    .therm_max_decic_i     (therm_max_decic_i),
    .pwr_mode_o            (host_pwr_mode_w),
    .custom_credits_o      (custom_credits_w),
    .boot_start_pulse_o    (boot_start_pulse_w),
    .boot_src_addr_o       (boot_src_addr_w),
    .boot_shard_count_o    (boot_shard_count_w),
    .boot_done_i           (boot_done_w),
    .req_valid_o           (req_valid_w),
    .req_ready_i           (req_ready_w),
    .req_desc_o            (req_desc_w),
    .tok_batch_valid_i     (tok_batch_valid_w),
    .tok_batch_ready_o     (tok_batch_ready_w),
    .tok_batch_i           (tok_batch_w)
  );
`else
  // Clean synthesizable standalone BAR0 MMIO + REQ_RING / TOK_RING DMA controller
  logic [1:0]  csr_pwr_mode_r;
  logic [7:0]  csr_custom_cred_r;
  logic        csr_boot_pulse_r;
  logic [15:0] csr_boot_shards_r;
  logic [63:0] csr_boot_src_r;
  logic [63:0] csr_req_base_r;
  logic [15:0] csr_req_head_r;
  logic [15:0] csr_req_tail_r;
  logic [63:0] csr_tok_base_r;
  logic [15:0] csr_tok_head_r;
  logic [15:0] csr_tok_tail_r;
  logic [63:0] csr_perf_cyc_r;
  logic [15:0] csr_steps_done_r;
  logic [15:0] csr_toks_acc_r;

  // AXI4-Lite slave state
  logic                        aw_cap_r, w_cap_r;
  logic [HOST_MMIO_ADDR_W-1:0] aw_addr_r;
  logic [31:0]                 w_data_r;
  logic                        b_vld_r;
  logic                        r_vld_r;
  logic [31:0]                 r_data_r;

  // REQ_RING DMA fetcher state
  typedef enum logic [1:0] {
    RQ_IDLE = 2'd0,
    RQ_DMA  = 2'd1,
    RQ_WAIT = 2'd2,
    RQ_HOLD = 2'd3
  } rq_state_e;
  rq_state_e         rq_state_r;
  gc_host_req_desc_t rq_desc_r;

  // TOK_RING DMA writer state
  logic               tk_wr_vld_r;
  logic [63:0]        tk_wr_addr_r;
  logic [511:0]       tk_wr_data_r;
  logic               msix_r;

  wire host_en = (rank_id_i == 2'd0);

  assign hi_awready     = host_en && !aw_cap_r && !b_vld_r;
  assign hi_wready      = host_en && !w_cap_r  && !b_vld_r;
  assign hi_bvalid      = host_en && b_vld_r;
  assign hi_arready     = host_en && !r_vld_r;
  assign hi_rvalid      = host_en && r_vld_r;
  assign hi_rdata       = r_data_r;

  assign hi_dma_rd_vld  = host_en && (rq_state_r == RQ_DMA);
  assign hi_dma_rd_addr = csr_req_base_r + ({48'd0, (csr_req_head_r % RING_DEPTH[15:0])} << 6);
  assign hi_dma_wr_vld  = host_en && tk_wr_vld_r;
  assign hi_dma_wr_addr = tk_wr_addr_r;
  assign hi_dma_wr_data = tk_wr_data_r;
  assign hi_msix        = host_en && msix_r;

  always @(*) begin
    if (therm_max_decic_i >= 16'd850 && pwr_mode_e'(csr_pwr_mode_r) == PWR_MODE_TURBO_770W)
      host_pwr_mode_w = PWR_MODE_ECO_300W;
    else
      host_pwr_mode_w = pwr_mode_e'(csr_pwr_mode_r);
  end
  assign custom_credits_w   = csr_custom_cred_r;
  assign boot_start_pulse_w = host_en && csr_boot_pulse_r;
  assign boot_src_addr_w    = csr_boot_src_r;
  assign boot_shard_count_w = csr_boot_shards_r;

  assign req_valid_w       = host_en && (rq_state_r == RQ_HOLD);
  assign req_desc_w        = rq_desc_r;
  wire   tok_ring_not_full = ((csr_tok_tail_r - csr_tok_head_r) < RING_DEPTH[15:0]);
  assign tok_batch_ready_w = host_en && !tk_wr_vld_r && tok_ring_not_full;

  wire [31:0] chip_status_w = {16'd0, active_m_w, fsm_phase_w, 1'b0, boot_done_w,
                               (fsm_phase_w != FSM_IDLE), (fsm_phase_w == FSM_IDLE)};

  wire [HOST_MMIO_ADDR_W-1:0] axil_wr_a_w = aw_cap_r ? aw_addr_r : s_axil_awaddr_i;
  wire [31:0]                 axil_wr_d_w = w_cap_r  ? w_data_r  : s_axil_wdata_i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      csr_pwr_mode_r    <= PWR_MODE_TURBO_770W;
      csr_custom_cred_r <= 8'd255;
      csr_boot_pulse_r  <= 1'b0;
      csr_boot_shards_r <= 16'd2;
      csr_boot_src_r    <= 64'd0;
      csr_req_base_r    <= 64'd0;
      csr_req_head_r    <= 16'd0;
      csr_req_tail_r    <= 16'd0;
      csr_tok_base_r    <= 64'd0;
      csr_tok_head_r    <= 16'd0;
      csr_tok_tail_r    <= 16'd0;
      csr_perf_cyc_r    <= 64'd0;
      csr_steps_done_r  <= 16'd0;
      csr_toks_acc_r    <= 16'd0;

      aw_cap_r          <= 1'b0;
      w_cap_r           <= 1'b0;
      aw_addr_r         <= '0;
      w_data_r          <= 32'd0;
      b_vld_r           <= 1'b0;
      r_vld_r           <= 1'b0;
      r_data_r          <= 32'd0;

      rq_state_r        <= RQ_IDLE;
      rq_desc_r         <= '0;
      tk_wr_vld_r       <= 1'b0;
      tk_wr_addr_r      <= 64'd0;
      tk_wr_data_r      <= 512'd0;
      msix_r            <= 1'b0;
    end else begin
      csr_boot_pulse_r <= 1'b0;
      msix_r           <= 1'b0;

      if (host_en && fsm_phase_w != FSM_IDLE) begin
        csr_perf_cyc_r <= csr_perf_cyc_r + 64'd1;
      end

      // AXI4-Lite Write Capture & Commit
      if (s_axil_awvalid_i && hi_awready) begin
        aw_cap_r  <= 1'b1;
        aw_addr_r <= s_axil_awaddr_i;
      end
      if (s_axil_wvalid_i && hi_wready) begin
        w_cap_r  <= 1'b1;
        w_data_r <= s_axil_wdata_i;
      end
      if (b_vld_r && s_axil_bready_i) begin
        b_vld_r <= 1'b0;
      end

      if ((aw_cap_r || (s_axil_awvalid_i && hi_awready)) &&
          (w_cap_r  || (s_axil_wvalid_i  && hi_wready))  && !b_vld_r) begin
        aw_cap_r <= 1'b0;
        w_cap_r  <= 1'b0;
        b_vld_r  <= 1'b1;

        case (axil_wr_a_w)
          CSR_PWR_MODE: begin
            csr_pwr_mode_r    <= axil_wr_d_w[1:0];
            csr_custom_cred_r <= axil_wr_d_w[15:8];
          end
          CSR_BOOT_DMA_CTRL: begin
            csr_boot_pulse_r  <= axil_wr_d_w[0];
            csr_boot_shards_r <= axil_wr_d_w[31:16];
          end
          CSR_BOOT_SRC_LO:    csr_boot_src_r[31:0]  <= axil_wr_d_w;
          CSR_BOOT_SRC_HI:    csr_boot_src_r[63:32] <= axil_wr_d_w;
          CSR_REQ_RING_LO:    csr_req_base_r[31:0]  <= axil_wr_d_w;
          CSR_REQ_RING_HI:    csr_req_base_r[63:32] <= axil_wr_d_w;
          CSR_REQ_HEAD_TAIL:  csr_req_tail_r        <= axil_wr_d_w[31:16];
          CSR_TOK_RING_LO:    csr_tok_base_r[31:0]  <= axil_wr_d_w;
          CSR_TOK_RING_HI:    csr_tok_base_r[63:32] <= axil_wr_d_w;
          CSR_TOK_HEAD_TAIL:  csr_tok_head_r        <= axil_wr_d_w[15:0];
          default: ;
        endcase
      end

      // AXI4-Lite Read
      if (r_vld_r && s_axil_rready_i) begin
        r_vld_r <= 1'b0;
      end
      if (s_axil_arvalid_i && hi_arready) begin
        r_vld_r <= 1'b1;
        case (s_axil_araddr_i)
          CSR_DEV_ID_VERSION: r_data_r <= GC_DEV_ID_MAGIC;
          CSR_CHIP_STATUS:    r_data_r <= chip_status_w;
          CSR_PWR_MODE:       r_data_r <= {16'd0, csr_custom_cred_r, 6'd0, host_pwr_mode_w};
          CSR_BOOT_DMA_CTRL:  r_data_r <= {csr_boot_shards_r, 15'd0, 1'b0};
          CSR_BOOT_SRC_LO:    r_data_r <= csr_boot_src_r[31:0];
          CSR_BOOT_SRC_HI:    r_data_r <= csr_boot_src_r[63:32];
          CSR_REQ_RING_LO:    r_data_r <= csr_req_base_r[31:0];
          CSR_REQ_RING_HI:    r_data_r <= csr_req_base_r[63:32];
          CSR_REQ_HEAD_TAIL:  r_data_r <= {csr_req_tail_r, csr_req_head_r};
          CSR_TOK_RING_LO:    r_data_r <= csr_tok_base_r[31:0];
          CSR_TOK_RING_HI:    r_data_r <= csr_tok_base_r[63:32];
          CSR_TOK_HEAD_TAIL:  r_data_r <= {csr_tok_tail_r, csr_tok_head_r};
          CSR_PERF_CYCLE_LO:  r_data_r <= csr_perf_cyc_r[31:0];
          CSR_PERF_CYCLE_HI:  r_data_r <= csr_perf_cyc_r[63:32];
          CSR_PERF_STEP_STATS:r_data_r <= {csr_toks_acc_r, csr_steps_done_r};
          CSR_THERM_MAX_DECIC:r_data_r <= {16'd0, therm_max_decic_i};
          default:            r_data_r <= 32'd0;
        endcase
      end

      // REQ_RING DMA Fetch FSM
      if (host_en) begin
        case (rq_state_r)
          RQ_IDLE: begin
            if (csr_req_tail_r != csr_req_head_r) begin
              rq_state_r <= RQ_DMA;
            end
          end
          RQ_DMA: begin
            if (m_dma_rd_ready_i) begin
              rq_state_r <= RQ_WAIT;
            end
          end
          RQ_WAIT: begin
            if (m_dma_rd_resp_valid_i) begin
              rq_desc_r  <= gc_host_req_desc_t'(m_dma_rd_data_i);
              rq_state_r <= RQ_HOLD;
            end
          end
          RQ_HOLD: begin
            if (req_ready_w) begin
              csr_req_head_r <= csr_req_head_r + 16'd1;
              rq_state_r     <= RQ_IDLE;
            end
          end
        endcase

        // TOK_RING DMA Write + MSI-X Pulse
        if (tk_wr_vld_r && m_dma_wr_ready_i) begin
          tk_wr_vld_r      <= 1'b0;
          csr_tok_tail_r   <= csr_tok_tail_r + 16'd1;
          csr_steps_done_r <= csr_steps_done_r + 16'd1;
          csr_toks_acc_r   <= csr_toks_acc_r + {8'd0, tok_batch_w.n_accepted};
          msix_r           <= 1'b1;
        end else if (!tk_wr_vld_r && tok_batch_valid_w && tok_ring_not_full) begin
          tk_wr_vld_r  <= 1'b1;
          tk_wr_addr_r <= csr_tok_base_r + ({48'd0, (csr_tok_tail_r % RING_DEPTH[15:0])} << 6);
          tk_wr_data_r <= tok_batch_w;
        end
      end
    end
  end
`endif

  // Gate external host ports strictly to rank 0
  assign s_axil_awready_o = (rank_id_i == 2'd0) ? hi_awready     : 1'b0;
  assign s_axil_wready_o  = (rank_id_i == 2'd0) ? hi_wready      : 1'b0;
  assign s_axil_bvalid_o  = (rank_id_i == 2'd0) ? hi_bvalid      : 1'b0;
  assign s_axil_arready_o = (rank_id_i == 2'd0) ? hi_arready     : 1'b0;
  assign s_axil_rvalid_o  = (rank_id_i == 2'd0) ? hi_rvalid      : 1'b0;
  assign s_axil_rdata_o   = (rank_id_i == 2'd0) ? hi_rdata       : 32'd0;
  assign m_dma_rd_valid_o = (rank_id_i == 2'd0) ? hi_dma_rd_vld  : 1'b0;
  assign m_dma_rd_addr_o  = (rank_id_i == 2'd0) ? hi_dma_rd_addr : 64'd0;
  assign m_dma_wr_valid_o = (rank_id_i == 2'd0) ? hi_dma_wr_vld  : 1'b0;
  assign m_dma_wr_addr_o  = (rank_id_i == 2'd0) ? hi_dma_wr_addr : 64'd0;
  assign m_dma_wr_data_o  = (rank_id_i == 2'd0) ? hi_dma_wr_data : 512'd0;
  assign msi_x_irq_o      = (rank_id_i == 2'd0) ? hi_msix        : 1'b0;

  // ===========================================================================
  // 2. SRAM-Pinned MoE Router, Engram Hash AGU & HBM4 Token-Bucket Throttle
  // ===========================================================================
  logic        moe_route_vld_w, moe_route_rdy_w, moe_route_done_w;
  logic        moe_img_span_en_w;
  logic [31:0] moe_img_span_start_w, moe_img_span_end_w;
  logic        eng_pref_vld_w, eng_pref_rdy_w, eng_pref_done_w, eng_tbl_idx_w;
  logic        vis_unfold_trig_w;
  logic [15:0] vis_grid_h_w, vis_grid_w_w;
  logic [31:0] tile_token_pos_w;

  logic                  hbm_op_vld_w, hbm_op_wr_w, hbm_op_rdy_w, hbm_op_done_w;
  logic [HBM_ADDR_W-1:0] hbm_op_addr_w;
  logic [HBM_DATA_W-1:0] hbm_op_wdata_w;
  logic                  hbm_grant_w;
  logic [HBM_ADDR_W-1:0] eng_hbm_addr_w;

`ifdef GC_INTEGRATED_SUBSYSTEMS
  logic [TOP_K_EXP-1:0][15:0] mr_topk_ids;
  logic [TOP_K_EXP-1:0][31:0] mr_topk_wgts;
  logic                       mr_eng_addr_vld;
  logic [31:0]                mr_unfold_src_idx;
  logic                       mr_unfold_zpad;

  gc_mem_route #(
    .N_EXPERTS (N_ROUTED_EXP),
    .TOP_K     (TOP_K_EXP)
  ) u_mem_route (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .pwr_mode_i             (eff_pwr_mode_w),
    .custom_credits_i       (custom_credits_w),
    .route_valid_i          (moe_route_vld_w),
    .route_ready_o          (moe_route_rdy_w),
    .token_pos_i            (tile_token_pos_w),
    .img_span_en_i          (moe_img_span_en_w),
    .img_span_start_i       (moe_img_span_start_w),
    .img_span_end_i         (moe_img_span_end_w),
    .gate_scores_i          ('0),
    .bias_text_i            ('0),
    .bias_vl_i              ('0),
    .route_out_valid_o      (moe_route_done_w),
    .topk_expert_ids_o      (mr_topk_ids),
    .topk_expert_weights_o  (mr_topk_wgts),
    .eng_valid_i            (eng_pref_vld_w),
    .eng_ready_o            (eng_pref_rdy_w),
    .ngram_tokens_i         ({32'd1, 32'd2, 32'd3, tile_token_pos_w}),
    .hash_mults_i           ({64'd7, 64'd13, 64'd31, 64'd61}),
    .prime_mod_i            (64'd65521),
    .table_base_addr_i      (eng_tbl_idx_w ? 40'h1A_0000_0000 : 40'h13_0000_0000),
    .row_stride_bytes_i     (16'd64),
    .eng_addr_valid_o       (mr_eng_addr_vld),
    .eng_hbm_addr_o         (eng_hbm_addr_w),
    .hbm_req_valid_i        (hbm_op_vld_w || eng_pref_vld_w),
    .hbm_req_grant_o        (hbm_grant_w),
    .vit_h_i                (vis_grid_h_w),
    .vit_w_i                (vis_grid_w_w),
    .unfold_linear_idx_i    (32'd0),
    .unfold_src_patch_idx_o (mr_unfold_src_idx),
    .unfold_zero_pad_o      (mr_unfold_zpad)
  );
  assign eng_pref_done_w = mr_eng_addr_vld;
`else
  // Standalone 1-cycle SRAM-pinned Router + Engram Hash AGU + Eco/Turbo HBM Token Bucket
  logic [8:0] tb_credits_r;
  logic       route_done_r;
  logic       eng_done_r;

  assign moe_route_rdy_w  = 1'b1;
  assign moe_route_done_w = route_done_r;
  assign eng_pref_rdy_w   = 1'b1;
  assign eng_pref_done_w  = eng_done_r;
  assign eng_hbm_addr_w   = (eng_tbl_idx_w ? 40'h1A_0000_0000 : 40'h13_0000_0000) +
                            {20'd0, (tile_token_pos_w[13:0] ^ 14'h15A5), 6'd0};

  // Token bucket grant: TURBO=100%, ECO=~40% (102/256), SLEEP=0 (unless boot/idle), CUSTOM
  assign hbm_grant_w = (eff_pwr_mode_w == PWR_MODE_TURBO_770W) ? 1'b1 :
                       (eff_pwr_mode_w == PWR_MODE_SLEEP_48W)  ? 1'b0 :
                       (tb_credits_r >= 9'd256);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      tb_credits_r <= 9'd256;
      route_done_r <= 1'b0;
      eng_done_r   <= 1'b0;
    end else begin
      route_done_r <= moe_route_vld_w;
      eng_done_r   <= eng_pref_vld_w;

      if (eff_pwr_mode_w == PWR_MODE_ECO_300W) begin
        if (hbm_op_vld_w && hbm_grant_w)
          tb_credits_r <= tb_credits_r - 9'd154; // ~40% duty cycle
        else if (tb_credits_r < 9'd256)
          tb_credits_r <= tb_credits_r + 9'd102;
      end else if (eff_pwr_mode_w == PWR_MODE_CUSTOM) begin
        if (hbm_op_vld_w && hbm_grant_w)
          tb_credits_r <= tb_credits_r - (9'd256 - {1'b0, custom_credits_w});
        else if (tb_credits_r < 9'd256)
          tb_credits_r <= tb_credits_r + {1'b0, custom_credits_w};
      end else begin
        tb_credits_r <= 9'd256;
      end
    end
  end
`endif

  // Local HBM4 512-bit Port Controller (connects FSM HBM ops & Engram prefetch)
  typedef enum logic [1:0] {
    H_IDLE    = 2'd0,
    H_RD_WAIT = 2'd1,
    H_WR_DONE = 2'd2
  } hbm_state_e;
  hbm_state_e hbm_state_r;

  wire hbm_can_issue = (hbm_state_r == H_IDLE) && hbm_grant_w;
  assign hbm_rd_valid_o = hbm_can_issue && hbm_op_vld_w && !hbm_op_wr_w;
  assign hbm_rd_addr_o  = hbm_op_addr_w;
  assign hbm_wr_valid_o = hbm_can_issue && hbm_op_vld_w && hbm_op_wr_w;
  assign hbm_wr_addr_o  = hbm_op_addr_w;
  assign hbm_wr_data_o  = hbm_op_wdata_w;

  assign hbm_op_rdy_w   = hbm_can_issue && (hbm_op_wr_w ? hbm_wr_ready_i : hbm_rd_ready_i);
  assign hbm_op_done_w  = ((hbm_state_r == H_RD_WAIT) && hbm_rd_resp_valid_i) ||
                          (hbm_state_r == H_WR_DONE);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      hbm_state_r <= H_IDLE;
    end else begin
      case (hbm_state_r)
        H_IDLE: begin
          if (hbm_op_vld_w && hbm_op_rdy_w) begin
            if (hbm_op_wr_w)
              hbm_state_r <= H_WR_DONE;
            else
              hbm_state_r <= H_RD_WAIT;
          end
        end
        H_RD_WAIT: begin
          if (hbm_rd_resp_valid_i) begin
            hbm_state_r <= H_IDLE;
          end
        end
        H_WR_DONE: begin
          hbm_state_r <= H_IDLE;
        end
        default: hbm_state_r <= H_IDLE;
      endcase
    end
  end

  // ===========================================================================
  // 3. Array of GCORES_PER_DIE Compute Tiles (gc_gcore)
  // ===========================================================================
  logic             tile_cmd_vld_w;
  logic [2:0]       tile_cmd_op_w;
  mxu_mode_e        tile_mxu_mode_w;
  sfu_op_e          tile_sfu_op_w;
  kv_fp4_mode_e     tile_kv_mode_w;
  logic [5:0]       tile_layer_id_w;
  logic [7:0]       tile_active_m_w;
  logic [31:0]      tile_step_seed_w;
  logic [3:0]       tile_slot_idx_w;
  logic             tile_is_draft_w;
  logic [63:0]      tile_in_vec_w;
  logic             tile_done_rdy_w;

  logic [GCORES_PER_DIE-1:0] gcore_cmd_rdy;
  logic [GCORES_PER_DIE-1:0] gcore_done_vld;
  logic [63:0]               gcore_out_vec   [0:GCORES_PER_DIE-1];
  bf16_t                     gcore_max_logit [0:GCORES_PER_DIE-1];
  logic [31:0]               gcore_best_tok  [0:GCORES_PER_DIE-1];
  block32_fp4_t              gcore_kv_fp4    [0:GCORES_PER_DIE-1];
  logic [GCORES_PER_DIE-1:0] gcore_busy;

  // Broadcast command to all GCORES_PER_DIE tiles simultaneously when all are ready
  wire tile_all_ready = &gcore_cmd_rdy;
  wire tile_all_done  = &gcore_done_vld;

  genvar g;
  generate
    for (g = 0; g < GCORES_PER_DIE; g = g + 1) begin : gen_gcore
      gc_gcore #(
        .GCORE_ID       (g),
        .MODEL_DIM      (MODEL_DIM),
        .INTER_PER_DIE  (INTER_PER_DIE),
        .HEAD_DIM       (32),
        .IDX_TOPK       (4),
        .VOCAB_SIZE     (VOCAB_SIZE),
        .IMAGE_TOKEN_ID (IMAGE_TOKEN_ID)
      ) u_gcore (
        .clk               (clk),
        .rst_n             (rst_n),
        .rank_id_i         (rank_id_i),
        .sram_wr_en_i      (hbm_rd_resp_valid_i),
        .sram_wr_addr_i    (tile_layer_id_w),
        .sram_wr_data_i    (hbm_rd_data_i[63:0]),
        .cmd_valid_i       (tile_cmd_vld_w && tile_all_ready),
        .cmd_ready_o       (gcore_cmd_rdy[g]),
        .cmd_op_i          (tile_cmd_op_w),
        .mxu_mode_i        (tile_mxu_mode_w),
        .sfu_op_i          (tile_sfu_op_w),
        .kv_mode_i         (tile_kv_mode_w),
        .layer_id_i        (tile_layer_id_w),
        .active_m_i        (tile_active_m_w),
        .token_pos_i       (tile_token_pos_w),
        .step_seed_i       (tile_step_seed_w),
        .slot_idx_i        (tile_slot_idx_w),
        .is_draft_i        (tile_is_draft_w),
        .in_vec_i          (tile_in_vec_w),
        .done_valid_o      (gcore_done_vld[g]),
        .done_ready_i      (tile_done_rdy_w && tile_all_done),
        .out_vec_o         (gcore_out_vec[g]),
        .local_max_logit_o (gcore_max_logit[g]),
        .local_best_tok_o  (gcore_best_tok[g]),
        .kv_fp4_out_o      (gcore_kv_fp4[g]),
        .busy_o            (gcore_busy[g])
      );
    end
  endgenerate

  // ===========================================================================
  // 4. UCIe 2x2 Mesh Endpoint & Pipelined BF16 Collective Engine
  // ===========================================================================
  logic         coll_vld_w, coll_rdy_w;
  ucie_op_e     coll_op_w;
  logic [7:0]   coll_tag_w;
  logic [255:0] coll_shards_w;
  bf16_t        coll_logit_w;
  logic [31:0]  coll_tok_id_w;
  logic [15:0]  coll_bcast_idx_w;
  logic [223:0] coll_bcast_pay_w;

  logic         coll_done_vld_w, coll_done_rdy_w;
  logic [7:0]   coll_done_tag_w;
  logic [63:0]  coll_red_shard_w;
  logic [255:0] coll_gath_shards_w;
  bf16_t        coll_best_logit_w;
  logic [31:0]  coll_best_tok_w;
  logic [15:0]  coll_bcast_idx_rx_w;
  logic [223:0] coll_bcast_pay_rx_w;

  logic                                    p2p_tx_rdy_unused, p2p_rx_vld_unused;
  ucie_flit_t                              p2p_rx_flit_unused;

  gc_ucie_mesh_ep #(
    .SHARD_LANES (SHARD_LANES)
  ) u_ucie_ep (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .rank_id_i              (rank_id_i),
    .loc_tx_valid_i         (1'b0),
    .loc_tx_ready_o         (p2p_tx_rdy_unused),
    .loc_tx_flit_i          ('0),
    .loc_rx_valid_o         (p2p_rx_vld_unused),
    .loc_rx_ready_i         (1'b1),
    .loc_rx_flit_o          (p2p_rx_flit_unused),
    .coll_valid_i           (coll_vld_w),
    .coll_ready_o           (coll_rdy_w),
    .coll_op_i              (coll_op_w),
    .coll_tag_i             (coll_tag_w),
    .coll_shards_i          (coll_shards_w),
    .coll_logit_i           (coll_logit_w),
    .coll_tok_id_i          (coll_tok_id_w),
    .coll_bcast_idx_i       (coll_bcast_idx_w),
    .coll_bcast_payload_i   (coll_bcast_pay_w),
    .coll_done_valid_o      (coll_done_vld_w),
    .coll_done_ready_i      (coll_done_rdy_w),
    .coll_done_tag_o        (coll_done_tag_w),
    .coll_reduced_shard_o   (coll_red_shard_w),
    .coll_gathered_shards_o (coll_gath_shards_w),
    .coll_best_logit_o      (coll_best_logit_w),
    .coll_best_tok_id_o     (coll_best_tok_w),
    .coll_bcast_idx_o       (coll_bcast_idx_rx_w),
    .coll_bcast_payload_o   (coll_bcast_pay_rx_w),
    .ucie_x_tx_valid_o      (ucie_x_tx_valid_o),
    .ucie_x_tx_ready_i      (ucie_x_tx_ready_i),
    .ucie_x_tx_flit_o       (ucie_x_tx_flit_o),
    .ucie_x_rx_valid_i      (ucie_x_rx_valid_i),
    .ucie_x_rx_ready_o      (ucie_x_rx_ready_o),
    .ucie_x_rx_flit_i       (ucie_x_rx_flit_i),
    .ucie_y_tx_valid_o      (ucie_y_tx_valid_o),
    .ucie_y_tx_ready_i      (ucie_y_tx_ready_i),
    .ucie_y_tx_flit_o       (ucie_y_tx_flit_o),
    .ucie_y_rx_valid_i      (ucie_y_rx_valid_i),
    .ucie_y_rx_ready_o      (ucie_y_rx_ready_o),
    .ucie_y_rx_flit_i       (ucie_y_rx_flit_i)
  );

  // ===========================================================================
  // 5. Hardwired 4-Phase Layer Sequencer (gc_layer_fsm)
  // ===========================================================================
  gc_layer_fsm #(
    .N_LAYERS       (N_LAYERS),
    .N_MTP_LAYERS   (N_MTP_LAYERS),
    .DSPARK_BLK     (DSPARK_BLK),
    .VOCAB_SIZE     (VOCAB_SIZE),
    .IMAGE_TOKEN_ID (IMAGE_TOKEN_ID),
    .SHARD_LANES    (SHARD_LANES)
  ) u_layer_fsm (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .rank_id_i              (rank_id_i),
    .boot_start_pulse_i     (boot_start_pulse_w),
    .boot_src_addr_i        (boot_src_addr_w),
    .boot_shard_count_i     (boot_shard_count_w),
    .boot_done_o            (boot_done_w),
    .pwr_mode_i             (eff_pwr_mode_w),
    .bcast_pwr_mode_o       (bcast_pwr_mode_w),
    .req_valid_i            (req_valid_w),
    .req_ready_o            (req_ready_w),
    .req_desc_i             (req_desc_w),
    .tok_batch_valid_o      (tok_batch_valid_w),
    .tok_batch_ready_i      (tok_batch_ready_w),
    .tok_batch_o            (tok_batch_w),
    .tile_cmd_valid_o       (tile_cmd_vld_w),
    .tile_cmd_ready_i       (tile_all_ready),
    .tile_cmd_op_o          (tile_cmd_op_w),
    .tile_mxu_mode_o        (tile_mxu_mode_w),
    .tile_sfu_op_o          (tile_sfu_op_w),
    .tile_kv_mode_o         (tile_kv_mode_w),
    .tile_layer_id_o        (tile_layer_id_w),
    .tile_active_m_o        (tile_active_m_w),
    .tile_token_pos_o       (tile_token_pos_w),
    .tile_step_seed_o       (tile_step_seed_w),
    .tile_slot_idx_o        (tile_slot_idx_w),
    .tile_is_draft_o        (tile_is_draft_w),
    .tile_in_vec_o          (tile_in_vec_w),
    .tile_done_valid_i      (tile_all_done),
    .tile_done_ready_o      (tile_done_rdy_w),
    .tile_out_vec_i         (gcore_out_vec[0]),
    .tile_max_logit_i       (gcore_max_logit[0]),
    .tile_best_tok_i        (gcore_best_tok[0]),
    .moe_route_valid_o      (moe_route_vld_w),
    .moe_route_ready_i      (moe_route_rdy_w),
    .moe_route_done_i       (moe_route_done_w),
    .moe_img_span_en_o      (moe_img_span_en_w),
    .moe_img_span_start_o   (moe_img_span_start_w),
    .moe_img_span_end_o     (moe_img_span_end_w),
    .eng_prefetch_valid_o   (eng_pref_vld_w),
    .eng_prefetch_ready_i   (eng_pref_rdy_w),
    .eng_prefetch_done_i    (eng_pref_done_w),
    .eng_table_idx_o        (eng_tbl_idx_w),
    .vis_unfold_trig_o      (vis_unfold_trig_w),
    .vis_grid_h_o           (vis_grid_h_w),
    .vis_grid_w_o           (vis_grid_w_w),
    .hbm_op_valid_o         (hbm_op_vld_w),
    .hbm_op_wr_o            (hbm_op_wr_w),
    .hbm_op_addr_o          (hbm_op_addr_w),
    .hbm_op_wdata_o         (hbm_op_wdata_w),
    .hbm_op_ready_i         (hbm_op_rdy_w),
    .hbm_op_done_i          (hbm_op_done_w),
    .coll_valid_o           (coll_vld_w),
    .coll_ready_i           (coll_rdy_w),
    .coll_op_o              (coll_op_w),
    .coll_tag_o             (coll_tag_w),
    .coll_shards_o          (coll_shards_w),
    .coll_logit_o           (coll_logit_w),
    .coll_tok_id_o          (coll_tok_id_w),
    .coll_bcast_idx_o       (coll_bcast_idx_w),
    .coll_bcast_payload_o   (coll_bcast_pay_w),
    .coll_done_valid_i      (coll_done_vld_w),
    .coll_done_ready_o      (coll_done_rdy_w),
    .coll_done_tag_i        (coll_done_tag_w),
    .coll_reduced_shard_i   (coll_red_shard_w),
    .coll_gathered_shards_i (coll_gath_shards_w),
    .coll_best_logit_i      (coll_best_logit_w),
    .coll_best_tok_id_i     (coll_best_tok_w),
    .coll_bcast_idx_i       (coll_bcast_idx_rx_w),
    .coll_bcast_payload_i   (coll_bcast_pay_rx_w),
    .fsm_phase_o            (fsm_phase_w),
    .active_m_o             (active_m_w),
    .kv_commit_pos_o        (kv_commit_pos_w),
    .kv_rollback_pulse_o    (kv_rollback_pulse_w),
    .kv_rollback_count_o    (kv_rollback_cnt_w),
    .cur_layer_attr_o       (cur_layer_attr_w)
  );

endmodule : gc_gchiplet_top

`endif // GC_GCHIPLET_TOP_SV
