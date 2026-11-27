// SPDX-License-Identifier: Apache-2.0
// Full 20-Die gchip CoWoS Package Top-Level (4x gchiplet + 16x HBM4 Ports + 2x2 UCIe Mesh)
//
// Instantiates:
//   - 4x gc_gchiplet_top (rank_id_i = 0, 1, 2, 3 -> x=rank[0], y=rank[1])
//   - 8x unidirectional 1-cycle interposer flight-time UCIe register slices
//     forming the 2x2 mesh: 0<->1 (X), 2<->3 (X), 0<->2 (Y), 1<->3 (Y)
//   - Exposes gchiplet 0's AXI4-Lite BAR0 + 512b Host/NVMe DMA + MSI-X to gbox
//   - Exposes 4x per-gchiplet 512-bit HBM4 ports and per-die observability
//
// Parameterized with gchip-full production defaults, overridable to gchip-tiny.

`ifndef GC_GCHIP_TOP_SV
`define GC_GCHIP_TOP_SV

`include "gc_pkg.sv"

// =============================================================================
// 1-Cycle Interposer Flight-Time UCIe Register Slice (2-Entry Skid Buffer)
//   - Zero combinational path between source die and destination die on both
//     valid/flit AND ready (breaks full interposer timing path in both dirs)
//   - Strictly 1-cycle flight-time latency when link is empty
//   - Sustained 1 flit/cycle throughput under zero backpressure
// =============================================================================
module gc_ucie_link_slice import gc_pkg::*; (
  input  logic       clk,
  input  logic       rst_n,

  input  logic       in_valid_i,
  output logic       in_ready_o,
  input  ucie_flit_t in_flit_i,

  output logic       out_valid_o,
  input  logic       out_ready_i,
  output ucie_flit_t out_flit_o
);

  logic       main_valid_q;
  ucie_flit_t main_flit_q;
  logic       skid_valid_q;
  ucie_flit_t skid_flit_q;

  wire push = in_valid_i && in_ready_o;

  assign in_ready_o  = !skid_valid_q;
  assign out_valid_o = main_valid_q;
  assign out_flit_o  = main_flit_q;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      main_valid_q <= 1'b0;
      main_flit_q  <= '0;
      skid_valid_q <= 1'b0;
      skid_flit_q  <= '0;
    end else begin
      if (skid_valid_q) begin
        // Both main and skid occupied; in_ready_o == 0 so push == 0
        if (out_ready_i) begin
          main_flit_q  <= skid_flit_q;
          main_valid_q <= 1'b1;
          skid_valid_q <= 1'b0;
        end
      end else begin
        // Skid empty
        if (!main_valid_q) begin
          if (push) begin
            main_flit_q  <= in_flit_i;
            main_valid_q <= 1'b1;
          end
        end else begin
          // Main valid, skid empty
          if (out_ready_i) begin
            if (push) begin
              main_flit_q  <= in_flit_i;
              main_valid_q <= 1'b1;
            end else begin
              main_valid_q <= 1'b0;
            end
          end else if (push) begin
            skid_flit_q  <= in_flit_i;
            skid_valid_q <= 1'b1;
          end
        end
      end
    end
  end

endmodule : gc_ucie_link_slice

// =============================================================================
// Full 20-Die gchip CoWoS Package Top-Level
// =============================================================================
module gc_gchip_top import gc_pkg::*; #(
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

  // -------------------------------------------------------------------------
  // gbox Mainboard Host Interface (Connected to gchiplet 0)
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
  // 4x Per-gchiplet 512-bit HBM4 Ports (16x HBM4 Stacks Total, 4/gchiplet)
  // -------------------------------------------------------------------------
  output logic [3:0]                   hbm_rd_valid_o,
  input  logic [3:0]                   hbm_rd_ready_i,
  output logic [3:0][HBM_ADDR_W-1:0]   hbm_rd_addr_o,
  input  logic [3:0]                   hbm_rd_resp_valid_i,
  input  logic [3:0][HBM_DATA_W-1:0]   hbm_rd_data_i,

  output logic [3:0]                   hbm_wr_valid_o,
  input  logic [3:0]                   hbm_wr_ready_i,
  output logic [3:0][HBM_ADDR_W-1:0]   hbm_wr_addr_o,
  output logic [3:0][HBM_DATA_W-1:0]   hbm_wr_data_o,

  // -------------------------------------------------------------------------
  // Per-Die Observability & UCIe Interposer Link Activity Strobes
  // -------------------------------------------------------------------------
  output logic [3:0][3:0]              die_fsm_phase_o,
  output logic [3:0][1:0]              die_pwr_mode_o,
  output logic [3:0][31:0]             die_kv_commit_pos_o,
  output logic [3:0]                   die_boot_done_o,
  output logic [3:0]                   ucie_x_tx_fire_o,
  output logic [3:0]                   ucie_y_tx_fire_o
);

  // ===========================================================================
  // Internal UCIe 2x2 Mesh Wires (TX -> 1-Cycle Flight Slice -> Peer RX)
  // ===========================================================================
  logic       ch_x_tx_vld  [0:3];
  logic       ch_x_tx_rdy  [0:3];
  ucie_flit_t ch_x_tx_flit [0:3];
  logic       ch_x_rx_vld  [0:3];
  logic       ch_x_rx_rdy  [0:3];
  ucie_flit_t ch_x_rx_flit [0:3];

  logic       ch_y_tx_vld  [0:3];
  logic       ch_y_tx_rdy  [0:3];
  ucie_flit_t ch_y_tx_flit [0:3];
  logic       ch_y_rx_vld  [0:3];
  logic       ch_y_rx_rdy  [0:3];
  ucie_flit_t ch_y_rx_flit [0:3];

  // Per-die status & unused host outputs on ranks 1..3
  fsm_phase_e ch_phase     [0:3];
  pwr_mode_e  ch_pwr_mode  [0:3];
  logic [31:0] ch_kv_pos   [0:3];
  logic        ch_boot     [0:3];

  logic        unused_awr  [1:3];
  logic        unused_wr   [1:3];
  logic        unused_bv   [1:3];
  logic        unused_arr  [1:3];
  logic        unused_rv   [1:3];
  logic [31:0] unused_rd   [1:3];
  logic        unused_drdv [1:3];
  logic [63:0] unused_drda [1:3];
  logic        unused_dwrv [1:3];
  logic [63:0] unused_dwra [1:3];
  logic [511:0] unused_dwrd [1:3];
  logic        unused_msix [1:3];

  // ===========================================================================
  // 1. 4x gc_gchiplet_top Instances (Ranks 0, 1, 2, 3)
  // ===========================================================================
  genvar r;
  generate
    for (r = 0; r < 4; r = r + 1) begin : gen_gchiplet
      localparam logic [1:0] RANK_ID = r[1:0];

      if (r == 0) begin : gen_rank0
        gc_gchiplet_top #(
          .MODEL_DIM      (MODEL_DIM),
          .MOE_INTER_DIM  (MOE_INTER_DIM),
          .N_LAYERS       (N_LAYERS),
          .N_MTP_LAYERS   (N_MTP_LAYERS),
          .N_ROUTED_EXP   (N_ROUTED_EXP),
          .TOP_K_EXP      (TOP_K_EXP),
          .DSPARK_BLK     (DSPARK_BLK),
          .VOCAB_SIZE     (VOCAB_SIZE),
          .IMAGE_TOKEN_ID (IMAGE_TOKEN_ID),
          .VISION_DIM     (VISION_DIM),
          .GCORES_PER_DIE (GCORES_PER_DIE),
          .RING_DEPTH     (RING_DEPTH)
        ) u_gchiplet (
          .clk                   (clk),
          .rst_n                 (rst_n),
          .rank_id_i             (RANK_ID),
          .s_axil_awvalid_i      (s_axil_awvalid_i),
          .s_axil_awready_o      (s_axil_awready_o),
          .s_axil_awaddr_i       (s_axil_awaddr_i),
          .s_axil_wvalid_i       (s_axil_wvalid_i),
          .s_axil_wready_o       (s_axil_wready_o),
          .s_axil_wdata_i        (s_axil_wdata_i),
          .s_axil_bvalid_o       (s_axil_bvalid_o),
          .s_axil_bready_i       (s_axil_bready_i),
          .s_axil_arvalid_i      (s_axil_arvalid_i),
          .s_axil_arready_o      (s_axil_arready_o),
          .s_axil_araddr_i       (s_axil_araddr_i),
          .s_axil_rvalid_o       (s_axil_rvalid_o),
          .s_axil_rready_i       (s_axil_rready_i),
          .s_axil_rdata_o        (s_axil_rdata_o),
          .m_dma_rd_valid_o      (m_dma_rd_valid_o),
          .m_dma_rd_ready_i      (m_dma_rd_ready_i),
          .m_dma_rd_addr_o       (m_dma_rd_addr_o),
          .m_dma_rd_resp_valid_i (m_dma_rd_resp_valid_i),
          .m_dma_rd_data_i       (m_dma_rd_data_i),
          .m_dma_wr_valid_o      (m_dma_wr_valid_o),
          .m_dma_wr_ready_i      (m_dma_wr_ready_i),
          .m_dma_wr_addr_o       (m_dma_wr_addr_o),
          .m_dma_wr_data_o       (m_dma_wr_data_o),
          .msi_x_irq_o           (msi_x_irq_o),
          .therm_max_decic_i     (therm_max_decic_i),
          .hbm_rd_valid_o        (hbm_rd_valid_o[0]),
          .hbm_rd_ready_i        (hbm_rd_ready_i[0]),
          .hbm_rd_addr_o         (hbm_rd_addr_o[0]),
          .hbm_rd_resp_valid_i   (hbm_rd_resp_valid_i[0]),
          .hbm_rd_data_i         (hbm_rd_data_i[0]),
          .hbm_wr_valid_o        (hbm_wr_valid_o[0]),
          .hbm_wr_ready_i        (hbm_wr_ready_i[0]),
          .hbm_wr_addr_o         (hbm_wr_addr_o[0]),
          .hbm_wr_data_o         (hbm_wr_data_o[0]),
          .ucie_x_tx_valid_o     (ch_x_tx_vld[0]),
          .ucie_x_tx_ready_i     (ch_x_tx_rdy[0]),
          .ucie_x_tx_flit_o      (ch_x_tx_flit[0]),
          .ucie_x_rx_valid_i     (ch_x_rx_vld[0]),
          .ucie_x_rx_ready_o     (ch_x_rx_rdy[0]),
          .ucie_x_rx_flit_i      (ch_x_rx_flit[0]),
          .ucie_y_tx_valid_o     (ch_y_tx_vld[0]),
          .ucie_y_tx_ready_i     (ch_y_tx_rdy[0]),
          .ucie_y_tx_flit_o      (ch_y_tx_flit[0]),
          .ucie_y_rx_valid_i     (ch_y_rx_vld[0]),
          .ucie_y_rx_ready_o     (ch_y_rx_rdy[0]),
          .ucie_y_rx_flit_i      (ch_y_rx_flit[0]),
          .fsm_phase_o           (ch_phase[0]),
          .pwr_mode_o            (ch_pwr_mode[0]),
          .kv_commit_pos_o       (ch_kv_pos[0]),
          .boot_done_o           (ch_boot[0])
        );
      end else begin : gen_rank_peer
        gc_gchiplet_top #(
          .MODEL_DIM      (MODEL_DIM),
          .MOE_INTER_DIM  (MOE_INTER_DIM),
          .N_LAYERS       (N_LAYERS),
          .N_MTP_LAYERS   (N_MTP_LAYERS),
          .N_ROUTED_EXP   (N_ROUTED_EXP),
          .TOP_K_EXP      (TOP_K_EXP),
          .DSPARK_BLK     (DSPARK_BLK),
          .VOCAB_SIZE     (VOCAB_SIZE),
          .IMAGE_TOKEN_ID (IMAGE_TOKEN_ID),
          .VISION_DIM     (VISION_DIM),
          .GCORES_PER_DIE (GCORES_PER_DIE),
          .RING_DEPTH     (RING_DEPTH)
        ) u_gchiplet (
          .clk                   (clk),
          .rst_n                 (rst_n),
          .rank_id_i             (RANK_ID),
          .s_axil_awvalid_i      (1'b0),
          .s_axil_awready_o      (unused_awr[r]),
          .s_axil_awaddr_i       ({HOST_MMIO_ADDR_W{1'b0}}),
          .s_axil_wvalid_i       (1'b0),
          .s_axil_wready_o       (unused_wr[r]),
          .s_axil_wdata_i        (32'd0),
          .s_axil_bvalid_o       (unused_bv[r]),
          .s_axil_bready_i       (1'b1),
          .s_axil_arvalid_i      (1'b0),
          .s_axil_arready_o      (unused_arr[r]),
          .s_axil_araddr_i       ({HOST_MMIO_ADDR_W{1'b0}}),
          .s_axil_rvalid_o       (unused_rv[r]),
          .s_axil_rready_i       (1'b1),
          .s_axil_rdata_o        (unused_rd[r]),
          .m_dma_rd_valid_o      (unused_drdv[r]),
          .m_dma_rd_ready_i      (1'b0),
          .m_dma_rd_addr_o       (unused_drda[r]),
          .m_dma_rd_resp_valid_i (1'b0),
          .m_dma_rd_data_i       (512'd0),
          .m_dma_wr_valid_o      (unused_dwrv[r]),
          .m_dma_wr_ready_i      (1'b0),
          .m_dma_wr_addr_o       (unused_dwra[r]),
          .m_dma_wr_data_o       (unused_dwrd[r]),
          .msi_x_irq_o           (unused_msix[r]),
          .therm_max_decic_i     (therm_max_decic_i),
          .hbm_rd_valid_o        (hbm_rd_valid_o[r]),
          .hbm_rd_ready_i        (hbm_rd_ready_i[r]),
          .hbm_rd_addr_o         (hbm_rd_addr_o[r]),
          .hbm_rd_resp_valid_i   (hbm_rd_resp_valid_i[r]),
          .hbm_rd_data_i         (hbm_rd_data_i[r]),
          .hbm_wr_valid_o        (hbm_wr_valid_o[r]),
          .hbm_wr_ready_i        (hbm_wr_ready_i[r]),
          .hbm_wr_addr_o         (hbm_wr_addr_o[r]),
          .hbm_wr_data_o         (hbm_wr_data_o[r]),
          .ucie_x_tx_valid_o     (ch_x_tx_vld[r]),
          .ucie_x_tx_ready_i     (ch_x_tx_rdy[r]),
          .ucie_x_tx_flit_o      (ch_x_tx_flit[r]),
          .ucie_x_rx_valid_i     (ch_x_rx_vld[r]),
          .ucie_x_rx_ready_o     (ch_x_rx_rdy[r]),
          .ucie_x_rx_flit_i      (ch_x_rx_flit[r]),
          .ucie_y_tx_valid_o     (ch_y_tx_vld[r]),
          .ucie_y_tx_ready_i     (ch_y_tx_rdy[r]),
          .ucie_y_tx_flit_o      (ch_y_tx_flit[r]),
          .ucie_y_rx_valid_i     (ch_y_rx_vld[r]),
          .ucie_y_rx_ready_o     (ch_y_rx_rdy[r]),
          .ucie_y_rx_flit_i      (ch_y_rx_flit[r]),
          .fsm_phase_o           (ch_phase[r]),
          .pwr_mode_o            (ch_pwr_mode[r]),
          .kv_commit_pos_o       (ch_kv_pos[r]),
          .boot_done_o           (ch_boot[r])
        );
      end

      // Per-die observability packing
      assign die_fsm_phase_o[r]     = ch_phase[r];
      assign die_pwr_mode_o[r]      = ch_pwr_mode[r];
      assign die_kv_commit_pos_o[r] = ch_kv_pos[r];
      assign die_boot_done_o[r]     = ch_boot[r];
      assign ucie_x_tx_fire_o[r]    = ch_x_tx_vld[r] && ch_x_tx_rdy[r];
      assign ucie_y_tx_fire_o[r]    = ch_y_tx_vld[r] && ch_y_tx_rdy[r];
    end
  endgenerate

  // ===========================================================================
  // 2. 2x2 UCIe Mesh Interposer 1-Cycle Flight-Time Register Slices
  //      X links: 0 <-> 1, 2 <-> 3  (peer = r ^ 1)
  //      Y links: 0 <-> 2, 1 <-> 3  (peer = r ^ 2)
  // ===========================================================================
  genvar s;
  generate
    for (s = 0; s < 4; s = s + 1) begin : gen_ucie_interposer
      localparam int X_PEER = s ^ 1;
      localparam int Y_PEER = s ^ 2;

      gc_ucie_link_slice u_ucie_x_slice (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid_i  (ch_x_tx_vld[s]),
        .in_ready_o  (ch_x_tx_rdy[s]),
        .in_flit_i   (ch_x_tx_flit[s]),
        .out_valid_o (ch_x_rx_vld[X_PEER]),
        .out_ready_i (ch_x_rx_rdy[X_PEER]),
        .out_flit_o  (ch_x_rx_flit[X_PEER])
      );

      gc_ucie_link_slice u_ucie_y_slice (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid_i  (ch_y_tx_vld[s]),
        .in_ready_o  (ch_y_tx_rdy[s]),
        .in_flit_i   (ch_y_tx_flit[s]),
        .out_valid_o (ch_y_rx_vld[Y_PEER]),
        .out_ready_i (ch_y_rx_rdy[Y_PEER]),
        .out_flit_o  (ch_y_rx_flit[Y_PEER])
      );
    end
  endgenerate

endmodule : gc_gchip_top

`endif // GC_GCHIP_TOP_SV
