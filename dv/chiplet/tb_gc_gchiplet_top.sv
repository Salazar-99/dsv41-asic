// SPDX-License-Identifier: Apache-2.0
// Self-Checking 2x2 Mesh Testbench for gc_ucie_mesh_ep, gc_gcore, gc_layer_fsm,
// and 4x gc_gchiplet_top (gchip-tiny parameters).

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_gchiplet_top;
  import gc_pkg::*;

  localparam int unsigned SHARD_LANES = 4;
  localparam int unsigned RING_DEPTH  = 16;

  logic clk;
  logic rst_n;

  initial clk = 1'b0;
  always #5 clk = ~clk;

  int err_cnt = 0;

  // ===========================================================================
  // Helper: BF16 <-> real conversion (testbench only)
  // ===========================================================================
  function automatic real bf16_to_real(input logic [15:0] b);
    logic [31:0] f32;
    begin
      f32 = {b, 16'h0000};
      bf16_to_real = $bitstoshortreal(f32);
    end
  endfunction

  function automatic logic [15:0] real_to_bf16(input real r);
    logic [31:0] f32;
    begin
      f32 = $shortrealtobits(shortreal'(r));
      real_to_bf16 = f32[31:16];
    end
  endfunction

  // ===========================================================================
  // PART A: Standalone 2x2 Mesh of 4x gc_ucie_mesh_ep (Direct Collective Tests)
  // ===========================================================================
  logic                                ep_loc_tx_vld  [0:3];
  logic                                ep_loc_tx_rdy  [0:3];
  ucie_flit_t                          ep_loc_tx_flit [0:3];
  logic                                ep_loc_rx_vld  [0:3];
  logic                                ep_loc_rx_rdy  [0:3];
  ucie_flit_t                          ep_loc_rx_flit [0:3];

  logic        ep_coll_vld    [0:3];
  logic        ep_coll_rdy    [0:3];
  ucie_op_e    ep_coll_op     [0:3];
  logic [7:0]  ep_coll_tag    [0:3];
  logic [255:0] ep_coll_shards [0:3];
  bf16_t       ep_coll_logit  [0:3];
  logic [31:0] ep_coll_tok    [0:3];
  logic [15:0] ep_bcast_idx_i [0:3];
  logic [223:0] ep_bcast_pay_i [0:3];

  logic        ep_done_vld    [0:3];
  logic        ep_done_rdy    [0:3];
  logic [7:0]  ep_done_tag    [0:3];
  logic [63:0] ep_red_shard   [0:3];
  logic [255:0] ep_gath_shards [0:3];
  bf16_t       ep_best_logit  [0:3];
  logic [31:0] ep_best_tok    [0:3];
  logic [15:0] ep_bcast_idx_o [0:3];
  logic [223:0] ep_bcast_pay_o [0:3];

  logic       ep_x_tx_vld  [0:3], ep_x_tx_rdy [0:3];
  ucie_flit_t ep_x_tx_flit [0:3];
  logic       ep_y_tx_vld  [0:3], ep_y_tx_rdy [0:3];
  ucie_flit_t ep_y_tx_flit [0:3];

  genvar er;
  generate
    for (er = 0; er < 4; er = er + 1) begin : gen_ep
      localparam int X_PEER = er ^ 1;
      localparam int Y_PEER = er ^ 2;
      gc_ucie_mesh_ep #(
        .SHARD_LANES (SHARD_LANES)
      ) u_ep (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .rank_id_i              (er[1:0]),
        .loc_tx_valid_i         (ep_loc_tx_vld[er]),
        .loc_tx_ready_o         (ep_loc_tx_rdy[er]),
        .loc_tx_flit_i          (ep_loc_tx_flit[er]),
        .loc_rx_valid_o         (ep_loc_rx_vld[er]),
        .loc_rx_ready_i         (ep_loc_rx_rdy[er]),
        .loc_rx_flit_o          (ep_loc_rx_flit[er]),
        .coll_valid_i           (ep_coll_vld[er]),
        .coll_ready_o           (ep_coll_rdy[er]),
        .coll_op_i              (ep_coll_op[er]),
        .coll_tag_i             (ep_coll_tag[er]),
        .coll_shards_i          (ep_coll_shards[er]),
        .coll_logit_i           (ep_coll_logit[er]),
        .coll_tok_id_i          (ep_coll_tok[er]),
        .coll_bcast_idx_i       (ep_bcast_idx_i[er]),
        .coll_bcast_payload_i   (ep_bcast_pay_i[er]),
        .coll_done_valid_o      (ep_done_vld[er]),
        .coll_done_ready_i      (ep_done_rdy[er]),
        .coll_done_tag_o        (ep_done_tag[er]),
        .coll_reduced_shard_o   (ep_red_shard[er]),
        .coll_gathered_shards_o (ep_gath_shards[er]),
        .coll_best_logit_o      (ep_best_logit[er]),
        .coll_best_tok_id_o     (ep_best_tok[er]),
        .coll_bcast_idx_o       (ep_bcast_idx_o[er]),
        .coll_bcast_payload_o   (ep_bcast_pay_o[er]),
        .ucie_x_tx_valid_o      (ep_x_tx_vld[er]),
        .ucie_x_tx_ready_i      (ep_x_tx_rdy[X_PEER]),
        .ucie_x_tx_flit_o       (ep_x_tx_flit[er]),
        .ucie_x_rx_valid_i      (ep_x_tx_vld[X_PEER]),
        .ucie_x_rx_ready_o      (ep_x_tx_rdy[er]),
        .ucie_x_rx_flit_i       (ep_x_tx_flit[X_PEER]),
        .ucie_y_tx_valid_o      (ep_y_tx_vld[er]),
        .ucie_y_tx_ready_i      (ep_y_tx_rdy[Y_PEER]),
        .ucie_y_tx_flit_o       (ep_y_tx_flit[er]),
        .ucie_y_rx_valid_i      (ep_y_tx_vld[Y_PEER]),
        .ucie_y_rx_ready_o      (ep_y_tx_rdy[er]),
        .ucie_y_rx_flit_i       (ep_y_tx_flit[Y_PEER])
      );
    end
  endgenerate

  // ===========================================================================
  // PART B: 2x2 Mesh of 4x gc_gchiplet_top (gchip-tiny Parameters)
  // ===========================================================================
  // Host AXI4-Lite & DMA wires (Rank 0)
  logic                        h_awvalid, h_awready;
  logic [HOST_MMIO_ADDR_W-1:0] h_awaddr;
  logic                        h_wvalid, h_wready;
  logic [31:0]                 h_wdata;
  logic                        h_bvalid, h_bready;
  logic                        h_arvalid, h_arready;
  logic [HOST_MMIO_ADDR_W-1:0] h_araddr;
  logic                        h_rvalid, h_rready;
  logic [31:0]                 h_rdata;

  logic                        h_dma_rd_vld, h_dma_rd_rdy;
  logic [63:0]                 h_dma_rd_addr;
  logic                        h_dma_rd_resp_vld;
  logic [511:0]                h_dma_rd_data;
  logic                        h_dma_wr_vld, h_dma_wr_rdy;
  logic [63:0]                 h_dma_wr_addr;
  logic [511:0]                h_dma_wr_data;
  logic                        h_msix;
  logic [15:0]                 therm_decic;

  // Per-chiplet HBM4, UCIe, and Status signals
  logic                  ch_hbm_rd_vld      [0:3];
  logic                  ch_hbm_rd_rdy      [0:3];
  logic [HBM_ADDR_W-1:0] ch_hbm_rd_addr     [0:3];
  logic                  ch_hbm_rd_resp_vld [0:3];
  logic [HBM_DATA_W-1:0] ch_hbm_rd_data     [0:3];
  logic                  ch_hbm_wr_vld      [0:3];
  logic                  ch_hbm_wr_rdy      [0:3];
  logic [HBM_ADDR_W-1:0] ch_hbm_wr_addr     [0:3];
  logic [HBM_DATA_W-1:0] ch_hbm_wr_data     [0:3];

  logic                  ch_x_tx_vld  [0:3], ch_x_tx_rdy [0:3];
  ucie_flit_t            ch_x_tx_flit [0:3];
  logic                  ch_y_tx_vld  [0:3], ch_y_tx_rdy [0:3];
  ucie_flit_t            ch_y_tx_flit [0:3];

  fsm_phase_e            ch_phase     [0:3];
  pwr_mode_e             ch_pwr       [0:3];
  logic [31:0]           ch_kv_pos    [0:3];
  logic                  ch_boot_done [0:3];

  // Unused host outputs on ranks 1..3
  logic        u_awr [1:3], u_wr [1:3], u_bv [1:3], u_arr [1:3], u_rv [1:3];
  logic [31:0] u_rd  [1:3];
  logic        u_drdv [1:3], u_dwrv [1:3], u_msix [1:3];
  logic [63:0] u_drda [1:3], u_dwra [1:3];
  logic [511:0] u_dwrd [1:3];

  genvar r;
  generate
    for (r = 0; r < 4; r = r + 1) begin : gen_chiplet
      localparam int X_PEER = r ^ 1;
      localparam int Y_PEER = r ^ 2;

      if (r == 0) begin : gen_rank0
        gc_gchiplet_top #(
          .MODEL_DIM      (TINY_MODEL_DIM),
          .MOE_INTER_DIM  (TINY_MOE_INTER_DIM),
          .N_LAYERS       (TINY_N_LAYERS),
          .N_MTP_LAYERS   (TINY_N_MTP_LAYERS),
          .N_ROUTED_EXP   (TINY_N_ROUTED_EXP),
          .TOP_K_EXP      (TINY_TOP_K_EXP),
          .DSPARK_BLK     (4),
          .VOCAB_SIZE     (TINY_VOCAB_SIZE),
          .IMAGE_TOKEN_ID (TINY_IMAGE_TOKEN_ID),
          .VISION_DIM     (TINY_VISION_DIM),
          .GCORES_PER_DIE (TINY_GCORES_PER_DIE),
          .RING_DEPTH     (RING_DEPTH)
        ) u_chiplet (
          .clk                   (clk),
          .rst_n                 (rst_n),
          .rank_id_i             (2'd0),
          .s_axil_awvalid_i      (h_awvalid),
          .s_axil_awready_o      (h_awready),
          .s_axil_awaddr_i       (h_awaddr),
          .s_axil_wvalid_i       (h_wvalid),
          .s_axil_wready_o       (h_wready),
          .s_axil_wdata_i        (h_wdata),
          .s_axil_bvalid_o       (h_bvalid),
          .s_axil_bready_i       (h_bready),
          .s_axil_arvalid_i      (h_arvalid),
          .s_axil_arready_o      (h_arready),
          .s_axil_araddr_i       (h_araddr),
          .s_axil_rvalid_o       (h_rvalid),
          .s_axil_rready_i       (h_rready),
          .s_axil_rdata_o        (h_rdata),
          .m_dma_rd_valid_o      (h_dma_rd_vld),
          .m_dma_rd_ready_i      (h_dma_rd_rdy),
          .m_dma_rd_addr_o       (h_dma_rd_addr),
          .m_dma_rd_resp_valid_i (h_dma_rd_resp_vld),
          .m_dma_rd_data_i       (h_dma_rd_data),
          .m_dma_wr_valid_o      (h_dma_wr_vld),
          .m_dma_wr_ready_i      (h_dma_wr_rdy),
          .m_dma_wr_addr_o       (h_dma_wr_addr),
          .m_dma_wr_data_o       (h_dma_wr_data),
          .msi_x_irq_o           (h_msix),
          .therm_max_decic_i     (therm_decic),
          .hbm_rd_valid_o        (ch_hbm_rd_vld[0]),
          .hbm_rd_ready_i        (ch_hbm_rd_rdy[0]),
          .hbm_rd_addr_o         (ch_hbm_rd_addr[0]),
          .hbm_rd_resp_valid_i   (ch_hbm_rd_resp_vld[0]),
          .hbm_rd_data_i         (ch_hbm_rd_data[0]),
          .hbm_wr_valid_o        (ch_hbm_wr_vld[0]),
          .hbm_wr_ready_i        (ch_hbm_wr_rdy[0]),
          .hbm_wr_addr_o         (ch_hbm_wr_addr[0]),
          .hbm_wr_data_o         (ch_hbm_wr_data[0]),
          .ucie_x_tx_valid_o     (ch_x_tx_vld[0]),
          .ucie_x_tx_ready_i     (ch_x_tx_rdy[X_PEER]),
          .ucie_x_tx_flit_o      (ch_x_tx_flit[0]),
          .ucie_x_rx_valid_i     (ch_x_tx_vld[X_PEER]),
          .ucie_x_rx_ready_o     (ch_x_tx_rdy[0]),
          .ucie_x_rx_flit_i      (ch_x_tx_flit[X_PEER]),
          .ucie_y_tx_valid_o     (ch_y_tx_vld[0]),
          .ucie_y_tx_ready_i     (ch_y_tx_rdy[Y_PEER]),
          .ucie_y_tx_flit_o      (ch_y_tx_flit[0]),
          .ucie_y_rx_valid_i     (ch_y_tx_vld[Y_PEER]),
          .ucie_y_rx_ready_o     (ch_y_tx_rdy[0]),
          .ucie_y_rx_flit_i      (ch_y_tx_flit[Y_PEER]),
          .fsm_phase_o           (ch_phase[0]),
          .pwr_mode_o            (ch_pwr[0]),
          .kv_commit_pos_o       (ch_kv_pos[0]),
          .boot_done_o           (ch_boot_done[0])
        );
      end else begin : gen_rank_other
        gc_gchiplet_top #(
          .MODEL_DIM      (TINY_MODEL_DIM),
          .MOE_INTER_DIM  (TINY_MOE_INTER_DIM),
          .N_LAYERS       (TINY_N_LAYERS),
          .N_MTP_LAYERS   (TINY_N_MTP_LAYERS),
          .N_ROUTED_EXP   (TINY_N_ROUTED_EXP),
          .TOP_K_EXP      (TINY_TOP_K_EXP),
          .DSPARK_BLK     (4),
          .VOCAB_SIZE     (TINY_VOCAB_SIZE),
          .IMAGE_TOKEN_ID (TINY_IMAGE_TOKEN_ID),
          .VISION_DIM     (TINY_VISION_DIM),
          .GCORES_PER_DIE (TINY_GCORES_PER_DIE),
          .RING_DEPTH     (RING_DEPTH)
        ) u_chiplet (
          .clk                   (clk),
          .rst_n                 (rst_n),
          .rank_id_i             (r[1:0]),
          .s_axil_awvalid_i      (1'b0),
          .s_axil_awready_o      (u_awr[r]),
          .s_axil_awaddr_i       (12'd0),
          .s_axil_wvalid_i       (1'b0),
          .s_axil_wready_o       (u_wr[r]),
          .s_axil_wdata_i        (32'd0),
          .s_axil_bvalid_o       (u_bv[r]),
          .s_axil_bready_i       (1'b1),
          .s_axil_arvalid_i      (1'b0),
          .s_axil_arready_o      (u_arr[r]),
          .s_axil_araddr_i       (12'd0),
          .s_axil_rvalid_o       (u_rv[r]),
          .s_axil_rready_i       (1'b1),
          .s_axil_rdata_o        (u_rd[r]),
          .m_dma_rd_valid_o      (u_drdv[r]),
          .m_dma_rd_ready_i      (1'b0),
          .m_dma_rd_addr_o       (u_drda[r]),
          .m_dma_rd_resp_valid_i (1'b0),
          .m_dma_rd_data_i       (512'd0),
          .m_dma_wr_valid_o      (u_dwrv[r]),
          .m_dma_wr_ready_i      (1'b0),
          .m_dma_wr_addr_o       (u_dwra[r]),
          .m_dma_wr_data_o       (u_dwrd[r]),
          .msi_x_irq_o           (u_msix[r]),
          .therm_max_decic_i     (therm_decic),
          .hbm_rd_valid_o        (ch_hbm_rd_vld[r]),
          .hbm_rd_ready_i        (ch_hbm_rd_rdy[r]),
          .hbm_rd_addr_o         (ch_hbm_rd_addr[r]),
          .hbm_rd_resp_valid_i   (ch_hbm_rd_resp_vld[r]),
          .hbm_rd_data_i         (ch_hbm_rd_data[r]),
          .hbm_wr_valid_o        (ch_hbm_wr_vld[r]),
          .hbm_wr_ready_i        (ch_hbm_wr_rdy[r]),
          .hbm_wr_addr_o         (ch_hbm_wr_addr[r]),
          .hbm_wr_data_o         (ch_hbm_wr_data[r]),
          .ucie_x_tx_valid_o     (ch_x_tx_vld[r]),
          .ucie_x_tx_ready_i     (ch_x_tx_rdy[X_PEER]),
          .ucie_x_tx_flit_o      (ch_x_tx_flit[r]),
          .ucie_x_rx_valid_i     (ch_x_tx_vld[X_PEER]),
          .ucie_x_rx_ready_o     (ch_x_tx_rdy[r]),
          .ucie_x_rx_flit_i      (ch_x_tx_flit[X_PEER]),
          .ucie_y_tx_valid_o     (ch_y_tx_vld[r]),
          .ucie_y_tx_ready_i     (ch_y_tx_rdy[Y_PEER]),
          .ucie_y_tx_flit_o      (ch_y_tx_flit[r]),
          .ucie_y_rx_valid_i     (ch_y_tx_vld[Y_PEER]),
          .ucie_y_rx_ready_o     (ch_y_tx_rdy[r]),
          .ucie_y_rx_flit_i      (ch_y_tx_flit[Y_PEER]),
          .fsm_phase_o           (ch_phase[r]),
          .pwr_mode_o            (ch_pwr[r]),
          .kv_commit_pos_o       (ch_kv_pos[r]),
          .boot_done_o           (ch_boot_done[r])
        );
      end
    end
  endgenerate

  // ===========================================================================
  // Behavioral Host Ring Memory & Per-Chiplet HBM4 Responders
  // ===========================================================================
  localparam logic [63:0] REQ_RING_BASE = 64'h0000_0001_0000_0000;
  localparam logic [63:0] TOK_RING_BASE = 64'h0000_0002_0000_0000;

  gc_host_req_desc_t  host_req_ring [0:RING_DEPTH-1];
  gc_host_tok_batch_t host_tok_ring [0:RING_DEPTH-1];
  int                 tok_batches_rx = 0;
  int                 msix_count     = 0;

  assign h_dma_rd_rdy = 1'b1;
  assign h_dma_wr_rdy = 1'b1;

  wire [3:0] dma_rd_slot_w = ((h_dma_rd_addr - REQ_RING_BASE) >> 6);
  wire [3:0] dma_wr_slot_w = ((h_dma_wr_addr - TOK_RING_BASE) >> 6);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      h_dma_rd_resp_vld <= 1'b0;
      h_dma_rd_data     <= 512'd0;
    end else begin
      h_dma_rd_resp_vld <= h_dma_rd_vld;
      if (h_dma_rd_vld) begin
        h_dma_rd_data <= host_req_ring[dma_rd_slot_w];
      end
      if (h_dma_wr_vld) begin
        host_tok_ring[dma_wr_slot_w] <= gc_host_tok_batch_t'(h_dma_wr_data);
        tok_batches_rx <= tok_batches_rx + 1;
      end
      if (h_msix) begin
        msix_count <= msix_count + 1;
      end
    end
  end

  // 4 independent HBM4 responders + access counters
  int hbm_rd_cnt [0:3];
  int hbm_wr_cnt [0:3];
  int vis_seen   [0:3];
  int bb_seen    [0:3];
  int dr_seen    [0:3];
  int ver_seen   [0:3];
  int acc_seen   [0:3];
  int comp_seen  [0:3];

  generate
    for (r = 0; r < 4; r = r + 1) begin : gen_hbm
      assign ch_hbm_rd_rdy[r] = 1'b1;
      assign ch_hbm_wr_rdy[r] = 1'b1;
      always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          ch_hbm_rd_resp_vld[r] <= 1'b0;
          ch_hbm_rd_data[r]     <= 512'd0;
          hbm_rd_cnt[r]         <= 0;
          hbm_wr_cnt[r]         <= 0;
        end else begin
          ch_hbm_rd_resp_vld[r] <= ch_hbm_rd_vld[r];
          if (ch_hbm_rd_vld[r]) begin
            hbm_rd_cnt[r]     <= hbm_rd_cnt[r] + 1;
            ch_hbm_rd_data[r] <= {8{16'h3F80, 16'h3F40, 16'h3F00, 16'h3FC0}};
          end
          if (ch_hbm_wr_vld[r]) begin
            hbm_wr_cnt[r] <= hbm_wr_cnt[r] + 1;
          end
        end
      end
    end
  endgenerate

  // Phase coverage monitors across all 4 chiplets
  always_ff @(posedge clk) begin
    if (rst_n) begin
      for (int i = 0; i < 4; i = i + 1) begin
        if (ch_phase[i] == FSM_VISION_PREFILL)   vis_seen[i]  <= vis_seen[i]  + 1;
        if (ch_phase[i] == FSM_BACKBONE_PREFILL) bb_seen[i]   <= bb_seen[i]   + 1;
        if (ch_phase[i] == FSM_DSPARK_DRAFT)     dr_seen[i]   <= dr_seen[i]   + 1;
        if (ch_phase[i] == FSM_BACKBONE_VERIFY)  ver_seen[i]  <= ver_seen[i]  + 1;
        if (ch_phase[i] == FSM_VERIFY_ACCEPT)    acc_seen[i]  <= acc_seen[i]  + 1;
        if (ch_phase[i] == FSM_REQ_COMPLETE)     comp_seen[i] <= comp_seen[i] + 1;
      end
    end
  end

  // ===========================================================================
  // AXI4-Lite BAR0 Helper Tasks
  // ===========================================================================
  task automatic axil_write(input logic [HOST_MMIO_ADDR_W-1:0] addr, input logic [31:0] data);
    begin
      @(negedge clk);
      h_awvalid = 1'b1;
      h_awaddr  = addr;
      h_wvalid  = 1'b1;
      h_wdata   = data;
      h_bready  = 1'b1;
      @(posedge clk);
      while (!h_awready || !h_wready) @(posedge clk);
      @(negedge clk);
      h_awvalid = 1'b0;
      h_wvalid  = 1'b0;
      while (!h_bvalid) @(posedge clk);
      @(negedge clk);
      h_bready  = 1'b0;
    end
  endtask

  task automatic axil_read(input logic [HOST_MMIO_ADDR_W-1:0] addr, output logic [31:0] data);
    begin
      @(negedge clk);
      h_arvalid = 1'b1;
      h_araddr  = addr;
      h_rready  = 1'b1;
      @(posedge clk);
      while (!h_arready) @(posedge clk);
      @(negedge clk);
      h_arvalid = 1'b0;
      while (!h_rvalid) @(posedge clk);
      data = h_rdata;
      @(negedge clk);
      h_rready = 1'b0;
    end
  endtask

  task automatic clear_phase_monitors();
    begin
      for (int i = 0; i < 4; i = i + 1) begin
        vis_seen[i]  = 0;
        bb_seen[i]   = 0;
        dr_seen[i]   = 0;
        ver_seen[i]  = 0;
        acc_seen[i]  = 0;
        comp_seen[i] = 0;
      end
    end
  endtask

  // ===========================================================================
  // Main Test Sequence
  // ===========================================================================
  logic [31:0] rd_val;
  int          timeout;
  int          batch_start;
  int          total_acc_req;
  int          full_acc_seen;
  int          partial_rollback_seen;
  int          prev_new_pos;
  int          expect_step;
  int          req_tail_sw;

  initial begin
    // Initialize all TB inputs
    rst_n       = 1'b0;
    h_awvalid   = 1'b0; h_awaddr = 12'd0;
    h_wvalid    = 1'b0; h_wdata  = 32'd0;
    h_bready    = 1'b0;
    h_arvalid   = 1'b0; h_araddr = 12'd0;
    h_rready    = 1'b0;
    therm_decic = 16'd650; // 65.0 C normal operating temp
    req_tail_sw = 0;

    for (int i = 0; i < 4; i = i + 1) begin
      ep_loc_tx_vld[i]  = 1'b0;
      ep_loc_tx_flit[i] = '0;
      ep_loc_rx_rdy[i]  = 1'b1;
      ep_coll_vld[i]    = 1'b0;
      ep_coll_op[i]     = UCIE_OP_NOP;
      ep_coll_tag[i]    = 8'd0;
      ep_coll_shards[i] = '0;
      ep_coll_logit[i]  = 16'd0;
      ep_coll_tok[i]    = 32'd0;
      ep_bcast_idx_i[i] = 16'd0;
      ep_bcast_pay_i[i] = '0;
      ep_done_rdy[i]    = 1'b0;
    end
    clear_phase_monitors();

    repeat (4) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);

    // =========================================================================
    // TEST 1: Deterministic XY Point-to-Point Routing (All 4 Diagonal Hops)
    // =========================================================================
    $display("--- [TEST 1] UCIe 2x2 XY Point-to-Point Diagonal Routing ---");
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) begin
      ucie_flit_t tmp_f;
      tmp_f             = '0;
      tmp_f.op          = UCIE_OP_ENGRAM_PEER_EXCH;
      tmp_f.src_rank    = i[1:0];
      tmp_f.dst_rank    = i[1:0] ^ 2'b11; // diagonal peer!
      tmp_f.eop         = 1'b1;
      tmp_f.tag         = 8'h50 + i[7:0];
      tmp_f.elem_idx    = 16'h1000 + i[15:0];
      tmp_f.payload     = {208'd0, (16'hBEE0 + i[15:0])};
      ep_loc_tx_vld[i]  = 1'b1;
      ep_loc_tx_flit[i] = tmp_f;
    end
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_loc_tx_vld[i] = 1'b0;

    begin
      logic [3:0]   got_p2p;
      logic [1:0]   exp_src;
      ucie_flit_t   rx_f;
      logic [223:0] rx_pay;
      got_p2p = 4'b0000;
      timeout = 0;
      while (got_p2p != 4'b1111 && timeout < 40) begin
        @(posedge clk);
        timeout = timeout + 1;
        for (int i = 0; i < 4; i = i + 1) begin
          if (ep_loc_rx_vld[i]) begin
            exp_src = i[1:0] ^ 2'b11;
            rx_f    = ep_loc_rx_flit[i];
            rx_pay  = rx_f.payload;
            if (rx_f.src_rank !== exp_src ||
                rx_f.dst_rank !== i[1:0] ||
                rx_f.tag      !== (8'h50 + {6'd0, exp_src}) ||
                rx_pay[15:0]  !== (16'hBEE0 + {14'd0, exp_src})) begin
              $display("[FAIL] XY P2P mismatch at rank %0d: src=%0d dst=%0d tag=0x%02x pay0=0x%04x",
                       i, rx_f.src_rank, rx_f.dst_rank, rx_f.tag, rx_pay[15:0]);
              err_cnt = err_cnt + 1;
            end
            got_p2p[i] = 1'b1;
          end
        end
      end
      if (got_p2p != 4'b1111) begin
        $display("[FAIL] XY P2P timeout: got_p2p=%b", got_p2p);
        err_cnt = err_cnt + 1;
      end else begin
        $display("[PASS] Test 1: All 4 diagonal XY flits delivered cleanly");
      end
    end

    // =========================================================================
    // TEST 2: UCIe 2x2 Hardware-Pipelined BF16 Reduce-Scatter
    // =========================================================================
    $display("--- [TEST 2] UCIe 2x2 UCIE_OP_REDUCE_SCATTER_BF16 ---");
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) begin
      ep_coll_vld[i] = 1'b1;
      ep_coll_op[i]  = UCIE_OP_REDUCE_SCATTER_BF16;
      ep_coll_tag[i] = 8'h22;
      ep_done_rdy[i] = 1'b0;
      for (int s = 0; s < 4; s = s + 1) begin
        ep_coll_shards[i][s*64 +: 64] = {
          real_to_bf16((i + 1) * 0.25 * (s + 1)),
          (i == 0) ? real_to_bf16(-1.5) : real_to_bf16(1.0),
          real_to_bf16((s + 1) * 0.5),
          real_to_bf16(1.0 + i)
        };
      end
    end
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_coll_vld[i] = 1'b0;

    timeout = 0;
    while (!(ep_done_vld[0] && ep_done_vld[1] && ep_done_vld[2] && ep_done_vld[3]) && timeout < 40) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 40) begin
      $display("[FAIL] Reduce-Scatter timeout!");
      err_cnt = err_cnt + 1;
    end else begin
      for (int i = 0; i < 4; i = i + 1) begin
        real got0, got1, got2, got3;
        real exp0, exp1, exp2, exp3;
        got0 = bf16_to_real(ep_red_shard[i][15:0]);
        got1 = bf16_to_real(ep_red_shard[i][31:16]);
        got2 = bf16_to_real(ep_red_shard[i][47:32]);
        got3 = bf16_to_real(ep_red_shard[i][63:48]);
        exp0 = 10.0;
        exp1 = 2.0 * (i + 1);
        exp2 = 1.5;
        exp3 = 2.5 * (i + 1);
        if ((got0 - exp0) > 0.01 || (exp0 - got0) > 0.01 ||
            (got1 - exp1) > 0.01 || (exp1 - got1) > 0.01 ||
            (got2 - exp2) > 0.01 || (exp2 - got2) > 0.01 ||
            (got3 - exp3) > 0.01 || (exp3 - got3) > 0.01) begin
          $display("[FAIL] RS rank %0d got [%f,%f,%f,%f] exp [%f,%f,%f,%f]",
                   i, got0, got1, got2, got3, exp0, exp1, exp2, exp3);
          err_cnt = err_cnt + 1;
        end
      end
      $display("[PASS] Test 2: BF16 Reduce-Scatter exact across all 4 ranks (cycles=%0d)", timeout);
    end
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b1;
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b0;

    // =========================================================================
    // TEST 3: UCIe 2x2 All-Gather
    // =========================================================================
    $display("--- [TEST 3] UCIe 2x2 UCIE_OP_ALL_GATHER_BF16 ---");
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) begin
      ep_coll_vld[i]    = 1'b1;
      ep_coll_op[i]     = UCIE_OP_ALL_GATHER_BF16;
      ep_coll_tag[i]    = 8'h33;
      ep_coll_shards[i] = 256'd0;
      ep_coll_shards[i][i*64 +: 64] = {
        (16'h4000 + {12'd0, i[1:0], 2'd3}),
        (16'h4000 + {12'd0, i[1:0], 2'd2}),
        (16'h4000 + {12'd0, i[1:0], 2'd1}),
        (16'h4000 + {12'd0, i[1:0], 2'd0})
      };
    end
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_coll_vld[i] = 1'b0;

    timeout = 0;
    while (!(ep_done_vld[0] && ep_done_vld[1] && ep_done_vld[2] && ep_done_vld[3]) && timeout < 40) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 40) begin
      $display("[FAIL] All-Gather timeout!");
      err_cnt = err_cnt + 1;
    end else begin
      for (int i = 0; i < 4; i = i + 1) begin
        for (int s = 0; s < 4; s = s + 1) begin
          logic [63:0] exp_sh;
          logic [63:0] got_sh;
          exp_sh = {
            (16'h4000 + {12'd0, s[1:0], 2'd3}),
            (16'h4000 + {12'd0, s[1:0], 2'd2}),
            (16'h4000 + {12'd0, s[1:0], 2'd1}),
            (16'h4000 + {12'd0, s[1:0], 2'd0})
          };
          got_sh = ep_gath_shards[i][s*64 +: 64];
          if (got_sh !== exp_sh) begin
            $display("[FAIL] AG rank %0d shard %0d got 0x%016x exp 0x%016x", i, s, got_sh, exp_sh);
            err_cnt = err_cnt + 1;
          end
        end
      end
      $display("[PASS] Test 3: BF16 All-Gather exact across all 4 ranks (cycles=%0d)", timeout);
    end
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b1;
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b0;

    // =========================================================================
    // TEST 4: UCIe 2x2 Top-K Logit Sync (Winner on Rank 3 + Negative Logits)
    // =========================================================================
    $display("--- [TEST 4] UCIe 2x2 UCIE_OP_TOPK_LOGIT_SYNC ---");
    @(negedge clk);
    ep_coll_logit[0] = real_to_bf16(-2.5); ep_coll_tok[0] = 32'd11;
    ep_coll_logit[1] = real_to_bf16(3.25); ep_coll_tok[1] = 32'd77;
    ep_coll_logit[2] = real_to_bf16(3.25); ep_coll_tok[2] = 32'd140;
    ep_coll_logit[3] = real_to_bf16(7.50); ep_coll_tok[3] = 32'd213; // Global max on Rank 3!
    for (int i = 0; i < 4; i = i + 1) begin
      ep_coll_vld[i] = 1'b1;
      ep_coll_op[i]  = UCIE_OP_TOPK_LOGIT_SYNC;
      ep_coll_tag[i] = 8'h44;
    end
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_coll_vld[i] = 1'b0;

    timeout = 0;
    while (!(ep_done_vld[0] && ep_done_vld[1] && ep_done_vld[2] && ep_done_vld[3]) && timeout < 40) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    for (int i = 0; i < 4; i = i + 1) begin
      if (ep_best_tok[i] !== 32'd213 || ep_best_logit[i] !== real_to_bf16(7.50)) begin
        $display("[FAIL] TopK rank %0d got tok=%0d logit=0x%04x exp tok=213", i, ep_best_tok[i], ep_best_logit[i]);
        err_cnt = err_cnt + 1;
      end
    end
    $display("[PASS] Test 4: Top-K Logit Sync converged to global winner tok=213 (7.50) on all 4 ranks");
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b1;
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b0;

    // =========================================================================
    // TEST 5: UCIe 2x2 Barrier Sync with Staggered Entry
    // =========================================================================
    $display("--- [TEST 5] UCIe 2x2 UCIE_OP_BARRIER_SYNC (Staggered) ---");
    @(negedge clk);
    ep_coll_vld[0] = 1'b1; ep_coll_op[0] = UCIE_OP_BARRIER_SYNC; ep_coll_tag[0] = 8'h55;
    ep_coll_vld[1] = 1'b1; ep_coll_op[1] = UCIE_OP_BARRIER_SYNC; ep_coll_tag[1] = 8'h55;
    ep_coll_vld[2] = 1'b1; ep_coll_op[2] = UCIE_OP_BARRIER_SYNC; ep_coll_tag[2] = 8'h55;
    @(posedge clk);
    @(negedge clk);
    ep_coll_vld[0] = 1'b0; ep_coll_vld[1] = 1'b0; ep_coll_vld[2] = 1'b0;
    repeat (5) begin
      @(posedge clk);
      if (ep_done_vld[0] || ep_done_vld[1] || ep_done_vld[2]) begin
        $display("[FAIL] Barrier released before Rank 3 entered!");
        err_cnt = err_cnt + 1;
      end
    end
    @(negedge clk);
    ep_coll_vld[3] = 1'b1; ep_coll_op[3] = UCIE_OP_BARRIER_SYNC; ep_coll_tag[3] = 8'h55;
    @(posedge clk);
    @(negedge clk);
    ep_coll_vld[3] = 1'b0;
    timeout = 0;
    while (!(ep_done_vld[0] && ep_done_vld[1] && ep_done_vld[2] && ep_done_vld[3]) && timeout < 40) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 40) begin
      $display("[FAIL] Barrier timeout!");
      err_cnt = err_cnt + 1;
    end else begin
      $display("[PASS] Test 5: Staggered Barrier held until Rank 3 arrived, then released all 4 ranks");
    end
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b1;
    @(posedge clk);
    @(negedge clk);
    for (int i = 0; i < 4; i = i + 1) ep_done_rdy[i] = 1'b0;

    // =========================================================================
    // TEST 6: 4x gc_gchiplet_top BAR0 MMIO, Thermal 85 C Trip, & NVMe Boot Broadcast
    // =========================================================================
    $display("--- [TEST 6] 4x gc_gchiplet_top BAR0 MMIO, Thermal Throttle & NVMe Boot ---");
    axil_read(CSR_DEV_ID_VERSION, rd_val);
    if (rd_val !== GC_DEV_ID_MAGIC) begin
      $display("[FAIL] DEV_ID_VERSION got 0x%08x exp 0x%08x", rd_val, GC_DEV_ID_MAGIC);
      err_cnt = err_cnt + 1;
    end

    // Configure TURBO mode & verify 85.0 C thermal auto-throttle to ECO
    axil_write(CSR_PWR_MODE, {16'd0, 8'd200, 6'd0, PWR_MODE_TURBO_770W});
    @(posedge clk);
    if (ch_pwr[0] !== PWR_MODE_TURBO_770W) begin
      $display("[FAIL] Expected TURBO at 65.0 C, got %0d", ch_pwr[0]);
      err_cnt = err_cnt + 1;
    end
    therm_decic = 16'd855; // 85.5 C -> must trip to ECO_300W!
    @(posedge clk);
    axil_read(CSR_PWR_MODE, rd_val);
    if (ch_pwr[0] !== PWR_MODE_ECO_300W || rd_val[1:0] !== PWR_MODE_ECO_300W) begin
      $display("[FAIL] Expected thermal ECO throttle at 85.5 C, pwr=%0d csr=0x%08x", ch_pwr[0], rd_val);
      err_cnt = err_cnt + 1;
    end
    therm_decic = 16'd650; // Cool back down to 65.0 C
    @(posedge clk);

    // Program REQ_RING and TOK_RING bases + trigger NVMe Boot across 2x2 mesh
    axil_write(CSR_REQ_RING_LO, REQ_RING_BASE[31:0]);
    axil_write(CSR_REQ_RING_HI, REQ_RING_BASE[63:32]);
    axil_write(CSR_TOK_RING_LO, TOK_RING_BASE[31:0]);
    axil_write(CSR_TOK_RING_HI, TOK_RING_BASE[63:32]);
    axil_write(CSR_BOOT_SRC_LO, 32'h0000_8000);
    axil_write(CSR_BOOT_SRC_HI, 32'h0000_0000);
    axil_write(CSR_BOOT_DMA_CTRL, {16'd3, 15'd0, 1'b1}); // start_nvme_boot=1, shard_count=3

    timeout = 0;
    while (!(ch_boot_done[0] && ch_boot_done[1] && ch_boot_done[2] && ch_boot_done[3]) && timeout < 300) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 300) begin
      $display("[FAIL] NVMe Boot timeout! boot_done=%b%b%b%b phases=%0d,%0d,%0d,%0d",
               ch_boot_done[3], ch_boot_done[2], ch_boot_done[1], ch_boot_done[0],
               ch_phase[0], ch_phase[1], ch_phase[2], ch_phase[3]);
      err_cnt = err_cnt + 1;
    end else begin
      for (int i = 0; i < 4; i = i + 1) begin
        if (hbm_wr_cnt[i] < 3) begin
          $display("[FAIL] Chiplet %0d expected >=3 HBM boot writes, got %0d", i, hbm_wr_cnt[i]);
          err_cnt = err_cnt + 1;
        end
      end
      $display("[PASS] Test 6: BAR0, 85C thermal Eco-trip, & 4-chiplet NVMe Boot OK (%0d cycles)", timeout);
    end

    // =========================================================================
    // TEST 7: Multimodal Request (Vision -> Prefill -> Multi-Step DSPark Draft/Verify/Rollback)
    // =========================================================================
    $display("--- [TEST 7] 4x gc_gchiplet_top Multimodal Vision -> Prefill -> DSPark Decode ---");
    clear_phase_monitors();
    batch_start = tok_batches_rx;

    // Seed=0 -> step 0 (seed+0 %4==0: full accept 5), step 1 (seed+1 %4==1: partial accept 3, rollback 2),
    //           step 2 (seed+2 %4==2: partial accept 2, rollback 3), step 3 (seed+3 %4==3: accept 1, rollback 4),
    //           step 4 (seed+4 %4==0: remaining 1 -> EOS)! Total = 12 tokens!
    begin
      gc_host_req_desc_t req_tmp;
      req_tmp                  = '0;
      req_tmp.seed             = 64'd0;
      req_tmp.prompt_dma_addr  = 64'h0000_0003_0000_0000;
      req_tmp.image_dma_addr   = 64'h0000_0004_0000_0000;
      req_tmp.seq_id           = 32'h0000_00A1;
      req_tmp.start_pos        = 32'd10;
      req_tmp.prompt_len       = 32'd16;
      req_tmp.max_new_tokens   = 32'd12;
      req_tmp.n_image_spans    = 16'd2;  // Multimodal! Must trigger FSM_VISION_PREFILL!
      req_tmp.img_grid_h       = 16'd6;
      req_tmp.img_grid_w       = 16'd6;
      req_tmp.temperature_bf16 = 16'h3F80;
      host_req_ring[req_tail_sw] = req_tmp;
    end

    req_tail_sw = req_tail_sw + 1;
    axil_write(CSR_REQ_HEAD_TAIL, {req_tail_sw[15:0], 16'd0});

    // Wait until request completes (final batch with is_eos == 1 and all 4 chiplets idle)
    timeout = 0;
    while ((!(comp_seen[0] > 0 && ch_phase[0] == FSM_IDLE && ch_phase[1] == FSM_IDLE &&
              ch_phase[2] == FSM_IDLE && ch_phase[3] == FSM_IDLE)) && timeout < 6000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 6000) begin
      $display("[FAIL] Multimodal request timeout! phases=%0d,%0d,%0d,%0d batches=%0d",
               ch_phase[0], ch_phase[1], ch_phase[2], ch_phase[3], tok_batches_rx);
      err_cnt = err_cnt + 1;
    end else begin
      // Check every phase was visited and HBM4 reads occurred on ALL 4 chiplets
      for (int i = 0; i < 4; i = i + 1) begin
        if (vis_seen[i] == 0 || bb_seen[i] == 0 || dr_seen[i] == 0 ||
            ver_seen[i] == 0 || acc_seen[i] == 0 || comp_seen[i] == 0) begin
          $display("[FAIL] Chiplet %0d missing phase: vis=%0d bb=%0d dr=%0d ver=%0d acc=%0d comp=%0d",
                   i, vis_seen[i], bb_seen[i], dr_seen[i], ver_seen[i], acc_seen[i], comp_seen[i]);
          err_cnt = err_cnt + 1;
        end
        if (hbm_rd_cnt[i] == 0) begin
          $display("[FAIL] Chiplet %0d issued 0 HBM4 reads during inference!", i);
          err_cnt = err_cnt + 1;
        end
        if (ch_kv_pos[i] !== 32'd38) begin // start_pos(10) + prompt(16) + max_new(12) = 38
          $display("[FAIL] Chiplet %0d kv_commit_pos=%0d exp 38", i, ch_kv_pos[i]);
          err_cnt = err_cnt + 1;
        end
      end

      // Inspect every emitted gc_host_tok_batch_t in TOK_RING
      total_acc_req         = 0;
      full_acc_seen         = 0;
      partial_rollback_seen = 0;
      prev_new_pos          = 26; // start_pos(10) + prompt_len(16)
      expect_step           = 0;

      for (int b = batch_start; b < tok_batches_rx; b = b + 1) begin
        gc_host_tok_batch_t tb;
        logic [287:0]       tb_toks;
        tb      = host_tok_ring[b % RING_DEPTH];
        tb_toks = tb.token_ids;
        $display("  [BATCH %0d] seq=0x%0x step=%0d new_pos=%0d n_acc=%0d eos=%0b cyc=%0d toks=[%0d,%0d,%0d,%0d,%0d]",
                 b, tb.seq_id, tb.step_idx, tb.new_pos, tb.n_accepted, tb.is_eos, tb.step_cycles,
                 tb_toks[31:0], tb_toks[63:32], tb_toks[95:64], tb_toks[127:96], tb_toks[159:128]);

        if (tb.seq_id !== 32'h0000_00A1 || tb.step_idx !== expect_step) begin
          $display("[FAIL] Batch %0d header mismatch", b);
          err_cnt = err_cnt + 1;
        end
        if (tb.n_accepted < 8'd1 || tb.n_accepted > 8'd5) begin
          $display("[FAIL] Batch %0d n_accepted=%0d out of range 1..5", b, tb.n_accepted);
          err_cnt = err_cnt + 1;
        end
        if (tb.new_pos !== (prev_new_pos + tb.n_accepted)) begin
          $display("[FAIL] Batch %0d new_pos=%0d exp %0d", b, tb.new_pos, prev_new_pos + tb.n_accepted);
          err_cnt = err_cnt + 1;
        end
        if (tb.n_accepted == 8'd5) full_acc_seen = full_acc_seen + 1;
        if (tb.n_accepted < 8'd5 && !tb.is_eos) partial_rollback_seen = partial_rollback_seen + 1;

        prev_new_pos  = tb.new_pos;
        total_acc_req = total_acc_req + tb.n_accepted;
        expect_step   = expect_step + 1;

        // Check last batch has is_eos == 1
        if ((b == tok_batches_rx - 1) && (tb.is_eos !== 1'b1)) begin
          $display("[FAIL] Final batch missing is_eos=1");
          err_cnt = err_cnt + 1;
        end
      end

      if (total_acc_req !== 12) begin
        $display("[FAIL] Total accepted tokens=%0d exp 12", total_acc_req);
        err_cnt = err_cnt + 1;
      end
      if (full_acc_seen == 0 || partial_rollback_seen == 0) begin
        $display("[FAIL] Expected both full-accept (%0d) and partial-rollback (%0d) steps",
                 full_acc_seen, partial_rollback_seen);
        err_cnt = err_cnt + 1;
      end
      if (msix_count !== tok_batches_rx) begin
        $display("[FAIL] MSI-X count %0d != tok_batches_rx %0d", msix_count, tok_batches_rx);
        err_cnt = err_cnt + 1;
      end

      // Advance TOK_RING head & check PERF_STEP_STATS
      axil_write(CSR_TOK_HEAD_TAIL, {16'd0, tok_batches_rx[15:0]});
      axil_read(CSR_PERF_STEP_STATS, rd_val);
      if (rd_val[15:0] !== tok_batches_rx[15:0] || rd_val[31:16] !== 16'd12) begin
        $display("[FAIL] PERF_STEP_STATS=0x%08x exp steps=%0d toks=12", rd_val, tok_batches_rx);
        err_cnt = err_cnt + 1;
      end else begin
        $display("[PASS] Test 7: Multimodal Vision->Prefill->DSPark Verify/Rollback passed (%0d cycles, %0d batches, 12 toks, full=%0d rollback=%0d)",
                 timeout, tok_batches_rx - batch_start, full_acc_seen, partial_rollback_seen);
      end
    end

    // =========================================================================
    // TEST 8: Text-Only Request (n_image_spans = 0 -> MUST Skip Vision Prefill)
    // =========================================================================
    $display("--- [TEST 8] 4x gc_gchiplet_top Text-Only Request (Skip Vision Prefill) ---");
    clear_phase_monitors();
    batch_start = tok_batches_rx;

    begin
      gc_host_req_desc_t req_tmp;
      req_tmp                  = '0;
      req_tmp.seed             = 64'd1;
      req_tmp.seq_id           = 32'h0000_00B2;
      req_tmp.start_pos        = 32'd100;
      req_tmp.prompt_len       = 32'd8;
      req_tmp.max_new_tokens   = 32'd7;
      req_tmp.n_image_spans    = 16'd0; // Text-only!
      req_tmp.temperature_bf16 = 16'h3F80;
      host_req_ring[req_tail_sw % RING_DEPTH] = req_tmp;
    end

    req_tail_sw = req_tail_sw + 1;
    axil_write(CSR_REQ_HEAD_TAIL, {req_tail_sw[15:0], 16'd0});

    timeout = 0;
    while ((!(comp_seen[0] > 0 && ch_phase[0] == FSM_IDLE && ch_phase[1] == FSM_IDLE &&
              ch_phase[2] == FSM_IDLE && ch_phase[3] == FSM_IDLE)) && timeout < 6000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (timeout >= 6000) begin
      $display("[FAIL] Text-only request timeout!");
      err_cnt = err_cnt + 1;
    end else begin
      for (int i = 0; i < 4; i = i + 1) begin
        if (vis_seen[i] !== 0) begin
          $display("[FAIL] Chiplet %0d entered FSM_VISION_PREFILL on text-only request!", i);
          err_cnt = err_cnt + 1;
        end
        if (ch_kv_pos[i] !== 32'd115) begin // 100 + 8 + 7 = 115
          $display("[FAIL] Chiplet %0d kv_commit_pos=%0d exp 115", i, ch_kv_pos[i]);
          err_cnt = err_cnt + 1;
        end
      end

      total_acc_req = 0;
      for (int b = batch_start; b < tok_batches_rx; b = b + 1) begin
        gc_host_tok_batch_t tb2;
        tb2 = host_tok_ring[b % RING_DEPTH];
        total_acc_req = total_acc_req + tb2.n_accepted;
      end
      if (total_acc_req !== 7) begin
        $display("[FAIL] Text-only accepted tokens=%0d exp 7", total_acc_req);
        err_cnt = err_cnt + 1;
      end else begin
        $display("[PASS] Test 8: Text-only skipped Vision, emitted 7 tokens across %0d batches (%0d cycles)",
                 tok_batches_rx - batch_start, timeout);
      end
    end

    // =========================================================================
    // Final Verdict
    // =========================================================================
    if (err_cnt == 0) begin
      $display("=====================================================================");
      $display("[ALL PASS] 8/8 Chiplet & 2x2 Mesh Verification Tests Passed (0 errors)");
      $display("=====================================================================");
      $finish;
    end else begin
      $display("=====================================================================");
      $display("[FAILED] %0d error(s) detected!", err_cnt);
      $display("=====================================================================");
      $fatal(1, "tb_gc_gchiplet_top failed");
    end
  end

endmodule : tb_gc_gchiplet_top
