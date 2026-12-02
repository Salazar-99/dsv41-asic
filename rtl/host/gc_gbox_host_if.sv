// SPDX-License-Identifier: Apache-2.0
// gchiplet 0 <-> gbox USB4 / PCIe BAR0 MMIO, REQ_RING DMA Fetcher,
// NVMe P2P Boot Controller, and TOK_RING + MSI-X Streaming Output Unit.

`include "gc_pkg.sv"

module gc_gbox_host_if import gc_pkg::*; #(
  parameter int unsigned RING_DEPTH = 16
) (
  input  logic                        clk,
  input  logic                        rst_n,
  // AXI4-Lite 12-bit BAR0 MMIO Slave (from gbox USB4-to-PCIe bridge)
  input  logic                        s_axil_awvalid_i,
  output logic                        s_axil_awready_o,
  input  logic [HOST_MMIO_ADDR_W-1:0] s_axil_awaddr_i,
  input  logic                        s_axil_wvalid_i,
  output logic                        s_axil_wready_o,
  input  logic [31:0]                 s_axil_wdata_i,
  output logic                        s_axil_bvalid_o,
  input  logic                        s_axil_bready_i,
  input  logic                        s_axil_arvalid_i,
  output logic                        s_axil_arready_o,
  input  logic [HOST_MMIO_ADDR_W-1:0] s_axil_araddr_i,
  output logic                        s_axil_rvalid_o,
  input  logic                        s_axil_rready_i,
  output logic [31:0]                 s_axil_rdata_o,
  // Host / NVMe 512-bit DMA Read/Write Master
  output logic                        m_dma_rd_valid_o,
  input  logic                        m_dma_rd_ready_i,
  output logic [63:0]                 m_dma_rd_addr_o,
  input  logic                        m_dma_rd_resp_valid_i,
  input  logic [511:0]                m_dma_rd_data_i,
  output logic                        m_dma_wr_valid_o,
  input  logic                        m_dma_wr_ready_i,
  output logic [63:0]                 m_dma_wr_addr_o,
  output logic [511:0]                m_dma_wr_data_o,
  // MSI-X Interrupt Pulse to Laptop over USB4
  output logic                        msi_x_irq_o,
  // Internal Control & Streaming Interfaces to gchiplet 0 Sequencer
  input  fsm_phase_e                  fsm_phase_i,
  input  logic [7:0]                  active_m_i,
  input  logic [15:0]                 therm_max_decic_i,
  output pwr_mode_e                   pwr_mode_o,
  output logic [7:0]                  custom_credits_o,
  output logic                        boot_start_pulse_o,
  output logic [63:0]                 boot_src_addr_o,
  output logic [15:0]                 boot_shard_count_o,
  input  logic                        boot_done_i,
  output logic                        req_valid_o,
  input  logic                        req_ready_i,
  output gc_host_req_desc_t           req_desc_o,
  input  logic                        tok_batch_valid_i,
  output logic                        tok_batch_ready_o,
  input  gc_host_tok_batch_t          tok_batch_i
);

  // ===========================================================================
  // Local Constants & FSM Types
  // ===========================================================================
  localparam logic [15:0] RING_LAST_IDX     = RING_DEPTH - 1;
  localparam logic [15:0] THERM_TRIP_DECIC  = 16'd850; // 85.0 C

  typedef enum logic [1:0] {
    REQ_IDLE     = 2'd0,
    REQ_DMA_ADDR = 2'd1,
    REQ_DMA_RESP = 2'd2,
    REQ_PRESENT  = 2'd3
  } req_fsm_e;

  typedef enum logic [0:0] {
    TOK_IDLE   = 1'b0,
    TOK_DMA_WR = 1'b1
  } tok_fsm_e;

  // ===========================================================================
  // AXI4-Lite Slave Registers & Signals
  // ===========================================================================
  logic                        aw_captured_q;
  logic [HOST_MMIO_ADDR_W-1:0] aw_addr_q;
  logic                        w_captured_q;
  logic [31:0]                 w_data_q;
  logic                        bvalid_q;

  logic                        rvalid_q;
  logic [31:0]                 rdata_q;

  logic                        aw_fire;
  logic                        w_fire;
  logic                        wr_commit;
  logic [HOST_MMIO_ADDR_W-1:0] wr_addr;
  logic [31:0]                 wr_data;
  logic                        ar_fire;

  assign s_axil_awready_o = !aw_captured_q && !bvalid_q;
  assign s_axil_wready_o  = !w_captured_q  && !bvalid_q;
  assign s_axil_bvalid_o  = bvalid_q;

  assign s_axil_arready_o = !rvalid_q;
  assign s_axil_rvalid_o  = rvalid_q;
  assign s_axil_rdata_o   = rdata_q;

  assign aw_fire   = s_axil_awvalid_i && s_axil_awready_o;
  assign w_fire    = s_axil_wvalid_i  && s_axil_wready_o;
  assign wr_commit = (aw_captured_q || aw_fire) && (w_captured_q || w_fire);
  assign wr_addr   = aw_captured_q ? aw_addr_q : s_axil_awaddr_i;
  assign wr_data   = w_captured_q  ? w_data_q  : s_axil_wdata_i;
  assign ar_fire   = s_axil_arvalid_i && s_axil_arready_o;

  // ===========================================================================
  // CSR State Registers
  // ===========================================================================
  pwr_mode_e   sw_pwr_mode_q;
  logic [7:0]  custom_credits_q;

  logic        boot_start_pulse_q;
  logic [63:0] boot_src_addr_q;
  logic [15:0] boot_shard_count_q;

  logic [63:0] req_ring_base_q;
  logic [15:0] req_head_q;
  logic [15:0] req_tail_q;

  logic [63:0] tok_ring_base_q;
  logic [15:0] tok_head_q;
  logic [15:0] tok_tail_q;

  logic [63:0] perf_cycle_q;
  logic [15:0] steps_completed_q;
  logic [15:0] tokens_accepted_total_q;

  // Thermal auto-throttle to Eco (300W) at >= 85.0 C
  logic      therm_trip;
  pwr_mode_e eff_pwr_mode;

  assign therm_trip       = (therm_max_decic_i >= THERM_TRIP_DECIC);
  always_comb begin
    if (therm_trip) begin
      eff_pwr_mode = PWR_MODE_ECO_300W;
    end else begin
      eff_pwr_mode = sw_pwr_mode_q;
    end
  end
  assign pwr_mode_o       = eff_pwr_mode;
  assign custom_credits_o = custom_credits_q;

  assign boot_start_pulse_o = boot_start_pulse_q;
  assign boot_src_addr_o    = boot_src_addr_q;
  assign boot_shard_count_o = boot_shard_count_q;

  // Chip status bits
  logic status_idle;
  logic status_busy;
  logic [31:0] chip_status_word;

  assign status_idle      = (fsm_phase_i == FSM_IDLE);
  assign status_busy      = (fsm_phase_i != FSM_IDLE);
  assign chip_status_word = {16'd0, active_m_i, fsm_phase_i, 1'b0, boot_done_i, status_busy, status_idle};

  // ===========================================================================
  // REQ_RING DMA Fetcher State & Next-Pointer Logic
  // ===========================================================================
  req_fsm_e          req_state_q;
  gc_host_req_desc_t req_desc_q;
  logic [15:0]       next_req_head;
  logic [63:0]       m_dma_rd_addr_q;
  logic [41:0]       req_base_hi_p1_q;

  // 16-bit add on bits [21:6] + 1-bit carry-select on precomputed [63:22]+1
  logic [16:0]       req_addr_mid_sum;
  assign req_addr_mid_sum = {1'b0, req_ring_base_q[21:6]} + {1'b0, req_head_q};

  assign next_req_head    = (req_head_q == RING_LAST_IDX) ? 16'd0 : (req_head_q + 16'd1);
  assign m_dma_rd_valid_o = (req_state_q == REQ_DMA_ADDR);
  assign m_dma_rd_addr_o  = m_dma_rd_addr_q;
  assign req_valid_o      = (req_state_q == REQ_PRESENT);
  assign req_desc_o       = req_desc_q;

  // ===========================================================================
  // TOK_RING DMA Output & MSI-X State
  // ===========================================================================
  tok_fsm_e           tok_state_q;
  gc_host_tok_batch_t tok_batch_q;
  logic               msi_x_irq_q;
  logic [15:0]        next_tok_tail;
  logic               tok_ring_full;
  logic [63:0]        m_dma_wr_addr_q;
  logic [41:0]        tok_base_hi_p1_q;

  logic [16:0]        tok_addr_mid_sum;
  assign tok_addr_mid_sum = {1'b0, tok_ring_base_q[21:6]} + {1'b0, tok_tail_q};

  assign next_tok_tail     = (tok_tail_q == RING_LAST_IDX) ? 16'd0 : (tok_tail_q + 16'd1);
  assign tok_ring_full     = (next_tok_tail == tok_head_q);
  assign tok_batch_ready_o = (tok_state_q == TOK_IDLE) && !tok_ring_full;
  assign m_dma_wr_valid_o  = (tok_state_q == TOK_DMA_WR);
  assign m_dma_wr_addr_o   = m_dma_wr_addr_q;
  assign m_dma_wr_data_o   = tok_batch_q;
  assign msi_x_irq_o       = msi_x_irq_q;

  // ===========================================================================
  // Combinational CSR Read Mux
  // ===========================================================================
  logic [HOST_MMIO_ADDR_W-1:0] ar_word_addr;
  logic [31:0]                 boot_src_lo;
  logic [31:0]                 boot_src_hi;
  logic [31:0]                 req_ring_lo;
  logic [31:0]                 req_ring_hi;
  logic [31:0]                 tok_ring_lo;
  logic [31:0]                 tok_ring_hi;
  logic [31:0]                 perf_cycle_lo;
  logic [31:0]                 perf_cycle_hi;
  logic [31:0]                 csr_rdata_mux;

  assign ar_word_addr  = {s_axil_araddr_i[HOST_MMIO_ADDR_W-1:2], 2'b00};
  assign boot_src_lo   = boot_src_addr_q[31:0];
  assign boot_src_hi   = boot_src_addr_q[63:32];
  assign req_ring_lo   = req_ring_base_q[31:0];
  assign req_ring_hi   = req_ring_base_q[63:32];
  assign tok_ring_lo   = tok_ring_base_q[31:0];
  assign tok_ring_hi   = tok_ring_base_q[63:32];
  assign perf_cycle_lo = perf_cycle_q[31:0];
  assign perf_cycle_hi = perf_cycle_q[63:32];

  always_comb begin
    csr_rdata_mux = 32'd0;
    case (ar_word_addr)
      CSR_DEV_ID_VERSION:  csr_rdata_mux = GC_DEV_ID_MAGIC;
      CSR_CHIP_STATUS:     csr_rdata_mux = chip_status_word;
      CSR_PWR_MODE:        csr_rdata_mux = {16'd0, custom_credits_q, 6'd0, eff_pwr_mode};
      CSR_BOOT_DMA_CTRL:   csr_rdata_mux = {boot_shard_count_q, 16'd0};
      CSR_BOOT_SRC_LO:     csr_rdata_mux = boot_src_lo;
      CSR_BOOT_SRC_HI:     csr_rdata_mux = boot_src_hi;
      CSR_REQ_RING_LO:     csr_rdata_mux = req_ring_lo;
      CSR_REQ_RING_HI:     csr_rdata_mux = req_ring_hi;
      CSR_REQ_HEAD_TAIL:   csr_rdata_mux = {req_tail_q, req_head_q};
      CSR_TOK_RING_LO:     csr_rdata_mux = tok_ring_lo;
      CSR_TOK_RING_HI:     csr_rdata_mux = tok_ring_hi;
      CSR_TOK_HEAD_TAIL:   csr_rdata_mux = {tok_tail_q, tok_head_q};
      CSR_PERF_CYCLE_LO:   csr_rdata_mux = perf_cycle_lo;
      CSR_PERF_CYCLE_HI:   csr_rdata_mux = perf_cycle_hi;
      CSR_PERF_STEP_STATS: csr_rdata_mux = {tokens_accepted_total_q, steps_completed_q};
      CSR_THERM_MAX_DECIC: csr_rdata_mux = {16'd0, therm_max_decic_i};
      default:             csr_rdata_mux = 32'd0;
    endcase
  end

  // ===========================================================================
  // Sequential Logic: AXI4-Lite, CSRs, REQ_RING FSM, TOK_RING FSM, Counters
  // ===========================================================================
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      aw_captured_q           <= 1'b0;
      aw_addr_q               <= '0;
      w_captured_q            <= 1'b0;
      w_data_q                <= 32'd0;
      bvalid_q                <= 1'b0;
      rvalid_q                <= 1'b0;
      rdata_q                 <= 32'd0;

      sw_pwr_mode_q           <= PWR_MODE_SLEEP_48W;
      custom_credits_q        <= 8'd0;

      boot_start_pulse_q      <= 1'b0;
      boot_src_addr_q         <= 64'd0;
      boot_shard_count_q      <= 16'd0;

      req_ring_base_q         <= 64'd0;
      req_head_q              <= 16'd0;
      req_tail_q              <= 16'd0;

      tok_ring_base_q         <= 64'd0;
      m_dma_rd_addr_q         <= 64'd0;
      m_dma_wr_addr_q         <= 64'd0;
      req_base_hi_p1_q        <= 42'd1;
      tok_base_hi_p1_q        <= 42'd1;
      tok_head_q              <= 16'd0;
      tok_tail_q              <= 16'd0;

      perf_cycle_q            <= 64'd0;
      steps_completed_q       <= 16'd0;
      tokens_accepted_total_q <= 16'd0;

      req_state_q             <= REQ_IDLE;
      req_desc_q              <= '0;

      tok_state_q             <= TOK_IDLE;
      tok_batch_q             <= '0;
      msi_x_irq_q             <= 1'b0;
    end else begin
      // Single-cycle pulse defaults
      boot_start_pulse_q <= 1'b0;
      msi_x_irq_q        <= 1'b0;

      // -----------------------------------------------------------------------
      // AXI4-Lite Write Channel
      // -----------------------------------------------------------------------
      if (bvalid_q && s_axil_bready_i) begin
        bvalid_q <= 1'b0;
      end

      if (wr_commit) begin
        aw_captured_q <= 1'b0;
        w_captured_q  <= 1'b0;
        bvalid_q      <= 1'b1;

        case ({wr_addr[HOST_MMIO_ADDR_W-1:2], 2'b00})
          CSR_PWR_MODE: begin
            sw_pwr_mode_q    <= pwr_mode_e'(wr_data[1:0]);
            custom_credits_q <= wr_data[15:8];
          end
          CSR_BOOT_DMA_CTRL: begin
            boot_shard_count_q <= wr_data[31:16];
            boot_start_pulse_q <= wr_data[0];
          end
          CSR_BOOT_SRC_LO: begin
            boot_src_addr_q[31:0] <= wr_data;
          end
          CSR_BOOT_SRC_HI: begin
            boot_src_addr_q[63:32] <= wr_data;
          end
          CSR_REQ_RING_LO: begin
            req_ring_base_q[31:0] <= wr_data;
          end
          CSR_REQ_RING_HI: begin
            req_ring_base_q[63:32] <= wr_data;
          end
          CSR_REQ_HEAD_TAIL: begin
            // [15:0] head is HW consumer RO; [31:16] tail is Host producer RW
            req_tail_q <= wr_data[31:16];
          end
          CSR_TOK_RING_LO: begin
            tok_ring_base_q[31:0] <= wr_data;
          end
          CSR_TOK_RING_HI: begin
            tok_ring_base_q[63:32] <= wr_data;
          end
          CSR_TOK_HEAD_TAIL: begin
            // [15:0] head is Host consumer RW; [31:16] tail is HW producer RO
            tok_head_q <= wr_data[15:0];
          end
          default: begin
            // RO or unmapped CSR: ignore write
          end
        endcase
      end else begin
        if (aw_fire) begin
          aw_captured_q <= 1'b1;
          aw_addr_q     <= s_axil_awaddr_i;
        end
        if (w_fire) begin
          w_captured_q  <= 1'b1;
          w_data_q      <= s_axil_wdata_i;
        end
      end

      // -----------------------------------------------------------------------
      // AXI4-Lite Read Channel
      // -----------------------------------------------------------------------
      if (rvalid_q && s_axil_rready_i) begin
        rvalid_q <= 1'b0;
      end else if (ar_fire) begin
        rvalid_q <= 1'b1;
        rdata_q  <= csr_rdata_mux;
      end

      // -----------------------------------------------------------------------
      // Pre-compute base_hi + 1 (2-cycle pipeline when base CSRs change)
      // -----------------------------------------------------------------------
      req_base_hi_p1_q <= req_ring_base_q[63:22] + 42'd1;
      tok_base_hi_p1_q <= tok_ring_base_q[63:22] + 42'd1;

      // -----------------------------------------------------------------------
      // 64-bit Active Cycle Counter (split 32-bit low + 32-bit high)
      // -----------------------------------------------------------------------
      if (status_busy) begin
        perf_cycle_q[31:0] <= perf_cycle_q[31:0] + 32'd1;
        if (perf_cycle_q[31:0] == 32'hFFFF_FFFF) begin
          perf_cycle_q[63:32] <= perf_cycle_q[63:32] + 32'd1;
        end
      end

      // -----------------------------------------------------------------------
      // REQ_RING Descriptor DMA Fetcher FSM
      // -----------------------------------------------------------------------
      case (req_state_q)
        REQ_IDLE: begin
          if (req_head_q != req_tail_q) begin
            m_dma_rd_addr_q <= {
              req_addr_mid_sum[16] ? req_base_hi_p1_q : req_ring_base_q[63:22],
              req_addr_mid_sum[15:0],
              req_ring_base_q[5:0]
            };
            req_state_q     <= REQ_DMA_ADDR;
          end
        end
        REQ_DMA_ADDR: begin
          if (m_dma_rd_ready_i) begin
            req_state_q <= REQ_DMA_RESP;
          end
        end
        REQ_DMA_RESP: begin
          if (m_dma_rd_resp_valid_i) begin
            req_desc_q  <= m_dma_rd_data_i;
            req_state_q <= REQ_PRESENT;
          end
        end
        REQ_PRESENT: begin
          if (req_ready_i) begin
            req_head_q  <= next_req_head;
            req_state_q <= REQ_IDLE;
          end
        end
        default: begin
          req_state_q <= REQ_IDLE;
        end
      endcase

      // -----------------------------------------------------------------------
      // TOK_RING Streaming DMA Output & MSI-X FSM
      // -----------------------------------------------------------------------
      case (tok_state_q)
        TOK_IDLE: begin
          if (tok_batch_valid_i && !tok_ring_full) begin
            tok_batch_q     <= tok_batch_i;
            m_dma_wr_addr_q <= {
              tok_addr_mid_sum[16] ? tok_base_hi_p1_q : tok_ring_base_q[63:22],
              tok_addr_mid_sum[15:0],
              tok_ring_base_q[5:0]
            };
            tok_state_q     <= TOK_DMA_WR;
          end
        end
        TOK_DMA_WR: begin
          if (m_dma_wr_ready_i) begin
            tok_tail_q              <= next_tok_tail;
            steps_completed_q       <= steps_completed_q + 16'd1;
            tokens_accepted_total_q <= tokens_accepted_total_q + {8'd0, tok_batch_q.n_accepted};
            msi_x_irq_q             <= 1'b1;
            tok_state_q             <= TOK_IDLE;
          end
        end
        default: begin
          tok_state_q <= TOK_IDLE;
        end
      endcase
    end
  end

endmodule : gc_gbox_host_if
