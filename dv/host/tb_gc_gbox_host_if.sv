// SPDX-License-Identifier: Apache-2.0
// Self-checking testbench for gc_gbox_host_if (BAR0 AXI4-Lite MMIO,
// NVMe boot handshake, thermal 85.0 C Eco auto-throttle, REQ_RING DMA fetcher
// wrap-around, and TOK_RING DMA output + MSI-X + full-ring backpressure).

`timescale 1ns/1ps
`include "gc_pkg.sv"

module tb_gc_gbox_host_if;
  import gc_pkg::*;

  localparam int unsigned RING_DEPTH = 16;
  localparam int unsigned NUM_REQS   = 24;
  localparam int unsigned NUM_BATCH  = 24;

  localparam logic [63:0] REQ_BASE_ADDR = 64'h0000_0001_0000_0000;
  localparam logic [63:0] TOK_BASE_ADDR = 64'h0000_0002_0000_0000;

  // Clock & Reset
  logic clk;
  logic rst_n;

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // AXI4-Lite Slave
  logic                        s_axil_awvalid;
  logic                        s_axil_awready;
  logic [HOST_MMIO_ADDR_W-1:0] s_axil_awaddr;
  logic                        s_axil_wvalid;
  logic                        s_axil_wready;
  logic [31:0]                 s_axil_wdata;
  logic                        s_axil_bvalid;
  logic                        s_axil_bready;
  logic                        s_axil_arvalid;
  logic                        s_axil_arready;
  logic [HOST_MMIO_ADDR_W-1:0] s_axil_araddr;
  logic                        s_axil_rvalid;
  logic                        s_axil_rready;
  logic [31:0]                 s_axil_rdata;

  // DMA Read/Write Master
  logic         m_dma_rd_valid;
  logic         m_dma_rd_ready;
  logic [63:0]  m_dma_rd_addr;
  logic         m_dma_rd_resp_valid;
  logic [511:0] m_dma_rd_data;
  logic         m_dma_wr_valid;
  logic         m_dma_wr_ready;
  logic [63:0]  m_dma_wr_addr;
  logic [511:0] m_dma_wr_data;

  // MSI-X & Sequencer Interfaces
  logic               msi_x_irq;
  fsm_phase_e         fsm_phase;
  logic [7:0]         active_m;
  logic [15:0]        therm_max_decic;
  pwr_mode_e          pwr_mode;
  logic [7:0]         custom_credits;
  logic               boot_start_pulse;
  logic [63:0]        boot_src_addr;
  logic [15:0]        boot_shard_count;
  logic               boot_done;
  logic               req_valid;
  logic               req_ready;
  gc_host_req_desc_t  req_desc;
  logic               tok_batch_valid;
  logic               tok_batch_ready;
  gc_host_tok_batch_t tok_batch;

  // DUT
  gc_gbox_host_if #(
    .RING_DEPTH(RING_DEPTH)
  ) dut (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .s_axil_awvalid_i      (s_axil_awvalid),
    .s_axil_awready_o      (s_axil_awready),
    .s_axil_awaddr_i       (s_axil_awaddr),
    .s_axil_wvalid_i       (s_axil_wvalid),
    .s_axil_wready_o       (s_axil_wready),
    .s_axil_wdata_i        (s_axil_wdata),
    .s_axil_bvalid_o       (s_axil_bvalid),
    .s_axil_bready_i       (s_axil_bready),
    .s_axil_arvalid_i      (s_axil_arvalid),
    .s_axil_arready_o      (s_axil_arready),
    .s_axil_araddr_i       (s_axil_araddr),
    .s_axil_rvalid_o       (s_axil_rvalid),
    .s_axil_rready_i       (s_axil_rready),
    .s_axil_rdata_o        (s_axil_rdata),
    .m_dma_rd_valid_o      (m_dma_rd_valid),
    .m_dma_rd_ready_i      (m_dma_rd_ready),
    .m_dma_rd_addr_o       (m_dma_rd_addr),
    .m_dma_rd_resp_valid_i (m_dma_rd_resp_valid),
    .m_dma_rd_data_i       (m_dma_rd_data),
    .m_dma_wr_valid_o      (m_dma_wr_valid),
    .m_dma_wr_ready_i      (m_dma_wr_ready),
    .m_dma_wr_addr_o       (m_dma_wr_addr),
    .m_dma_wr_data_o       (m_dma_wr_data),
    .msi_x_irq_o           (msi_x_irq),
    .fsm_phase_i           (fsm_phase),
    .active_m_i            (active_m),
    .therm_max_decic_i     (therm_max_decic),
    .pwr_mode_o            (pwr_mode),
    .custom_credits_o      (custom_credits),
    .boot_start_pulse_o    (boot_start_pulse),
    .boot_src_addr_o       (boot_src_addr),
    .boot_shard_count_o    (boot_shard_count),
    .boot_done_i           (boot_done),
    .req_valid_o           (req_valid),
    .req_ready_i           (req_ready),
    .req_desc_o            (req_desc),
    .tok_batch_valid_i     (tok_batch_valid),
    .tok_batch_ready_o     (tok_batch_ready),
    .tok_batch_i           (tok_batch)
  );

  // ===========================================================================
  // Error & Check Counters
  // ===========================================================================
  int err_cnt   = 0;
  int check_cnt = 0;

  task automatic check_eq32(input string name, input logic [31:0] got, input logic [31:0] exp);
    check_cnt = check_cnt + 1;
    if (got !== exp) begin
      $display("[FAIL] %s: got=0x%08x exp=0x%08x @ %0t", name, got, exp, $time);
      err_cnt = err_cnt + 1;
    end
  endtask

  task automatic check_eq64(input string name, input logic [63:0] got, input logic [63:0] exp);
    check_cnt = check_cnt + 1;
    if (got !== exp) begin
      $display("[FAIL] %s: got=0x%016x exp=0x%016x @ %0t", name, got, exp, $time);
      err_cnt = err_cnt + 1;
    end
  endtask

  task automatic check_eq512(input string name, input logic [511:0] got, input logic [511:0] exp);
    check_cnt = check_cnt + 1;
    if (got !== exp) begin
      $display("[FAIL] %s: 512-bit mismatch @ %0t", name, $time);
      $display("       got[63:0]=0x%016x exp[63:0]=0x%016x", got[63:0], exp[63:0]);
      $display("       got[511:448]=0x%016x exp[511:448]=0x%016x", got[511:448], exp[511:448]);
      err_cnt = err_cnt + 1;
    end
  endtask

  // ===========================================================================
  // AXI4-Lite Helper Tasks
  // ===========================================================================
  task automatic axil_write(
    input logic [HOST_MMIO_ADDR_W-1:0] addr,
    input logic [31:0]                 data,
    input int                          aw_delay,
    input int                          w_delay
  );
    int cyc;
    bit aw_done, w_done;
    aw_done = 0;
    w_done  = 0;
    cyc     = 0;

    @(posedge clk);
    while (!aw_done || !w_done) begin
      if (!aw_done && (cyc >= aw_delay)) begin
        s_axil_awvalid <= 1'b1;
        s_axil_awaddr  <= addr;
      end else begin
        s_axil_awvalid <= 1'b0;
      end

      if (!w_done && (cyc >= w_delay)) begin
        s_axil_wvalid <= 1'b1;
        s_axil_wdata  <= data;
      end else begin
        s_axil_wvalid <= 1'b0;
      end

      @(posedge clk);
      if (s_axil_awvalid && s_axil_awready) begin
        aw_done = 1;
        s_axil_awvalid <= 1'b0;
      end
      if (s_axil_wvalid && s_axil_wready) begin
        w_done = 1;
        s_axil_wvalid <= 1'b0;
      end
      cyc = cyc + 1;
    end

    s_axil_bready <= 1'b1;
    while (!s_axil_bvalid) @(posedge clk);
    @(posedge clk);
    s_axil_bready <= 1'b0;
  endtask

  task automatic axil_read(
    input  logic [HOST_MMIO_ADDR_W-1:0] addr,
    output logic [31:0]                 data
  );
    @(posedge clk);
    s_axil_arvalid <= 1'b1;
    s_axil_araddr  <= addr;
    s_axil_rready  <= 1'b0;
    @(posedge clk);
    while (!s_axil_arready) @(posedge clk);
    s_axil_arvalid <= 1'b0;
    // Wait 1 extra cycle before asserting rready to test backpressure
    @(posedge clk);
    s_axil_rready  <= 1'b1;
    while (!s_axil_rvalid) @(posedge clk);
    data = s_axil_rdata;
    @(posedge clk);
    s_axil_rready  <= 1'b0;
  endtask

  // ===========================================================================
  // Host Memory Models for REQ_RING and TOK_RING + MSI-X Monitor
  // ===========================================================================
  logic [511:0] host_req_mem [0:RING_DEPTH-1];
  logic [511:0] host_tok_mem [0:RING_DEPTH-1];
  logic [63:0]  last_dma_rd_addr;
  logic [63:0]  last_dma_wr_addr;
  int           dma_rd_count = 0;
  int           dma_wr_count = 0;
  int           msix_count   = 0;
  int           boot_pulse_count = 0;

  // Track MSI-X pulses and boot pulses
  always @(posedge clk) begin
    if (rst_n) begin
      if (msi_x_irq)        msix_count       <= msix_count + 1;
      if (boot_start_pulse) boot_pulse_count <= boot_pulse_count + 1;
    end
  end

  // Simulated 2-cycle latency DMA Read Responder with periodic ready stall
  logic         dma_rd_pend_q;
  logic [63:0]  dma_rd_addr_pend_q;
  int           dma_rd_stall_cnt;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      m_dma_rd_ready      <= 1'b0;
      m_dma_rd_resp_valid <= 1'b0;
      m_dma_rd_data       <= 512'd0;
      dma_rd_pend_q       <= 1'b0;
      dma_rd_addr_pend_q  <= 64'd0;
      dma_rd_stall_cnt    <= 0;
    end else begin
      dma_rd_stall_cnt    <= dma_rd_stall_cnt + 1;
      m_dma_rd_ready      <= (dma_rd_stall_cnt % 3 != 0); // 1-in-3 cycle stall
      m_dma_rd_resp_valid <= 1'b0;

      if (dma_rd_pend_q) begin
        m_dma_rd_resp_valid <= 1'b1;
        m_dma_rd_data       <= host_req_mem[(dma_rd_addr_pend_q - REQ_BASE_ADDR) >> 6];
        dma_rd_pend_q       <= 1'b0;
      end

      if (m_dma_rd_valid && m_dma_rd_ready) begin
        dma_rd_pend_q      <= 1'b1;
        dma_rd_addr_pend_q <= m_dma_rd_addr;
        last_dma_rd_addr   <= m_dma_rd_addr;
        dma_rd_count       <= dma_rd_count + 1;
      end
    end
  end

  // Simulated DMA Write Sink with periodic ready stall
  int dma_wr_stall_cnt;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      m_dma_wr_ready   <= 1'b0;
      dma_wr_stall_cnt <= 0;
    end else begin
      dma_wr_stall_cnt <= dma_wr_stall_cnt + 1;
      m_dma_wr_ready   <= (dma_wr_stall_cnt % 2 == 0); // alternate ready

      if (m_dma_wr_valid && m_dma_wr_ready) begin
        host_tok_mem[(m_dma_wr_addr - TOK_BASE_ADDR) >> 6] <= m_dma_wr_data;
        last_dma_wr_addr <= m_dma_wr_addr;
        dma_wr_count     <= dma_wr_count + 1;
      end
    end
  end

  // Helper to build a deterministic 512-bit request descriptor
  function automatic logic [511:0] make_req_desc(input int idx);
    gc_host_req_desc_t d;
    d.seed             = 64'hCAFE_0000_0000_0000 + idx;
    d.prompt_dma_addr  = 64'h0000_0010_0000_0000 + (idx * 64);
    d.image_dma_addr   = 64'h0000_0020_0000_0000 + (idx * 128);
    d.seq_id           = 32'h1000 + idx;
    d.start_pos        = idx * 4;
    d.prompt_len       = 32'd32 + idx;
    d.max_new_tokens   = 32'd64;
    d.n_image_spans    = 16'(idx % 3);
    d.img_grid_h       = 16'd16;
    d.img_grid_w       = 16'd16;
    d.temperature_bf16 = 16'h3F80;
    d.reserved         = 128'd0;
    make_req_desc      = d;
  endfunction

  // Helper to build a deterministic 512-bit token batch
  function automatic logic [511:0] make_tok_batch(input int idx, input logic [7:0] n_acc);
    gc_host_tok_batch_t b;
    b.seq_id       = 32'h2000 + idx;
    b.step_idx     = idx;
    b.new_pos      = 32'd100 + idx * 4;
    b.n_accepted   = n_acc;
    b.is_eos       = (idx == NUM_BATCH - 1) ? 1'b1 : 1'b0;
    b.step_cycles  = 23'd1234 + idx;
    b.token_ids[0] = 32'h5000 + (idx * 16) + 0;
    b.token_ids[1] = 32'h5000 + (idx * 16) + 1;
    b.token_ids[2] = 32'h5000 + (idx * 16) + 2;
    b.token_ids[3] = 32'h5000 + (idx * 16) + 3;
    b.token_ids[4] = 32'h5000 + (idx * 16) + 4;
    b.token_ids[5] = 32'h5000 + (idx * 16) + 5;
    b.token_ids[6] = 32'h5000 + (idx * 16) + 6;
    b.token_ids[7] = 32'h5000 + (idx * 16) + 7;
    b.token_ids[8] = 32'h5000 + (idx * 16) + 8;
    b.reserved     = 96'd0;
    make_tok_batch = b;
  endfunction

  // ===========================================================================
  // Main Test Sequence
  // ===========================================================================
  logic [31:0] rval, rval_hi;
  logic [63:0] cyc_before, cyc_after;
  logic [511:0] exp_req, exp_tok;
  int i, slot, expected_tokens_total;
  int req_tail_sw, tok_head_sw;

  initial begin
    // Initialize all inputs
    rst_n           = 1'b0;
    s_axil_awvalid  = 1'b0;
    s_axil_awaddr   = '0;
    s_axil_wvalid   = 1'b0;
    s_axil_wdata    = 32'd0;
    s_axil_bready   = 1'b0;
    s_axil_arvalid  = 1'b0;
    s_axil_araddr   = '0;
    s_axil_rready   = 1'b0;
    fsm_phase       = FSM_IDLE;
    active_m        = 8'd0;
    therm_max_decic = 16'd420; // 42.0 C nominal
    boot_done       = 1'b0;
    req_ready       = 1'b0;
    tok_batch_valid = 1'b0;
    tok_batch       = '0;

    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);

    // -------------------------------------------------------------------------
    // TEST 1: DEV_ID_VERSION & RO Write Protection
    // -------------------------------------------------------------------------
    $display("--- TEST 1: DEV_ID_VERSION & RO protection ---");
    axil_read(CSR_DEV_ID_VERSION, rval);
    check_eq32("DEV_ID_VERSION", rval, GC_DEV_ID_MAGIC);

    // Attempt write to RO DEV_ID_VERSION (AW before W)
    axil_write(CSR_DEV_ID_VERSION, 32'hDEAD_BEEF, 0, 2);
    axil_read(CSR_DEV_ID_VERSION, rval);
    check_eq32("DEV_ID_VERSION after RO write", rval, GC_DEV_ID_MAGIC);

    // -------------------------------------------------------------------------
    // TEST 2: CHIP_STATUS & 64-bit PERF_CYCLE Counter
    // -------------------------------------------------------------------------
    $display("--- TEST 2: CHIP_STATUS & PERF_CYCLE ---");
    axil_read(CSR_CHIP_STATUS, rval);
    check_eq32("CHIP_STATUS idle", rval, 32'h0000_0001);

    axil_read(CSR_PERF_CYCLE_LO, rval);
    axil_read(CSR_PERF_CYCLE_HI, rval_hi);
    cyc_before = {rval_hi, rval};
    check_eq64("PERF_CYCLE idle == 0", cyc_before, 64'd0);

    // Switch to busy phase
    fsm_phase = FSM_BACKBONE_PREFILL;
    active_m  = 8'h09;
    repeat (10) @(posedge clk);
    axil_read(CSR_CHIP_STATUS, rval);
    check_eq32("CHIP_STATUS busy", rval, {16'd0, 8'h09, FSM_BACKBONE_PREFILL, 1'b0, 1'b0, 1'b1, 1'b0});

    fsm_phase = FSM_IDLE;
    active_m  = 8'd0;
    @(posedge clk);
    axil_read(CSR_PERF_CYCLE_LO, rval);
    axil_read(CSR_PERF_CYCLE_HI, rval_hi);
    cyc_after = {rval_hi, rval};
    check_cnt = check_cnt + 1;
    if (cyc_after < 64'd10) begin
      $display("[FAIL] PERF_CYCLE did not increment during busy: %0d", cyc_after);
      err_cnt = err_cnt + 1;
    end

    // -------------------------------------------------------------------------
    // TEST 3: NVMe P2P Boot Handshake (W before AW)
    // -------------------------------------------------------------------------
    $display("--- TEST 3: NVMe P2P Boot Handshake ---");
    axil_write(CSR_BOOT_SRC_LO, 32'h89AB_CDEF, 2, 0);
    axil_write(CSR_BOOT_SRC_HI, 32'h0123_4567, 0, 0);
    check_eq64("boot_src_addr_o", boot_src_addr, 64'h0123_4567_89AB_CDEF);

    axil_read(CSR_BOOT_SRC_LO, rval);
    check_eq32("CSR_BOOT_SRC_LO readback", rval, 32'h89AB_CDEF);
    axil_read(CSR_BOOT_SRC_HI, rval);
    check_eq32("CSR_BOOT_SRC_HI readback", rval, 32'h0123_4567);

    boot_pulse_count = 0;
    axil_write(CSR_BOOT_DMA_CTRL, {16'd42, 15'd0, 1'b1}, 0, 0);
    repeat (3) @(posedge clk);
    check_eq32("boot_shard_count_o", {16'd0, boot_shard_count}, 32'd42);
    check_eq32("boot_start_pulse single-cycle count", boot_pulse_count, 32'd1);

    boot_done = 1'b1;
    @(posedge clk);
    axil_read(CSR_CHIP_STATUS, rval);
    check_eq32("CHIP_STATUS boot_done", rval, 32'h0000_0005); // idle + boot_done

    // -------------------------------------------------------------------------
    // TEST 4: PWR_MODE & Automatic 85.0 C Thermal Eco-Throttle
    // -------------------------------------------------------------------------
    $display("--- TEST 4: PWR_MODE & 85.0 C Thermal Auto-Throttle ---");
    axil_write(CSR_PWR_MODE, {16'd0, 8'hA5, 6'd0, PWR_MODE_TURBO_770W}, 0, 0);
    @(posedge clk);
    check_eq32("pwr_mode_o Turbo", {30'd0, pwr_mode}, {30'd0, PWR_MODE_TURBO_770W});
    check_eq32("custom_credits_o", {24'd0, custom_credits}, 32'h0000_00A5);
    axil_read(CSR_PWR_MODE, rval);
    check_eq32("CSR_PWR_MODE readback Turbo", rval, {16'd0, 8'hA5, 6'd0, PWR_MODE_TURBO_770W});

    // 84.9 C: below threshold -> still Turbo
    therm_max_decic = 16'd849;
    @(posedge clk);
    check_eq32("pwr_mode_o @ 84.9 C", {30'd0, pwr_mode}, {30'd0, PWR_MODE_TURBO_770W});
    axil_read(CSR_THERM_MAX_DECIC, rval);
    check_eq32("CSR_THERM_MAX_DECIC @ 84.9 C", rval, 32'd849);

    // 85.0 C: trip threshold -> Eco (300W)
    therm_max_decic = 16'd850;
    @(posedge clk);
    check_eq32("pwr_mode_o @ 85.0 C trip", {30'd0, pwr_mode}, {30'd0, PWR_MODE_ECO_300W});
    axil_read(CSR_PWR_MODE, rval);
    check_eq32("CSR_PWR_MODE @ 85.0 C trip", rval, {16'd0, 8'hA5, 6'd0, PWR_MODE_ECO_300W});
    axil_read(CSR_THERM_MAX_DECIC, rval);
    check_eq32("CSR_THERM_MAX_DECIC @ 85.0 C", rval, 32'd850);

    // 91.5 C: still Eco (300W)
    therm_max_decic = 16'd915;
    @(posedge clk);
    check_eq32("pwr_mode_o @ 91.5 C", {30'd0, pwr_mode}, {30'd0, PWR_MODE_ECO_300W});

    // Cool down to 78.0 C -> restores SW-programmed Turbo
    therm_max_decic = 16'd780;
    @(posedge clk);
    check_eq32("pwr_mode_o restored @ 78.0 C", {30'd0, pwr_mode}, {30'd0, PWR_MODE_TURBO_770W});

    // -------------------------------------------------------------------------
    // TEST 5: REQ_RING DMA Fetcher & Wrap-Around across 24 Requests
    // -------------------------------------------------------------------------
    $display("--- TEST 5: REQ_RING DMA Fetcher & Wrap-Around (%0d reqs) ---", NUM_REQS);
    axil_write(CSR_REQ_RING_LO, REQ_BASE_ADDR[31:0], 0, 0);
    axil_write(CSR_REQ_RING_HI, REQ_BASE_ADDR[63:32], 0, 0);
    axil_read(CSR_REQ_RING_LO, rval);
    check_eq32("REQ_RING_LO", rval, REQ_BASE_ADDR[31:0]);
    axil_read(CSR_REQ_RING_HI, rval);
    check_eq32("REQ_RING_HI", rval, REQ_BASE_ADDR[63:32]);

    req_tail_sw = 0;
    for (i = 0; i < NUM_REQS; i = i + 1) begin
      slot = i % RING_DEPTH;
      exp_req = make_req_desc(i);
      host_req_mem[slot] = exp_req;

      req_tail_sw = (slot + 1) % RING_DEPTH;
      // Also write garbage 16'hBEEF into [15:0] to verify HW head is RO
      axil_write(CSR_REQ_HEAD_TAIL, {req_tail_sw[15:0], 16'hBEEF}, 0, 0);

      // Wait for DUT to fetch descriptor and assert req_valid
      while (!req_valid) @(posedge clk);

      // Verify DMA read address and descriptor payload
      check_eq64($sformatf("REQ[%0d] DMA rd addr", i), last_dma_rd_addr, REQ_BASE_ADDR + (slot * 64));
      check_eq512($sformatf("REQ[%0d] descriptor", i), req_desc, exp_req);

      // Hold req_ready low for 1 cycle on odd requests to verify handshake hold
      if (i % 2 == 1) @(posedge clk);
      req_ready <= 1'b1;
      @(posedge clk);
      req_ready <= 1'b0;
      @(posedge clk);

      // Verify head advanced to match tail (wrapping 15 -> 0)
      axil_read(CSR_REQ_HEAD_TAIL, rval);
      check_eq32($sformatf("REQ[%0d] HEAD_TAIL", i), rval, {req_tail_sw[15:0], req_tail_sw[15:0]});
    end
    check_eq32("Total REQ DMA reads", dma_rd_count, NUM_REQS);

    // -------------------------------------------------------------------------
    // TEST 6: TOK_RING Streaming Output, Full Backpressure, Wrap-Around & MSI-X
    // -------------------------------------------------------------------------
    $display("--- TEST 6: TOK_RING Full Backpressure, Wrap-Around & MSI-X (%0d batches) ---", NUM_BATCH);
    axil_write(CSR_TOK_RING_LO, TOK_BASE_ADDR[31:0], 0, 0);
    axil_write(CSR_TOK_RING_HI, TOK_BASE_ADDR[63:32], 0, 0);

    expected_tokens_total = 0;
    tok_head_sw = 0;

    // 6a: Push RING_DEPTH - 1 (15) batches WITHOUT advancing tok_head -> ring becomes FULL
    for (i = 0; i < (RING_DEPTH - 1); i = i + 1) begin
      logic [7:0] n_acc;
      int msix_before;
      n_acc = 8'((i % 5) + 1);
      exp_tok = make_tok_batch(i, n_acc);
      expected_tokens_total = expected_tokens_total + n_acc;
      msix_before = msix_count;

      while (!tok_batch_ready) @(posedge clk);
      tok_batch       <= exp_tok;
      tok_batch_valid <= 1'b1;
      @(posedge clk);
      tok_batch_valid <= 1'b0;

      // Wait for MSI-X pulse indicating DMA write completed
      while (msix_count == msix_before) @(posedge clk);
      @(posedge clk);

      check_eq64($sformatf("TOK[%0d] DMA wr addr", i), last_dma_wr_addr, TOK_BASE_ADDR + (i * 64));
      check_eq512($sformatf("TOK[%0d] payload", i), host_tok_mem[i], exp_tok);
    end

    // Ring is now full (head=0, tail=15): tok_batch_ready MUST be 0!
    @(posedge clk);
    check_eq32("TOK_RING full -> ready==0", {31'd0, tok_batch_ready}, 32'd0);

    // Present batch 15 while full and confirm it stalls until host advances tok_head
    exp_tok = make_tok_batch(RING_DEPTH - 1, 8'd3);
    expected_tokens_total = expected_tokens_total + 3;
    tok_batch       <= exp_tok;
    tok_batch_valid <= 1'b1;
    repeat (4) begin
      @(posedge clk);
      check_eq32("TOK_RING stalled while full", {31'd0, tok_batch_ready}, 32'd0);
    end

    // Host consumes 10 entries (tok_head = 10); also write 16'hCAFE into [31:16] to verify tail is RO.
    // Drop tok_batch_valid immediately on the cycle it handshakes while axil_write completes.
    tok_head_sw = 10;
    fork
      begin
        axil_write(CSR_TOK_HEAD_TAIL, {16'hCAFE, tok_head_sw[15:0]}, 0, 0);
      end
      begin
        @(posedge clk);
        while (!tok_batch_ready) @(posedge clk);
        tok_batch_valid <= 1'b0;
      end
    join

    // Wait for MSI-X pulse indicating batch 15 DMA write completed (wrapping tok_tail 15 -> 0)
    while (msix_count < RING_DEPTH) @(posedge clk);
    @(posedge clk);

    check_eq64("TOK[15] DMA wr addr", last_dma_wr_addr, TOK_BASE_ADDR + (15 * 64));
    check_eq512("TOK[15] payload", host_tok_mem[15], exp_tok);

    axil_read(CSR_TOK_HEAD_TAIL, rval);
    check_eq32("TOK_HEAD_TAIL wrapped tail==0", rval, {16'd0, tok_head_sw[15:0]});

    // 6b: Push remaining batches (16..23 -> slots 0..7) to verify wrap-around writes
    for (i = RING_DEPTH; i < NUM_BATCH; i = i + 1) begin
      logic [7:0] n_acc;
      int msix_before;
      slot = i % RING_DEPTH;
      n_acc = 8'((i % 4) + 1);
      exp_tok = make_tok_batch(i, n_acc);
      expected_tokens_total = expected_tokens_total + n_acc;
      msix_before = msix_count;

      while (!tok_batch_ready) @(posedge clk);
      tok_batch       <= exp_tok;
      tok_batch_valid <= 1'b1;
      @(posedge clk);
      tok_batch_valid <= 1'b0;

      while (msix_count == msix_before) @(posedge clk);
      @(posedge clk);

      check_eq64($sformatf("TOK[%0d] wrap DMA wr addr", i), last_dma_wr_addr, TOK_BASE_ADDR + (slot * 64));
      check_eq512($sformatf("TOK[%0d] wrap payload", i), host_tok_mem[slot], exp_tok);
    end

    // Verify final TOK_HEAD_TAIL, MSI-X count, DMA write count, and PERF_STEP_STATS
    axil_read(CSR_TOK_HEAD_TAIL, rval);
    check_eq32("Final TOK_HEAD_TAIL", rval, {16'(NUM_BATCH % RING_DEPTH), tok_head_sw[15:0]});
    check_eq32("Total MSI-X pulses", msix_count, NUM_BATCH);
    check_eq32("Total TOK DMA writes", dma_wr_count, NUM_BATCH);

    axil_read(CSR_PERF_STEP_STATS, rval);
    check_eq32("PERF_STEP_STATS", rval, {expected_tokens_total[15:0], NUM_BATCH[15:0]});

    // -------------------------------------------------------------------------
    // Summary
    // -------------------------------------------------------------------------
    if (err_cnt == 0) begin
      $display("================================================================");
      $display("PASS: tb_gc_gbox_host_if (%0d checks passed, 0 errors)", check_cnt);
      $display("================================================================");
    end else begin
      $display("================================================================");
      $display("FAIL: tb_gc_gbox_host_if (%0d errors out of %0d checks)", err_cnt, check_cnt);
      $display("================================================================");
      $fatal(1);
    end
    $finish;
  end

endmodule : tb_gc_gbox_host_if
