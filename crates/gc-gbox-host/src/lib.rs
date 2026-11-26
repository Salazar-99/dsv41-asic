//! Laptop-side `gbox` USB4 / PCIe BAR0 MMIO ring-buffer driver & Verilator DPI-C host harness.
//! Owned by the `usb4-host` swarm worker.

pub use gc_types::{csr, GcHostReqDesc, GcHostTokBatch, PwrMode, GC_DEV_ID_MAGIC};
