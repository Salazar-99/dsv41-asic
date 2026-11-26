//! Laptop-side USB4 / PCIe BAR0 MMIO ring-buffer driver & Verilator DPI-C host harness.
//! Owned by the `usb4-host` swarm worker.

pub use dsv41_types::{csr, HostReqDesc, HostTokBatch, PwrMode, DSV41_DEV_ID_MAGIC};
