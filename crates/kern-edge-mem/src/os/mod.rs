//! Operating-system abstraction boundary for low-level virtual memory, NUMA placement,
//! page-cache control, dynamic library loading, and host hardware/memory telemetry.
//!
//! All raw platform syscalls (`mmap`, `munmap`, `madvise`, `posix_fadvise`, `SYS_mbind`,
//! `SYS_move_pages`, `io_uring`, Linux AIO, `O_DIRECT` file I/O, `sched_setaffinity`,
//! `dlopen`/`dlsym`/`dlclose`, `/proc/*`, `/sys/*`) are isolated inside target-specific
//! submodules so cross-platform support (Windows / macOS in v2) only needs to implement
//! this boundary.

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "linux")]
pub use linux::*;

#[cfg(not(target_os = "linux"))]
compile_error!("kern-edge-mem currently supports Linux hosts (Windows/macOS OS backends are planned for v2)");
