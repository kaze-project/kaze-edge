//! Feature-gated `dlopen("libcupti.so")` opt-in probe for `--trace-gpu-kernels`.
//!
//! Default builds have `#![forbid(unsafe_code)]` and zero CUPTI linkage; enabling the optional
//! `cupti` crate feature dynamically probes `libcupti.so` via `kaze_edge_mem::os::DynLib`.

/// Outcome of probing CUPTI GPU kernel activity support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuptiProbeStatus {
    Available { library_path: String, version: u32 },
    Unavailable(String),
}

#[cfg(feature = "cupti")]
pub fn probe_cupti() -> CuptiProbeStatus {
    use kaze_edge_mem::os::DynLib;
    use std::path::Path;

    let candidates =
        ["libcupti.so", "/usr/local/cuda/extras/CUPTI/lib64/libcupti.so", "/usr/local/cuda/lib64/libcupti.so"];
    for cand in candidates {
        let Ok(lib) = DynLib::open(Path::new(cand)) else {
            continue;
        };
        // SAFETY: `cuptiGetVersion` has standard C signature `CUptiResult cuptiGetVersion(uint32_t*)`.
        let Some(ver_fn): Option<unsafe extern "C" fn(*mut u32) -> i32> =
            (unsafe { lib.symbol_opt("cuptiGetVersion") })
        else {
            continue;
        };
        let mut ver = 0u32;
        // SAFETY: `ver` is a valid stack-allocated `u32` output pointer.
        let rc = unsafe { ver_fn(&mut ver as *mut u32) };
        if rc == 0 {
            return CuptiProbeStatus::Available { library_path: cand.to_string(), version: ver };
        }
        return CuptiProbeStatus::Unavailable(format!(
            "loaded `{cand}` but `cuptiGetVersion` returned error code {rc} (check GPU profiling permissions)"
        ));
    }
    CuptiProbeStatus::Unavailable(
        "could not dlopen `libcupti.so` (GPU kernel tracing disabled; zero-privilege step/span tracing remains active)"
            .to_string(),
    )
}

#[cfg(not(feature = "cupti"))]
pub fn probe_cupti() -> CuptiProbeStatus {
    CuptiProbeStatus::Unavailable(
        "CUPTI feature not enabled in this build (rebuild with `--features kaze-edge-trace/cupti` to enable `dlopen(\"libcupti.so\")`; zero-privilege step/span tracing remains active)"
            .to_string(),
    )
}
