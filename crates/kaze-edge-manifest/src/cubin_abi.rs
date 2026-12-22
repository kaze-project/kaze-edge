//! Pure-Rust (`#![forbid(unsafe_code)]`, zero-CUDA) offline ELF64 `.cubin` ABI parser.
//!
//! Reads `.nv.info.<entry>` sections directly from NVIDIA `.cubin` ELF64 binaries and decodes:
//! - `EIATTR_PARAM_CBANK` (`0x0a04` -> `EIFMT_SVAL (0x04)`, `attr = 0x0a`, 8 B payload)
//! - `EIATTR_KPARAM_INFO` (`0x1704` -> `EIFMT_SVAL (0x04)`, `attr = 0x17`, 12 B payload)
//!
//! Verifies every CUDA kernel launch's entry symbol, parameter count, byte widths, and offsets
//! offline without requiring a GPU or CUDA driver.

use std::collections::BTreeMap;
use std::path::Path;

use crate::layout::{abi_param_descriptors, AbiParamDesc};
use crate::types::{Launch, Manifest, ModuleTarget};
use crate::{AbiMismatch, VerifyReport};

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const SHT_NOBITS: u32 = 8;

const EIFMT_NVAL: u8 = 0x01;
const EIFMT_BVAL: u8 = 0x02;
const EIFMT_HVAL: u8 = 0x03;
const EIFMT_SVAL: u8 = 0x04;

/// `EIATTR_PARAM_CBANK` (`tag = 0x0a04` in little-endian `[fmt=0x04, attr=0x0a]`).
pub const EIATTR_PARAM_CBANK: u8 = 0x0a;
/// `EIATTR_KPARAM_INFO` (`tag = 0x1704` in little-endian `[fmt=0x04, attr=0x17]`).
pub const EIATTR_KPARAM_INFO: u8 = 0x17;

/// Single decoded kernel parameter from `EIATTR_KPARAM_INFO`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubinKernelParam {
    pub ordinal: u16,
    pub offset: u16,
    pub size_bytes: u32,
}

/// Decoded ABI metadata for one kernel entry from `.nv.info.<entry>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubinKernelAbi {
    pub entry: String,
    pub param_cbank_offset: Option<u16>,
    pub param_cbank_size: Option<u16>,
    pub params: Vec<CubinKernelParam>,
}

/// Parsed `.nv.info.<entry>` ABI table for all kernels in one `.cubin` ELF64 binary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CubinAbiInfo {
    pub kernels: BTreeMap<String, CubinKernelAbi>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let sl = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([sl[0], sl[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let sl = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let sl = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]))
}

fn read_cstr(table: &[u8], off: usize) -> Option<&str> {
    let tail = table.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&tail[..nul]).ok()
}

/// Returns `true` when `bytes` has a full ELF64 header with a non-empty section header table
/// (distinguishing compiled `.cubin` artifacts from minimal `\x7fELF` test stubs).
pub fn has_elf64_section_table(bytes: &[u8]) -> bool {
    if bytes.len() < 64 || &bytes[0..4] != ELF_MAGIC {
        return false;
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return false;
    }
    let e_shoff = read_u64_le(bytes, 40).unwrap_or(0);
    let e_shentsize = read_u16_le(bytes, 58).unwrap_or(0);
    let e_shnum = read_u16_le(bytes, 60).unwrap_or(0);
    e_shoff > 0 && e_shentsize >= 64 && e_shnum > 0
}

/// Parses every `.nv.info.<entry>` section from an ELF64 `.cubin` byte slice.
pub fn parse_cubin_abi_bytes(bytes: &[u8]) -> Result<CubinAbiInfo, String> {
    if bytes.len() < 64 || &bytes[0..4] != ELF_MAGIC {
        return Err("not a valid ELF64 binary (missing \\x7fELF header or < 64 bytes)".to_string());
    }
    if bytes[4] != ELFCLASS64 {
        return Err(format!("unsupported ELF class {} (expected ELFCLASS64 = 2)", bytes[4]));
    }
    if bytes[5] != ELFDATA2LSB {
        return Err(format!("unsupported ELF endianness {} (expected little-endian ELFDATA2LSB = 1)", bytes[5]));
    }

    let e_shoff = read_u64_le(bytes, 40).ok_or_else(|| "truncated ELF64 header (e_shoff)".to_string())? as usize;
    let e_shentsize =
        read_u16_le(bytes, 58).ok_or_else(|| "truncated ELF64 header (e_shentsize)".to_string())? as usize;
    let e_shnum = read_u16_le(bytes, 60).ok_or_else(|| "truncated ELF64 header (e_shnum)".to_string())? as usize;
    let e_shstrndx = read_u16_le(bytes, 62).ok_or_else(|| "truncated ELF64 header (e_shstrndx)".to_string())? as usize;

    if e_shoff == 0 || e_shnum == 0 {
        return Err("ELF64 binary has no section header table".to_string());
    }
    if e_shentsize < 64 {
        return Err(format!("invalid ELF64 section header entry size {e_shentsize} (< 64)"));
    }
    let sht_end = e_shnum
        .checked_mul(e_shentsize)
        .and_then(|len| e_shoff.checked_add(len))
        .ok_or_else(|| "ELF64 section header table overflows usize".to_string())?;
    if sht_end > bytes.len() {
        return Err(format!("ELF64 section header table [{e_shoff}, {sht_end}) exceeds file size {}", bytes.len()));
    }
    if e_shstrndx >= e_shnum {
        return Err(format!("ELF64 e_shstrndx ({e_shstrndx}) >= e_shnum ({e_shnum})"));
    }

    let read_sec_header = |idx: usize| -> Result<(usize, u32, usize, usize), String> {
        let base = e_shoff + idx * e_shentsize;
        let sh_name = read_u32_le(bytes, base).ok_or_else(|| "truncated sh_name".to_string())? as usize;
        let sh_type = read_u32_le(bytes, base + 4).ok_or_else(|| "truncated sh_type".to_string())?;
        let sh_offset = read_u64_le(bytes, base + 24).ok_or_else(|| "truncated sh_offset".to_string())? as usize;
        let sh_size = read_u64_le(bytes, base + 32).ok_or_else(|| "truncated sh_size".to_string())? as usize;
        Ok((sh_name, sh_type, sh_offset, sh_size))
    };

    let read_sec_slice = |idx: usize, sh_offset: usize, sh_size: usize| -> Result<&[u8], String> {
        let end = sh_offset.checked_add(sh_size).ok_or_else(|| format!("ELF64 section[{idx}] offset+size overflow"))?;
        if end > bytes.len() {
            return Err(format!("ELF64 section[{idx}] [{sh_offset}, {end}) exceeds file size {}", bytes.len()));
        }
        Ok(&bytes[sh_offset..end])
    };

    let (_, shstr_type, shstr_off, shstr_size) = read_sec_header(e_shstrndx)?;
    if shstr_type == SHT_NOBITS {
        return Err("ELF64 section header string table has type SHT_NOBITS".to_string());
    }
    let shstrtab = read_sec_slice(e_shstrndx, shstr_off, shstr_size)?;

    let mut kernels = BTreeMap::new();
    for idx in 0..e_shnum {
        let (sh_name, sh_type, sh_off, sh_size) = read_sec_header(idx)?;
        if sh_type == SHT_NOBITS {
            continue;
        }
        let Some(name) = read_cstr(shstrtab, sh_name) else {
            continue;
        };
        let Some(entry) = name.strip_prefix(".nv.info.") else {
            continue;
        };
        if entry.is_empty() {
            continue;
        }
        let sec = read_sec_slice(idx, sh_off, sh_size)?;
        let parsed = parse_nv_info_section(entry, sec)?;
        kernels.insert(entry.to_string(), parsed);
    }

    Ok(CubinAbiInfo { kernels })
}

fn parse_nv_info_section(entry: &str, sec: &[u8]) -> Result<CubinKernelAbi, String> {
    let mut param_cbank_offset = None;
    let mut param_cbank_size = None;
    let mut params = Vec::new();
    let mut pos = 0usize;

    while pos + 4 <= sec.len() {
        let fmt = sec[pos];
        let attr = sec[pos + 1];
        let val16 = read_u16_le(sec, pos + 2).unwrap_or(0);
        match fmt {
            EIFMT_NVAL | EIFMT_BVAL | EIFMT_HVAL => {
                pos += 4;
            }
            EIFMT_SVAL => {
                let len = val16 as usize;
                let payload_start = pos + 4;
                let payload_end = payload_start
                    .checked_add(len)
                    .ok_or_else(|| format!(".nv.info.{entry}: SVAL length overflow at offset {pos}"))?;
                if payload_end > sec.len() {
                    return Err(format!(
                        ".nv.info.{entry}: SVAL attribute {attr:#04x} at offset {pos} declares {len} B exceeding section size {}",
                        sec.len()
                    ));
                }
                let payload = &sec[payload_start..payload_end];
                if attr == EIATTR_PARAM_CBANK && payload.len() >= 8 {
                    param_cbank_offset = read_u16_le(payload, 4);
                    param_cbank_size = read_u16_le(payload, 6);
                } else if attr == EIATTR_KPARAM_INFO && payload.len() >= 12 {
                    let ordinal = read_u16_le(payload, 4).unwrap_or(0);
                    let offset = read_u16_le(payload, 6).unwrap_or(0);
                    let size_and_flags = read_u32_le(payload, 8).unwrap_or(0);
                    let size_bytes = (size_and_flags >> 18) & 0x3FFF;
                    params.push(CubinKernelParam { ordinal, offset, size_bytes });
                }
                let padded = (len + 3) & !3;
                pos = payload_start.saturating_add(padded);
            }
            other => {
                return Err(format!(
                    ".nv.info.{entry}: unknown EIFMT format byte {other:#04x} (attr={attr:#04x}) at offset {pos}"
                ));
            }
        }
    }

    params.sort_by_key(|p| (p.ordinal, p.offset));
    Ok(CubinKernelAbi { entry: entry.to_string(), param_cbank_offset, param_cbank_size, params })
}

/// Computes expected CUDA natural-aligned parameter offsets `(offset, size, is_aggregate)`
/// (used for fallback offset reporting when a parameter is missing from the binary).
fn expected_param_offsets(param_descs: &[AbiParamDesc]) -> Vec<(u32, u32, bool)> {
    let mut out = Vec::with_capacity(param_descs.len());
    let mut off = 0u32;
    for desc in param_descs {
        let sz = u32::try_from(desc.size_bytes).unwrap_or(u32::MAX);
        if !desc.is_aggregate {
            off = align_u32(off, scalar_param_align(sz));
        }
        out.push((off, sz, desc.is_aggregate));
        off = off.saturating_add(sz);
    }
    out
}

fn scalar_param_align(sz: u32) -> u32 {
    match sz {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => 8,
    }
}

fn align_u32(off: u32, align: u32) -> u32 {
    if align <= 1 {
        return off;
    }
    let rem = off % align;
    if rem == 0 {
        off
    } else {
        off.saturating_add(align - rem)
    }
}

/// Verifies every manifest `ModuleLaunch` targeting `.cubin` module `mname` against the
/// offline ELF64 `.nv.info.<entry>` metadata in `path`, appending structured [`AbiMismatch`]
/// entries and Rule 8 errors into `report`.
pub fn verify_cubin_module_abi(
    manifest: &Manifest,
    mname: &str,
    path: &Path,
    loc: &str,
    strict: bool,
    report: &mut VerifyReport,
) {
    let Some(mspec) = manifest.modules.get(mname) else {
        return;
    };
    if mspec.target != ModuleTarget::Cubin {
        return;
    }

    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            if strict {
                report.push("E08_CUBIN_IO", loc, format!("failed to read `{}` for ABI check: {e}", path.display()));
            }
            return;
        }
    };

    if !strict && !has_elf64_section_table(&bytes) {
        return;
    }

    let info = match parse_cubin_abi_bytes(&bytes) {
        Ok(i) => i,
        Err(e) => {
            report.push(
                "E08_CUBIN_ELF",
                loc,
                format!("failed to parse ELF64 `.nv.info` metadata in `{}`: {e}", path.display()),
            );
            return;
        }
    };

    for (op_name, op) in &manifest.ops {
        for launch in &op.implementation.launches {
            let Launch::Module(ml) = launch else { continue };
            if ml.module != mname {
                continue;
            }
            let Some(kabi) = info.kernels.get(&ml.entry) else {
                report.push(
                    "E08_CUBIN_ENTRY_MISSING",
                    loc,
                    format!(
                        "op `{op_name}` references CUDA kernel entry `{}` not found in `.nv.info.*` of `{}`",
                        ml.entry,
                        path.display()
                    ),
                );
                continue;
            };

            let expected_descs = abi_param_descriptors(launch, op);
            let expected_layout = expected_param_offsets(&expected_descs);
            let mut op_mismatch = false;

            let mut by_ordinal: BTreeMap<u16, CubinKernelParam> = BTreeMap::new();
            for &p in &kabi.params {
                if by_ordinal.insert(p.ordinal, p).is_some() {
                    op_mismatch = true;
                    report.push(
                        "E08_CUBIN_ABI_MISMATCH",
                        loc,
                        format!(
                            "op `{op_name}` ({mname}::{}) duplicate EIATTR_KPARAM_INFO ordinal {} in `{}`",
                            ml.entry,
                            p.ordinal,
                            path.display()
                        ),
                    );
                }
            }

            let mut prev_end = 0u32;
            for (pidx, &(fallback_off, exp_sz, is_aggregate)) in expected_layout.iter().enumerate() {
                let ord = u16::try_from(pidx).ok();
                match ord.and_then(|o| by_ordinal.get(&o).copied()) {
                    Some(p) => {
                        let exp_off =
                            if !is_aggregate { align_u32(prev_end, scalar_param_align(exp_sz)) } else { prev_end };
                        let size_mismatch = p.size_bytes != exp_sz;
                        // Standard scalar/pointer params follow exact natural alignment from `prev_end`;
                        // `bytes<N>` aggregate structs may carry struct-specific alignment (e.g. 1/2/4/8/16 B,
                        // even when `N <= 8`) so require non-overlapping `p.offset >= prev_end`.
                        let offset_mismatch =
                            if !is_aggregate { u32::from(p.offset) != exp_off } else { u32::from(p.offset) < prev_end };
                        if size_mismatch || offset_mismatch {
                            op_mismatch = true;
                            report.push_abi_mismatch(AbiMismatch {
                                op: op_name.clone(),
                                param_idx: pidx,
                                manifest_bytes: exp_sz,
                                binary_bytes: p.size_bytes,
                                offset: u32::from(p.offset),
                            });
                            report.push(
                                "E08_CUBIN_ABI_MISMATCH",
                                loc,
                                format!(
                                    "op `{op_name}` ({mname}::{}) param[{pidx}] ABI mismatch in `{}`: manifest expects {exp_sz} B at offset {exp_off}, cubin has {} B at offset {}",
                                    ml.entry,
                                    path.display(),
                                    p.size_bytes,
                                    p.offset
                                ),
                            );
                        }
                        prev_end = u32::from(p.offset).saturating_add(p.size_bytes);
                    }
                    None => {
                        op_mismatch = true;
                        report.push_abi_mismatch(AbiMismatch {
                            op: op_name.clone(),
                            param_idx: pidx,
                            manifest_bytes: exp_sz,
                            binary_bytes: 0,
                            offset: fallback_off,
                        });
                        report.push(
                            "E08_CUBIN_ABI_MISMATCH",
                            loc,
                            format!(
                                "op `{op_name}` ({mname}::{}) param count/ordinal mismatch in `{}`: manifest has {} params, cubin is missing ordinal {pidx} ({exp_sz} B)",
                                ml.entry,
                                path.display(),
                                expected_layout.len()
                            ),
                        );
                    }
                }
            }

            for (&ord, &p) in &by_ordinal {
                let pidx = usize::from(ord);
                if pidx >= expected_layout.len() {
                    op_mismatch = true;
                    report.push_abi_mismatch(AbiMismatch {
                        op: op_name.clone(),
                        param_idx: pidx,
                        manifest_bytes: 0,
                        binary_bytes: p.size_bytes,
                        offset: u32::from(p.offset),
                    });
                    report.push(
                        "E08_CUBIN_ABI_MISMATCH",
                        loc,
                        format!(
                            "op `{op_name}` ({mname}::{}) param count/ordinal mismatch in `{}`: manifest has {} params, cubin has extra ordinal {pidx} of {} B at offset {}",
                            ml.entry,
                            path.display(),
                            expected_layout.len(),
                            p.size_bytes,
                            p.offset
                        ),
                    );
                }
            }

            if !op_mismatch {
                if let Some(cbank_sz) = kabi.param_cbank_size {
                    let needed =
                        kabi.params.iter().map(|p| u32::from(p.offset).saturating_add(p.size_bytes)).max().unwrap_or(0);
                    if needed > u32::from(cbank_sz) {
                        report.push(
                            "E08_CUBIN_ABI_MISMATCH",
                            loc,
                            format!(
                                "op `{op_name}` ({mname}::{}) param end ({needed} B) exceeds EIATTR_PARAM_CBANK size ({cbank_sz} B) in `{}`",
                                ml.entry,
                                path.display()
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Builds a minimal valid ELF64 `.cubin` byte image containing `.shstrtab` and one `.nv.info.<entry>`
/// section per `(entry, params)` tuple (used by offline unit tests).
#[cfg(test)]
pub(crate) fn build_synthetic_cubin_elf(kernels: &[(&str, &[(u16, u16, u32)])]) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let mut sec_name_offs = Vec::new();
    let shstrtab_name_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    let mut info_sections: Vec<Vec<u8>> = Vec::new();
    for (entry, params) in kernels {
        let name_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(format!(".nv.info.{entry}\0").as_bytes());
        sec_name_offs.push(name_off);

        let mut sec = Vec::new();
        let total_cbank = params.iter().map(|&(_, off, sz)| u32::from(off) + sz).max().unwrap_or(0) as u16;
        // EIATTR_PARAM_CBANK (fmt=0x04, attr=0x0a, len=8)
        sec.extend_from_slice(&[EIFMT_SVAL, EIATTR_PARAM_CBANK]);
        sec.extend_from_slice(&8u16.to_le_bytes());
        sec.extend_from_slice(&0u32.to_le_bytes());
        sec.extend_from_slice(&352u16.to_le_bytes());
        sec.extend_from_slice(&total_cbank.to_le_bytes());

        // Emit EIATTR_KPARAM_INFO in reverse ordinal order just like nvcc/ptxas.
        for &(ordinal, offset, size_bytes) in params.iter().rev() {
            sec.extend_from_slice(&[EIFMT_SVAL, EIATTR_KPARAM_INFO]);
            sec.extend_from_slice(&12u16.to_le_bytes());
            sec.extend_from_slice(&0u32.to_le_bytes());
            sec.extend_from_slice(&ordinal.to_le_bytes());
            sec.extend_from_slice(&offset.to_le_bytes());
            let sf = (size_bytes << 18) | 0x0001_f000;
            sec.extend_from_slice(&sf.to_le_bytes());
        }
        info_sections.push(sec);
    }

    // Layout: [64B ELF header][.shstrtab][info sections...][pad to 8][section headers]
    let mut out = vec![0u8; 64];
    let shstr_off = out.len() as u64;
    out.extend_from_slice(&shstrtab);
    while out.len() % 8 != 0 {
        out.push(0);
    }

    let mut info_bounds = Vec::new();
    for sec in &info_sections {
        let off = out.len() as u64;
        out.extend_from_slice(sec);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        info_bounds.push((off, sec.len() as u64));
    }

    let e_shoff = out.len() as u64;
    let e_shnum = (2 + info_sections.len()) as u16;
    let e_shstrndx = 1u16;

    // Section 0: NULL
    out.extend_from_slice(&[0u8; 64]);
    // Section 1: .shstrtab
    let mut sh = [0u8; 64];
    sh[0..4].copy_from_slice(&shstrtab_name_off.to_le_bytes());
    sh[4..8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB
    sh[24..32].copy_from_slice(&shstr_off.to_le_bytes());
    sh[32..40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());
    out.extend_from_slice(&sh);

    // Sections 2..: .nv.info.<entry>
    for (i, &(off, sz)) in info_bounds.iter().enumerate() {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&sec_name_offs[i].to_le_bytes());
        sh[4..8].copy_from_slice(&0x7000_0000u32.to_le_bytes()); // SHT_CUDA_INFO
        sh[24..32].copy_from_slice(&off.to_le_bytes());
        sh[32..40].copy_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sh);
    }

    // Fill ELF64 header
    out[0..4].copy_from_slice(ELF_MAGIC);
    out[4] = ELFCLASS64;
    out[5] = ELFDATA2LSB;
    out[6] = 1; // EV_CURRENT
    out[40..48].copy_from_slice(&e_shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&e_shnum.to_le_bytes());
    out[62..64].copy_from_slice(&e_shstrndx.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_hex;
    use crate::{verify, verify_artifacts_with_options, ArtifactCheckOptions, Manifest};

    #[test]
    fn parses_synthetic_cubin_nv_info_and_detects_param_mismatches() {
        let elf = build_synthetic_cubin_elf(&[("my_kernel", &[(0, 0, 8), (1, 8, 8), (2, 16, 4), (3, 24, 8)])]);
        let parsed = parse_cubin_abi_bytes(&elf).expect("parse synthetic cubin");
        let k = parsed.kernels.get("my_kernel").expect("kernel entry present");
        assert_eq!(k.param_cbank_size, Some(32));
        assert_eq!(k.params.len(), 4);
        assert_eq!(k.params[0], CubinKernelParam { ordinal: 0, offset: 0, size_bytes: 8 });
        assert_eq!(k.params[2], CubinKernelParam { ordinal: 2, offset: 16, size_bytes: 4 });
        assert_eq!(k.params[3], CubinKernelParam { ordinal: 3, offset: 24, size_bytes: 8 });

        // Test manifest expecting param[3] to be u32 (4 B) at offset 20 while cubin has 8 B at offset 24!
        let dir = std::env::temp_dir().join(format!("kaze-edge-cubin-abi-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good_elf = build_synthetic_cubin_elf(&[("my_kernel", &[(0, 0, 8), (1, 8, 8), (2, 16, 4), (3, 20, 4)])]);
        let bad_arch_elf = build_synthetic_cubin_elf(&[("my_kernel", &[(0, 0, 8), (1, 8, 8), (2, 16, 4), (3, 24, 8)])]);
        std::fs::write(dir.join("k.cubin"), &good_elf).unwrap();
        std::fs::write(dir.join("k_sm90.cubin"), &bad_arch_elf).unwrap();

        let good_sha = sha256_hex(&good_elf);
        let bad_sha = sha256_hex(&bad_arch_elf);
        let json = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "cubin-abi-test",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{
                "a": {{ "arena": "vram", "dtype": "f32", "shape": [16], "kind": "input" }},
                "b": {{ "arena": "vram", "dtype": "f32", "shape": [16], "kind": "output" }}
              }},
              "modules": {{
                "m": {{
                  "target": "cubin",
                  "source": "k.cubin",
                  "sha256": "{good_sha}",
                  "arch_sources": {{
                    "sm_90": {{ "source": "k_sm90.cubin", "sha256": "{bad_sha}" }}
                  }}
                }}
              }},
              "ops": {{
                "my_op": {{
                  "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32"],
                  "impl": {{ "launches": [{{ "module": "m", "entry": "my_kernel", "grid": [1,1,1], "block": [32,1,1] }}] }}
                }}
              }},
              "programs": {{
                "p": {{ "calls": [{{ "op": "my_op", "args": [{{ "buf": "a" }}, {{ "buf": "b" }}, {{ "u32": 1 }}, {{ "u32": 2 }}] }}] }}
              }}
            }}"#
        );
        let m = Manifest::from_json_str(&json).unwrap();
        let verified = verify(&m, None).unwrap();

        // Check that `arch_sources.sm_90` is inspected AND emits a structured `AbiMismatch`!
        let hook_calls = std::cell::RefCell::new(Vec::<String>::new());
        let hook = |_mname: &str, _mspec: &crate::ModuleSpec, path: &Path| -> Result<(), String> {
            hook_calls.borrow_mut().push(path.file_name().unwrap().to_string_lossy().into_owned());
            Ok(())
        };
        let err = verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions {
                kernels_dir: Some(&dir),
                check_abi: true,
                module_abi_hook: Some(&hook),
                ..Default::default()
            },
        )
        .unwrap_err();

        let called = hook_calls.borrow();
        assert!(called.contains(&"k.cubin".to_string()), "primary source must invoke hook");
        assert!(called.contains(&"k_sm90.cubin".to_string()), "arch_sources must invoke hook");
        assert_eq!(err.abi_mismatches.len(), 1);
        assert_eq!(
            err.abi_mismatches[0],
            AbiMismatch { op: "my_op".to_string(), param_idx: 3, manifest_bytes: 4, binary_bytes: 8, offset: 24 }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn handles_sht_nobits_small_bytes_aggregate_and_sparse_ordinals() {
        // 1. ELF64 containing a SHT_NOBITS section whose sh_offset + sh_size > file.len() must parse cleanly.
        let mut elf = build_synthetic_cubin_elf(&[("k_pack", &[(0, 0, 4), (1, 4, 8)])]);
        let e_shoff = read_u64_le(&elf, 40).unwrap() as usize;
        let e_shnum = read_u16_le(&elf, 60).unwrap();
        let mut nobits_sh = [0u8; 64];
        nobits_sh[4..8].copy_from_slice(&SHT_NOBITS.to_le_bytes());
        nobits_sh[24..32].copy_from_slice(&(elf.len() as u64).to_le_bytes());
        nobits_sh[32..40].copy_from_slice(&(1024 * 1024u64).to_le_bytes()); // exceeds file size!
                                                                            // Append section header immediately after existing SHT (e_shoff is at the end of `build_synthetic_cubin_elf`).
        assert_eq!(e_shoff + usize::from(e_shnum) * 64, elf.len());
        elf.extend_from_slice(&nobits_sh);
        elf[60..62].copy_from_slice(&(e_shnum + 1).to_le_bytes());

        let parsed = parse_cubin_abi_bytes(&elf).expect("SHT_NOBITS exceeding file len must not fail");
        assert!(parsed.kernels.contains_key("k_pack"));

        // 2. Small aggregate `bytes<8>` placed at 4-byte aligned offset 4 (after a u32) must pass!
        let dir = std::env::temp_dir().join(format!("kaze-edge-cubin-nobits-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("k.cubin"), &elf).unwrap();
        let sha = sha256_hex(&elf);
        let json = format!(
            r#"{{
              "schema_version": "edge-1",
              "model": "cubin-pack8-test",
              "arenas": {{ "vram": {{ "tier": "vram_static" }} }},
              "buffers": {{ "a": {{ "arena": "vram", "dtype": "f32", "shape": [4], "kind": "input" }} }},
              "modules": {{ "m": {{ "target": "cubin", "source": "k.cubin", "sha256": "{sha}" }} }},
              "ops": {{
                "my_op": {{
                  "params": ["in buffer<f32>@vram", "u32"],
                  "impl": {{
                    "launches": [{{
                      "module": "m",
                      "entry": "k_pack",
                      "params": ["u32", "bytes<8>"],
                      "grid": [1,1,1],
                      "block": [32,1,1],
                      "args": [
                        {{ "param": 1 }},
                        {{ "pack": {{ "size": 8, "fields": [{{ "at": 0, "u32": 1 }}, {{ "at": 4, "u32": 2 }}] }} }}
                      ]
                    }}]
                  }}
                }}
              }},
              "programs": {{ "p": {{ "calls": [{{ "op": "my_op", "args": [{{ "buf": "a" }}, {{ "u32": 7 }}] }}] }} }}
            }}"#
        );
        let m = Manifest::from_json_str(&json).unwrap();
        let verified = verify(&m, None).unwrap();
        verify_artifacts_with_options(
            &verified,
            &ArtifactCheckOptions { kernels_dir: Some(&dir), check_abi: true, ..Default::default() },
        )
        .expect("4-byte aligned bytes<8> aggregate struct must pass cubin ABI check");

        // 3. Sparse ordinal (missing ordinal 0, having ordinal 1 and 2) must be rejected by ordinal lookup!
        let sparse_elf = build_synthetic_cubin_elf(&[("k_pack", &[(1, 0, 4), (2, 4, 8)])]);
        std::fs::write(dir.join("k.cubin"), &sparse_elf).unwrap();
        let mut m_sparse = m.clone();
        m_sparse.modules.get_mut("m").unwrap().sha256 = sha256_hex(&sparse_elf);
        let v_sparse = verify(&m_sparse, None).unwrap();
        let err_sparse = verify_artifacts_with_options(
            &v_sparse,
            &ArtifactCheckOptions { kernels_dir: Some(&dir), check_abi: true, ..Default::default() },
        )
        .expect_err("sparse ordinals must fail closed");
        assert!(err_sparse.has_code("E08_CUBIN_ABI_MISMATCH"), "got: {err_sparse}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
