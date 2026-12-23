//! Zero-dependency pure-Rust Apache Parquet v1 writer & reader (`PAR1`, PLAIN uncompressed
//! `DATA_PAGE`, Thrift Compact Protocol `PageHeader` + `FileMetaData` + `key_value_metadata`).
//!
//! Writes atomically via `<path>.part` -> `std::fs::rename` so readers never observe partial files.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
const MAX_THRIFT_DEPTH: usize = 32;

// Thrift Compact Protocol wire types
const CT_STOP: u8 = 0;
const CT_TRUE: u8 = 1;
const CT_FALSE: u8 = 2;
const CT_I8: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_DOUBLE: u8 = 7;
const CT_BINARY: u8 = 8;
const CT_LIST: u8 = 9;
const CT_SET: u8 = 10;
const CT_MAP: u8 = 11;
const CT_STRUCT: u8 = 12;

// Parquet physical types
const PT_BOOLEAN: i32 = 0;
const PT_INT32: i32 = 1;
const PT_INT64: i32 = 2;
const PT_FLOAT: i32 = 4;
const PT_BYTE_ARRAY: i32 = 6;

const REP_REQUIRED: i32 = 0;
const CONVERTED_UTF8: i32 = 0;
const CODEC_UNCOMPRESSED: i32 = 0;
const ENC_PLAIN: i32 = 0;
const ENC_RLE: i32 = 3;
const PAGE_DATA_V1: i32 = 0;

/// Metadata persisted in Parquet `key_value_metadata`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceFileMetadata {
    pub model: String,
    pub manifest_sha256: String,
    pub version: String,
    pub clock_offset_ns: i64,
    pub extra: BTreeMap<String, String>,
}

impl TraceFileMetadata {
    fn to_kv_pairs(&self) -> Vec<(String, String)> {
        let mut pairs = vec![
            ("model".to_string(), self.model.clone()),
            ("manifest_sha256".to_string(), self.manifest_sha256.clone()),
            ("version".to_string(), self.version.clone()),
            ("clock_offset_ns".to_string(), self.clock_offset_ns.to_string()),
        ];
        for (k, v) in &self.extra {
            if !matches!(k.as_str(), "model" | "manifest_sha256" | "version" | "clock_offset_ns") {
                pairs.push((k.clone(), v.clone()));
            }
        }
        pairs
    }

    fn from_kv_map(mut map: BTreeMap<String, String>) -> Self {
        let model = map.remove("model").unwrap_or_default();
        let manifest_sha256 = map.remove("manifest_sha256").unwrap_or_default();
        let version = map.remove("version").unwrap_or_default();
        let clock_offset_ns = map.remove("clock_offset_ns").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
        Self { model, manifest_sha256, version, clock_offset_ns, extra: map }
    }
}

/// Decoded step row from `<dir>/date=YYYY-MM-DD/rank=0/HHMMSS.steps.parquet`.
///
/// Shares `kaze-core`'s 8 core columns (`seq`, `program`, `shape`, `vars`, `kv`, `graph`,
/// `start_ns`, `end_ns`). Edge adds optional acceptance, residency and transfer counters.
/// Older files can contain just the integer batch mean (`accept_len`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepRecord {
    pub seq: i64,
    pub program: String,
    pub shape: String,
    pub vars: String,
    pub kv: i64,
    pub graph: bool,
    pub start_ns: i64,
    pub end_ns: i64,
    pub accept_len: i32,
    /// Sum for the whole verification batch. Zero means no exact measurement.
    pub accepted_total: i64,
    /// Comma-separated accepted counts in sequence order. Empty if unavailable.
    pub accept_lengths: String,
    pub vmm_kv_mib: f32,
    pub vmm_expert_mib: f32,
    pub expert_cache_hit_permille: i32,
    pub pcie_h2d_bytes: i64,
    pub nvme_read_bytes: i64,
}

/// Decoded span row from optional `--trace-spans` (`HHMMSS.spans.parquet`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanRecord {
    pub seq: i64,
    pub engine: String,
    pub name: String,
    pub start_ns: i64,
    pub end_ns: i64,
    pub bytes: i64,
    pub count: i64,
}

enum ColumnData {
    Bool(Vec<bool>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    Utf8(Vec<String>),
}

impl ColumnData {
    fn physical_type(&self) -> i32 {
        match self {
            ColumnData::Bool(_) => PT_BOOLEAN,
            ColumnData::I32(_) => PT_INT32,
            ColumnData::I64(_) => PT_INT64,
            ColumnData::F32(_) => PT_FLOAT,
            ColumnData::Utf8(_) => PT_BYTE_ARRAY,
        }
    }

    fn is_utf8(&self) -> bool {
        matches!(self, ColumnData::Utf8(_))
    }

    fn len(&self) -> usize {
        match self {
            ColumnData::Bool(v) => v.len(),
            ColumnData::I32(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::F32(v) => v.len(),
            ColumnData::Utf8(v) => v.len(),
        }
    }

    fn encode_plain(&self) -> Vec<u8> {
        match self {
            ColumnData::Bool(vals) => {
                let mut out = vec![0u8; vals.len().div_ceil(8)];
                for (i, &b) in vals.iter().enumerate() {
                    if b {
                        out[i / 8] |= 1u8 << (i % 8);
                    }
                }
                out
            }
            ColumnData::I32(vals) => {
                let mut out = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            ColumnData::I64(vals) => {
                let mut out = Vec::with_capacity(vals.len() * 8);
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            ColumnData::F32(vals) => {
                let mut out = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            ColumnData::Utf8(vals) => {
                let cap: usize = vals.iter().map(|s| 4 + s.len()).sum();
                let mut out = Vec::with_capacity(cap);
                for s in vals {
                    let b = s.as_bytes();
                    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    out.extend_from_slice(b);
                }
                out
            }
        }
    }
}

struct ColumnSpec {
    name: &'static str,
    data: ColumnData,
}

// ---------------------------------------------------------------------------
// Thrift Compact Protocol Encoder
// ---------------------------------------------------------------------------

struct CompactWriter {
    buf: Vec<u8>,
}

impl CompactWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn write_varint(&mut self, mut n: u64) {
        loop {
            if (n & !0x7f) == 0 {
                self.buf.push(n as u8);
                break;
            }
            self.buf.push(((n & 0x7f) as u8) | 0x80);
            n >>= 7;
        }
    }

    fn write_zigzag_i16(&mut self, v: i16) {
        let z = ((v << 1) ^ (v >> 15)) as u16;
        self.write_varint(u64::from(z));
    }

    fn write_zigzag_i32(&mut self, v: i32) {
        let z = ((v << 1) ^ (v >> 31)) as u32;
        self.write_varint(u64::from(z));
    }

    fn write_zigzag_i64(&mut self, v: i64) {
        let z = ((v << 1) ^ (v >> 63)) as u64;
        self.write_varint(z);
    }

    fn write_field_header(&mut self, last_id: &mut i16, field_id: i16, compact_type: u8) {
        let delta = field_id - *last_id;
        if delta > 0 && delta <= 15 {
            self.buf.push(((delta as u8) << 4) | (compact_type & 0x0f));
        } else {
            self.buf.push(compact_type & 0x0f);
            self.write_zigzag_i16(field_id);
        }
        *last_id = field_id;
    }

    fn write_stop(&mut self) {
        self.buf.push(CT_STOP);
    }

    fn write_i32_field(&mut self, last_id: &mut i16, field_id: i16, v: i32) {
        self.write_field_header(last_id, field_id, CT_I32);
        self.write_zigzag_i32(v);
    }

    fn write_i64_field(&mut self, last_id: &mut i16, field_id: i16, v: i64) {
        self.write_field_header(last_id, field_id, CT_I64);
        self.write_zigzag_i64(v);
    }

    fn write_str(&mut self, s: &str) {
        let b = s.as_bytes();
        self.write_varint(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    fn write_str_field(&mut self, last_id: &mut i16, field_id: i16, s: &str) {
        self.write_field_header(last_id, field_id, CT_BINARY);
        self.write_str(s);
    }

    fn write_list_header(&mut self, elem_type: u8, len: usize) {
        if len < 15 {
            self.buf.push(((len as u8) << 4) | (elem_type & 0x0f));
        } else {
            self.buf.push(0xf0 | (elem_type & 0x0f));
            self.write_varint(len as u64);
        }
    }
}

fn encode_data_page_header(num_values: usize, payload_len: usize) -> Result<Vec<u8>, String> {
    let payload_i32 =
        i32::try_from(payload_len).map_err(|_| format!("Parquet page payload length {payload_len} exceeds i32"))?;
    let values_i32 =
        i32::try_from(num_values).map_err(|_| format!("Parquet page num_values {num_values} exceeds i32"))?;
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    w.write_i32_field(&mut last, 1, PAGE_DATA_V1);
    w.write_i32_field(&mut last, 2, payload_i32);
    w.write_i32_field(&mut last, 3, payload_i32);
    // field 5: DataPageHeader struct
    w.write_field_header(&mut last, 5, CT_STRUCT);
    let mut dlast = 0i16;
    w.write_i32_field(&mut dlast, 1, values_i32);
    w.write_i32_field(&mut dlast, 2, ENC_PLAIN);
    w.write_i32_field(&mut dlast, 3, ENC_RLE);
    w.write_i32_field(&mut dlast, 4, ENC_RLE);
    w.write_stop();
    w.write_stop();
    Ok(w.buf)
}

struct WrittenColumnMeta {
    name: &'static str,
    physical_type: i32,
    is_utf8: bool,
    num_values: i64,
    data_page_offset: i64,
    total_size: i64,
}

fn encode_file_metadata(num_rows: i64, cols: &[WrittenColumnMeta], meta: &TraceFileMetadata) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;

    // 1: version = 1
    w.write_i32_field(&mut last, 1, 1);

    // 2: schema (root + leaf columns)
    w.write_field_header(&mut last, 2, CT_LIST);
    w.write_list_header(CT_STRUCT, 1 + cols.len());
    {
        let mut slast = 0i16;
        w.write_str_field(&mut slast, 4, "schema");
        w.write_i32_field(&mut slast, 5, cols.len() as i32);
        w.write_stop();
    }
    for c in cols {
        let mut slast = 0i16;
        w.write_i32_field(&mut slast, 1, c.physical_type);
        w.write_i32_field(&mut slast, 3, REP_REQUIRED);
        w.write_str_field(&mut slast, 4, c.name);
        if c.is_utf8 {
            w.write_i32_field(&mut slast, 6, CONVERTED_UTF8);
        }
        w.write_stop();
    }

    // 3: num_rows
    w.write_i64_field(&mut last, 3, num_rows);

    // 4: row_groups (0 row groups for empty files per Apache Parquet spec; 1 row group when num_rows > 0)
    let total_byte_size: i64 = cols.iter().map(|c| c.total_size).sum();
    w.write_field_header(&mut last, 4, CT_LIST);
    if num_rows == 0 {
        w.write_list_header(CT_STRUCT, 0);
    } else {
        w.write_list_header(CT_STRUCT, 1);
        {
            let mut rglast = 0i16;
            // 1: columns
            w.write_field_header(&mut rglast, 1, CT_LIST);
            w.write_list_header(CT_STRUCT, cols.len());
            for c in cols {
                let mut cclast = 0i16;
                // 2: file_offset
                w.write_i64_field(&mut cclast, 2, c.data_page_offset);
                // 3: meta_data (ColumnMetaData)
                w.write_field_header(&mut cclast, 3, CT_STRUCT);
                {
                    let mut mlast = 0i16;
                    w.write_i32_field(&mut mlast, 1, c.physical_type);
                    // 2: encodings = [PLAIN]
                    w.write_field_header(&mut mlast, 2, CT_LIST);
                    w.write_list_header(CT_I32, 1);
                    w.write_zigzag_i32(ENC_PLAIN);
                    // 3: path_in_schema = [c.name]
                    w.write_field_header(&mut mlast, 3, CT_LIST);
                    w.write_list_header(CT_BINARY, 1);
                    w.write_str(c.name);
                    // 4: codec = UNCOMPRESSED
                    w.write_i32_field(&mut mlast, 4, CODEC_UNCOMPRESSED);
                    // 5: num_values
                    w.write_i64_field(&mut mlast, 5, c.num_values);
                    // 6: total_uncompressed_size
                    w.write_i64_field(&mut mlast, 6, c.total_size);
                    // 7: total_compressed_size
                    w.write_i64_field(&mut mlast, 7, c.total_size);
                    // 9: data_page_offset
                    w.write_i64_field(&mut mlast, 9, c.data_page_offset);
                    w.write_stop();
                }
                w.write_stop();
            }
            // 2: total_byte_size
            w.write_i64_field(&mut rglast, 2, total_byte_size);
            // 3: num_rows
            w.write_i64_field(&mut rglast, 3, num_rows);
            w.write_stop();
        }
    }

    // 5: key_value_metadata
    let kvs = meta.to_kv_pairs();
    if !kvs.is_empty() {
        w.write_field_header(&mut last, 5, CT_LIST);
        w.write_list_header(CT_STRUCT, kvs.len());
        for (k, v) in &kvs {
            let mut kvlast = 0i16;
            w.write_str_field(&mut kvlast, 1, k);
            w.write_str_field(&mut kvlast, 2, v);
            w.write_stop();
        }
    }

    // 6: created_by
    w.write_str_field(&mut last, 6, "kaze-edge-trace");
    w.write_stop();
    w.buf
}

fn part_path_for(path: &Path) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn write_columns_atomic(
    path: &Path,
    num_rows: usize,
    cols: &[ColumnSpec],
    meta: &TraceFileMetadata,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create trace dir `{}`: {e}", parent.display()))?;
        }
    }
    let part_path = part_path_for(path);
    let write_res = (|| -> Result<(), String> {
        {
            let file = File::create(&part_path).map_err(|e| format!("create `{}`: {e}", part_path.display()))?;
            let mut w = BufWriter::new(file);
            w.write_all(PARQUET_MAGIC).map_err(|e| format!("write magic: {e}"))?;
            let mut offset: u64 = 4;

            let mut written_meta = Vec::with_capacity(cols.len());
            for col in cols {
                if num_rows == 0 {
                    written_meta.push(WrittenColumnMeta {
                        name: col.name,
                        physical_type: col.data.physical_type(),
                        is_utf8: col.data.is_utf8(),
                        num_values: 0,
                        data_page_offset: offset as i64,
                        total_size: 0,
                    });
                    continue;
                }
                let payload = col.data.encode_plain();
                let page_hdr = encode_data_page_header(col.data.len(), payload.len())?;
                let data_page_offset = offset as i64;
                w.write_all(&page_hdr).map_err(|e| format!("write page header `{}`: {e}", col.name))?;
                w.write_all(&payload).map_err(|e| format!("write page payload `{}`: {e}", col.name))?;
                let total_size = (page_hdr.len() + payload.len()) as u64;
                offset += total_size;
                written_meta.push(WrittenColumnMeta {
                    name: col.name,
                    physical_type: col.data.physical_type(),
                    is_utf8: col.data.is_utf8(),
                    num_values: col.data.len() as i64,
                    data_page_offset,
                    total_size: total_size as i64,
                });
            }

            let footer = encode_file_metadata(num_rows as i64, &written_meta, meta);
            let footer_len = u32::try_from(footer.len()).map_err(|_| "Parquet footer exceeds u32".to_string())?;
            w.write_all(&footer).map_err(|e| format!("write footer: {e}"))?;
            w.write_all(&footer_len.to_le_bytes()).map_err(|e| format!("write footer len: {e}"))?;
            w.write_all(PARQUET_MAGIC).map_err(|e| format!("write trailing magic: {e}"))?;
            w.flush().map_err(|e| format!("flush `{}`: {e}", part_path.display()))?;
            let inner = w.into_inner().map_err(|e| format!("finish `{}`: {e}", part_path.display()))?;
            inner.sync_all().map_err(|e| format!("sync `{}`: {e}", part_path.display()))?;
        }
        std::fs::rename(&part_path, path)
            .map_err(|e| format!("atomic rename `{}` -> `{}`: {e}", part_path.display(), path.display()))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&part_path);
    }
    write_res
}

/// Preserve the original fourteen column positions, then append exact acceptance measurements.
pub fn write_steps_parquet(path: &Path, rows: &[StepRecord], meta: &TraceFileMetadata) -> Result<(), String> {
    let n = rows.len();
    let cols = vec![
        ColumnSpec { name: "seq", data: ColumnData::I64(rows.iter().map(|r| r.seq).collect()) },
        ColumnSpec { name: "program", data: ColumnData::Utf8(rows.iter().map(|r| r.program.clone()).collect()) },
        ColumnSpec { name: "shape", data: ColumnData::Utf8(rows.iter().map(|r| r.shape.clone()).collect()) },
        ColumnSpec { name: "vars", data: ColumnData::Utf8(rows.iter().map(|r| r.vars.clone()).collect()) },
        ColumnSpec { name: "kv", data: ColumnData::I64(rows.iter().map(|r| r.kv).collect()) },
        ColumnSpec { name: "graph", data: ColumnData::Bool(rows.iter().map(|r| r.graph).collect()) },
        ColumnSpec { name: "start_ns", data: ColumnData::I64(rows.iter().map(|r| r.start_ns).collect()) },
        ColumnSpec { name: "end_ns", data: ColumnData::I64(rows.iter().map(|r| r.end_ns).collect()) },
        ColumnSpec { name: "accept_len", data: ColumnData::I32(rows.iter().map(|r| r.accept_len).collect()) },
        ColumnSpec { name: "vmm_kv_mib", data: ColumnData::F32(rows.iter().map(|r| r.vmm_kv_mib).collect()) },
        ColumnSpec { name: "vmm_expert_mib", data: ColumnData::F32(rows.iter().map(|r| r.vmm_expert_mib).collect()) },
        ColumnSpec {
            name: "expert_cache_hit_permille",
            data: ColumnData::I32(rows.iter().map(|r| r.expert_cache_hit_permille).collect()),
        },
        ColumnSpec { name: "pcie_h2d_bytes", data: ColumnData::I64(rows.iter().map(|r| r.pcie_h2d_bytes).collect()) },
        ColumnSpec { name: "nvme_read_bytes", data: ColumnData::I64(rows.iter().map(|r| r.nvme_read_bytes).collect()) },
        ColumnSpec { name: "accepted_total", data: ColumnData::I64(rows.iter().map(|r| r.accepted_total).collect()) },
        ColumnSpec {
            name: "accept_lengths",
            data: ColumnData::Utf8(rows.iter().map(|r| r.accept_lengths.clone()).collect()),
        },
    ];
    write_columns_atomic(path, n, &cols, meta)
}

/// Atomically writes `spans.parquet` (`--trace-spans`) via `.part` rename.
pub fn write_spans_parquet(path: &Path, spans: &[SpanRecord], meta: &TraceFileMetadata) -> Result<(), String> {
    let n = spans.len();
    let cols = vec![
        ColumnSpec { name: "seq", data: ColumnData::I64(spans.iter().map(|s| s.seq).collect()) },
        ColumnSpec { name: "engine", data: ColumnData::Utf8(spans.iter().map(|s| s.engine.clone()).collect()) },
        ColumnSpec { name: "name", data: ColumnData::Utf8(spans.iter().map(|s| s.name.clone()).collect()) },
        ColumnSpec { name: "start_ns", data: ColumnData::I64(spans.iter().map(|s| s.start_ns).collect()) },
        ColumnSpec { name: "end_ns", data: ColumnData::I64(spans.iter().map(|s| s.end_ns).collect()) },
        ColumnSpec { name: "bytes", data: ColumnData::I64(spans.iter().map(|s| s.bytes).collect()) },
        ColumnSpec { name: "count", data: ColumnData::I64(spans.iter().map(|s| s.count).collect()) },
    ];
    write_columns_atomic(path, n, &cols, meta)
}

// ---------------------------------------------------------------------------
// Thrift Compact Protocol Decoder & Parquet v1 Reader
// ---------------------------------------------------------------------------

struct CompactReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CompactReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or_else(|| "unexpected EOF in Thrift Compact stream".to_string())?;
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or_else(|| "Thrift binary length overflow".to_string())?;
        let sl = self.buf.get(self.pos..end).ok_or_else(|| "truncated Thrift binary payload".to_string())?;
        self.pos = end;
        Ok(sl)
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            if shift >= 64 {
                return Err("Thrift varint overflow".to_string());
            }
            let b = self.read_u8()?;
            out |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    fn read_zigzag_i16(&mut self) -> Result<i16, String> {
        let v = self.read_varint()? as u16;
        Ok(((v >> 1) as i16) ^ -((v & 1) as i16))
    }

    fn read_zigzag_i32(&mut self) -> Result<i32, String> {
        let v = self.read_varint()? as u32;
        Ok(((v >> 1) as i32) ^ -((v & 1) as i32))
    }

    fn read_zigzag_i64(&mut self) -> Result<i64, String> {
        let v = self.read_varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.read_varint()?).map_err(|_| "Thrift string length overflow".to_string())?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes).map(|s| s.to_string()).map_err(|e| format!("invalid UTF-8 string: {e}"))
    }

    fn read_field_header(&mut self, last_id: &mut i16) -> Result<Option<(i16, u8)>, String> {
        let b = self.read_u8()?;
        if b == CT_STOP {
            return Ok(None);
        }
        let ftype = b & 0x0f;
        let delta = (b >> 4) & 0x0f;
        let fid = if delta != 0 {
            last_id.checked_add(i16::from(delta)).ok_or_else(|| "Thrift compact field id overflow".to_string())?
        } else {
            self.read_zigzag_i16()?
        };
        *last_id = fid;
        Ok(Some((fid, ftype)))
    }

    fn read_list_header(&mut self) -> Result<(u8, usize), String> {
        let b = self.read_u8()?;
        let etype = b & 0x0f;
        let sz_nibble = (b >> 4) & 0x0f;
        let len = if sz_nibble < 15 {
            usize::from(sz_nibble)
        } else {
            usize::try_from(self.read_varint()?).map_err(|_| "Thrift list length overflow".to_string())?
        };
        if len > self.remaining() {
            return Err(format!("Thrift list length {len} exceeds remaining {} bytes", self.remaining()));
        }
        Ok((etype, len))
    }

    fn skip_value(&mut self, ftype: u8) -> Result<(), String> {
        self.skip_value_depth(ftype, 0, false)
    }

    fn skip_value_depth(&mut self, ftype: u8, depth: usize, in_container: bool) -> Result<(), String> {
        if depth >= MAX_THRIFT_DEPTH {
            return Err(format!("Thrift Compact nesting depth exceeds limit {MAX_THRIFT_DEPTH}"));
        }
        match ftype {
            CT_TRUE | CT_FALSE => {
                if in_container {
                    let _ = self.read_u8()?;
                }
                Ok(())
            }
            CT_I8 => {
                let _ = self.read_u8()?;
                Ok(())
            }
            CT_I16 | CT_I32 | CT_I64 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            CT_DOUBLE => {
                let _ = self.read_bytes(8)?;
                Ok(())
            }
            CT_BINARY => {
                let len =
                    usize::try_from(self.read_varint()?).map_err(|_| "Thrift binary length overflow".to_string())?;
                let _ = self.read_bytes(len)?;
                Ok(())
            }
            CT_LIST | CT_SET => {
                let (et, len) = self.read_list_header()?;
                for _ in 0..len {
                    self.skip_value_depth(et, depth + 1, true)?;
                }
                Ok(())
            }
            CT_MAP => {
                let len = usize::try_from(self.read_varint()?).map_err(|_| "Thrift map length overflow".to_string())?;
                if len > 0 {
                    let kv = self.read_u8()?;
                    if len.saturating_mul(2) > self.remaining() {
                        return Err(format!("Thrift map length {len} exceeds remaining {} bytes", self.remaining()));
                    }
                    let kt = (kv >> 4) & 0x0f;
                    let vt = kv & 0x0f;
                    for _ in 0..len {
                        self.skip_value_depth(kt, depth + 1, true)?;
                        self.skip_value_depth(vt, depth + 1, true)?;
                    }
                }
                Ok(())
            }
            CT_STRUCT => {
                let mut last = 0i16;
                while let Some((_, ft)) = self.read_field_header(&mut last)? {
                    self.skip_value_depth(ft, depth + 1, false)?;
                }
                Ok(())
            }
            other => Err(format!("unknown Thrift Compact field type {other}")),
        }
    }
}

#[derive(Debug, Default)]
struct ParsedColumnChunk {
    name: String,
    physical_type: i32,
    codec: i32,
    num_values: i64,
    data_page_offset: i64,
    total_compressed_size: i64,
}

#[derive(Debug, Default)]
struct ParsedSchemaColumn {
    name: String,
    physical_type: Option<i32>,
    repetition_type: Option<i32>,
}

#[derive(Debug, Default)]
struct ParsedFooter {
    schema: Vec<ParsedSchemaColumn>,
    has_non_required_group: bool,
    num_rows: i64,
    row_groups: Vec<Vec<ParsedColumnChunk>>,
    kv_meta: BTreeMap<String, String>,
}

fn parse_column_metadata(r: &mut CompactReader<'_>) -> Result<ParsedColumnChunk, String> {
    let mut c = ParsedColumnChunk::default();
    let mut last = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last)? {
        match (fid, ft) {
            (1, CT_I32) => c.physical_type = r.read_zigzag_i32()?,
            (3, CT_LIST) => {
                let (et, len) = r.read_list_header()?;
                let mut parts = Vec::with_capacity(len.min(r.remaining()));
                for _ in 0..len {
                    if et == CT_BINARY {
                        parts.push(r.read_string()?);
                    } else {
                        r.skip_value_depth(et, 1, true)?;
                    }
                }
                c.name = parts.join(".");
            }
            (4, CT_I32) => c.codec = r.read_zigzag_i32()?,
            (5, CT_I64) => c.num_values = r.read_zigzag_i64()?,
            (7, CT_I64) => c.total_compressed_size = r.read_zigzag_i64()?,
            (9, CT_I64) => c.data_page_offset = r.read_zigzag_i64()?,
            _ => r.skip_value(ft)?,
        }
    }
    Ok(c)
}

fn parse_column_chunk(r: &mut CompactReader<'_>) -> Result<ParsedColumnChunk, String> {
    let mut chunk = ParsedColumnChunk::default();
    let mut last = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last)? {
        match (fid, ft) {
            (3, CT_STRUCT) => chunk = parse_column_metadata(r)?,
            _ => r.skip_value(ft)?,
        }
    }
    Ok(chunk)
}

fn parse_row_group(r: &mut CompactReader<'_>) -> Result<Vec<ParsedColumnChunk>, String> {
    let mut cols = Vec::new();
    let mut last = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last)? {
        match (fid, ft) {
            (1, CT_LIST) => {
                let (et, len) = r.read_list_header()?;
                if et != CT_STRUCT {
                    return Err("Parquet RowGroup.columns list must contain structs".to_string());
                }
                for _ in 0..len {
                    cols.push(parse_column_chunk(r)?);
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(cols)
}

fn parse_footer(buf: &[u8]) -> Result<ParsedFooter, String> {
    let mut r = CompactReader::new(buf);
    let mut out = ParsedFooter::default();
    let mut last = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last)? {
        match (fid, ft) {
            (2, CT_LIST) => {
                let (et, len) = r.read_list_header()?;
                if et != CT_STRUCT {
                    return Err("Parquet FileMetaData.schema list must contain structs".to_string());
                }
                for idx in 0..len {
                    let mut col = ParsedSchemaColumn::default();
                    let mut slast = 0i16;
                    while let Some((sfid, sft)) = r.read_field_header(&mut slast)? {
                        match (sfid, sft) {
                            (1, CT_I32) => col.physical_type = Some(r.read_zigzag_i32()?),
                            (3, CT_I32) => col.repetition_type = Some(r.read_zigzag_i32()?),
                            (4, CT_BINARY) => col.name = r.read_string()?,
                            _ => r.skip_value(sft)?,
                        }
                    }
                    if col.physical_type.is_some() && !col.name.is_empty() {
                        out.schema.push(col);
                    } else if idx > 0 && col.repetition_type.is_some_and(|rt| rt != REP_REQUIRED) {
                        out.has_non_required_group = true;
                    }
                }
            }
            (3, CT_I64) => out.num_rows = r.read_zigzag_i64()?,
            (4, CT_LIST) => {
                let (et, len) = r.read_list_header()?;
                if et != CT_STRUCT {
                    return Err("Parquet FileMetaData.row_groups list must contain structs".to_string());
                }
                for _ in 0..len {
                    out.row_groups.push(parse_row_group(&mut r)?);
                }
            }
            (5, CT_LIST) => {
                let (et, len) = r.read_list_header()?;
                if et != CT_STRUCT {
                    return Err("Parquet key_value_metadata list must contain structs".to_string());
                }
                for _ in 0..len {
                    let mut k = String::new();
                    let mut v = String::new();
                    let mut kvlast = 0i16;
                    while let Some((kfid, kft)) = r.read_field_header(&mut kvlast)? {
                        match (kfid, kft) {
                            (1, CT_BINARY) => k = r.read_string()?,
                            (2, CT_BINARY) => v = r.read_string()?,
                            _ => r.skip_value(kft)?,
                        }
                    }
                    if !k.is_empty() {
                        out.kv_meta.insert(k, v);
                    }
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(out)
}

struct ParsedPageHeader {
    page_type: i32,
    compressed_size: usize,
    num_values: usize,
    encoding: i32,
    header_bytes: usize,
}

fn parse_page_header(buf: &[u8]) -> Result<ParsedPageHeader, String> {
    let mut r = CompactReader::new(buf);
    let mut page_type = -1i32;
    let mut compressed_size = 0usize;
    let mut num_values = 0usize;
    let mut encoding = -1i32;
    let mut last = 0i16;
    while let Some((fid, ft)) = r.read_field_header(&mut last)? {
        match (fid, ft) {
            (1, CT_I32) => page_type = r.read_zigzag_i32()?,
            (3, CT_I32) => {
                compressed_size =
                    usize::try_from(r.read_zigzag_i32()?).map_err(|_| "negative page compressed_size".to_string())?;
            }
            (5, CT_STRUCT) => {
                let mut dlast = 0i16;
                while let Some((dfid, dft)) = r.read_field_header(&mut dlast)? {
                    match (dfid, dft) {
                        (1, CT_I32) => {
                            num_values = usize::try_from(r.read_zigzag_i32()?)
                                .map_err(|_| "negative page num_values".to_string())?;
                        }
                        (2, CT_I32) => encoding = r.read_zigzag_i32()?,
                        _ => r.skip_value(dft)?,
                    }
                }
            }
            _ => r.skip_value(ft)?,
        }
    }
    Ok(ParsedPageHeader { page_type, compressed_size, num_values, encoding, header_bytes: r.pos })
}

fn read_parquet_columns(path: &Path) -> Result<(TraceFileMetadata, usize, BTreeMap<String, ColumnData>), String> {
    let raw = std::fs::read(path).map_err(|e| format!("read Parquet `{}`: {e}", path.display()))?;
    if raw.len() < 12 || &raw[0..4] != PARQUET_MAGIC || &raw[raw.len() - 4..] != PARQUET_MAGIC {
        return Err(format!("`{}` is not a valid Parquet file (missing PAR1 magic)", path.display()));
    }
    let footer_len =
        u32::from_le_bytes([raw[raw.len() - 8], raw[raw.len() - 7], raw[raw.len() - 6], raw[raw.len() - 5]]) as usize;
    let footer_start = raw
        .len()
        .checked_sub(8)
        .and_then(|end| end.checked_sub(footer_len))
        .ok_or_else(|| format!("Parquet `{}` footer length {footer_len} exceeds file size", path.display()))?;
    if footer_start < 4 {
        return Err(format!(
            "Parquet `{}` footer length {footer_len} overlaps leading PAR1 magic (footer_start={footer_start})",
            path.display()
        ));
    }
    let footer = parse_footer(&raw[footer_start..raw.len() - 8])?;
    if footer.has_non_required_group {
        return Err(format!(
            "Parquet `{}` contains optional/repeated schema group (definition/repetition levels are not supported)",
            path.display()
        ));
    }
    for scol in &footer.schema {
        if scol.repetition_type != Some(REP_REQUIRED) {
            return Err(format!(
                "Parquet `{}` column `{}` uses unsupported repetition_type {:?} (nullable/repeated definition levels are not supported)",
                path.display(),
                scol.name,
                scol.repetition_type
            ));
        }
    }
    let meta = TraceFileMetadata::from_kv_map(footer.kv_meta);
    let total_rows =
        usize::try_from(footer.num_rows).map_err(|_| format!("negative num_rows in `{}`", path.display()))?;

    let mut columns: BTreeMap<String, ColumnData> = BTreeMap::new();
    for rg in &footer.row_groups {
        for chunk in rg {
            if chunk.codec != CODEC_UNCOMPRESSED {
                return Err(format!(
                    "Parquet `{}` column `{}` uses unsupported compression codec {}",
                    path.display(),
                    chunk.name,
                    chunk.codec
                ));
            }
            let start = usize::try_from(chunk.data_page_offset).map_err(|_| "negative data_page_offset".to_string())?;
            if start < 4 {
                return Err(format!(
                    "Parquet `{}` column `{}` data_page_offset {start} overlaps leading PAR1 magic",
                    path.display(),
                    chunk.name
                ));
            }
            let chunk_len =
                usize::try_from(chunk.total_compressed_size).map_err(|_| "negative chunk size".to_string())?;
            let end = start.checked_add(chunk_len).ok_or_else(|| "chunk bounds overflow".to_string())?;
            if end > footer_start {
                return Err(format!("Parquet `{}` column `{}` exceeds data region", path.display(), chunk.name));
            }
            let mut cursor = start;
            let expected = usize::try_from(chunk.num_values).map_err(|_| {
                format!(
                    "Parquet `{}` column `{}` has negative num_values {}",
                    path.display(),
                    chunk.name,
                    chunk.num_values
                )
            })?;
            let mut decoded_count = 0usize;
            while decoded_count < expected && cursor < end {
                let ph = parse_page_header(&raw[cursor..end])?;
                if ph.page_type != PAGE_DATA_V1 || ph.encoding != ENC_PLAIN {
                    return Err(format!(
                        "Parquet `{}` column `{}` unsupported page_type={} encoding={}",
                        path.display(),
                        chunk.name,
                        ph.page_type,
                        ph.encoding
                    ));
                }
                let pstart = cursor + ph.header_bytes;
                let pend = pstart.checked_add(ph.compressed_size).ok_or_else(|| "page bounds overflow".to_string())?;
                if pend > end {
                    return Err(format!("Parquet `{}` column `{}` truncated page payload", path.display(), chunk.name));
                }
                let payload = &raw[pstart..pend];
                decode_plain_into(&mut columns, &chunk.name, chunk.physical_type, ph.num_values, payload)?;
                decoded_count =
                    decoded_count.checked_add(ph.num_values).ok_or_else(|| "page num_values overflow".to_string())?;
                cursor = pend;
            }
            if decoded_count != expected {
                return Err(format!(
                    "Parquet `{}` column `{}` decoded {decoded_count} values, expected {expected}",
                    path.display(),
                    chunk.name
                ));
            }
            // Handle 0-row column cleanly so callers still see empty column entries.
            if expected == 0 && !columns.contains_key(&chunk.name) {
                let empty = empty_column_for_physical_type(chunk.physical_type)?;
                columns.insert(chunk.name.clone(), empty);
            }
        }
    }
    if footer.row_groups.is_empty() && total_rows == 0 {
        for scol in &footer.schema {
            if let Some(pt) = scol.physical_type {
                if !columns.contains_key(&scol.name) {
                    columns.insert(scol.name.clone(), empty_column_for_physical_type(pt)?);
                }
            }
        }
    }
    Ok((meta, total_rows, columns))
}

fn empty_column_for_physical_type(physical_type: i32) -> Result<ColumnData, String> {
    match physical_type {
        PT_BOOLEAN => Ok(ColumnData::Bool(Vec::new())),
        PT_INT32 => Ok(ColumnData::I32(Vec::new())),
        PT_INT64 => Ok(ColumnData::I64(Vec::new())),
        PT_FLOAT => Ok(ColumnData::F32(Vec::new())),
        PT_BYTE_ARRAY => Ok(ColumnData::Utf8(Vec::new())),
        other => Err(format!("unsupported Parquet physical type {other}")),
    }
}

fn decode_plain_into(
    columns: &mut BTreeMap<String, ColumnData>,
    name: &str,
    physical_type: i32,
    num_values: usize,
    payload: &[u8],
) -> Result<(), String> {
    match physical_type {
        PT_BOOLEAN => {
            let need = num_values.div_ceil(8);
            if payload.len() != need {
                return Err(format!(
                    "BOOLEAN column `{name}` payload length {} does not match expected {need} bytes (nullable/extra level bytes unsupported)",
                    payload.len()
                ));
            }
            let entry = columns.entry(name.to_string()).or_insert_with(|| ColumnData::Bool(Vec::new()));
            let ColumnData::Bool(vec) = entry else {
                return Err(format!("column `{name}` physical type mismatch"));
            };
            for i in 0..num_values {
                vec.push((payload[i / 8] & (1u8 << (i % 8))) != 0);
            }
            Ok(())
        }
        PT_INT32 => {
            let need = num_values.checked_mul(4).ok_or_else(|| format!("INT32 column `{name}` size overflow"))?;
            if payload.len() != need {
                return Err(format!(
                    "INT32 column `{name}` payload length {} does not match expected {need} bytes (nullable/extra level bytes unsupported)",
                    payload.len()
                ));
            }
            let entry = columns.entry(name.to_string()).or_insert_with(|| ColumnData::I32(Vec::new()));
            let ColumnData::I32(vec) = entry else {
                return Err(format!("column `{name}` physical type mismatch"));
            };
            for c in payload.chunks_exact(4) {
                vec.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(())
        }
        PT_INT64 => {
            let need = num_values.checked_mul(8).ok_or_else(|| format!("INT64 column `{name}` size overflow"))?;
            if payload.len() != need {
                return Err(format!(
                    "INT64 column `{name}` payload length {} does not match expected {need} bytes (nullable/extra level bytes unsupported)",
                    payload.len()
                ));
            }
            let entry = columns.entry(name.to_string()).or_insert_with(|| ColumnData::I64(Vec::new()));
            let ColumnData::I64(vec) = entry else {
                return Err(format!("column `{name}` physical type mismatch"));
            };
            for c in payload.chunks_exact(8) {
                vec.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
            }
            Ok(())
        }
        PT_FLOAT => {
            let need = num_values.checked_mul(4).ok_or_else(|| format!("FLOAT column `{name}` size overflow"))?;
            if payload.len() != need {
                return Err(format!(
                    "FLOAT column `{name}` payload length {} does not match expected {need} bytes (nullable/extra level bytes unsupported)",
                    payload.len()
                ));
            }
            let entry = columns.entry(name.to_string()).or_insert_with(|| ColumnData::F32(Vec::new()));
            let ColumnData::F32(vec) = entry else {
                return Err(format!("column `{name}` physical type mismatch"));
            };
            for c in payload.chunks_exact(4) {
                vec.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(())
        }
        PT_BYTE_ARRAY => {
            let entry = columns.entry(name.to_string()).or_insert_with(|| ColumnData::Utf8(Vec::new()));
            let ColumnData::Utf8(vec) = entry else {
                return Err(format!("column `{name}` physical type mismatch"));
            };
            let mut pos = 0usize;
            for _ in 0..num_values {
                if pos.checked_add(4).is_none_or(|e| e > payload.len()) {
                    return Err(format!("truncated BYTE_ARRAY length in column `{name}`"));
                }
                let len =
                    u32::from_le_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]]) as usize;
                pos += 4;
                let end = pos.checked_add(len).ok_or_else(|| format!("BYTE_ARRAY length overflow in `{name}`"))?;
                let sl = payload.get(pos..end).ok_or_else(|| format!("truncated BYTE_ARRAY data in `{name}`"))?;
                let s = std::str::from_utf8(sl).map_err(|e| format!("invalid UTF-8 in column `{name}`: {e}"))?;
                vec.push(s.to_string());
                pos = end;
            }
            if pos != payload.len() {
                return Err(format!(
                    "BYTE_ARRAY column `{name}` has {} trailing unread bytes (nullable/extra level bytes unsupported)",
                    payload.len() - pos
                ));
            }
            Ok(())
        }
        other => Err(format!("unsupported Parquet physical type {other} in column `{name}`")),
    }
}

/// Reads a `steps.parquet` file written by `kaze-edge serve --trace`.
pub fn read_steps_parquet(path: &Path) -> Result<(TraceFileMetadata, Vec<StepRecord>), String> {
    let (meta, n, cols) = read_parquet_columns(path)?;
    let get_i64 = |name: &str| -> Result<&[i64], String> {
        match cols.get(name) {
            Some(ColumnData::I64(v)) if v.len() == n => Ok(v.as_slice()),
            _ => Err(format!("Parquet `{}` missing or malformed INT64 column `{name}`", path.display())),
        }
    };
    let get_i32_opt = |name: &str| -> Option<&[i32]> {
        match cols.get(name) {
            Some(ColumnData::I32(v)) if v.len() == n => Some(v.as_slice()),
            _ => None,
        }
    };
    let get_f32_opt = |name: &str| -> Option<&[f32]> {
        match cols.get(name) {
            Some(ColumnData::F32(v)) if v.len() == n => Some(v.as_slice()),
            _ => None,
        }
    };
    let get_i64_opt = |name: &str| -> Option<&[i64]> {
        match cols.get(name) {
            Some(ColumnData::I64(v)) if v.len() == n => Some(v.as_slice()),
            _ => None,
        }
    };
    let get_bool = |name: &str| -> Result<&[bool], String> {
        match cols.get(name) {
            Some(ColumnData::Bool(v)) if v.len() == n => Ok(v.as_slice()),
            _ => Err(format!("Parquet `{}` missing or malformed BOOLEAN column `{name}`", path.display())),
        }
    };
    let get_utf8 = |name: &str| -> Result<&[String], String> {
        match cols.get(name) {
            Some(ColumnData::Utf8(v)) if v.len() == n => Ok(v.as_slice()),
            _ => Err(format!("Parquet `{}` missing or malformed UTF8 column `{name}`", path.display())),
        }
    };

    let seq = get_i64("seq")?;
    let program = get_utf8("program")?;
    let shape = get_utf8("shape")?;
    let vars = get_utf8("vars")?;
    let kv = get_i64("kv")?;
    let graph = get_bool("graph")?;
    let start_ns = get_i64("start_ns")?;
    let end_ns = get_i64("end_ns")?;
    let accept_len = get_i32_opt("accept_len");
    let accepted_total = cols.contains_key("accepted_total").then(|| get_i64("accepted_total")).transpose()?;
    let accept_lengths = cols.contains_key("accept_lengths").then(|| get_utf8("accept_lengths")).transpose()?;
    let vmm_kv_mib = get_f32_opt("vmm_kv_mib");
    let vmm_expert_mib = get_f32_opt("vmm_expert_mib");
    let hit_pm = get_i32_opt("expert_cache_hit_permille");
    let pcie_h2d = get_i64_opt("pcie_h2d_bytes");
    let nvme_read = get_i64_opt("nvme_read_bytes");

    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        rows.push(StepRecord {
            seq: seq[i],
            program: program[i].clone(),
            shape: shape[i].clone(),
            vars: vars[i].clone(),
            kv: kv[i],
            graph: graph[i],
            start_ns: start_ns[i],
            end_ns: end_ns[i],
            accept_len: accept_len.map_or(0, |v| v[i]),
            accepted_total: accepted_total.map_or(0, |v| v[i]),
            accept_lengths: accept_lengths.map_or_else(String::new, |v| v[i].clone()),
            vmm_kv_mib: vmm_kv_mib.map_or(0.0, |v| v[i]),
            vmm_expert_mib: vmm_expert_mib.map_or(0.0, |v| v[i]),
            expert_cache_hit_permille: hit_pm.map_or(0, |v| v[i]),
            pcie_h2d_bytes: pcie_h2d.map_or(0, |v| v[i]),
            nvme_read_bytes: nvme_read.map_or(0, |v| v[i]),
        });
    }
    Ok((meta, rows))
}

/// Reads an optional `spans.parquet` file written by `kaze-edge serve --trace --trace-spans`.
pub fn read_spans_parquet(path: &Path) -> Result<(TraceFileMetadata, Vec<SpanRecord>), String> {
    let (meta, n, cols) = read_parquet_columns(path)?;
    let get_i64 = |name: &str| -> Result<&[i64], String> {
        match cols.get(name) {
            Some(ColumnData::I64(v)) if v.len() == n => Ok(v.as_slice()),
            _ => Err(format!("Parquet `{}` missing or malformed INT64 column `{name}`", path.display())),
        }
    };
    let get_utf8 = |name: &str| -> Result<&[String], String> {
        match cols.get(name) {
            Some(ColumnData::Utf8(v)) if v.len() == n => Ok(v.as_slice()),
            _ => Err(format!("Parquet `{}` missing or malformed UTF8 column `{name}`", path.display())),
        }
    };

    let seq = get_i64("seq")?;
    let engine = get_utf8("engine")?;
    let name = get_utf8("name")?;
    let start_ns = get_i64("start_ns")?;
    let end_ns = get_i64("end_ns")?;
    let bytes = get_i64("bytes")?;
    let count = get_i64("count")?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(SpanRecord {
            seq: seq[i],
            engine: engine[i].clone(),
            name: name[i].clone(),
            start_ns: start_ns[i],
            end_ns: end_ns[i],
            bytes: bytes[i],
            count: count[i],
        });
    }
    Ok((meta, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_step_files_without_exact_counts_remain_readable() {
        let path = std::env::temp_dir().join(format!("kaze-legacy-{}.steps.parquet", std::process::id()));
        let mut cols = vec![
            ColumnSpec { name: "seq", data: ColumnData::I64(vec![0]) },
            ColumnSpec { name: "program", data: ColumnData::Utf8(vec!["verify".into()]) },
            ColumnSpec { name: "shape", data: ColumnData::Utf8(vec!["rows=4,seqs=1".into()]) },
            ColumnSpec { name: "vars", data: ColumnData::Utf8(vec![String::new()]) },
            ColumnSpec { name: "kv", data: ColumnData::I64(vec![32]) },
            ColumnSpec { name: "graph", data: ColumnData::Bool(vec![false]) },
            ColumnSpec { name: "start_ns", data: ColumnData::I64(vec![0]) },
            ColumnSpec { name: "end_ns", data: ColumnData::I64(vec![1]) },
            ColumnSpec { name: "accept_len", data: ColumnData::I32(vec![3]) },
        ];
        let write = |cols: &[ColumnSpec]| {
            write_columns_atomic(&path, 1, cols, &TraceFileMetadata::default()).unwrap();
            let result = read_steps_parquet(&path);
            std::fs::remove_file(&path).unwrap();
            result
        };
        let (_, rows) = write(&cols).unwrap();
        assert_eq!(rows[0].accept_len, 3);
        assert_eq!(rows[0].accepted_total, 0);
        assert!(rows[0].accept_lengths.is_empty());
        for name in ["accepted_total", "accept_lengths"] {
            cols.push(ColumnSpec { name, data: ColumnData::Bool(vec![false]) });
            assert!(write(&cols).unwrap_err().contains(name));
            cols.pop();
        }
    }
}
