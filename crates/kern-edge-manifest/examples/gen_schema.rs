//! Emit the `edge-1` manifest wire-format definition as JSON Schema.
//!
//! `crates/kern-edge-manifest/src/types.rs` is the single source of truth; the committed
//! `schema/manifest-edge-v1.schema.json` is golden-checked in unit tests:
//!
//! ```sh
//! cargo run -p kern-edge-manifest --example gen_schema > schema/manifest-edge-v1.schema.json
//! ```

fn main() {
    print!("{}", kern_edge_manifest::json_schema_pretty());
}
