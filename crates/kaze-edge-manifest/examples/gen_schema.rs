//! Emit the `edge-1` manifest wire-format definition as JSON Schema.
//!
//! `crates/kaze-edge-manifest/src/types.rs` is the single source of truth; the committed
//! `schema/manifest-edge-v1.schema.json` is golden-checked in unit tests:
//!
//! ```sh
//! cargo run -p kaze-edge-manifest --example gen_schema > schema/manifest-edge-v1.schema.json
//! ```

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--contract") {
        print!("{}", kaze_edge_manifest::render_contract_markdown());
    } else {
        print!("{}", kaze_edge_manifest::json_schema_pretty());
    }
}
