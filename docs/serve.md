# Local Agent Serving (`kern-edge serve`)

`kern-edge-serve` is a lightweight, 100% pure-CPU (`#![forbid(unsafe_code)]`, zero CUDA/OS crate dependencies), single-binary HTTP/1.1 + SSE server designed for local interactive AI Agents and coding assistants. Execution engines plug in through the `ServeBackend` trait wired in `kern-edge-cli`.

---

## 1. Layered Frontend Architecture

To stay lean and self-contained (no `protoc`, no `libssl`, no heavy datacenter serving framework) while remaining strictly model-agnostic:

1. **HTTP/SSE Transport**: Built on `axum` + `tokio` (`rt-multi-thread`, `net`, `sync`, `time`, `macros`, `signal`) with Keep-Alive, CORS, 64 MiB request bodies for long-context prompts, `spawn_blocking` prompt preparation off Tokio worker threads, and immediate SSE flushing. It enforces **`Drop`-based client-disconnect cancellation** (halting compute immediately when a client aborts) and graceful `SIGINT`/`SIGTERM` teardown (calling `sched.shutdown()` immediately inside `with_graceful_shutdown` so active SSE streams close without hanging).
2. **Tokenization**: Pure-Rust `huggingface/tokenizers` (`fancy-regex`, zero C++ `oniguruma`) loading standard root Hugging Face `tokenizer.json` (use `--tokenizer <path>` for custom directories), bounded incremental UTF-8 streaming decoding, and `generation_config.json` EOS discovery.
3. **Chat Templates & `history_tokens` Boundary**: `minijinja` rendering the checkpoint's own `chat_template.jinja` / `tokenizer_config.json` (with Python dict/string compatibility helpers, `tojson`, `items`, `raise_exception`). For multi-message conversations, dual-rendering `messages[..n-1]` (without `add_generation_prompt`) against full `messages` measures exact `history_tokens: Option<usize>` for prefix reuse without model-specific code; single-message prompts return `history_tokens = None` so Radix prefix reuse is not artificially disabled.
4. **Pluggable Tool & Reasoning Parsers & Stop Holdback**: Selected purely from closed `edge-1` `manifest.chat` enums or `kern-edge serve` CLI overrides (`--tool-parser <mode>`, `--reasoning-parser <mode>`, plus `--ram-budget <size>` for host DRAM snapshot budgeting):
   - `tool_parser`: `"none"` | `"qwen3_coder"` (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`) | `"hermes"` (`<tool_call>{"name":...,"arguments":...}</tool_call>`) | `"auto"` (auto-detects JSON vs XML tool blocks)
   - `reasoning_parser`: `"none"` | `"think_tags"` (`<think>...</think>` → OpenAI `reasoning_content` / Anthropic `thinking` block) | `"auto"`
   - Tool-call detection emits `FinishReason::ToolCalls`, triggering short-TTL VRAM pinning instead of immediate DRAM demotion on `FinishReason::Stop`.
   - Multi-token `stop` / `stop_sequences` holdback buffers potential prefix matches so partial stop strings never leak into SSE deltas or JSON responses; Anthropic responses emit `"stop_reason": "stop_sequence"` with the matched `"stop_sequence"`.

---

## 2. Endpoints & Error Envelopes

| Method & Path | Role |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE + non-streaming JSON, `tools`, `tool_calls`, `reasoning_content`, `X-Session-Id`, `X-Priority`) |
| `POST /v1/messages` | Anthropic Messages API (streaming 6-event SSE + non-streaming JSON, `thinking` & `tool_use` blocks, `stop_reason: "stop_sequence"`, `X-Session-Id`, `X-Priority`) |
| `POST /v1/kv/warm` | Frontend focus/keystroke hint: pre-stages session KV/recurrent state back into VRAM via VMM slide (executed synchronously on the scheduler actor thread in v1) |
| `POST /v1/kv/blur` | Tab blur / hide hint: immediately demotes an idle session to DRAM and reclaims VMM chunks to `expert_cache` (`409 Conflict` if the session is actively running) |
| `POST /v1/vram` | Elastic VRAM reservation (`{"reserve_mib": N}`): updates `ElasticVmmLedger` `reserved_vram_bytes` via tail-unmap to share the GPU with desktop apps (`409 Conflict` on `OutOfCapacity`), or releases (`reserve_mib: 0`) to regrow |
| `GET /v1/pool/status` | Live VMM allocations, active/demoted/spilled sessions, residency ratio, and scheduler metrics |
| `GET /v1/models` | Model metadata from manifest |
| `GET /health` | Liveness and schema version |

- **Conflict Guards (`409 Conflict`)**: Concurrent requests reusing an already-active `session_id`, `/v1/kv/blur` targeting an active in-flight session, and `/v1/vram` reservations that violate minimum VRAM floors return HTTP `409 Conflict`.
- **Input, Backpressure & Shutdown Status Codes**: Empty `messages` arrays or 0-token prompts return `400 Bad Request`; HTTP→actor command queue saturation returns `503 Service Unavailable`; non-streaming requests interrupted by server shutdown before completion return `503 Service Unavailable`.
- **Standard JSON Error Envelopes**:
  - OpenAI & control-plane routes: `{"error": {"message": "...", "type": "..."}}`
  - Anthropic `/v1/messages`: `{"type": "error", "error": {"type": "...", "message": "..."}}`

---

## 3. Scheduler Actor Model & Session Isolation

A single scheduler actor thread owns `SessionPoolManager`, `ConcurrencyGate`, `PrefillTimeSlicer`, and the `ServeBackend`. HTTP handlers communicate over a bounded HTTP→actor command channel (`256`, returning `503 Service Unavailable` on saturation), bounded actor→HTTP SSE stream channels (`256`), and `AtomicBool` cancellation flags, avoiding GPU lock contention while keeping `/v1/kv/*` and `/v1/vram` responsive between prefill chunks and decode steps.

For single-slot GPU backends, the runtime snapshots live sequence-scoped KV/recurrent state to host DRAM (within `--ram-budget`) on demotion or session switch, then resets GPU sequence state via `reset_sequence_state(true)` (preserving `preserve_on_reset` expert-cache metadata).

Prefix reuse is gated by `ServeBackend::reusable_prefix_len`: for recurrent/GDN states on single-slot backends, only the session's exact resident or restored prefix length (never an arbitrary rewound suffix or another session's state) is physically reusable. Otherwise, the backend fails closed or re-prefills cleanly from position 0 rather than attending over stale or uninitialized VRAM.
