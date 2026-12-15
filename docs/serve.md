# Local Agent Serving (`kern-edge serve`)

`kern-edge-serve` is a lightweight, 100% pure-CPU (`#![forbid(unsafe_code)]`, zero CUDA/OS crate dependencies), single-binary HTTP/1.1 + SSE server designed for local interactive AI Agents and coding assistants. Execution engines plug in through the `ServeBackend` trait wired in `kern-edge-cli`.

---

## 1. Layered Frontend Architecture

To stay lean and self-contained (no `protoc`, no `libssl`, no heavy datacenter serving framework) while remaining strictly model-agnostic:

1. **HTTP/SSE Transport**: Built on `axum` + `tokio` (`rt-multi-thread`, `net`, `sync`, `time`, `macros`, `signal`) with Keep-Alive, CORS, 64 MiB request bodies for long-context prompts, `spawn_blocking` prompt preparation off Tokio worker threads via a pure-CPU `PromptFrontend` in `AppState`, and non-blocking per-request SSE queues (emitting an explicit stream error and aborting stalled slow readers rather than blocking the scheduler actor). Because `AppState` holds `PromptFrontend` rather than the backend, `SchedulerActor` is the sole owner of `Arc<dyn ServeBackend>`, enforcing **`Drop`-based client-disconnect cancellation** and deterministic backend `Drop` teardown before `ServeHandle::shutdown()` returns on `SIGINT`/`SIGTERM`.
2. **Tokenization**: Pure-Rust `huggingface/tokenizers` (`fancy-regex`, zero C++ `oniguruma`) loading standard root Hugging Face `tokenizer.json` (use `--tokenizer <path>` for custom directories), bounded incremental UTF-8 streaming decoding, and `generation_config.json` EOS discovery.
3. **Chat Templates & Incremental Prompt Tokenization**: `minijinja` rendering the checkpoint's own `chat_template.jinja` / `tokenizer_config.json` (with Python dict/string compatibility helpers, `tojson`, `items`, `raise_exception`, `strftime_now`, omitting unset `enable_thinking`/`tools` kwargs). Prompts use single-pass rendering with special-token-boundary delta tokenization backed by a bounded `PromptTokenCache` to avoid re-tokenizing long multi-turn prefixes while preserving full Radix prefix reuse across turns without model-specific code.
4. **Pluggable Tool & Reasoning Parsers & Stop Holdback**: Selected purely from closed `edge-1` `manifest.chat` enums or `kern-edge serve` CLI overrides (`--tool-parser <mode>`, `--reasoning-parser <mode>`, plus `--ram-budget <size>` for host DRAM snapshot budgeting):
   - `tool_parser`: `"none"` | `"qwen3_coder"` (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`) | `"hermes"` (`<tool_call>{"name":...,"arguments":...}</tool_call>`) | `"auto"` (auto-detects JSON vs XML tool blocks)
   - `reasoning_parser`: `"none"` | `"think_tags"` (`<think>...</think>` → OpenAI `reasoning_content` / Anthropic `thinking` block) | `"auto"`
   - Tool-call detection emits `FinishReason::ToolCalls`, triggering short-TTL VRAM pinning instead of immediate DRAM demotion on `FinishReason::Stop`.
   - Multi-token `stop` / `stop_sequences` holdback buffers potential prefix matches so partial stop strings never leak into SSE deltas or JSON responses; Anthropic responses emit `"stop_reason": "stop_sequence"` with the matched `"stop_sequence"`.

---

## 2. Endpoints & Error Envelopes

| Method & Path | Role |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE with `stream_options.include_usage`, `usage.prompt_tokens_details.cached_tokens`, and 15s keepalive + non-streaming JSON, `tools`, `tool_calls`, `reasoning_content`, `logprobs`/`top_logprobs`, penalties, `min_tokens`, `speculative_draft_tokens`, `X-Session-Id`, `X-Priority`) |
| `POST /v1/completions` | OpenAI legacy text Completions (streaming SSE + non-streaming JSON, `echo`, `stop`, `logprobs`, sampling params) |
| `POST /v1/messages` | Anthropic Messages API (streaming 6-event SSE with additive `input_tokens` + `cache_read_input_tokens` and 15s `ping` keepalive + non-streaming JSON, `thinking` & `tool_use` blocks, `stop_reason: "stop_sequence"`, `speculative_draft_tokens`, `X-Session-Id`, `X-Priority`) |
| `POST /v1/messages/count_tokens` | Anthropic token-counting endpoint returning exact rendered prompt `input_tokens` |
| `POST /v1/kv/warm` | Frontend focus/keystroke hint: pre-stages session KV/recurrent state back into VRAM via VMM slide (`501 Not Implemented` if backend reports `supports_device_state_demote == false`; `409 Conflict` on single-slot backends if another request is actively running) |
| `POST /v1/kv/blur` | Tab blur / hide hint: immediately demotes an idle session in pool accounting (single-slot GPU backends keep slot 1 lazily warm until evicted or VMM-shrunk) and reclaims VMM chunks to `expert_cache` (`409 Conflict` if the session is actively running) |
| `POST /v1/vram` | Elastic VRAM reservation (`{"reserve_mib": N}`): updates `ElasticVmmLedger` `reserved_vram_bytes` via tail-unmap to share the GPU with desktop apps (`409 Conflict` on `OutOfCapacity`), or releases (`reserve_mib: 0`) to regrow |
| `GET /v1/pool/status` | Live VMM allocations, active/demoted/spilled sessions, residency ratio, and scheduler metrics |
| `GET /v1/models` & `GET /v1/models/{id}` | Model list and per-model metadata from manifest |
| `GET /health` | Liveness and schema version |

- **Conflict Guards (`409 Conflict`)**: Concurrent requests reusing an already-active `session_id`, `/v1/kv/blur` targeting an active in-flight session, and `/v1/vram` reservations that violate minimum VRAM floors return HTTP `409 Conflict`.
- **Input, Backpressure & Shutdown Status Codes**: Empty `messages` arrays, 0-token prompts, or prompts exceeding `max_context` return `400 Bad Request`; HTTP→actor command queue saturation returns `503 Service Unavailable`; non-streaming requests interrupted by server shutdown before completion return `503 Service Unavailable`.
- **Standard JSON Error Envelopes**:
  - OpenAI & control-plane routes: `{"error": {"message": "...", "type": "..."}}`
  - Anthropic `/v1/messages`: `{"type": "error", "error": {"type": "...", "message": "..."}}`

---

## 3. Scheduler Actor Model & Session Isolation

A single scheduler actor thread owns `SessionPoolManager`, `ConcurrencyGate`, `PrefillTimeSlicer`, and the `ServeBackend`. HTTP handlers communicate over a bounded HTTP→actor command channel (`256`, returning `503 Service Unavailable` on saturation), bounded actor→HTTP SSE stream channels (`256`), and `AtomicBool` cancellation flags, avoiding GPU lock contention while keeping `/v1/kv/*` and `/v1/vram` responsive between prefill chunks and decode steps.

For single-slot GPU backends (`BackendCapabilities::max_resident_slots == 1`), the scheduler executes one active request run-to-completion to avoid cross-session slot thrashing, keeps GPU slot 1 lazily warm across turns (only resetting via `reset_sequence_state(true)` when an incompatible prompt evicts it or elastic VMM unmaps sequence pages), and stores lightweight host-RAM `RecurrentCheckpoint` snapshots of mutable `PerSeq` recurrent states and non-preserved `Carry` buffers (within `--ram-budget`, never duplicating multi-GiB `PagedTokens` KV pages). When `manifest.chat.reasoning_parser` enables think-tag parsing (`think_tags` / `auto`), prefill also checkpoints right before a trailing open-think generation suffix so standard OpenAI clients that strip `<think>...</think>` on subsequent turns hit the exact prefix anonymously without requiring `X-Session-Id`.

Prefix reuse is gated by `ServeBackend::reusable_prefix_len` and token-verified in `prefill_chunk` via `expected_prefix`: only an exact live slot prefix, a free longest-common-prefix rewind on pure-KV models, a matching `RecurrentCheckpoint` in the current unbroken GPU KV generation, or a complete carry-only DRAM snapshot is physically reusable. When a manifest declares `spec_decode` with unconditional `Fill::OutputTokens` and `Fill::AcceptedCount` writes, `CliServeBackend::decode_step_batch` automatically runs multi-token speculative rounds via the shared `SpecDecodeStep` contract (using device-side `Fill::OutputTokens` directly whenever the active program reads every non-default sampling fill requested, and falling back to a zero-steady-state-allocation `O(V)` 256-bin log-prob histogram CPU sampler with reusable `SamplerScratch` that fails closed on non-finite logits or invalid parameters). Otherwise, the backend rebuilds cleanly from position 0 rather than attending over stale or uninitialized VRAM.
