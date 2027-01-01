# Architecture Overview — zstd_nrp

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Zero-dependency `#![no_std]` + `alloc` Zstandard implementation: `zstd_compress*.rs` + strategy modules (`zstd_fast.rs`, `zstd_double_fast.rs`, `zstd_lazy.rs`, `zstd_opt.rs`, `zstd_ldm.rs`, `fse_compress.rs`, `huf_compress.rs`), `zstd_decompress.rs`, `stream.rs`/`io.rs` bounded streaming, and `dict_train.rs` (`FASTCOVER`).

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

Zero external dependencies, `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` readiness, `O(window_size)` streaming RAM bounds, and byte-for-byte frame parity with `zstd` v1.5.7 across negative levels through 22.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
