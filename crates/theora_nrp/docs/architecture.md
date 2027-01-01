# Architecture Overview — theora_nrp

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Pure-Rust Theora video decoder layered over `ogg_nrp`: `info.rs`/`quant.rs`/`huffdec.rs` parse setup headers, `decode.rs`/`idct.rs`/`state.rs` reconstruct 4:2:0, 4:2:2, and 4:4:4 Y'CbCr planes and post-processing filters, `color.rs` converts to RGB/RGBA/BGRA, and `ogv.rs` provides push/seek `.ogv` playback.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

Single sister dependency (`ogg_nrp`), `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` decoding, bounded `.ogv` bisection seeking, and plane-for-plane byte parity with `libtheora` 1.1.1.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
