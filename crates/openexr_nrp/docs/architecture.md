# Architecture Overview — openexr_nrp

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Stateless `#![no_std]` + `alloc` OpenEXR block codec library: `src/half.rs`, `src/rle.rs`, `src/zip.rs` (backed by `libdeflate_nrp`), and `src/huf.rs` provide core codecs, while feature-gated `src/dwa/` implements DWAA/DWAB.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

Single sister dependency (`libdeflate_nrp`), `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`, cross-ISA bit-identical blocks matching OpenEXRCore v3.5.4 on x86-64 (including NaN payloads), and exact damaged-block rejection.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
