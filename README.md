# nrp-foundry

Consolidated monorepo for the `nrp-foundry` pure-Rust, zero-third-party-dependency codec and media libraries plus the documentation website.

All source repositories were imported non-destructively from the [`nrp-foundry`](https://github.com/nrp-foundry) GitHub organization. GitHub Actions workflows (`.github/workflows/*.yml`) were intentionally excluded.

## Workspace Layout

- `crates/` — 13 pure-Rust crates (`edition = "2024"`, `rust-version = "1.100"`) unified under a single Cargo workspace (`resolver = "3"`).
- `website/` — Documentation site imported from `nrp-foundry/nrp-foundry.github.io`.

## Crates & License Matrix

| Crate | Version | License | Internal Dependencies | Origin |
| --- | --- | --- | --- | --- |
| `libdeflate_nrp` | `0.4.0` | `MIT` | — | `nrp-foundry/libdeflate_nrp` |
| `miniz_nrp` | `0.4.0` | `MIT` | — | `nrp-foundry/miniz_nrp` |
| `ogg_nrp` | `0.3.0` | `BSD-3-Clause` | — | `nrp-foundry/ogg_nrp` |
| `zfp_nrp` | `0.4.0` | `BSD-3-Clause` | — | `nrp-foundry/zfp_nrp` |
| `zstd_nrp` | `0.4.0` | `BSD-3-Clause OR GPL-2.0-only` | — | `nrp-foundry/zstd_nrp` |
| `opal_nrp` | `0.3.0` | `MIT` | `miniz_nrp` | `nrp-foundry/opal_nrp` |
| `openexr_nrp` | `0.4.0` | `BSD-3-Clause` | `libdeflate_nrp` | `nrp-foundry/openexr_nrp` |
| `rustb-vorbis` | `0.3.0` | `MIT OR Unlicense` | `ogg_nrp` | `nrp-foundry/rustb-vorbis` |
| `theora_nrp` | `0.3.0` | `BSD-3-Clause` | `ogg_nrp` | `nrp-foundry/theora_nrp` |
| `stb_image_nrp` | `0.4.0` | `MIT OR Unlicense` | `libdeflate_nrp` (dev: `miniz_nrp`, `stb_image_write_nrp`) | `nrp-foundry/stb_image_nrp` |
| `stb_image_write_nrp` | `0.4.0` | `MIT OR Unlicense` | `libdeflate_nrp`, `miniz_nrp` | `nrp-foundry/stb_image_write_nrp` |
| `tinyexr_nrp` | `0.5.0` | `BSD-3-Clause` | `miniz_nrp`, `zfp_nrp`, `openexr_nrp` | `nrp-foundry/tinyexr_nrp` |
| `rustbcx` | `0.9.0` | `Apache-2.0` | `miniz_nrp`, `stb_image_nrp`, `stb_image_write_nrp`, `tinyexr_nrp`, `zstd_nrp` | `nrp-foundry/rustbcx` |

Each crate retains its own `LICENSE` (and any `COPYING`, `NOTICE`, or auxiliary license files such as `rustbcx/LICENSE-*.txt`) under `crates/<name>/`.

## Building & Testing

```bash
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

Because every sibling dependency uses both `version` and `path = "../<dep>"`, the workspace builds and tests completely offline while preserving crates.io metadata.
