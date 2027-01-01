# nrp-foundry

Consolidated monorepo for the [NRP Foundry](https://stkeights.github.io/nrp-foundry/) pure-Rust, zero-third-party-dependency codec and media libraries plus the documentation website.

- **Website:** <https://stkeights.github.io/nrp-foundry/>
- **Repository:** <https://github.com/stkeights/nrp-foundry>

## Workspace Layout

- `crates/` — 13 pure-Rust crates (`edition = "2024"`, `rust-version = "1.100"`) unified under a single Cargo workspace (`resolver = "3"`).
- `site/` — Documentation site generator (`site/generator`) and static output (`site/docs`) served via GitHub Pages at <https://stkeights.github.io/nrp-foundry/>.

## Crates & License Matrix

| Crate | Version | License | Internal Dependencies | Path |
| --- | --- | --- | --- | --- |
| [`libdeflate_nrp`](https://stkeights.github.io/nrp-foundry/crates/libdeflate_nrp/) | `0.4.1` | `MIT` | — | [`crates/libdeflate_nrp`](crates/libdeflate_nrp) |
| [`miniz_nrp`](https://stkeights.github.io/nrp-foundry/crates/miniz_nrp/) | `0.4.1` | `MIT` | — | [`crates/miniz_nrp`](crates/miniz_nrp) |
| [`ogg_nrp`](https://stkeights.github.io/nrp-foundry/crates/ogg_nrp/) | `0.3.1` | `BSD-3-Clause` | — | [`crates/ogg_nrp`](crates/ogg_nrp) |
| [`zfp_nrp`](https://stkeights.github.io/nrp-foundry/crates/zfp_nrp/) | `0.4.1` | `BSD-3-Clause` | — | [`crates/zfp_nrp`](crates/zfp_nrp) |
| [`zstd_nrp`](https://stkeights.github.io/nrp-foundry/crates/zstd_nrp/) | `0.4.1` | `BSD-3-Clause OR GPL-2.0-only` | — | [`crates/zstd_nrp`](crates/zstd_nrp) |
| [`opal_nrp`](https://stkeights.github.io/nrp-foundry/crates/opal_nrp/) | `0.3.1` | `MIT` | `miniz_nrp` | [`crates/opal_nrp`](crates/opal_nrp) |
| [`openexr_nrp`](https://stkeights.github.io/nrp-foundry/crates/openexr_nrp/) | `0.4.1` | `BSD-3-Clause` | `libdeflate_nrp` | [`crates/openexr_nrp`](crates/openexr_nrp) |
| [`rustb-vorbis`](https://stkeights.github.io/nrp-foundry/crates/rustb-vorbis/) | `0.3.1` | `MIT OR Unlicense` | `ogg_nrp` | [`crates/rustb-vorbis`](crates/rustb-vorbis) |
| [`theora_nrp`](https://stkeights.github.io/nrp-foundry/crates/theora_nrp/) | `0.3.1` | `BSD-3-Clause` | `ogg_nrp` | [`crates/theora_nrp`](crates/theora_nrp) |
| [`stb_image_nrp`](https://stkeights.github.io/nrp-foundry/crates/stb_image_nrp/) | `0.4.1` | `MIT OR Unlicense` | `libdeflate_nrp` (dev: `miniz_nrp`, `stb_image_write_nrp`) | [`crates/stb_image_nrp`](crates/stb_image_nrp) |
| [`stb_image_write_nrp`](https://stkeights.github.io/nrp-foundry/crates/stb_image_write_nrp/) | `0.4.1` | `MIT OR Unlicense` | `libdeflate_nrp`, `miniz_nrp` | [`crates/stb_image_write_nrp`](crates/stb_image_write_nrp) |
| [`tinyexr_nrp`](https://stkeights.github.io/nrp-foundry/crates/tinyexr_nrp/) | `0.5.1` | `BSD-3-Clause` | `miniz_nrp`, `zfp_nrp`, `openexr_nrp` | [`crates/tinyexr_nrp`](crates/tinyexr_nrp) |
| [`rustbcx`](https://stkeights.github.io/nrp-foundry/crates/rustbcx/) | `0.9.1` | `Apache-2.0` | `miniz_nrp`, `stb_image_nrp`, `stb_image_write_nrp`, `tinyexr_nrp`, `zstd_nrp` | [`crates/rustbcx`](crates/rustbcx) |

Each crate retains its own `LICENSE` (and any `COPYING`, `NOTICE`, or auxiliary license files such as `rustbcx/LICENSE-*.txt`) under `crates/<name>/`.

## Building & Testing

```bash
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

Because every sibling dependency uses both `version` and `path = "../<dep>"`, the workspace builds and tests completely offline while preserving crates.io metadata.
