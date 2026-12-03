# A Robust Pipeline for Polycube Segmentation of Meshes with Arbitrary Genus

## Getting Started

This project requires the Rust programming language and the Cargo package manager. The recommended installation method is [rustup](https://rustup.rs/).

Meshes of positive genus also need two external programs:
- [TetGen](https://wias-berlin.de/software/tetgen/) (genus ≥ 1): tetrahedralizes the volume.
- [DiskScissors](https://github.com/SteffenHinderink/DiskScissors) (genus ≥ 2): certifies the skeleton.

Both are found on `PATH`, or through these environment variables:

| Variable | Meaning |
|---|---|
| `TETGEN_EXECUTABLE` | Path to `tetgen` |
| `DISKSCISSORS_EXECUTABLE` | Path to `diskscissors` |
| `DISKSCISSORS_JOBS` | Parallel DiskScissors runs (default: all cores) |

On Linux, build both and point the variables at the binaries, e.g. `export TETGEN_EXECUTABLE=~/.local/bin/tetgen`.
On Windows, a path ending in `.exe` runs natively; any other path is run inside WSL (as a Linux path), so Linux builds in WSL work too.

## How to Run

Release build:
```
cargo run -p gui --release
```
