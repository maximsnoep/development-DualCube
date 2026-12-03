# A Robust Pipeline for Polycube Segmentation of Meshes with Arbitrary Genus

## Getting Started

This project requires the Rust programming language and the Cargo package manager. The recommended installation method is [rustup](https://rustup.rs/).

Meshes of positive genus also need two external programs:
- [TetGen](https://github.com/TetGen/TetGen) (genus >= 1): for tetrahedralization.
- [DiskScissors](https://github.com/SteffenHinderink/DiskScissors) (genus ≥>=2): for certifying volume-contractibility of skeleton loops.

Both are found on `PATH`, or through the environment variables `TETGEN_EXECUTABLE` and `DISKSCISSORS_EXECUTABLE`.

## How to Run

Release build:
```
cargo run -p gui --release
```
