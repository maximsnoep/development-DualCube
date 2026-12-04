# DualCube: Robust Polycube Maps
> Maxim Snoep ([ALGO](https://algo.win.tue.nl))<br>
> Bas Paardekooper ([ALGO](https://algo.win.tue.nl) and [NLR](https://www.nlr.org/nl/))<br>
> Stevie-Ray Janssen ([NLR](https://www.nlr.org/nl/))<br>
> Bettina Speckmann ([ALGO](https://algo.win.tue.nl))<br>
> Kevin Verbeek ([ALGO](https://algo.win.tue.nl))<br>

**DualCube** is a research-oriented implementation of robust algorithms for polycube map construction.[^1][^2]

It provides:
- robust polycube segmentations on triangle meshes,
- an interactive GUI for visualization and manual interaction,
- automatic initialization for higher-genus inputs using skeletons,

Work in progress:
- a lightweight CLI for batch processing

[^1]: SNOEP M., SPECKMANN B., VERBEEK K.: Polycubes via dual loops. In _Proceedings of the 2025 SIAM International Meshing Roundtable (IMR)_ (2025). [doi:10.1137/1.9781611978575.7](https://doi.org/10.1137/1.9781611978575.7)
[^2]: SNOEP M., SPECKMANN B., VERBEEK K.: Robust construction of polycube segmentations via dual loops. In _Proceedings of the 2025 Symposium on Geometry Processing (SGP)_ (2025). [doi:10.1111/cgf.70195](https://doi.org/10.1111/cgf.70195)

## Getting Started

### Prerequisites

DualCube requires the Rust programming language and the Cargo package manager. The recommended installation method is [rustup](https://rustup.rs/). To download or update the repository, you will also want [git](https://git-scm.com/install/).

#### Higher-genus inputs

Meshes with higher-genus (genus >= 1) are initialized from a skeleton, which needs two external programs:
- [TetGen](https://github.com/TetGen/TetGen) (genus >= 1): for tetrahedralization.
- [DiskScissors](https://github.com/SteffenHinderink/DiskScissors) (genus >= 2): for certifying volume-contractibility of skeleton loops.

Both are found on `PATH`, or through the environment variables `TETGEN_EXECUTABLE` and `DISKSCISSORS_EXECUTABLE`.

### Clone the project

To clone the development repository:
```
git clone https://www.github.com/maximsnoep/DualCube
cd DualCube
```

To clone the official stable repository:
```
git clone https://www.github.com/tue-alga/DualCube
cd DualCube
```

### Update to the latest version

```
git pull
```

## How to Run

This workspace contains separate `gui` and `cli` packages, so the recommended way to run them is with package-based Cargo commands using `-p ...`. By default, `cargo run` uses the `dev` profile. For optimized runs, use `--release`.

### Run the GUI

```
cargo run -p gui
```

Release build:
```
cargo run -p gui --release
```

### Run the CLI

```
cargo run -p cli
```

Release build:
```
cargo run -p cli --release
```

## Status

DualCube is an active research codebase intended for experimentation, visualization, and batch testing. Interfaces, workflows, and file formats may continue to evolve.

## License

DualCube is licensed under the [MIT License](LICENSE).
