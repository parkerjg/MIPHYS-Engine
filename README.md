# MIPHYS Engine v0.4

The standalone CLI and the optional WEBWORLD HD pathway use the same `runtime/` sources. WEBWORLD retrieves a pinned GitHub commit, verifies its SHA-256 inventory and stages those files for the cluster. Jobs record the runtime digest and, for WEBWORLD runs, the pinned commit in `engine-run.json`. Local CLI runs record a null commit because a working tree can differ from Git.

For new WEBWORLD HD On-the-fly jobs, v0.4 distributes detector-pair setup across the selected MPI allocation. Its coordinator prepares and verifies any compact #12 response once per acquisition. See the [HD I/O audit](docs/hd-io.md) for the input contract, remaining disk I/O and qualification commands.

Research software for discrete PET acquisition and three-dimensional OSEM reconstruction. This first extraction runs the production HD single-allocation AB6 implementation on Linux with Python, C++ and MPI. A small synthetic scanner, phantom, measurement generator and independent dense numerical check are included.

**Start here.** Build on the machine that will run the example. The example needs no website, PHP, database, scheduler, user account or external scanner files. It uses a full native grid, three iterations and eight angular subsets, as in the extracted HD implementation.

## Build

Use Python 3.12, Bash, a C++17 compiler with OpenMP, and the development headers and launcher for the same MPI installation. On Debian or Ubuntu, packages typically include `build-essential`, `python3-venv`, `openmpi-bin` and `libopenmpi-dev`. On Windows use a Linux environment such as WSL2 for computation. Keep runs on a filesystem that supports hard links and file locks.

From the repository root on a Linux machine with those prerequisites installed, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build.py --verify
python build.py
```

The build checks the release inventory and compiles `wire.so`, `miphys_osem.so` and `tof311.so` in `runtime/`. The default wrappers are `mpicc` and `g++`. Set `MPI_CC` and `CXX` to change compilers. The production flags include `-march=native`. Build for the intended compute nodes and use matching CPU and MPI environments. Finish building before starting a job.

## Run a complete experiment

Use a fresh folder for each acquisition. The example uses two local MPI ranks. If only one slot is available, append `--ranks 1` to the fixture generation command.

```bash
python examples/make_fixture.py runs/demo --mode ultrafast
python acquisition.py runs/demo/acquisition/ab6 --then runs/demo/recon --trace
python examples/check_fixture.py runs/demo
```

The example builds a verified 16-face, 96-crystal scanner with 2,000 incident detector pairs and a 12 × 12 × 2 activity grid. The 60-second F-18 simulation yielded **64,893** coincidences with the reference software and seed 781. The checker tests measured counts, forward predictions on occupied bins, eight sensitivity volumes, backprojection numerators, and all 24 subset images against a dense NumPy calculation. Without `--trace`, it checks the readout and the three iteration images.

- Open `runs/demo/recon/reconstruction.nii` for the final FP64 volume in scanner coordinates.
- Inspect `runs/demo/acquisition/readout/blocks.json` for detector blocks, units, exposure and measurement provenance.
- Inspect `runs/demo/acquisition/ab6/batch-status.json` for completion and resident resource reuse.
- Inspect `runs/demo/recon/summary.json` and `timings.tsv` for checksums, iteration records and per-rank timing.

## Run acquisition and reconstruction separately

This example generates an ordered incident pair list directly from the scanner and grid. No saved voxel projector is required for either stage. See [On-the-fly](docs/on-the-fly.md) for the data boundary, optional effects and recovery rules.

```bash
python examples/make_fixture.py runs/separate --mode onfly --expected
python acquisition.py runs/separate/acquisition/ab6
python reqon.py runs/separate/recon --input runs/separate/acquisition/readout --trace
python examples/check_fixture.py runs/separate
```

The two commands start separate MPI sessions. The reconstruction consumes an existing readout and its frozen metadata. The dense checker also reads the original activity so that it can independently predict the counts. Use `--then STAGE` for each additional prepared reconstruction in a shared session. UltraFast holds compatible geometry across stages in that session.

## Execution choices

| Mode | Behavior |
| --- | --- |
| `ultrafast` | Keep rank-owned geometry and reusable operators resident across compatible stages. |
| `conventional` | Process precomputed coefficients in the groups specified by the execution plan. |
| `onfly` | Keep incident pairs local to the allocation and compute 16-ray finite-face geometry on demand. |

Choose the mode when preparing the plan. The engine checks placement and eligibility before using it. The example accepts `--expected` to replace sampled integer counts with noise-free expected counts. Full-size traces can consume substantial storage. Enable them only for diagnostics.

For production-sized input, use a prepared HD stage as described in [the input guide](docs/inputs.md). The included example is a working reference for building the files programmatically. This release does not translate arbitrary WEBWORLD exports or create all production scanner, detector-response and background caches. Browser execution, Monte Carlo acquisition, listmode import and other OSEM schedules remain outside v0.4.

## Verification and release

```bash
python -m unittest discover -s tests -v
python tests/qualify.py
```

See [local numerical results and their limits](docs/validation.md), [source and data provenance](docs/provenance.md), and [GitHub release process](docs/github.md). This is a research development snapshot. No open-source license has been selected for this distribution.
