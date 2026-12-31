# MIPHYS Engine v0.5

Simulate discrete PET measurements and reconstruct them with three-dimensional ordered-subsets expectation maximization (OSEM). Supply your own scanner, source, acquisition settings and reconstruction recipes as separate files. The Engine builds execution plans locally. A Linux checkout with Python, a C++ compiler and MPI can run the examples without a website account or a saved system matrix.

[Input formats](docs/file-formats.md) · [Saved geometry](docs/stored.md) · [MPI planning](docs/layout.md) · [Validation](docs/validation.md) · [Provenance](docs/provenance.md)

## Build on Linux

Use Python 3.12, Bash, a C++17 compiler with OpenMP and matching MPI development headers, compiler wrapper and launcher. Build for the target CPU. The supplied build uses `-march=native`. Use a Linux environment such as WSL2 for computation on Windows.

From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build.py --verify
python build.py
```

The defaults are `mpicc` and `g++`. The build places three shared libraries and their receipt in `runtime/`. Build once before launching jobs. Rebuild after changing runtime versions, MPI installations or target CPUs.

## Acquire and run two reconstructions

The [example files](examples/files) describe a synthetic 96-crystal ring, F-18 activity, a 60-second acquisition with expected coincidences, randoms (#8) and directional detector response (#12). The first reconstruction omits the directional correction. The second enables it. Both include the randoms correction.

```bash
f=examples/files
python acquisition.py \
  --scanner "$f/scanner.json" --source "$f/source.json" \
  --settings "$f/acquisition.json" --strategy onfly \
  --recon "$f/recon-off.json" --recon "$f/recon-on.json" \
  --ranks-per-node 2 --memory-gib 8 --output runs/measurements
```

This launches one MPI job. It prepares the detector pairs and calibration, simulates one measurement dataset and runs the recipes in order. Omit both `--recon` arguments for acquisition alone. Add `--check` to preview inputs and per-node memory without creating output. The engine checks actual pair counts and routing inside MPI. A dry run checks metadata and estimates. It cannot prove every payload is intact or predict peak usage exactly.

The example yields 2,000 accepted incident pairs and approximately 41,548.83 expected coincidences. Fractional expectations are intentional. Set `poisson` to `true` in a new acquisition settings file for sampled integer counts.

## Reconstruct existing measurements

Pass the completed measurement directory, the same scanner and a reconstruction recipe. Use a fresh output path each time.

```bash
python reqon.py \
  --scanner examples/files/scanner.json --input runs/measurements \
  --settings examples/files/recon-on.json --strategy onfly \
  --ranks-per-node 2 --memory-gib 8 --output runs/repeat
```

ReQon creates a new plan from the sealed acquisition. No original activity image, source JSON, acquisition settings file, previous stage plan or website is needed. A missing readout stops the job. To change the scanner or simulated physics, acquire new measurements.

## Use Python

From the repository root, use the same filenames as the CLI. Each call launches one isolated local MPI session, returns the absolute output path on success and raises `subprocess.CalledProcessError` if the command fails. A successful `check=True` returns `None`. Use the CLI under a scheduler for multi-node work.

```python
from pathlib import Path
from miphys import acquire, reconstruct, iter_counts

f = Path("examples/files")
data = acquire(
    scanner=f / "scanner.json", source=f / "source.json",
    settings=f / "acquisition.json", strategy="onfly",
    recon=[f / "recon-off.json", f / "recon-on.json"],
    ranks=2, memory_gib=8, output="runs/python-data",
)
print(sum(block.sum() for faces, block in iter_counts(data)))
result = reconstruct(
    scanner=f / "scanner.json", input=data,
    settings=f / "recon-on.json", strategy="onfly",
    ranks=2, memory_gib=8, output="runs/python-recon",
)
print(result / "reconstruction.nii")
```

The optional `projector` keyword supplies a saved V2 weights directory. Omit `recon` for acquisition alone. To inspect individual files, use `from miphys import inputs` and call `inputs.scanner(path)`, `inputs.source(path)`, `inputs.acquisition(path)` or `inputs.reconstruction(path)`. The [file guide](docs/file-formats.md) includes a NumPy volume generator and details of dimensions, units, coordinates, calibration and count settings.

## Outputs

| Location relative to the acquisition | Contents |
| --- | --- |
| `ab6/batch-status.json` | All-stage status and completed stage count. A complete acquisition can coexist with an unfinished reconstruction. |
| `ab6/engine-run.json`, `ab6/file-inputs.json` | Runtime digest, driver hashes, input identities, chosen strategy, memory estimate and ordered recipes |
| `ab6-measurement.json`, `readout/blocks.json` | Measurement seal, detector-pair inventory, physical count totals and exposure metadata |
| `readout/arrays-v150.json`, `readout/values-*.npybin` | Indexed, lossless NumPy records in one stream. `iter_counts` yields zero-based face pairs and raw expected FP64 or sampled int64 count arrays. |
| `recon-01/`, `recon-02/` | One directory per requested reconstruction. Each contains `reconstruction.nii`, `summary.json`, iteration images and timings. |

Separate ReQon writes its reconstruction directly under its own output directory. Keep the complete measurement directory at its original absolute path. It contains scanner metadata, correction inputs and measurement identities. A saved V2 projector must also remain at its original path. Absolute paths participate in the seals in this release. Keep your original source separately if you want to repeat the simulation. ReQon needs only the frozen acquisition metadata and correction data alongside the measured counts and matching scanner.

## Strategies and resource limits

| Strategy | Acquisition input | Reconstruction |
| --- | --- | --- |
| `onfly` (default) | Native grid and ring geometry. Each rank generates its pairs in memory and traces 16 rays per pair. | Recreates the matched pairs inside MPI. No stored voxel coefficients. |
| `ultrafast` | Supply `--projector PATH` to a compatible, verified V2 weights directory. | Keeps rank-owned coefficients resident across the job. |
| `streaming` or `conventional` | Supply the same V2 inputs as UltraFast. | Reads groups of saved coefficients within the memory budget. Recorded internally as `conventional`. |

ReQon can switch between the two saved modes. On-the-fly acquisitions retain their matrix-free identity. See [a complete saved example](docs/stored.md). The default resource settings are one node, one MPI rank and an 8 GiB planning budget. The engine does not request scheduler resources itself.

To launch inside an existing allocation, match the launcher's rank count and consecutive ranks per node to the plan. Stage the built checkout and inputs on paths visible to the allocation. For example, on a host with two MPI slots, run

```bash
mpiexec -n 2 python -u acquisition.py --mpi \
  --nodes 1 --ranks-per-node 2 --memory-gib 8 \
  --scanner examples/files/scanner.json --source examples/files/source.json \
  --settings examples/files/acquisition-basic.json --output runs/geometry-only
```

For Slurm, replace the launcher prefix with the site's MPI-compatible `srun` invocation. Include `--mpi` to prevent a second launch. Use one CPU per rank and block placement. [Memory estimates](docs/layout.md) and [I/O behavior](docs/hd-io.md) describe the initial and resolved plans.

## Scope and tests

The file interface currently supports physical-crystal rings, native XYZ grids, expected or Poisson counts, optional randoms and a calibrated directional detector model. On-the-fly also supports a native voxel attenuation map (#3). HD uses the full native grid, three iterations and eight angular subsets. For #12-off comparison against directional measurements the solver reports and excludes structural zeros. Read the support audit with the images.

Existing [prepared AB6 stage commands](docs/inputs.md) remain available. Other legacy physics options still require prepared inputs. The file interface does not import arbitrary website jobs, Monte Carlo or listmode data. Browser and scheduler interfaces are maintained separately.

```bash
python -m unittest discover -s tests -v
python tests/qualify_files.py
```

The second command needs two MPI slots. Use `--trace` on small runs for subset-level diagnostics. Traces can consume substantial storage. See [qualification details](docs/validation.md) and the [release process](docs/github.md). This is a research development version. No project software license has been selected.
