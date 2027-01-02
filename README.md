# MIPHYS Engine v0.10

Simulate discrete PET measurements and reconstruct them with three-dimensional ordered-subsets expectation maximization (OSEM). Supply your own scanner, optional scene, source, acquisition settings and reconstruction recipes as separate files. The Engine builds execution plans locally. A Linux checkout with Python, a C++ compiler and MPI can run the examples without a website account or a saved system matrix.

[Twelve effects and correction choices](docs/effects.md) · [Input formats](docs/file-formats.md) · [Saved geometry](docs/stored.md) · [MPI planning](docs/layout.md) · [Validation](docs/validation.md) · [Provenance](docs/provenance.md)

## Select the physics once

Set acquisition effects in the settings file and corrections in each reconstruction recipe. Keep scanner calibration, material labels, attenuation and source activity in separate inputs. Use the same recipe for an inline comparison or an independent reconstruction. The [effect catalog](miphys/effects.json) defines the shared names. Projection strategy and MPI placement are execution options.

Each [reconstruction recipe](docs/file-formats.md#reconstruction) sets its own positive integer iteration count and 1, 2, 4 or 8 subsets. Keep `"algorithm": "osem"` for every schedule. One subset gives MLEM. Existing 3 × 8 recipes work unchanged. To compare several recipes on one acquisition, repeat `--recon` with `acquisition.py` or `--settings` with `reqon.py`.

All twelve HD effects are available across two compatible detector configurations. The geometric model can include #5 and #6. The directional #12 model includes efficiency losses and positioning, so it excludes those two switches. See the [parameter guide](docs/effects.md) for the acquisition and reconstruction fields.

## Share setup across recipes

Pass the recipes together to either entry point. Engine v0.10 keeps their order. A standalone acquisition with inline recipes passes counts and available backgrounds directly to reconstruction in RAM while saving the packed readout for independent use. A new ReQon job verifies the saved measurement before reuse.

For on-the-fly projection, consecutive recipes with the same linear operator can reuse native sensitivities and detector routing. Changing the subset count regroups the eight native bins. Changing attenuation or the detector model rebuilds sensitivity. An intervening #12-off comparison can still leave the original directional weights available for #12-on reconstruction.

Inspect `acquisitionEffects` in `batch-status.json` for the sealed acquisition. Each reconstruction's `summary.json` reports `setupReuse` and `setupSecondsByPhase`. See the [memory and I/O notes](docs/hd-io.md) for reuse limits. No new command-line switches are needed.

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

## Reconstruct an existing WEBWORLD acquisition

Run `reqon.py` against the completed HD acquisition on the filesystem where it was made. Use the folder containing `ab6-measurement.json` as `--input`. ReQon reads the measured detector blocks directly, uses the acquisition's frozen scanner and creates a fresh reconstruction plan. It needs no scanner export, source, website session or previous reconstruction. Leave the original files in place and choose a new output directory outside them.

For a small dataset on a local MPI host, replace the acquisition path and adjust resources to suit the data.

```bash
acq=/absolute/path/to/acquisition
python3 reqon.py --input "$acq" --settings examples/files/recon-on.json \
  --strategy onfly --ranks-per-node 2 --memory-gib 8 --output runs/replay --check
```

Remove `--check` to execute. In Python, call `miphys.reconstruct(input=acq, settings="examples/files/recon-on.json", output="runs/replay", ranks=2)`. Continue passing the original `--scanner` for standalone Engine acquisitions.

For **Big Red 200**, use the [ReQon Slurm script](examples/br200-reqon.sbatch) from a clean checkout. It builds in the job. Replace JOB_ID with your completed WEBWORLD acquisition or standalone `hd_inline` job number and ACCOUNT with your allocation. For a standalone job the script reads the scanner from `runs/JOB_ID/inputs/scanner.json` in the acquisition checkout. Supply `--scanner FILE` if you kept it elsewhere.

```bash
acq=$(bash examples/br200-reqon.sbatch --resolve JOB_ID) &&
bash examples/br200-reqon.sbatch --check "$acq" examples/files/recon-off.json examples/files/recon-on.json
```

Review the printed path, measurement digest, physics and memory estimate. With the same shell and inputs, submit both reconstructions in one independent job. For a single reconstruction, supply just one recipe in both commands.

```bash
sbatch -A ACCOUNT examples/br200-reqon.sbatch "$acq" examples/files/recon-off.json examples/files/recon-on.json
```

Both `recon-on.json` and `recon-off.json` request matched randoms (#8) and three iterations of eight subsets with attenuation correction off. They differ in directional response (#12). Use `recon-basic.json` to disable all three corrections. See [compatibility, I/O and verification](docs/webworld.md) for other settings and for locating the acquisition without Slurm accounting.

## Run an exported experiment

The file interface accepts a resolved scene, a calibrated scanner, a scan-start activity volume, acquisition settings and ordered reconstruction recipes. An HD experiment ZIP transports these independent inputs. It contains no executable code or projector. You can also supply the files directly.

In WEBWORLD, open the experiment in Experiments and select **Experiment library → Export for MIPHYS Engine 0.8.1**. Review the download before sharing it. The archive contains your response probabilities, activity and optional quantitative references. With additional effects it may include material labels, a detector spectrum or a measured scanner profile. Retain the original ZIP for reproduction. Use a new destination directory when unpacking.

```bash
python3 -m miphys.bundle miphys-experiment-0.8.1.zip inputs
f=inputs
python3 acquisition.py --check --strategy onfly \
  --scanner "$f/scanner.json" --scene "$f/scene.json" --source "$f/source.json" \
  --settings "$f/acquisition.json" --recon "$f/recon-01.json" --recon "$f/recon-02.json" \
  --nodes 16 --ranks-per-node 48 --memory-gib 240 --output runs/measurements
```

The example checks a two-recipe experiment. Match the number and order of `--recon` arguments to `experiment.json`. Omit `--check` and supply `--mpi` under the appropriate MPI launcher to acquire on multiple nodes. For a local run, use one node and a rank count and memory limit suitable for the computer and input.

### Big Red 200

Run from a clean v0.10 checkout with the ZIP in the parent directory. The [Slurm example](examples/br200-hd.sbatch) loads the site modules and builds on the compute node. It reads the ZIP directly, so skip manual unpacking for this workflow. Replace ACCOUNT with the allocation.

```bash
bash examples/br200-hd.sbatch --check ../miphys-experiment-0.8.1.zip
sbatch -A ACCOUNT examples/br200-hd.sbatch ../miphys-experiment-0.8.1.zip
```

Engine v0.10 reads v0.8.1 exports directly. For a table touching a voxel volume with a known exterior material, read [support contact](docs/file-formats.md#support-contact). Supply the same optional `--support-background-cm-inv MU` after the ZIP in both commands. Without it, the strict separation check remains in effect.

Confirm the export version, acquisition effects, grid, isotope, activity, expected or sampled counts, recipe order and memory estimate before submitting. For #3, check that the original attenuation dimensions and `affineMm` are present. They may differ from the emission grid. A failed export leaves any previous ZIP unchanged. See [attenuation geometry](docs/file-formats.md#attenuation-geometry) for details. The example requests 16 nodes with 48 ranks and 240 GiB per node for up to 8 hours. It launches a single MPI step for detector setup, acquisition and every exported reconstruction. The actual routing and memory check runs in MPI. Keep the ZIP and checkout unchanged through completion. Use separate checkouts for concurrent builds.

To check a different allocation before submitting, see [Slurm layout options](docs/layout.md#checking-another-slurm-layout). Read `hd-JOBID.log`. The job keeps the verified inputs in `runs/JOBID/inputs/`, the shared measurements in `runs/JOBID/acq/readout/` and images under `runs/JOBID/acq/recon-NN/`. For two recipes, expect `PASS 3 stages`. Each reconstruction summary should report `iterations × subsets` completed updates, or 24 for a 3 × 8 recipe. Check `acq/ab6/batch-status.json` for the build commit and readout digest. These checks verify execution and reuse. Compare the images separately when qualifying a new scanner.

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

Pass the completed measurement directory, the same scanner and one or more reconstruction recipes in the desired order. Use a fresh output path each time.

```bash
python reqon.py \
  --scanner examples/files/scanner.json --input runs/measurements \
  --settings examples/files/recon-off.json --settings examples/files/recon-on.json \
  --strategy onfly \
  --ranks-per-node 2 --memory-gib 8 --output runs/repeat
```

Use one `--settings` argument per recipe. Two recipes produce `runs/repeat/recon-01/` and `runs/repeat/recon-02/`. With one recipe, files stay directly under `runs/repeat/`. Each reconstruction starts from its own initial image. Compatible stages reuse the measured counts in RAM. Each `summary.json` reports `measurementAccess` as `loaded` or `resident`.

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
    settings=[f / "recon-off.json", f / "recon-on.json"], strategy="onfly",
    ranks=2, memory_gib=8, output="runs/python-recon",
)
print(result / "recon-02" / "reconstruction.nii")
```

The optional `projector` keyword supplies a saved V2 weights directory. Omit `recon` for acquisition alone. To inspect individual files, use `from miphys import inputs` and call `inputs.scanner(path)`, `inputs.scene(path)`, `inputs.source(path, scene_path=scene)`, `inputs.acquisition(path)` or `inputs.reconstruction(path)`. The [file guide](docs/file-formats.md) includes a NumPy volume generator and details of dimensions, units, coordinates, calibration and count settings.

## Outputs

| Location relative to the acquisition | Contents |
| --- | --- |
| `ab6/batch-status.json` | All-stage status and completed stage count. A complete acquisition can coexist with an unfinished reconstruction. |
| `ab6/engine-run.json`, `ab6/file-inputs.json` | Runtime digest, driver hashes, input identities, chosen strategy, memory estimate and ordered recipes |
| `ab6-measurement.json`, `readout/blocks.json` | Measurement seal, detector-pair inventory, physical count totals and exposure metadata |
| `readout/arrays-v150.json`, `readout/values-*.npybin` | Indexed, lossless NumPy records in one stream. `iter_counts` yields zero-based face pairs and raw expected FP64 or sampled int64 count arrays. |
| `recon-01/`, `recon-02/` | One directory per requested reconstruction. Each contains `reconstruction.nii`, `summary.json`, iteration images and timings. |

Independent ReQon keeps the original single-recipe layout. With one `--settings` argument or `settings=f / "recon-on.json"`, the image is `reconstruction.nii` directly in the output directory. With multiple recipes, each gets its own `recon-01/`, `recon-02/` and so on in input order. The shared `batch-status.json` and `file-inputs.json` stay at the output root. Each reconstruction has a `reqon-readout.json` receipt identifying the reused measurement.

Keep the complete measurement directory at its original absolute path. It contains scanner metadata, correction inputs and measurement identities. A saved V2 projector must also remain at its original path. Absolute paths participate in the seals in this release. Keep your original source separately if you want to repeat the simulation. ReQon needs only the frozen acquisition metadata and correction data alongside the measured counts and matching scanner.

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

HD uses physical-crystal rings and the full native XYZ grid. For a #12-off comparison against directional measurements the solver reports and excludes structural zeros. Read the support audit with the images. Stored timing needs a V2 geometry with verified v311 data. Full-angular v313 support covers replay with existing weights.

Existing [prepared AB6 stage commands](docs/inputs.md) remain available. WEBWORLD input is limited to the completed HD acquisitions described above. Monte Carlo and listmode inputs are outside this release. Browser and scheduler interfaces are maintained separately.

```bash
python -m unittest discover -s tests -v
python tests/qualify_files.py
python tests/qualify_iterations.py
python tests/qualify_webworld.py
python tests/qualify_backgrounds.py
```

The MPI qualification scripts need two MPI slots. Use `--trace` on small runs for subset-level diagnostics. Traces can consume substantial storage. See [qualification details](docs/validation.md) and the [release process](docs/github.md). This is a research development version. No project software license has been selected.
