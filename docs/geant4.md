# HM with Geant4

[Geant4](https://geant4.web.cern.ch/about/) is the external particle transport and interaction toolkit developed by the Geant4 Collaboration. MIPHYS defines the experiment and source, selects the physics configuration, assigns histories to MPI ranks, digitizes energy deposits, sorts coincidences, calibrates the measurement and reconstructs the image. Cite the Geant4 Collaboration for the transport physics. HD performs discrete projection. A detector response used in HD can come from an earlier Monte Carlo characterization.

## Choose the input

Use the [normal Engine build](../README.md#build-on-linux) and the same scanner, source, scene, acquisition and ordered reconstruction files as HD. Choose the matching files for one experiment. The Geant4 application contains the actual transport geometry and source. The Engine files define the imaging grid, correction models and calibration reference. The two exports must agree. Geometry, isotope and total activity checks alone cannot establish voxel-by-voxel equality of the emitting region, placement or materials.

| Available input | Additional software for that job |
|---|---|
| Trusted MIPHYS Geant4 project and application | External Geant4 installation and physics data on each transport node, Node.js 18+ for coincidence sorting |
| MIPHYS measured-listmode ZIP v1 or v2 | Node.js 18+ on reader nodes |
| The ZIP plus its matching WEBWORLD prepared-coincidence directory | Standard Engine dependencies |
| A completed Engine HM directory | Standard Engine dependencies and original scanner file |

A WEBWORLD experiment ZIP supplies the Engine inputs. It does not include the Geant4 application. To unpack an Engine ZIP once, run the following from the checkout. The examples below assume two exported recipes and prebuilt MPI libraries.

```bash
python3 -m miphys.bundle ../miphys-experiment.zip inputs
f="$PWD/inputs"
common=(--scanner "$f/scanner.json" --source "$f/source.json" --scene "$f/scene.json"
        --settings "$f/acquisition.json" --recon "$f/recon-01.json" --recon "$f/recon-02.json"
        --strategy onfly --ranks-per-node 2 --memory-gib 8)
```

Adjust resources to fit your scanner. Two ranks and 8 GiB are small example values. Omit both recipes for acquisition alone. Use a new output directory for each invocation. Add `--check` for a preview without output or transport. Payload checks run while reading events. When using prepared coincidences the preview also hashes the source ZIP to check its identity.

## Use existing events

```bash
python3 acquisition.py --method geant4 --listmode ../listmode.zip "${common[@]}" --output runs/hm
```

Append `--prepared /absolute/path/to/prepared` when you already have the corresponding `miphys-prepared-coincidences-v1` directory with its manifest and parts. The input stays in place. The Engine stores a packed integer measurement for reuse and preserves the original event archive unchanged. It does not write a second listmode copy.

## Launch new transport

Start with a trusted unpacked MIPHYS Geant4 project v1.1.0, including `manifest/export-manifest.json`, exported for conventional PET with full raw hits, v145 effects and history-addressed RNG. The current exported CMake project requires Geant4 11.3.2, CMake 3.20+ and C++17. Prepare the toolkit environment and datasets for the cluster. Build the experiment-specific application in a fresh directory. Building and running a project executes its code. Only use a project you trust.

```bash
set -eo pipefail
pkg=$(realpath ../geant4-project)
build=$(mktemp -d "$PWD/../miphys-g4-build.XXXXXXXX")
cmake -S "$pkg" -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target miphys_g4 --parallel 4
transport=(--geant4-project "$pkg" --geant4-executable "$build/miphys_g4")
python3 acquisition.py --method geant4 "${transport[@]}" "${common[@]}" --output runs/transport --check
python3 acquisition.py --method geant4 "${transport[@]}" "${common[@]}" --output runs/transport
```

Only the specified local executable runs transport. The Engine verifies each run receipt against the project identity, seed, requested history count and offset. Changing the exported experiment requires rebuilding the application. The first command group above defines `common`. For a project archived as a ZIP, extract it into a fresh directory first and set `pkg` to the directory containing the top-level CMakeLists.txt.

A new job writes `listmode.zip` and `transport.json` under the chosen output alongside the common acquisition. If transport completes and later processing fails, the completed archive can be supplied to a fresh import. Check the archive first. Never combine incomplete parts or reuse a failed output directory.

## Reconstruct independently

For a completed HM acquisition use the ordinary sealed readout. ReQon skips Geant4, listmode sorting and measurement creation.

```bash
python3 reqon.py --input runs/hm --scanner "$f/scanner.json" \
  --settings "$f/recon-01.json" --settings "$f/recon-02.json" \
  --ranks-per-node 2 --memory-gib 8 --output runs/replay
```

If you only have a MIPHYS measured-listmode archive, supply the acquisition definition alongside the reconstruction recipe. This imports events and saves the reusable measurement in the output. Reconstructions start at `recon-01/`. A second ReQon call can pass `--input runs/from-events` without the ZIP, source or acquisition settings.

```bash
python3 reqon.py --input ../listmode.zip --scanner "$f/scanner.json" \
  --source "$f/source.json" --scene "$f/scene.json" --acquisition-settings "$f/acquisition.json" \
  --settings "$f/recon-02.json" --ranks-per-node 2 --memory-gib 8 --output runs/from-events
```

The Python API accepts the same options with underscores. For example, use `acquire(method="geant4", listmode=archive, ...)` or supply `geant4_project` and `geant4_executable`. Use `reconstruct(input=archive, acquisition_settings=acquisition, source=source, scene=scene, ...)` for direct import. `iter_counts` returns integer detector blocks.

## Big Red 200

The existing acquisition script unpacks the Engine ZIP, includes all exported recipes and uses one Slurm allocation. It keeps its historical filename. From a clean Engine checkout with Node.js available, preview and then submit an existing archive as follows. Replace ACCOUNT and select a layout appropriate for your experiment.

```bash
args=(../miphys-experiment.zip --listmode ../listmode.zip)
bash examples/br200-hd.sbatch --check "${args[@]}"
sbatch -A ACCOUNT -J hm_inline --output=hm-%j.log examples/br200-hd.sbatch "${args[@]}"
```

For new transport replace `--listmode ../listmode.zip` in the array with `"${transport[@]}"` from the build step. Make the Geant4 environment and executable available to all allocated nodes. The Engine does not submit a job array. Reuse the original [ReQon script](../examples/br200-reqon.sbatch) with the completed job number or absolute acquisition path and your recipe files.

- The export fixes the history partition, RNG and clock. Transport concurrency is the smaller of the number of exported shards and MPI ranks. A one-shard export uses one transport rank. Review the printed concurrency before submitting. Reconstruction uses the full allocation.
- Set `MIPHYS_G4_TMPDIR` to an existing writable node-local directory. Otherwise the launcher uses `SLURM_TMPDIR` or Python's temporary directory. Confirm local space for raw hits and a compact part per active rank. Global rate effects also require space for an ordered event spool on the coordinator. The Engine RAM estimate excludes the external toolkit and raw scratch.
- Ranks reduce hits locally. The coordinator assembles a single v2 archive in history order. It computes the digest during writing. A new import reads an existing ZIP for its digest and verifies chunks as they are consumed. Prepared streams and ordinary chunks can use multiple readers. Global electronics preserve one continuous chronological state. The coordinator merge and chronological sorting can limit throughput.
- Acquisition and ReQon share the projector, sensitivity calculation, MPI routes and compatible setup caches. On-the-fly requires no stored coefficients. For Streaming or UltraFast supply matching V2 geometry through the CLI. These strategies govern the MIPHYS operator, independently of Geant4 particle tracking.

## Measurement definition and limits

The HM readout contract is `miphys-hm-counts-v1`. The common AB6 seal binds it to the scanner, request and indexed arrays. `readout/blocks.json` records the event selection, calibration, archive digest and measurement totals. `ab6/batch-status.json` reports stage progress. Review `model-support.json` with each reconstruction for excluded unsupported observations.

- This adapter accepts ordinary, unit-weight, single-isotope PET on physical-crystal rings. Keep the full emitting activity inside the native grid. The matching selection includes true coincidences plus scatter when #4 is enabled and randoms when #8 is enabled. Other classes and same-face exclusions are counted separately. This selection uses simulation truth. Vendor listmode, optical transport, intrinsic background, PsSource, special reference and phase-space replay exports are outside this contract.
- Measured detector IDs and signed time differences determine the bins. The solver sees observed integer counts divided once by the executed pair-equivalent exposure. For N emitted pairs the exposure is N divided by scan-start activity in Bq. For N parent decays multiply by the positron yield before dividing. The timed clock duration and equivalent integrated duration are recorded separately. A fixed-history sample need not equal the requested HD scan duration.
- The HD Poisson option is recorded and skipped for event measurements. The transport export supplies the history seed. Each measured event is digitized once. Energy selection, applied electronics, timing, grouping and crystal variation are checked against the relevant receipts. Timing width comparisons are recorded without adding jitter to existing data.
- #1 positron transport requires physical materials and native annihilation. #5 or #12 selects physical detector transport. #6 is the separate localization model. #12 in reconstruction selects the calibrated response in the shared operator. Scatter, randoms and survival terms are correction estimates. A global coincidence dead time above zero also requires #8 and uses a projected primary rate to estimate processor load. No HD projection supplies the measured observations.
- Direct sorting supports measured-listmode v1 and v2 gzip CSV chunks up to 256 MiB and 200,000 singles per chunk. Larger chunks require matching prepared coincidences. Keep the complete readout at its original path. Preserve the input archives and toolkit versions separately for reproducibility.

The implementation checks used synthetic hit records and the MIPHYS reduction and sorting conventions. They exercise software integration only. Physical validation and full-scale timing require real Geant4 runs.
