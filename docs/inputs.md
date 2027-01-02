# Running prepared HD jobs

For standalone v0.8 commands with separate files see the [README](../README.md) and [file formats](file-formats.md). This page describes the older positional stage interface only.

The prepared interface retains the HD plan format and file identities. Start with `examples/make_fixture.py` to see every field populated for a supported geometric scanner. Run only trusted, locally prepared scientific plans. They contain filesystem paths and can reference large arrays.

For a matrix-free run see [On-the-fly](on-the-fly.md). The scanner plan can point to a verified pair-only directory. The original saved geometry format remains valid for previously acquired HD data.

## Stage directory

Both command-line entry points take a **stage directory** as their first argument. A stage has three files.

| File | Required role |
| --- | --- |
| `request.json` | Reconstruction-shaped AB6 request with the absolute acquisition directory, cache identity, correction flags, native grid selection, iterations and subsets. The acquisition stage uses this same shape to select the shared operator. |
| `scanner-plan.json` | Detector dimensions, ordered incident pair spans, geometry root, checked manifests, and any detector-response or timing references. |
| `execution.json` | Absolute stage and plan paths, matched readout path, mode, node and rank counts, threads per rank and contiguous LOR assignments. |

The acquisition stage lives at `<acquisition>/ab6`. Its parent contains the scientific acquisition request and the activity array `truth.npy` in Z, Y, X order. Use a sibling readout directory inside the acquisition directory. Each reconstruction uses its own fresh stage. The template has one at `<case>/recon`.

The CLI expects complete, already prepared AB6 inputs. When a model needs attenuation factors, compact #12 tables, timing, positron-range kernels, randoms, scatter or electronics state, provide the corresponding frozen files and receipts. The engine retains the production identity and model checks. It cannot infer those files from a NIfTI, a scanner name or a generic experiment JSON. The website adapter continues to supply its existing preparation steps.

## Measurement boundary

The acquisition writes a complete readout in a temporary directory and verifies it before publication. The inline acquisition seal is `ab6-measurement.json`. Keep the parent request, scanner references, saved maps, blocks and manifests together. Absolute paths and exact request bytes participate in current identities. Prepare the case at its final location. A copied or edited plan can fail verification.

`reqon.py` reads the stage's `matchedReadout`. Optional `--input` asserts the selected directory matches this binding. The command requires existing measurements and never synthesizes missing observations. Use a new prepared reconstruction directory to try another supported correction recipe against the same data. The verified acquisition and readout can be shared across reconstructions.

The physical-count model stores sampled counts as integer detector-pair blocks and expected counts as FP64 blocks. The reader verifies block hashes and divides by the recorded exposure once. Keep counts, expected counts and normalized rates distinct. Use the [file-mode HM adapter](geant4.md) for separate measurement provenance, event selection, time model, calibration and backgrounds. A sparse or listmode dataset cannot be relabeled as a discrete block dataset.

## Launch and review

Use `--check` to check the release sources, stage layout and execution plan without launching MPI. Scientific payload checks, input compatibility, allocation and runtime validation continue during execution. The default launcher starts `mpiexec` locally for the planned ranks of a single node. To use an existing allocation, launch one Python process per planned MPI rank, using your site's supported MPI integration. For example, with a prebuilt two-rank plan on one node, run

```bash
mpiexec -n 2 python -u acquisition.py runs/demo/acquisition/ab6 --mpi --then runs/demo/recon
```

For Slurm use the site's MPI launch options and bind ranks according to the frozen plan. Replace the entire `mpiexec -n 2` prefix with the site launcher. Keep `--mpi` to prevent a nested launch. The release and all inputs must be visible at identical paths to every rank. Use one thread per rank for the supplied example and on-the-fly execution.

A separate launch rebuilds memory. Combine stages with repeated `--then` arguments when resident reuse matters. Each stage must have the same geometry, readout, execution mode and compatible layout. Check the first stage's `engine-run.json` for the initial release and plan identifiers, then `batch-status.json` for completion. A failed stage can have partial outputs. Preserve it for diagnosis and create a fresh stage for a retry. Never remove a live job's output or lock files.
