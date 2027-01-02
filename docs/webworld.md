# Independent ReQon for WEBWORLD HD data

Use this workflow when you already have detector measurements. The [experiment ZIP workflow](../README.md#run-an-exported-experiment) starts a new acquisition from a description of the experiment.

## Selecting a measurement

Use a trusted acquisition directory on the same filesystem, at its original absolute path. The Engine CLI and Python API also accept its `detector-readout-9x9` or `detector-readout-ab6-geometric` subdirectory. The site remains responsible for managing and retaining that data.

On Big Red 200, `bash examples/br200-reqon.sbatch --resolve JOB_ID` checks your Slurm accounting record for a completed acquisition. For a WEBWORLD `miphys_cached_acquisition` job it returns the working directory. For a standalone `hd_inline` job it returns the `runs/JOB_ID/acq` directory under that job's checkout. It never searches the scratch tree. If the record has expired, set `acq` to the absolute acquisition folder, then follow the [check and submission commands](../README.md#reconstruct-an-existing-webworld-acquisition). A combined run has one acquisition directory and separate reconstruction directories. Use the acquisition.

The Slurm example takes the acquisition directory or job ID, one or more recipe paths in order and optionally a projection strategy last. Resolving the ID on the login node keeps Slurm accounting out of the compute step. WEBWORLD inputs use the sealed scanner. For standalone inputs the script looks for `../inputs/scanner.json` relative to the acquisition folder. Supply `--scanner FILE` if the matching scanner is elsewhere.

The job requests 16 nodes, 48 MPI ranks per node, 240 GiB per node and eight hours. To plan another layout use `bash examples/br200-reqon.sbatch --check --layout N R G "$acq" RECIPE` with the same recipes and strategy as the job. Here N is the number of nodes, R is the rank count per node and G is GiB per node. Override the corresponding Slurm options at submission. The actual job reads its allocated resources. Keep the checkout, recipes and original files unchanged until the job finishes.

## Accepted inputs

- A completed, native full-grid discrete HD acquisition with the AB6 inline v2 receipt, matching request, geometry, count model when enabled and detector inventory. This includes the geometric and calibrated #12 operators with compatible acquisition physics. Standalone Engine datasets still use the matching scanner file.
- Each [recipe](file-formats.md#reconstruction) specifies a positive integer iteration count and 1, 2, 4 or 8 subsets. Choose corrections with the same [effect names](effects.md) as the inline recipes. A correction requires the corresponding acquisition physics. Reference #8 backgrounds and #12 tables must still be present when those effects were simulated. Preserve the original #3 map and transmission records for attenuated data.
- Starting with Engine v0.10.1, `reqon.py` accepts WEBWORLD's explicit AB6 v2 contract for matched scatter (#4) and rate effects (#9), as well as older sealed WEBWORLD requests without a contract field. Keep the original background and survival tables even for comparisons with a correction disabled. See the [example recipe](../README.md#reuse-matched-scatter-and-electronics-data).
- Use `onfly` for a pair-only or MPI scanner. A compatible saved V2 acquisition can also be reconstructed with `onfly` using its scanner metadata and pair identities. For `ultrafast` and `streaming`, retain the original coefficient files. Stored-mode layout and split verification limits still apply.
- Older unsealed acquisitions, calibration jobs, browser data, Monte Carlo, vendor listmode and relocated data are outside this interface. Missing files or incompatible identities require the correct original data. The reader never initiates an acquisition or repairs scratch files.

## I/O and results

The coordinator verifies the acquisition request, measurement seal, scanner and readout manifest during planning. `--check` creates no reconstruction directory. It avoids walking individual measurement files or reading all coefficients. A passing plan cannot prove all scratch files are present. During execution the reader checks each detector block's dimensions, type and SHA-256 as it loads the original observations. Sampled integer counts are normalized to rates in RAM for OSEM. `miphys.iter_counts(acq)` yields original values, one face pair at a time.

On-the-fly projection regenerates incident pairs in MPI memory and checks the ordered chunk hashes against the frozen inventory. It reads no saved voxel coefficients or pair payloads. The compact #12 tables are shared through MPI. Legacy acquisitions may require individual detector-block files and legacy #3 scalar files. The input storage format determines those reads. There is no repack, second counts dataset, new projector or staging of the website's code.

The Slurm example writes `reqon-JOB_ID.log` and `runs/reqon-JOB_ID/` under the checkout, using the **new** job number. One recipe keeps the original layout with all files at the output root. For multiple recipes, the per-recipe files go under `recon-01/`, `recon-02/` and so on in argument order.

| Location | File | Evidence |
|---|---|---|
| Root | `file-inputs.json` | Original acquisition and readout paths, measurement and scanner identities, ordered recipes, driver hashes and planning budget |
| Root | `batch-status.json` | Engine commit from a clean Git build, runtime digest and one completed stage per recipe |
| Per recipe | `reqon-readout.json` | `action` equals `reused`, `acquisitionSeconds` equals zero and `readoutSha256` matches the original `ab6-measurement.json` |
| Per recipe | `summary.json` | Readout digest, measured array identity, observation access (`loaded` or `resident`), corrections and `completedUpdates` equal to `iterations × subsets` |
| Per recipe | `reconstruction.nii` | Final reconstruction |

For a matched comparison, compare the original inline summary's `readoutSha` and `measuredSha` with those of the new run using the same recipe. Verify the image values separately. Differences in rank layout or projection strategy can change floating-point reduction order. A matching measurement digest alone does not establish image equivalence.
