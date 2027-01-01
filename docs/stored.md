# Using a saved V2 projector

Choose `ultrafast` for resident coefficients or `streaming` for memory-bounded groups. Both accept the same existing V2 weights directory. The engine records the historical strategy name `conventional` for streaming. An On-the-fly acquisition takes no projector path.

## Small reproducible example

From a built checkout, create a tiny V2 projector with the existing synthetic geometry example. Only its `weights` directory is used by the following file-based acquisition. The example has 96 crystals, a 12 × 12 × 2 grid, 2,000 accepted rows and 55,264 merged coefficients.

```bash
python examples/make_fixture.py runs/tiny-geometry --mode ultrafast

f=examples/files
python acquisition.py \
  --scanner "$f/scanner.json" --source "$f/source.json" \
  --settings "$f/acquisition.json" \
  --recon "$f/recon-off.json" --recon "$f/recon-on.json" \
  --projector runs/tiny-geometry/weights --strategy streaming \
  --ranks-per-node 2 --output runs/stored

python reqon.py \
  --scanner "$f/scanner.json" --input runs/stored \
  --settings "$f/recon-on.json" --strategy ultrafast \
  --ranks-per-node 2 --output runs/stored-repeat
```

Each output directory must be new. The two inline reconstructions use one MPI allocation with acquisition. Independent ReQon can switch between the two stored strategies while keeping the original scanner, calibration, projector and measurements. The projector location is recorded in the dataset. Keep it available at its original path. Both stored strategies accept the [HD effects](effects.md), including #3. New #3 acquisitions generate transmission factors in MPI. Stored #10 requires matching verified timing geometry.

## Supplying your own weights

Supply a complete `miphys-merged-angular-projector-v2` directory with its original Step 1 verification record. Required inputs include `manifest.json`, `identity.json`, `step1-verification.json`, `angular-distribution-v2.npz`, `detectors.npz` for randoms, and the original coefficient chunks. The native grid, FOV, center, slice spacing, acceptance bounds, physical detector coordinates and ordering must agree with the external files. A pair-only inventory or a compressed archive cannot be used as a weights directory.

The acquisition leaves the supplied weights untouched. The coordinator prepares requested #12 tables and #8 expectations within the allocation. Derived data goes into the acquisition directory. The projection and reconstruction ranks reuse these records. The public file interface never silently constructs a saved matrix. For details of the existing low-level geometry builder, see `python runtime/miphys_siddon_part1.py --help`. Its `--scene` input is the nested geometry scene format, distinct from the public scanner file.

## Verification and I/O

- `--check` reads metadata and verifies the scanner identity, Step 1 report, angular table checksum, manifest coverage and resource estimate. An unchanged manifest cannot establish that all coefficient files still exist.
- During a run the loader checks complete-chunk hashes as it reads pairs, offsets, voxel indices and FP64 coefficients. If a rank or streaming boundary splits a chunk, the coordinator checks its four payload files before projection. The extra check is limited to 128 split chunks and 8 GiB total. If exceeded, the plan is rejected. Try fewer ranks, increase the memory available for streaming groups or use On-the-fly for a fresh acquisition.
- Keep the projector immutable during execution. For an explicit full check after transfer or suspected storage damage, run the following command with the original geometry scene. This reads the entire saved geometry and can be expensive.

```bash
python runtime/miphys_projector_v2.py runs/tiny-geometry/weights \
  --scene runs/tiny-geometry/scene.json
```

The same [layout documentation](layout.md) describes per-node memory and chunk alignment. Full-scale shared-storage performance depends on the original matrix layout and the target cluster.
