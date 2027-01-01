# HD I/O audit for Engine v0.9

The [inventory](hd-io.csv) covers the 171 runtime entries and the Python drivers and modules. Regenerate it with `python3 tests/inventory_hd_io.py > docs/hd-io.csv`. A static call site may use a RAM buffer. The inventory does not measure Lustre wait time or actual I/O.

New standalone acquisitions pack TOF planes and bit-packed pre-PSF support into separate indexed streams. Scatter histories and scalar scatter blocks also use indexed streams. Each timing bin uses a shared randoms expectation scaled for the active face pair. The application still writes durable measurements, required model inputs and receipts. Stored coefficient trees and prior WEBWORLD datasets retain their original layouts.

## Standalone file mode

The coordinator reads the activity into FP64 memory once. It supplies the same array to singles preparation and the forward operator. The acquisition records its digest without persisting the emission raster. Directional tables and common manifests travel through MPI. On-the-fly rank diagnostics go into a single JSON file. The array store packs face blocks into one sequential, indexed stream per readout. The coordinator validates each detector block as it loads the first reconstruction. It keeps one observation set in RAM for sequential recipes with the same sealed readout, timing selection and timing support. Each stage verifies the readout manifest and checks the normalized measurement digest against the first stage. Changing the timing representation releases the previous set before setup and reloads the necessary blocks. The cache lasts for one MPI job. Each new job checks the original payloads again. The randoms background has its own packed inventory. With #3 and directional #12, the coordinator broadcasts the original attenuation samples and singles source points from RAM. Workers reuse the staged scanner descriptors and send ordered contributions by MPI. This creates no per-detector files.

The `measurementAccess` field in each reconstruction summary distinguishes a new observation load from reuse in memory. Backgrounds, correction data and metadata can still require reads. Reserve `--trace` for small numerical tests. It saves each update and retains the prediction blocks of a whole logical subset before writing them. The production memory estimate excludes those diagnostic copies.

Temporary setup, native compilation, geometry metadata, any supplied attenuation map, results, timings and optional traces still involve file I/O. For stored projection, the existing V2 coefficient tree remains a dependency. See [saved geometry verification](stored.md) for its extra I/O and limits. The file-based changes leave prepared-stage readout storage compatible with prior versions.

## Inherited v0.4 behavior for prepared jobs

| Path | v0.4 behavior and remaining exposure |
|---|---|
| New HD On-the-fly in Experiments | One allocation. MPI ranks enumerate disjoint source chunks, gather counts, SHA-256 digests and bounded samples, then generate and verify the chunks they own. Boundary chunks can overlap ranks. The logical paths in the inventory are keys for RAM vectors. There is no per-chunk pair payload on scratch. No coefficient pruning. |
| Compact #12 | Rank zero compiles one table set inside MPI, tests up to 32 pairs against the existing native response, checks probability mass and the adjoint and publishes the compact files once. It uses /dev/shm when writable with more than 2.5 GiB free, otherwise a temporary directory. The executable cache stays on an executable filesystem. Tables use buffered RAM loads. Rank zero verifies the source and shares the active arrays down a binary tree with a payload digest. The compact data persists for independent reconstructions. The new launch path budgets 32 MiB of table files per rank and rejects larger tables. |
| Straight-ray #3 | The coordinator rasterizes one map in temporary storage. The rasterizer can map this temporary file. MPI distributes the map and ranks retain FP64 transmissions. A single manifest carries their checksums. ReQon regenerates and checks them even when reconstructing an attenuated measurement without correction. No scalar file per chunk. |
| #8 and source preparation | Rank zero prepares source-dependent work inside the allocation. The background source gets a buffered read. Packed background streams, source files and reports persist. Singles work can still dominate while other ranks wait. |
| Acquisition, OSEM and separate ReQon | RAM vectors and compact tables survive inline stages. Existing projection groups and iteration math are preserved. Measurement blocks, counts, images, timings and completion seals persist. ReQon reuses measurements. File-backed readout scales as the number of face pairs, up to 703 for 38 faces and potentially thousands on larger scanners. Reconstructions may reread those blocks. |
| Shared filesystem | Runtime staging, imports, compiled libraries, metadata, source volumes, optional calibration inputs and result writes remain. A frozen request and scanner metadata are shared via MPI. Existing rank-level audit logs count Python opens during projection, excluding setup. They do not measure system calls or byte ranges. |
| Saved V2, UltraFast, Conventional and legacy inputs | Existing layouts and checks remain. UltraFast loads resident coefficients at setup. Conventional can reread groups. Historical pair plans can still inspect thousands of files. The original scanner builder, saved attenuation, timing, response, rate and scatter paths retain file-backed caches. This release does not migrate those archives or change their formats. |
| Other corrections | Range kernels, Gaussian material maps, normalization and detector-specific data may access calibration files. Full angular transport, scatter, rate effects, TOF and standalone crystal calibration retain saved-geometry restrictions. Their mathematics is unchanged. |

## Reproduction

A new acquisition has a frozen scene and native configuration in `ramPlan.scene` and `ramPlan.estimate.configuration`. The request and all stages carry the same `mergedProjectorV286.mpiRecipe`. The acquisition execution plan includes `mpiPairLimit` and WEBWORLD also supplies stage memory costs. The recipe is an estimate, never a measurement. At launch the coordinator verifies staged hashes, resolves the actual scanner and rank cuts, and writes the acquisition-specific manifest and updated stage plans. The original batch record remains in batch-web.json and the resolved plans are recorded in mpi-resolved.json before background binding. A failed setup requires a fresh job directory. Do not manufacture a completion marker.

Review uses the unordered-pair upper bound for small scanners and a provisional N²/6 count at 5,000 detectors and above, with triangular source ranges. Actual acceptance depends on the grid, scanner and cuts. A guard checks the actual count against the reviewed allowance, then estimates peak node memory with exact source spans. These are estimates of allocation demand, not measured RSS. A job may be rejected even if a different layout would fit. Stage estimates are sequential and should not be summed.

After building with MPI, run these from the Engine root in a disposable working checkout.

```bash
python3 -m unittest discover -s tests
python3 tests/qualify_mpi_inventory.py
python3 tests/qualify_mpi_scanner.py
```

The inventory test simulates 768 source partitions serially. The MPI test builds a small reference fixture, removes its scanner inputs before the MPI launch, exercises #3, #8 and #12, then builds a saved V2 reference. It compares 120 detector blocks, eight sensitivities per reconstruction and every one of the 24 updates per reconstruction at rtol 2e-11 and atol 2e-12. Both #3 and #12 toggle together in this fixture. The v0.5 file suite tests #12 separately. Full-size BR200 qualification remains outstanding.
