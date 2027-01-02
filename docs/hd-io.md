# HD I/O audit for Engine v0.10

The [inventory](hd-io.csv) covers the 171 runtime entries and the Python drivers and modules. Regenerate it with `python3 tests/inventory_hd_io.py > docs/hd-io.csv`. A static call site may use a RAM buffer. The inventory does not measure Lustre wait time or actual I/O.

New standalone acquisitions pack TOF planes and bit-packed pre-PSF support into separate indexed streams. Scatter histories and scalar scatter blocks also use indexed streams. Each timing bin uses a shared randoms expectation scaled for the active face pair. The application still writes durable measurements, required model inputs and receipts. Stored coefficient trees and prior WEBWORLD datasets retain their original layouts.

## Standalone file mode

The coordinator holds the activity in FP64 memory for singles preparation and forward projection. MPI distributes the directional tables, scanner manifests and bound stage requests. Image broadcasts use the host MPI collective with bounded byte counts. The engine still sums corrections in rank order. Application byte counters describe logical delivery to ranks, independent of the physical network topology.

### One sealed readout per batch

- File-mode acquisition writes the packed data for later use. For inline reconstruction it passes the same count arrays to the first recipe. This path checks the manifest, packed file sizes, in-memory count checksums and totals before normalizing in place. It does not reread the newly written count payload. A new ReQon job reads and verifies the saved payload. TOF planes and separate support data can still require reads.
- In `summary.json`, `measurementAccess: loaded` means the first initialization of a representation. With `setupReuse.acquisitionHandoff` the counts came from the acquisition buffers. `resident` means previously verified, read-only rates and their digest were retained. The job checks the sealed identity at every stage. A different timing representation can require a new load.
- The coordinator retains one post-loss randoms representation and the prepared scatter data when compatible. An uncorrected randoms recipe needs only a presence mask. A corrected recipe needs the actual rates. Survival factors are applied once to each newly prepared additive background.
- A #12-off comparison checks structural support for every native bin. For non-TOF data an included positive randoms expectation at every positive observation in a group proves support for that group. Any other group still uses the original unit-image forward projection. The excluded signal audit is produced either way.

### On-the-fly operators

The job holds at most one rank-local set of directional endpoint weights, keyed by scanner, calibration, exact rank ranges and the ordered pair bytes. The shared arrays are read-only. Angular redistribution and crystal-dependent scaling bypass this endpoint cache. Each incompatible stage rebuilds its support, sensitivity and routing. The #12-off operator always uses geometric response.

Consecutive non-TOF, non-redistributed recipes with the same linear operator and partition can reuse the eight local sensitivities and route links. Only iteration count, subset count or the additive #4 and #8 correction choices may differ. The original rank sum and grouping order are preserved. An identical subset schedule can also reuse the reduced sensitivities. Images, prediction buffers, correction ratios and unsupported-bin audits start fresh.

Each summary's `setupReuse` records the decisions, the number of reused directional pairs and the number of native support projections. `setupSecondsByPhase` gives coordinator elapsed time including waits within reconstruction setup. The batch scanner and acquisition stages are separate. All reuse ends with the MPI job.

Reserve `--trace` for small runs. It saves each update and retains the prediction blocks of a whole logical subset before writing them. The production memory estimate excludes these diagnostic copies.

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
