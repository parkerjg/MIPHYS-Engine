# On-the-fly HD on a native scanner grid

Use the two-stage example in the [README](../README.md). The CLI also accepts a prepared acquisition followed by one or more reconstruction stages in one allocation. Choose `onfly` when preparing every stage for that allocation.

## What is generated

1. The regular physical-crystal scanner supplies detector positions, coincidence acceptance and the native volume. The Engine tests the same entrance-face quadrature and clipping rules as the V2 builder. It retains an accepted pair when at least one of the 16 rays intersects the supported volume. There is no length threshold.
2. The pair plan stores the ordered uint32 detector IDs, scanner coordinates, angular nodes, identities and integrity records. Each pair occupies eight bytes. There are no CSR offsets, voxel lists, path lengths or stored geometric probability arrays. An example with 572,915,200 incident pairs uses 4,583,321,600 bytes (4.27 GiB) of indices plus metadata. The acquisition and all its reconstructions use this ordering.
3. The AB6 projector calculates coefficients as needed in the existing forward, sensitivity and backward operations. The planner still needs memory for local indices, images, measurements and enabled corrections. A pair-only input cannot be used to select UltraFast or Conventional.

## Inputs and reuse

`examples/make_fixture.py` demonstrates `miphys_otf_pairs.build(scene, configuration, out, workers)`. Supply a new or matching plan directory and store its manifest digest in the scanner plan and both stage requests. A new plan uses `mergedProjectorV286.onFlyPairs=true`. The web launcher stages the same runtime and calls `otf_prepare.py` with the reviewed scanner and preparation request before the first use. The portal keeps plans scoped to the owner, system, release, grid, detector setup and acceptance. Changed inputs can require new preparation.

The coordinator checks the actual pair files before projection. With the original scanner and plan metadata intact, a missing or corrupt pair chunk is regenerated only if its bytes match the original digest. Keep the scanner identity, manifest, calibration, acquisition and readout together. Deleting the entire directory is outside this repair mechanism. An older V2 HD readout retains its original manifest, detector metadata, pair files and any required calibration, factors and backgrounds. This version cannot infer missing legacy indices from a measurement.

## Effects

The matrix-free path supports geometric response and calibrated directional #12, optional #8 randoms and straight-ray #3 attenuation. The compact response is built from the frozen calibration. The optional attenuation pass traces the frozen map once per acquisition and saves an FP64 transmission per incident pair. This costs an additional eight bytes per pair plus preparation time and metadata. Its measurements and factors are bound to that acquisition. ReQon can switch corrections within the capabilities of the measured data.

The new preparation path excludes TOF, object scatter, rate effects, full angular non-collinearity and detector-specific crystal calibration. Use the existing supported workflow for those studies. This release covers HD only.

## Verification

Inspect `engine-run.json` for the version, mode, runtime digest and web commit. The stage `*-io.json` files report Python file opens by rank. Check `storedCoefficientOpens` is zero throughout. This application-level audit is supplemented by running on a fixture where the matrix files never exist. It is not a system-call tracer. See [validation](validation.md) for commands and scope.
