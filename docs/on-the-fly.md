# On-the-fly HD on a native scanner grid

Use the file-based example in the [README](../README.md). The CLI also accepts a prepared acquisition followed by one or more reconstruction stages in one allocation. Choose `onfly` when preparing every stage for that allocation.

## MPI setup in v0.4

Use the WEBWORLD On-the-fly option or a staged acquisition with a frozen `ramPlan`. The server reviews a recipe and submits one MPI batch. The first pass counts pairs and produces ordered chunk digests. A second pass constructs only the chunks intersecting each rank's equal share of incident rows. Each rank checks those bytes against the inventory. Later inline stages reuse them. A separate ReQon run regenerates its own share against the saved inventory and loads the verified detector calibration. Preserve the acquisition directory, including its ram-scanner directory, background, measurement and any frozen attenuation map. See [the audit](hd-io.md).

## Shared numerical model

1. The regular physical-crystal scanner supplies detector positions, coincidence acceptance and the native volume. The Engine tests the same entrance-face quadrature and clipping rules as the V2 builder. It retains an accepted pair when at least one of the 16 rays intersects the supported volume. There is no length threshold.
2. The in-memory plan holds the ordered uint32 detector IDs, scanner coordinates, angular nodes, identities and integrity records. Each pair occupies eight bytes. There are no CSR offsets, voxel lists, path lengths or stored geometric probability arrays. An example with 572,915,200 incident pairs uses 4,583,321,600 bytes (4.27 GiB) of indices plus metadata. The acquisition and all its reconstructions use this ordering.
3. The AB6 projector calculates coefficients as needed in the existing forward, sensitivity and backward operations. The planner still needs memory for local indices, images, measurements and enabled corrections. A pair-only input cannot be used to select UltraFast or Conventional.

## Compatibility with file-backed plans

`examples/make_fixture.py` demonstrates `miphys_otf_pairs.build(scene, configuration, out, workers)`. Supply a new or matching plan directory and store its manifest digest in the scanner plan and both stage requests. A new plan uses `mergedProjectorV286.onFlyPairs=true`. The file-backed fixture and existing plans retain this interface. New WEBWORLD v0.4 acquisitions use MPI setup.

The coordinator checks the actual pair files before projection. With the original scanner and plan metadata intact, a missing or corrupt pair chunk is regenerated only if its bytes match the original digest. Keep the scanner identity, manifest, calibration, acquisition and readout together. Deleting the entire directory is outside this repair mechanism. An older V2 HD readout retains its original manifest, detector metadata, pair files and any required calibration, factors and backgrounds. This version cannot infer missing legacy indices from a measurement.

## Effects

The matrix-free path supports geometric response and calibrated directional #12, optional #8 randoms and straight-ray #3 attenuation. The compact response is built from the frozen calibration. The MPI path traces the frozen map once per allocation and retains FP64 transmission in rank memory. File-backed plans save a transmission per incident pair. This costs an additional eight bytes per pair plus preparation time and metadata. Its measurements and factors are bound to that acquisition. ReQon can switch corrections within the capabilities of the measured data.

The original v0.4 web submitter has a narrower feature set. In the standalone Engine v0.8, see [all twelve effects](effects.md) for source models, detector choices, scatter, timing, rate effects and crystal normalization. The on-the-fly path uses the Gaussian family for non-collinearity. Full-angular replay requires the original saved angular weights.

## Verification

Inspect `engine-run.json` for the version, mode, runtime digest and web commit. The stage `*-io.json` files report Python file opens by rank. Check `storedCoefficientOpens` is zero throughout. This application-level audit is supplemented by running on a fixture where the matrix files never exist. It is not a system-call tracer. See [validation](validation.md) for commands and scope.
