# HD numerical qualification

## Version 0.9 schedules and independent replay

After building, run `python3 tests/qualify_iterations.py` with two local MPI slots. The test uses one synthetic acquisition with expected counts and four inline schedules (3 × 8, 1 × 1, 2 × 4 and 4 × 2). It checks the grouped sensitivities and rates, the first numerator sum and the one-step MLEM image. It then compares each inline sensitivity and image update exactly with a single independent ReQon run containing the recipes in reverse order. It checks the measurement identities and verifies that the acquisition files stayed unchanged.

## Version 0.8.2 support contact

The attenuation grid tests compare the primary samples and independent integrals for forward and reversed rays crossing a solid wall and a gas-filled edge. They check rejection of a wrong exterior value, ambiguous placement, rotated grids and deeper overlap. The default behavior continues to reject intersecting envelopes unless contact is explicitly enabled.

## Version 0.8.1 attenuation inputs

Run `python3 -m unittest discover -s tests`. The attenuation tests cover the original aligned form, independent dimensions, a reversed Y axis, translated voxel centers, disjoint box and curved supports, invalid affines, overlap rejection, primary grid sampling and single-photon path lengths. The directional singles test compares both rate vectors exactly across uneven partitions with migration between owners. Use `python3 tests/qualify_backgrounds.py` after building for multi-process background and replay checks.

## Version 0.8 effects and independent reconstruction

Build on Linux and run the following commands in order with two local MPI slots available.

```bash
python3 -m unittest discover -s tests
python3 tests/qualify_files.py
python3 tests/qualify_webworld.py
python3 tests/qualify_source_models.py
python3 tests/qualify_detectors.py --extended
python3 tests/qualify_saved_models.py
python3 tests/qualify_backgrounds.py
```

The local Linux build passed 45 unit tests and all six qualification programs. The two combined cases used small synthetic scanners and two MPI ranks. Each produced one readout, two inline reconstructions and an independent reconstruction. The independent run read the saved measurements after the source document had been removed.

| Comparison | Maximum absolute difference in 8 sensitivities | Maximum absolute difference in 24 OSEM updates |
| --- | ---: | ---: |
| Geometric #1–11, corrected inline vs independent | 0 | 0 |
| Directional #1–4 and #7–12, corrected inline vs independent | 0 | 0 |
| Scalar scatter without timing, inline vs independent | 0 | 0 |
| Rate effects without randoms, inline vs independent | 0 | 0 |
| Source models, on-the-fly vs resident or streamed V2 | 8.33 × 10⁻¹⁷ | 1.25 × 10⁻¹³ |
| Geometric #5, #6 and #11, on-the-fly vs resident or streamed V2 | 1.81 × 10⁻¹⁶ | 2.21 × 10⁻¹³ |

Nonzero entries are upper bounds rounded up. The [effect guide](effects.md) explains why #12 replaces #5 and #6 and how #7 sets the exposure. The tests also check count balance, rate survival, scatter, incompatible model requests, readout integrity and reuse. The saved-geometry tests include timing and legacy full-angular replay.

An additional compatibility check replayed eight local WEBWORLD-format test cases against previously saved reference images. Seven output NIfTI files matched byte for byte. The remaining on-the-fly replay differed by at most 6.22 × 10⁻¹⁵ in voxel values.

These results measure numerical consistency and preservation of the readout. They do not establish physical accuracy, clinical suitability, equivalence to Monte Carlo, or full-size BR200 scaling. For the full-size experiment, preserve the input bundle, revision, runtime digest, MPI layout, stage status and per-recipe outputs. Compare quantitative regions using the same grid, slices and mask. Verify independent ReQon against the corresponding inline recipe on the same acquisition.

## Version 0.7 independent WEBWORLD reconstruction

Run `python3 tests/qualify_webworld.py` after building with two MPI slots available. The test creates a tiny, private WEBWORLD-format fixture. It checks both input directory forms against the two original inline traces, with exact comparison of all eight sensitivities and 24 OSEM updates per recipe. It verifies source contents and modification times and requires rejection of a missing completion marker, mismatched readout path, incompatible scanner or projection strategy, nested output and damaged detector block. All deliberate changes are confined to temporary test data.

For production qualification, use a completed [WEBWORLD acquisition](webworld.md). Record the original job ID, both engine commits, measurement digests, corrections, execution layouts, timing and peak memory. Compare the reconstructed volume with the corresponding original inline volume. The small fixture is a software regression test and cannot establish full-scale performance or quantitative agreement.

## Version 0.6 file-based HD

The scene and archive tests cover aligned external volumes, checksum failures, invalid geometry, recipe order and exposure consistency. The file regression below also runs on v0.6. For a new exported experiment, record the original ZIP digest, build commit, runtime manifest, `ab6/file-inputs.json`, `ab6/mpi-setup.json` and `ab6/batch-status.json`. Confirm the expected number of stages, shared readout digest, correction flags and completed update count for every recipe. Initial dry-run estimates do not establish actual memory use or image equivalence.

On Linux with two local MPI ranks, the small synthetic export completed acquisition and two 24-update recipes, toggling #12 while retaining #8. A larger synthetic export passed input planning only. Full-scale cluster results require separate verification.

## Version 0.5 file-based HD baseline

Run from a fresh Linux build with two available local MPI slots. Run one test suite at a time.

```bash
python -m unittest discover -s tests -v
python tests/qualify_files.py
python tests/qualify.py
python tests/qualify.py --expected
```

The file-based suite compares a synthetic 96-crystal ring using #8 and #12, with attenuation disabled. The two recipes differ only in #12 correction. It exercises the Python API, the public CLIs and MPI. Each execution creates a new plan. The saved V2 geometry is built after completion of the On-the-fly job.

| Comparison on this fixture | Maximum absolute difference |
| --- | ---: |
| On-the-fly vs each stored strategy, 120 expected count blocks | 7.82 × 10⁻¹⁴ |
| On-the-fly vs each stored strategy, eight sensitivities, worst recipe | 1.81 × 10⁻¹⁶ |
| On-the-fly vs each stored strategy, all 24 updates, #12 OFF | 1.14 × 10⁻¹³ |
| On-the-fly vs each stored strategy, all 24 updates, #12 ON | 1.56 × 10⁻¹³ |
| Independent ReQon vs inline, eight sensitivities and 24 updates per recipe | 0 |

The test removes the source, acquisition settings, acquisition stages and previous reconstruction directories from the dataset before running ReQon. It also checks a saved streaming acquisition with a fresh UltraFast reconstruction. The replay tests require exact numerical equality. Cross-strategy comparisons use relative tolerance 2 × 10⁻¹¹ and absolute tolerance 2 × 10⁻¹². The suite requires rejection of an incompatible scanner, insufficient memory and a damaged packed block.

The second scanner has 18 faces, C-11, a different grid, a separate NumPy emission file and a voxel attenuation map. It acquires sampled counts on two ranks, removes the source inputs and reconstructs with one rank. This checks operation with changed inputs. It does not establish scanner calibration or large-scale performance. These results were obtained on one Linux host with MPICH. Full-size multi-node performance, MPI placement and memory requirements still need validation at the target site.

## Historical version 0.3

Use a fresh build. The end-to-end comparisons require two local MPI slots.

```bash
python -m unittest discover -s tests -p 'test_otf*.py' -v
python tests/qualify.py --ranks 2
python tests/qualify.py --ranks 2 --expected
python tests/qualify_otf_readout.py
python tests/qualify_otf_background.py
python tests/qualify_otf_background.py --expected
python tests/qualify_otf_combined.py
```

The two-rank geometric test compares each of 24 updates with Conventional and checks against a dense calculation. The readout test removes a pair chunk from a temporary new acquisition before separate reconstruction. It also reconstructs a temporary conventional measurement after removing the original voxel payloads. The background tests acquire with randoms and directional response, then compare #12 OFF and ON. In local expected and sampled runs all 120 face blocks per case passed, seeded counts were identical and the maximum absolute image difference across 96 updates was below 1.71 × 10⁻¹³. The #3 factor tests compare against saved V309 on separate small phantoms.

The optional combined test uses two MPI ranks, a synthetic 576-crystal ring and at least 1 GiB of temporary space. A 48 × 48 × 24 run with 72,000 pairs, #3, #8 and #12 matched all 72,000 reference scalar transmissions exactly. With #8 corrected in both reconstructions, the maximum absolute differences over 24 updates were 2.10 × 10⁻¹³ for #3 and #12 both off and 2.77 × 10⁻¹³ for both on.

These are fixture results. Qualify the intended scanner, effects, resource layout and MPI runtime independently before reporting full-scale equality or speed.

## Historical v0.2 numerical qualification

Local Linux tests used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, GCC 14.2.0 and Open MPI 5.0.7. The reference is the supplied source snapshot at `e69ed53cce4dc4bf0d26dd34eac1cec6942983e4`. These results characterize the fixtures below. Full ACR, distributed BR200 performance, memory limits and every correction combination need separate qualification.

## Reproduce the standalone checks

After building, run these commands from the repository root. The final two require four available MPI slots.

```bash
python -m unittest discover -s tests -v
python tests/qualify.py
python tests/qualify.py --expected --ranks 1
python tests/static_crystal_mpi.py runtime --compare12 --without-crystals --expected
python tests/static_crystal_mpi.py runtime --randoms --rates
```

The first suite contains five checks for physical counts, exposure normalization, material-specific positron range, the range transpose and changed background inputs. All five passed. The qualification script creates temporary cases and removes them on exit. For a persistent example use the commands in the README.

## Results on the 96-crystal fixture

The geometric scanner uses 16 finite-face samples per pair. The dense check uses the same verified V2 geometry coefficients and counting stream. It constructs a dense matrix, applies exposure to that matrix and computes its own projection, transpose, sensitivity and OSEM updates. The engine divides the measured data by exposure. The check compares all eight sensitivities and all 24 updates, including predictions communicated for occupied bins and the backprojected numerators. Arrays are compared with relative tolerance 2 × 10⁻¹¹ and absolute tolerance 2 × 10⁻¹². No noise tolerance is used for the seeded integer blocks.

| Input | Mode | Max absolute image difference vs dense reference over 24 updates | Max absolute image difference vs Conventional over 24 updates |
| --- | --- | ---: | ---: |
| Sampled, two ranks | Conventional | 7.105 × 10⁻¹⁴ | 0 |
| Sampled, two ranks | UltraFast | 7.105 × 10⁻¹⁴ | 0 |
| Sampled, two ranks | On-the-fly | 1.386 × 10⁻¹³ | 1.812 × 10⁻¹³ |
| Expected, one rank | Conventional | 5.684 × 10⁻¹⁴ | 0 |
| Expected, one rank | UltraFast | 5.684 × 10⁻¹⁴ | 0 |
| Expected, one rank | On-the-fly | 1.776 × 10⁻¹³ | 1.492 × 10⁻¹³ |

All sampled runs yielded 64,893 coincidences. The expectation was 64,916.7778264. The Conventional test launched reconstruction with the activity array withheld. The UltraFast test checked that geometry was loaded once per rank and retained through inline reconstruction. The on-the-fly audit reported zero stored coefficient opens. The suite also rejected a mismatched readout path and reuse of completed output folders.

## Separate four-rank operator tests

The adapted upstream static-crystal test uses a separate small synthetic detector and supplied response probabilities. It compares the extracted acquisition and solver routines with a dense calculation. Directional #12 corrected and uncorrected reconstructions passed for both Conventional and UltraFast with one shared acquisition, four reconstructions and 24 updates each. The second configuration with randoms and electronics rate effects passed six reconstructions of one realization. These are numerical regression checks. The synthetic probabilities do not establish physical detector accuracy.

## Comparison to the original HD deployment code

A separate integration harness staged the original and extracted releases using their respective PHP batch launchers. Local MPI replaced the scheduler launch. Both used the same two-rank UltraFast input and two inline reconstructions. Measurement identities and detector blocks agreed, and the three NIfTI images from each reconstruction matched byte for byte. Both reconstructions reported zero geometry reloads after acquisition. The original HD solver's traced output and the standalone CLI agreed exactly on all eight sensitivities, all 24 image updates and numerators, and the transmitted prediction arrays. This comparison requires the original source snapshot. It is separate from the self-contained checks above.

Before reporting speed or full-scanner equivalence, match the frozen experiment, scanner artifacts, CPU type, compiler, MPI layout and caches. Record acquisition checksums, correction settings, iteration images, setup time, memory and warm subset timings. Keep trace runs separate from performance measurements.

## GitHub delivery and scope

For the local WEBWORLD test, the PHP loader read an archive generated from a fixture Git commit of this release. The Linux launcher used local MPI in place of Slurm. A separate HTTPS simulation verified archive retrieval, checksums, credential handling and cache behavior. These checks do not qualify a particular GitHub account, institutional deployment, cluster network or full ACR experiment. Validate those with an opt-in test run and compare the job receipt with the published tag.
