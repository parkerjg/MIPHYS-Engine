# HD file formats

Pass filenames to the command line or Python API. Each file has one role. A filename inside a JSON document is resolved relative to that document. You can rename the files, keep them in different directories, or use absolute paths. UTF-8 JSON, unique keys and finite numbers are required. Unknown fields in the public input documents are errors.

| Argument | Example file | Purpose |
|---|---|---|
| `--scanner` | [scanner.json](../examples/files/scanner.json) | Physical geometry, optional detector acceptance and calibration |
| `--scene` | Optional `scene.json` | Native grid, resolved placement and optional attenuation |
| `--source` | [source.json](../examples/files/source.json) | Emission grid, scan-start activity and optional attenuation map |
| Acquisition `--settings` | [acquisition.json](../examples/files/acquisition.json) | Exposure, pair limits and simulated physics |
| Each inline `--recon` or ReQon `--settings` | [recon-off.json](../examples/files/recon-off.json), [recon-on.json](../examples/files/recon-on.json) | Reconstruction schedule and corrections |

The examples are synthetic. Their detector response and activity have no clinical interpretation. To start with geometry alone, remove the optional `calibration` field from a copy of the scanner and use [acquisition-basic.json](../examples/files/acquisition-basic.json) with [recon-basic.json](../examples/files/recon-basic.json).

For an [existing WEBWORLD acquisition](webworld.md), supply the original acquisition directory and a reconstruction recipe. Omit `--scanner`. The frozen measurement supplies the scanner identity.

## Scanner

Use `schema` equal to `miphys-scanner-v1`. The only required field besides the schema is `geometry`. The scanner has a regular ring of equally spaced planar detector faces. Face 1 lies along positive X. Subsequent faces advance toward positive Y. The axial direction is positive Z.

| Geometry field | Meaning |
|---|---|
| `type` | `ring` |
| `faceToFaceCm` | Inner diameter in centimeters |
| `detectorDepthCm` | Crystal depth in centimeters |
| `ring.blocks` | Integer number of detector faces, at least eight |
| `axialLengthCm` | Optional physical envelope in centimeters, at least as long as the active stack |
| `segmentation.mode` | `physical-crystals` |
| `segmentation.crystalSizeTangentialMm`, `segmentation.crystalSizeAxialMm` | Positive crystal sizes in millimeters |
| `segmentation.miniBlocksTangential`, `segmentation.crystalsPerMiniTangential` | Product gives crystals per face along the tangent |
| `segmentation.axialBlockRings`, `segmentation.miniBlocksAxial`, `segmentation.crystalsPerMiniAxial` | Product gives crystals per face along Z |
| `segmentation.crystalGapMm`, `segmentation.miniBlockGapMm`, `segmentation.axialBlockGapMm` | Optional gaps, each zero by default. A boundary uses the gap of its own level. |

All counts are positive integers. Detector order is face, tangential crystal, axial crystal, with axial index changing fastest. Active axial extent follows the sizes, counts and gaps. Within a mini-block the pitch is crystal size plus crystal gap. At the next mini-block it is crystal size plus mini-block gap. At the next axial block ring it is crystal size plus axial block gap. Check that the chosen active tangential width fits the ring faces. The geometric reader does not establish mechanical feasibility.

The optional scanner field `acceptance` applies hardware limits in addition to the acquisition limits. Choose `pair-angle` with `maxAngleDeg` in [0, 90], `ring-difference` with integer `maxRingDifference` ≥ 0, or `angle-and-ring` with both. The optional `excludedPairs` list uses one-based detector IDs. The face number is padded to at least two digits. This example excludes one pair.

```json
{
  "mode": "angle-and-ring",
  "maxAngleDeg": 45,
  "maxRingDifference": 1,
  "excludedPairs": [["01:1:1", "09:2:1"]]
}
```

Pair selection is unordered. A reversed exclusion removes the same incident pair. The strictest enabled scanner and acquisition limits apply to nominal crystal centers. Ring differences count axial crystal indices. The angle test uses axial separation divided by transverse distance. Candidates must cross between distinct faces. The geometry operator clips each of the 16 quadrature rays to the image volume and scanner bore. Any positive-length overlap can retain the pair, even when the center line misses. Misses contribute zero, with no renormalization of the remaining ray weights.

### Directional calibration (#12)

Set `calibration` to a filename when using #12. The file holds a complete [directional model](../examples/files/directional.json) or a frozen envelope with `contract`, `payload` (the exact JSON string) and `sha256` (lowercase SHA-256 of the UTF-8 payload). Preserve its bytes when reusing measurements. The software checks geometry, dimensions, entrance convention, coverage, probability mass and offsets. Scientific validity and calibration provenance remain the investigator's responsibility.

- The model has contract `miphys-empirical-detector-response-v109`, mode `directional-v111`, `referenceSurface` equal to `entrance`, and `illuminationOrigin` equal to `entrance-v111`.
- Provide the matching `geometry`, crystal counts `faces`, `tangential`, `axial`, energy window `windowKeV`, and `resolutionPercent`.
- In `axes`, use an integer `entryGrid` from 1 to 5, at least two ascending `polarDeg` values starting at zero through at most 75°, and at least three ascending `azimuthDeg` values in [0, 360) with circular gaps ≤ 180°. Coverage must span the rays used.
- Each `cells` entry contains zero-based `position` and `entry` pairs (tangential, axial), a `polarDeg`, an `azimuthDeg`, an `acceptance` and a `kernel`. Include every position and subcell, using only azimuth 0 for polar 0 and the entire azimuth axis for other polar angles.
- Each outcome has `offset` (face difference modulo face count, signed tangential difference, signed axial difference) and positive `probability`. Probabilities must sum to the stated acceptance, at most one. A cell permits at most 256 distinct outcomes.

The existing HD detector operator approximates the pair response by multiplying two endpoint means over the 16 directions. For each endpoint it keeps a 9 × 9 neighborhood, extending four crystals each way around the ring and along Z. Mass beyond that neighborhood is dropped without renormalization. Same-face measured outcomes are excluded. These response limits are separate from geometric ray tracing.

## Resolved scene

Supply `--scene` on acquisition or pass `scene=` to `miphys.acquire`. ReQon uses the measurement dataset and matching scanner. The source file alone remains sufficient for v0.5 inputs.

```json
{
  "schema": "miphys-scene-v1",
  "grid": [12, 12, 2],
  "fovMm": [24, 24, 6],
  "centerMm": [0, 0, 0],
  "attenuation": null
}
```

These coordinates match the example source. The native grid, field of view and center must agree exactly with the source. Voxel centers along each axis are `center + (index - (count - 1)/2) * fov/count` for zero-based indices. A scene supplied on the command line owns attenuation. Omit the source's attenuation field in this case. For #3 use an object with `units` equal to `cm^-1`, `values` equal to the NPY filename or a nested array and optional `sha256` over the complete NPY file.

A scene may include an object named `provenance` describing placement and materials. It is descriptive only. The export freezes the effects of placement in the voxel arrays. It cannot reconstruct the original editable phantom or rerasterize it at a new resolution. Change the scene in the editor and export again to do that.

### Attenuation geometry

Engine 0.8.1 accepts an independent attenuation grid. Specify `dims` and `affineMm` together in the `attenuation` object. Dimensions are X, Y, Z. Store the samples as a Z, Y, X array with X fastest. The 12 numbers in `affineMm` form a row-major 3 × 4 matrix that maps zero-based voxel **centers** (x, y, z, 1) to scanner coordinates in mm. Reflections and translations are already included. When both fields are absent the map inherits the emission grid and its orientation.

For example, this map has decreasing Y and a center at the origin. The NPY shape is (5, 7, 9).

```json
{
  "units": "cm^-1",
  "values": "attenuation.npy",
  "dims": [9, 7, 5],
  "affineMm": [1, 0, 0, -4, 0, -1, 0, 3, 0, 0, 1, -2],
  "support": {
    "type": "curved-slab", "sizeCm": [10, 0.2, 30],
    "centerCm": [0, -2, 0], "mu511CmInv": 0.09,
    "sagittaCm": 0.5, "segmentCount": 49
  }
}
```

One optional axis-aligned effective hardware support can accompany an explicitly placed map. For a `box` omit `sagittaCm` and `segmentCount`. For a `curved-slab` the sagitta must be nonnegative and less than half the width. Use 8 to 256 segments. By default, each segment must be disjoint from the full voxel map, including air.

The primary projector samples the original map and the support on the existing padded attenuation grid. Singles integrate the voxel paths and the support segments directly. #4 object scatter uses the native material labels only. Hardware attenuation at 511 keV supplies no elemental composition or scatter model. The full voxel map must fit the native field of view for #4.

### Support contact

For an axis-aligned attenuation grid and a table under the object (negative scanner Y), `acquisition.py --support-background-cm-inv MU` enables surface contact. The Python API accepts `support_background_cm_inv=MU`. For the Slurm example append the option after the ZIP in both the check and submission. Use the actual exterior coefficient in cm⁻¹ from the material definition. The value must equal the minimum stored voxel coefficient when represented as float32. Zero is valid for vacuum. This is an explicit material assignment by equality. Only use it if all intersecting voxels of that value represent exterior material.

The table occupies space outside the map and displaces the declared exterior only where their paths intersect. All other voxel values retain their entire physical extent. A segment may touch the lower half of the first foreground voxel layer. Reaching any intersected foreground voxel's center plane in Y stops the run. For a deeper collision, change the physical placement or provide one resolved composite volume. The policy leaves the source, material labels and original attenuation samples untouched. The primary projector uses the existing padded-grid center rule. The single-photon integral resolves fractional intersections along each segment.

The acquisition request records the input coefficient, displaced background volume, retained foreground volume and maximum contact depth. ReQon reuses the policy with the sealed measurement. An acquisition with #3 enabled still permits independent reconstruction recipes with attenuation correction disabled.

## Transport archive

`python3 -m miphys.bundle ARCHIVE.zip DIRECTORY` verifies the `miphys-hd-experiment-v1` inventory, SHA-256 values, relative references, isotope catalog and decay-integrated exposure. Use it for trusted exports. Checksums detect changes but do not authenticate the author. Extraction creates a fresh directory and never overwrites an existing one. Use `acquisition.py --check` for scientific and layout validation.

`experiment.json` lists the scanner, scene, source, acquisition, zero to 16 numbered recipes, optional detector and reference metadata, and payload digests. `SHA256SUMS` also covers the manifest. The archive carries one `activity.npy` plus `directional.json` when using #12 and `attenuation.npy` when using #3. Additional models can include `materials.u16` and `detector-efficiency.json`. NPY payloads are little-endian float32 with X fastest. A reference weight and scan-start activity describe normalization for subsequent analysis. They never replace the physical activity in the voxel array. The archive carries simulation inputs only. Detector readouts are generated by acquisition.

## Source

Use `schema` equal to `miphys-source-v1`. Supply the entire emitting volume, including any activity needed for singles estimates. The file reader performs no resampling. Prepare the grid in scanner coordinates before acquisition. The reported total activity covers the entire supplied grid. Geometric projection clips rays to the scanner bore, so keep emitting material inside it. Activity missing from an already cropped source cannot be inferred.

| Field | Format |
|---|---|
| `grid` | Three integer counts [X, Y, Z] from 1 to 32,767 each, with fewer than 2³² voxels in total |
| `fovMm` | Three positive field lengths [X, Y, Z] in millimeters |
| `centerMm` | Optional [X, Y, Z] grid center in millimeters. Defaults to [0, 0, 0]. |
| `isotope` | One key from the [physical-count catalog](../runtime/miphys_count_isotopes_v96.json), such as `f18` or `c11` |
| `referenceTime` | `scan-start` |
| `units` | `Bq/mm3`. Divide Bq/mL by 1,000. |
| `activity` | A nested numeric array or a filename ending in `.npy` with array shape [Z, Y, X]. Values must be finite, nonnegative and include at least one positive value. Activity is processed in float64. |
| `activitySha256` | Optional SHA-256 of the complete external NPY file including its header. |
| `normalization` | Optional `total-activity` or `voxel-activity`. The array is already normalized. |
| `fullSourceActivityBq`, `rasterActivityBq` | Supply both totals or neither. The raster integral must match the stated activity. Singles and randoms require complete source coverage. |
| `attenuation` | Optional object with `units` equal to `cm^-1` and `values` using the same array conventions. An independent placement can be supplied as described in [attenuation geometry](#attenuation-geometry). Use nonnegative 511 keV attenuation coefficients. The runtime stages a little-endian float32 map of up to 67,108,864 voxels. The file interface uses On-the-fly for #3. |

For axis length L and N voxels, spacing is L/N. The first voxel center is at center − (N−1) × spacing / 2. Scan-start activity in Bq equals the sum of voxel concentrations times the volume of one voxel in mm³. Use a single numeric NumPy array per file. Pickles and archives are rejected.

This Python example creates a source with a 0.5 mm transverse spacing and 1.5 mm axial spacing. It works with the example scanner using On-the-fly projection.

```python
import json
from pathlib import Path
import numpy as np

folder = Path("my-source")
folder.mkdir(exist_ok=True)
activity = np.zeros((4, 48, 48), dtype=np.float64)
activity[1:3, 15:33, 15:33] = 25.0
np.save(folder / "activity.npy", activity, allow_pickle=False)
doc = {
    "schema": "miphys-source-v1",
    "grid": [48, 48, 4],
    "fovMm": [24, 24, 6],
    "isotope": "f18",
    "units": "Bq/mm3",
    "referenceTime": "scan-start",
    "activity": "activity.npy"
}
(folder / "source.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
```

For #3, add `"attenuation": {"units": "cm^-1", "values": "mu.npy"}` to the source alongside the activity filename, provide that volume, and enable `attenuation` in the acquisition settings. The reconstruction recipe independently selects the matching correction.

## Acquisition

See [all twelve effects](effects.md) for the additional acquisition fields and the corresponding corrections. The basic fields follow.

Use `schema` equal to `miphys-acquisition-v1`. The count model integrates isotope decay and positron yield over the acquisition. No normalization to a target measured total is performed.

| Field | Format |
|---|---|
| `durationSeconds` | Positive duration up to 31,557,600 seconds |
| `seed` | Integer between 0 and 4,294,967,295 inclusive |
| `poisson` | `false` for expected counts, `true` for seeded Poisson draws |
| `maxObliquityDeg` | Allowed angle relative to the transverse plane in [0, 90] |
| `maxRingDifference` | Optional nonnegative integer. Omit or set to `null` to add no ring limit. |
| `empiricalDetector` | Boolean toggle for directional detector calibration (#12) |
| `attenuation` | Boolean toggle for transmitted coincidences through the supplied map (#3) |
| `randoms` | `false` or an object specifying a known-source singles estimate (#8) |

For randoms, supply `windowNs` in [0.05, 50]. This is a **half-width**. A value of 2.5 allows absolute time differences up to 2.5 ns, a full window of 5 ns. Quadrature settings are optional integers. `sourceGrid` defaults to 12 (2–32), `detectorTangential` to 3 (2–64), and `detectorAxial` to 5 (2–128). Assess convergence at the chosen settings before using quantitative results.

## Reconstruction

Use `schema` equal to `miphys-reconstruction-v1` and `algorithm` equal to `osem`. Set `iterations` to a positive integer and `subsets` to 1, 2, 4 or 8. One subset gives MLEM, with one update per iteration. The original 3 × 8 recipes still give 24 updates. Each recipe can choose its own schedule and corrections.

HD keeps the eight native angular bins. For `S` subsets, zero-based subset `j` uses all bins with `bin % S == j`. With four subsets the first update uses bins 0 and 4, the next uses 1 and 5, then 2 and 6, then 3 and 7. Within each group the solver holds the image fixed, sums the numerator and sensitivity contributions and then updates the image once. Each iteration visits every bin once.

Output uses the acquisition grid. Supply the three original boolean fields in `corrections` even for a geometric reconstruction.

- `empiricalDetector` uses the directional model. Setting this to false on directional measurements requests the geometric comparison.
- `randoms` uses the stored additive expectation.
- `attenuation` uses the matching transmission model.

Use the same scanner and the completed acquisition as input to ReQon. The original emission file is only needed during simulation. Repeat `--settings` in the desired order or pass a list of recipe paths as `settings` to `miphys.reconstruct` to compare schedules and corrections against the same measurements. See the [CLI](../README.md#reconstruct-existing-measurements) and [Python](../README.md#use-python) examples.
