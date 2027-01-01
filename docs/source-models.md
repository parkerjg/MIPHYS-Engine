# HD source effects and attenuation

Select positron range (#1), non-collinearity (#2) and photon attenuation (#3) in acquisition settings. Each reconstruction can independently enable the corresponding matched corrections. A correction requires that effect in the acquisition.

## Add a scene

Use the same native grid, field of view and center as the source. For the small example scanner and source, a complete scene with a uniform water label and an externally supplied attenuation map looks like this.

```json
{
  "schema": "miphys-scene-v1",
  "grid": [12, 12, 2],
  "fovMm": [24, 24, 6],
  "centerMm": [0, 0, 0],
  "materialField": {
    "labels": 0,
    "materials": [{"label": 0, "catalogMaterial": "water"}]
  },
  "attenuation": {"units": "cm^-1", "values": "mu.npy"}
}
```

The following command makes an illustrative 511 keV map in the same directory as the scene.

```bash
python -c "import numpy as np; np.save('mu.npy', np.full((2,12,12), .096, dtype='<f4'))"
```

Use `null` for the scene's `attenuation` if no map is needed. Without `--scene`, put `materialField` and the optional attenuation object directly in the source. File paths are relative to the JSON document that defines them.

- A single integer `labels` fills the volume. For heterogeneous material use a filename, such as `labels.u16` or `labels.npy`. Supply the shape Z × Y × X in C order with little-endian unsigned 16-bit values. The optional `materialField.sha256` covers the **raw label bytes**, excluding a NumPy header.
- Define each label once using an integer from 0 through 65534. Up to 512 materials are supported. Label 65535 means vacuum. A range or material-dependent Gaussian model rejects positive source activity in vacuum.
- Use a catalog ID from `runtime/miphys_positron_range_catalog_v1.json` or `runtime/miphys_nc_material_library_v84.json`. Alternatively provide a custom entry such as `{"label":3,"name":"M","densityGcm3":1.05,"massFractions":{"H":0.10,"O":0.90}}`. Fractions must sum to one within 0.001. A scalar attenuation value alone cannot determine the material.
- Attenuation values are nonnegative linear coefficients in inverse centimeters, with the same Z × Y × X shape. Supply a NumPy file or a nested array. For an external NumPy attenuation file, the optional `attenuation.sha256` covers the complete file.

## Select the models

Merge these fields into the acquisition settings.

```json
{
  "positronRange": true,
  "nonCollinearity": {"mode": "material-library"},
  "attenuation": true
}
```

For a matched reconstruction, add the same three keys under `corrections` with **boolean** values. Keep all other settings in the selected recipe. For example, save the scene above as `scene.json` next to `mu.npy`, then run the following from the built repository root.

```bash
python - <<'PY'
import json
from pathlib import Path
from miphys import acquire, reconstruct

f = Path("examples/files")
scan = json.loads((f/"acquisition-basic.json").read_text())
scan.update(positronRange=True, nonCollinearity={"mode": "material-library"}, attenuation=True)
recipe = json.loads((f/"recon-basic.json").read_text())
recipe["corrections"].update(positronRange=True, nonCollinearity=True, attenuation=True)
for name, doc in (("scan.json", scan), ("corrected.json", recipe)):
    with open(name, "x") as stream:
        json.dump(doc, stream)

opts = dict(scanner=f/"scanner.json", ranks=2, strategy="onfly", trace=True)
out = acquire(**opts, source=f/"source.json", scene="scene.json", settings="scan.json",
              recon=[f/"recon-basic.json", "corrected.json"], output="runs/material-scan")
reconstruct(**opts, input=out, settings="corrected.json", output="runs/material-replay")
PY
```

The first reconstruction omits the three corrections for comparison. The second and the independent ReQon reconstruction use the acquisition's frozen models. ReQon reads the original measurement in place. Keep the acquisition folder and the original projector available at their recorded locations.

## Physics and limits

1. **Positron range** uses the isotope from the source and the local material at emission. The v69r kernels integrate displacement between finite voxels. This is a local homogeneous-medium approximation at interfaces. The receipt `positron-range.json` records the model, stencil digests and loss outside the projector. ReQon can regenerate a missing cache entry locally only if the result matches the original digest.
2. **Gaussian non-collinearity** acts on the annihilation distribution. The default `true` or `{"mode":"material-library"}` selects fitted material mixtures. Missing fits are rejected. An explicit `{"mode":"water-reference"}` uses a single 0.5-degree approximation throughout the volume and needs no labels for #2 alone. For user widths, use `{"mode":"custom-widths","angularFwhmDeg":0.5,"materialFwhmDeg":{"label:3":0.6}}`. Keys may also be material names or catalog IDs. Widths must be positive and at most 5 degrees. Spatial FWHM is one quarter of the opposed crystal-center separation times angular FWHM in radians. This isotropic approximation applies near the center of the field of view. The receipt is `noncollinearity-operator.json`.
3. **Attenuation** samples the frozen map on the v309 grid. MPI ranks compute the transmission averaged over 16 weighted entrance rays per accepted pair. File-driven acquisition and ReQon use these FP64 factors in RAM for on-the-fly, streaming and UltraFast. The acquisition retains a digest inventory and one native map. ReQon verifies any recomputed factors against that inventory. A legacy WEBWORLD V2 acquisition may instead require its original saved factor files.

Source effects use zero exterior boundaries without rescaling lost activity. The transpose reverses the order of the selected operators. Mixtures and range are resolved on the native voxel grid.

### Existing full-angular acquisitions

ReQon also accepts an existing WEBWORLD v313 full-angular acquisition with its original V2 geometry, `angular-weights.json`, and completed material-specific weight cache. Select `--strategy ultrafast` or `--strategy streaming`. Acquisition through the new file settings supports the Gaussian models above. It does not create v313 weights. A missing or mismatched v313 inventory stops replay. Large legacy angular caches still require their existing shards. The memory estimate reserves the full owned angular span per rank even for streaming.

## Verification

After building the engine, run these from the repository root.

```bash
python tests/test_source_models.py
python tests/test_positron_range.py
python tests/test_otf_attenuation.py
python tests/qualify_source_models.py
python tests/qualify_saved_models.py
```

The final two tests require two local MPI slots. They create temporary synthetic measurements, compare eight sensitivities and all 24 OSEM updates, and check replay against inline reconstruction. The saved-model test builds a 128 × 128 × 8 V2 scanner, exercises #1 through #3 with v311 timing, and separately replays a small v313 full-angular dataset.
