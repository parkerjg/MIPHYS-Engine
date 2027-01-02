# Using the twelve HD effects

Use one scanner, scene, source and acquisition settings document. Supply one reconstruction recipe per comparison. An inline recipe and an independent ReQon recipe have the same meaning. For example, you can acquire with detector response enabled and reconstruct the same readout once with that model and once without it.

Each acquisition field below belongs in `acquisition.json`. Each correction field is a boolean inside `corrections` in a reconstruction recipe. Keep the three original booleans `attenuation`, `randoms` and `empiricalDetector`. Additional switches default to off. An acquisition sets the available models. A recipe requesting an absent model fails before projection.

| ID | Physical model | Acquisition field | Correction field |
|---|---|---|---|
| 1 | Positron range | `positronRange` | `positronRange` |
| 2 | Photon non-collinearity | `nonCollinearity` | `nonCollinearity` |
| 3 | 511 keV attenuation | `attenuation` | `attenuation` |
| 4 | Single and double object scatter | `scatter` | `scatter` |
| 5 | Energy-dependent detection efficiency | `energyEfficiency` | `energyEfficiency` |
| 6 | Intrinsic detector position response | `detectorPsf` | `detectorPsf` |
| 7 | Physical counts, decay and optional Poisson noise | `durationSeconds`, `seed`, `poisson` | Exposure scaling is automatic |
| 8 | Random coincidences | `randoms` | `randoms` |
| 9 | Dead time and pileup | `rateEffects` | `rateEffects` |
| 10 | Signed time of flight | `tof` | `tof` |
| 11 | Crystal variation and measured normalization | `crystalVariation` | `crystalNormalization` |
| 12 | Calibrated directional response | `empiricalDetector` | `empiricalDetector` |

## Choose compatible models

- [Source and attenuation](source-models.md) describes the native material labels, non-collinearity options and transmission map. New file acquisitions use the Gaussian family for #2. An existing full-angular v313 acquisition needs its matching saved weights.
- [Detector models](detector-models.md) gives the spectrum, intrinsic widths and crystal profile formats. Choose the geometric readout with #5 or #6 as needed, or choose #12. Enabling them together would count detector effects twice. #11 normalization needs an independent measured profile frozen before simulation. A simulated variation map is not a measured normalization.
- [Scatter, singles and electronics](backgrounds.md) describes the model parameters and approximations. #4 requires attenuation. Coupled scatter with #12 requires explicit acceptance of the energy approximation. #9 can use singles even when #8 is off.
- #7 is present in every new file acquisition. Set `poisson` to `false` to retain expected counts, or supply `true` and a reproducible seed for sampled measurements.

## Signed timing

Add this field to the acquisition settings, adjusting parameters for your experiment.

```json
{
  "tof": {
    "timingFwhmPs": 214,
    "binWidthPs": 100,
    "binCount": 3,
    "windowNs": 2.5
  }
}
```

Use an odd finite bin count from 1 to 127. Two additional bins retain both tails. `windowNs` is the coincidence half-window used for randoms. It must agree with the singles settings. If omitted it follows the singles window or defaults to 4 ns when no singles model is present. `tof: true` in the recipe uses timing bins. Leave it off for the measured marginal. The acquisition checks that the timing sum recovers the scalar result, exactly for sampled counts and within floating-point tolerance for expectations. On-the-fly derives path times from the rays. Stored projection requires verified v311 timing geometry.

Timing storage and memory increase with bin count. The coordinator retains measured timing planes during a timed reconstruction. Inspect `--check` for the actual scanner and recipe before allocating. A layout that fits a marginal reconstruction can exceed memory with TOF. Changing the number of bins changes the measurement.

## Reuse across methods

The [effect catalog](../miphys/effects.json) is data that Python, JavaScript and native adapters can read. It defines the effect numbers and acquisition and correction names. The [selection code](../miphys/effects.py) resolves the enabled sets once. The acquisition and independent reconstruction use the same selection and model checks. `file-inputs.json` records the selected IDs, recipe order and driver hashes. The MPI runtime compares each completed reconstruction report to its requested corrections.

The scientific inputs are independent of MPI placement and the choice of resident, streamed or computed coefficients. The same readout can support several compatible reconstruction recipes. Transport-specific work belongs in the producer of those measurements. Execution-specific work, such as MPI distribution, native vector operations or browser workers, belongs in the implementation of the selected operators. A Monte Carlo producer should identify which effects were already simulated before any downstream operator is applied.

HD and [Geant4 HM](geant4.md) share the reconstruction operators. The HM acquisition uses the Geant4 effect and digitizer receipts to check matching settings. Browser execution, a native MIPHYS transport model and vendor listmode decoding are outside this release.

## Reproduce the two combined tests

From a built checkout with two MPI slots run

```bash
python3 tests/qualify_backgrounds.py
```

This generates small synthetic data in a temporary directory. The geometric run exercises #1–11. The directional run exercises #1–4 and #7–12. Each creates one measurement and two inline comparisons. The test removes the source document, reruns the corrected recipe with independent ReQon, checks all eight subset sensitivities and 24 updates exactly, and verifies that the acquisition directory stayed unchanged. Additional cases cover scalar scatter and rates without random coincidences. These comparisons test software consistency. Independent physical validation requires reference measurements or a separate forward model.
