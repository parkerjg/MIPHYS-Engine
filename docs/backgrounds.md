# Object scatter, randoms and electronics in HD

Add the following fields to an acquisition settings document. This example assumes the directional detector calibration in `examples/files/directional.json`, a full native scene with a material field and attenuation map, and a source entirely inside the native grid. The parameter values illustrate the file interface. Use scanner-specific parameters for an experiment.

```json
{
  "attenuation": true,
  "empiricalDetector": true,
  "scatter": {
    "energyWindowKeV": [425, 650],
    "energyResolutionFwhmPercentAt511": 12,
    "settings": {
      "mcEnergyApproximation": 1,
      "seed": 9401,
      "coupledHistories": 1000000
    }
  },
  "randoms": {
    "windowNs": 2.5,
    "sourceGrid": 12,
    "detectorTangential": 3,
    "detectorAxial": 5
  },
  "rateEffects": {
    "grouping": "block",
    "deadTimeMode": "nonparalyzable",
    "deadTimeNs": 300,
    "pileupWindowNs": 100,
    "coincidenceDeadTimeMode": "nonparalyzable",
    "coincidenceDeadTimeNs": 0,
    "timeNodes": 32
  }
}
```

Choose the corrections explicitly in each reconstruction recipe. For the acquisition above the corresponding `corrections` object is

```json
{
  "attenuation": true,
  "empiricalDetector": true,
  "scatter": true,
  "randoms": true,
  "rateEffects": true
}
```

Turning a correction off changes the reconstruction model while retaining the original prompts. ReQon reads the sealed measurement and the associated backgrounds in place. Preserve the acquisition directory, including the indexed array streams and receipts.

## Model choices

- **#4 object scatter** requires #3 attenuation and a native `materialField`. The energy window and resolution must agree with any #5, #11 or #12 calibration. The geometric model uses the original single- and double-scatter quadrature. It accepts `scatterGrid`, `pairMultiplicity`, `detectorTangential`, `detectorAxial` and `seed` inside `settings`. With #2, #8, #9, #10, #11 or #12, the v123 sampler instead uses `seed` and `coupledHistories` to estimate first- and second-order scatter, preserving correlated pair timing. This samples one component of HD. The primary projection remains discrete. Check integration noise over multiple seeds and history counts. The #12 approximation requires explicit `mcEnergyApproximation: 1` and scales acceptance with the energy-window ratio while retaining the 511 keV migration model.
- **#8 randoms** integrates independent single-photon rates from the annihilation source. `windowNs` denotes the half-width of the coincidence gate. Scattered singles contribute when #4 is enabled. The #12 directional quadrature evaluates all physical entrance channels. The saved additive background comes from the known simulated activity distribution.
- **#9 electronics** uses a grouped stationary Poisson load model with decay quadrature and an isolation veto for pileup. The grouping options are `block`, `mini-block`, `crystal` and `electronics`. Set `electronicsTangential` and `electronicsAxial` to define custom tiles for `electronics`. Both dead-time modes accept `paralyzable` and `nonparalyzable`. A nonzero `coincidenceDeadTimeNs` adds the global prompt processor using the matched primary, scatter and randoms. This model does not sum overlapping pulse energies or simulate pulse waveforms. To enable #9 without #8, set `randoms` to `false` and move its original settings object under `rateEffects.singles`. This computes the singles load without adding random coincidences.

## Execution and checks

Object scatter uses the existing MPI allocation. The coordinator consumes results in fixed order and writes indexed streams. For #3 with #12, the acquisition distributes the directional singles calculation for #8 or #9 by entrance detector. The coordinator accumulates contributions in detector order and prepares the electronics model. Other singles modes still use the coordinator. Compact survival tables up to 16 MiB each are distributed in RAM during sensitivity setup. Larger tables retain the shared file mapping to limit per-rank memory.

Review `scatter-report.json`, `randoms-report.json`, `rate-effects-report.json` and `readout/blocks.json` for enabled effects. The readout stores primary and random expectations in counts and the scatter component as a rate. With #9 enabled, the expected prompt count equals `primaryAfterCounts + randomAfterCounts + scatter.after * physicalCounts.exposureSeconds`, with zero for absent terms. Poisson draws can differ from this expectation.

After building the engine, run `python3 tests/qualify_backgrounds.py` with two MPI slots. It exercises the synthetic geometric and directional detector models, a scalar scatter-only background, and electronics without randoms. It checks count accounting and compares eight sensitivities and all 24 corrected OSEM updates against independent ReQon replay. The fixture tests software behavior. Scientific validation requires independent data.
