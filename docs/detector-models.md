# Detector settings for HD

The scanner describes the detector grid and any measured calibration. The acquisition settings select which detector effects act on the incident photons. Each reconstruction independently selects the effects to include in its operator. An omitted optional effect or correction is off.

## Separate energy, positioning and crystal response

Add these keys to a physical-count acquisition with geometric readout. Use a spectrum calibrated for the scanner material and dimensions. A relative filename is resolved from the acquisition settings file.

```json
{
  "empiricalDetector": false,
  "energyEfficiency": {
    "path": "detector-efficiency.json",
    "energyWindowKeV": [425, 650],
    "energyResolutionFwhmPercentAt511": 12
  },
  "detectorPsf": {
    "tangentialFwhmMm": 1.0,
    "axialFwhmMm": 1.0
  },
  "crystalVariation": {
    "energyWindowKeV": [425, 650],
    "energyResolutionFwhmPercentAt511": 12,
    "settings": {
      "efficiencyMean": 0.97,
      "efficiencySdPercent": 2,
      "gainSdPercent": 1,
      "seed": 10701,
      "disabledIds": [],
      "overrides": []
    }
  }
}
```

- **#5** uses the v95 isolated-crystal deposited-energy spectrum, including the no-interaction and full-energy bins. The Engine checks spectrum axes, accounting and detector dimensions. An optional `sha256` pins the calibration file. The acquisition saves the verified spectrum once. ReQon reads the sealed copy, even if the original calibration folder is gone.
- **#6** applies detector-face Gaussian localization and nearest-crystal assignment before count sampling. Widths are FWHM in mm, from 0 to 20 inclusive. The transpose uses the same detector response. The ideal-bin support for uncorrected comparisons is stored in one indexed stream under `readout/psf-support` for file-based acquisitions.
- **#11** applies static efficiency and gain variation, with optional disabled crystal IDs or overrides. Each override has an `id` and optional `efficiency` and `gain`. IDs must exist in this scanner. The energy window must span 511 keV. #11 and #5 must agree on window and resolution. Physical crystal state is saved for reproducibility. The disabled-channel mask is respected even in uncorrected comparisons.

For geometric reconstruction with all three corrections, use these fields under `corrections` in the reconstruction recipe, alongside the other selected corrections.

```json
{
  "empiricalDetector": false,
  "energyEfficiency": true,
  "detectorPsf": true,
  "crystalNormalization": true
}
```

## Directional response

#12 includes detector efficiency and localization. Set `empiricalDetector` true and omit separate #5 and #6. #11 is still available on assigned readout channels. Its window and resolution must match the directional calibration. Use `gainSdPercent` zero and unity gains for exact unit gain. If gain varies, set `mcGainMethod` to `photopeak-ratio-v126` inside `crystalVariation` to explicitly accept the 511 keV photopeak approximation. The Engine rejects varying gains without that choice.

## Independent measured normalization

A #11 simulation can run without a measured calibration. For `crystalNormalization` true, supply a prior independent uniform-source singles profile in `scanner.json` under `definition.normalization.profile`. Obtain this profile from the scanner calibration workflow before collecting the measurement. ReQon never estimates normalization from the image under study or substitutes the simulated efficiency and gain. It rejects missing or incompatible profiles. Omit this correction for a deliberately unnormalized reconstruction.

The scanner definition includes `id`, `version` and `configurationFingerprint`. Profiles follow `miphys-crystal-normalization-v107` and carry scanner identity, detector order and centers, response signature, calibration request digest, creation time, provenance and QC. The measured factors are forward endpoint efficiencies, serialized as Base64 little-endian float32. Energy calibration, gain convention, enabled channels and readout family must match. Retain the unmodified scanner used in the acquisition for standalone replay.

## Reproduce the software tests

After building the Engine, run with two available MPI slots.

```bash
python3 tests/qualify_detectors.py
```

The fixtures exercise a geometric acquisition with #5/#6/#11 and a directional acquisition with #11/#12. Each runs an uncorrected and a corrected inline reconstruction, then independent ReQon on the same frozen measurement. The test compares all eight sensitivity images and all 24 OSEM updates exactly. It also checks that a changed detector topology is rejected. The synthetic calibration in these tests exercises the file and operator contracts. It provides no evidence of scanner accuracy.

Pass `--extended` to exercise #5 and #11 independently without a normalization profile, then compare the geometric case with streaming and UltraFast on a saved V2 projector. These cross-strategy checks use relative tolerance 2e-11 and absolute tolerance 2e-12.
