# Source and data inventory

This research snapshot was extracted from HD at commit `e69ed53cce4dc4bf0d26dd34eac1cec6942983e4`. The runtime SHA-256 inventory digest is `09727aa101ea32307e201350859c1f843aa2de098c6a1fa81074770073e79ca8`.

- `upstream.json` lists the original paths relative to the source tools directory and the original digests. Filenames are flattened in `runtime/`, matching the production staging layout. The 142 entries in the original AB6 batch manifest retain their exact bytes, including native kernels, the solver, acquisition routines and six JSON data files.
- Of the three further source adapters, `miphys_ab6_inline.py` and `reqon_ab6_report.py` are unchanged. The sole adaptation to `web_batch.py` separates the status and audit output folder from the compiled library location and exposes the existing optional solver trace. See `orchestration.diff` for every changed line.
- `engine_v02.py` is the common MPI launcher. It is included alongside the source adapters in the 163-file release manifest. The standalone CLI and optional web integration use the same versioned runtime. The website integration is distributed separately.
- `cli.py`, `build.py`, `acquisition.py`, `reqon.py`, the geometric example, its dense checker and the qualification runner support standalone use. The four-rank crystal tests and unit tests are adapted from the same snapshot. Import paths refer to the flattened runtime. The energy fixture contains only the model and freeze helpers from the v95 energy test.
- Version 0.2 also includes 16 unchanged preparation and support files from the same upstream tree, including the xraylib notice. The new `projector-files.json` identifies the isolated projector subset of the original batch manifest. Its paths are logical names. The runtime stores their basenames.
- The complete upstream manifest includes shared utilities for earlier modes and MC-related handling. Their presence is part of reproducing the staged source inventory. Only the HD batch interface documented in this release is supported. Historical diagnostic scripts, alternate launchers and other conditional imports may require their original test environments or additional modules.

## Data review before public distribution

No project license was selected for this snapshot. The maintainers should decide the software license and review ownership, permissions and acknowledgements for bundled data before making a public release. Preserve the per-file citations and source identifiers. The following inventory is taken from the supplied scientific files.

| File in runtime | Recorded provenance |
| --- | --- |
| miphys_count_isotopes_v96.json | Frozen MIPHYS source parameters, including the Ge-68 equilibrium assumption. |
| miphys_noncollinearity_atoms_v75.json | Bohlen et al. model and data inputs from Geant4 atomic shells and xraylib Compton profiles. |
| miphys_noncollinearity_library_v75.json | Angular data derived from the atomic inputs, with source checksums and model citation. |
| miphys_nc_material_library_v84.json | Material mixture fits, source hashes, scope and fit criteria. |
| miphys_positron_range_catalog_v1.json | Paneque-Yunta et al., [Physics in Medicine & Biology 70, 165013](https://doi.org/10.1088/1361-6560/adf591). The catalog records PRcomp data sources, versions and known limitations. Review the data terms separately from the article. |
| miphys_scatter_xsections_v94.json | xraylib 4.3.0 CS_Total / EPDL and Klein–Nishina scattering model. |

No production job directories, patient images, scanner caches, cloud credentials, PHP files or website assets are part of the standalone archive. Build outputs and example runs are local and excluded from version control by default when using the documented paths.
