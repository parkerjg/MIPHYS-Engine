# HD placement and memory

The file interface takes `--nodes`, `--ranks-per-node` and `--memory-gib`. These values describe the allocation available to MIPHYS. They do not reserve scheduler resources. Use contiguous, node-major MPI rank placement, with one CPU per rank and the requested number of ranks on each node. The planner models user-space memory. Always compare its estimates with measurements from the target system, particularly for a new scanner or MPI library.

## Preflight

Add `--check` to the acquisition or ReQon command. The coordinator calculates a common partition for the ordered stages. The memory limit is 96% of the specified GiB per node. Every stage must fit. For a planning error, increase the memory allocation or reduce the ranks per node. Changing node count may also help. Review the estimate again after changing resources.

An execution record uses byte counts in `memory.budgetBytes`, `memory.peakBytes` and `memory.stagePeakBytes`. Stage peaks are in execution order. Stages run sequentially, so the largest peak determines the budget. These fields record what the planner predicted. They are estimates, even after the measurement inventory becomes exact.

### Checking another Slurm layout

Both BR200 scripts accept `--check --layout NODES RANKS_PER_NODE GIB_PER_NODE` before the usual inputs. Without the option, both check 16 × 48 with 240 GiB per node. Check the proposed allocation first and pass the corresponding options to `sbatch` only when ready to submit. During execution, the scripts use the allocation reported by Slurm.

```bash
bash examples/br200-hd.sbatch --check --layout 16 4 240 ../miphys-experiment-0.8.1.zip
# If this is the intended allocation and the check passed
sbatch -A r01073 --nodes=16 --ntasks-per-node=4 --mem=240G examples/br200-hd.sbatch ../miphys-experiment-0.8.1.zip
```

For example, a local planning test with 60,800 detectors, a 128 × 128 × 263 grid, #8, #9, #12, 41 finite timing bins and two **marginal** reconstructions estimated 869.26 GiB per node at 16 × 48. At 16 × 4 the estimate fell to 209.73 GiB. These are preflight estimates, with a separate check after MPI pair generation. They do not measure execution time. Timed reconstruction has its own memory requirement. Do not silently change bin count, detector models or correction choices to fit a job.

## On-the-fly

A new acquisition estimates pair inventory without tracing the scanner. For D detectors the preview uses D(D−1)/2 pairs below 5,000 detectors and floor(D²/6) otherwise. Its first-endpoint distribution approximates the triangular domain of ordered pairs. Acceptance, field of view and crystal geometry determine the actual count. The preview can overestimate or underestimate it.

The planner reserves 384 MiB per rank for the base runtime, 192 MiB for ray workspaces and 1,400 bytes per owned pair for retained endpoints and supporting arrays. It adds image, calibration, detector routing, rank-zero aggregation and background costs. Detector routing uses the eight native angular bins and the directional stencil when present. The [reconstruction schedule](file-formats.md#reconstruction) groups these bins into 1, 2, 4 or 8 subsets. Acquisition and reconstruction have separate tile budgets. The #12 table allowance for new On-the-fly acquisitions is 32 MiB per rank. The coordinator checks the final table footprint.

The first MPI pass collects row counts and checksums. The pair guard is the preview count plus one pair for each 2,048 bytes of remaining per-node budget multiplied by the node count. The actual inventory must fit this guard and supply at least one row per rank. Before projection, the engine checks all stage costs against the resolved detector spans. If the inventory exceeds either bound, the job stops. It cannot reduce the requested physics or switch strategies to fit.

Each rank owns a contiguous interval with boundaries at floor(total pairs × rank / ranks). Its groups contain up to 32,768 rows. Pair vectors are regenerated into memory. The saved inventory supports fresh partitions for independent reconstruction. A fresh ReQon plan uses the resolved counts and compact table sizes, without repeating acquisition.

## Stored V2

The planner consumes the manifest's row, detector and entry ranges. Optional entry prefixes tighten partial-range bounds. UltraFast retains one span per rank. Streaming (`conventional`) chooses contiguous groups that fit the remaining memory and accounts for retained endpoints and group metadata. The plan prefers whole chunks so the loader can verify their checksums as it reads. If there are too few nonempty chunks, or a whole-chunk assignment would exceed twice the nominal rounded-up rank length, it uses equal row partitions. Partial chunks require bounded extra verification. Some coarse saved matrices may require a different placement.

All inline stages share the same assignment. For UltraFast the runtime checks every resident rank's actual interval against the reviewed first stage and checks that the intervals cover the inventory exactly once. Floating-point reductions can change slightly when ownership or MPI placement changes. Save execution records when comparing numerical results.

## Additional model costs

The planner reserves space for source operators, detector PSF, scatter, electronics, timing data and any existing v313 inventory. Timing estimates include two tail bins. Acquisition streams timing data by face pair. Timed reconstruction retains observations and support in coordinator RAM and reuses exchange buffers. Increasing node count alone may not solve a coordinator memory limit. The estimates are planning bounds on selected arrays and workspaces. Measure actual peak memory and phase time on the target system before treating a layout as validated.
