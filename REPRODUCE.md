# Reproduce the RAIRR #188 worked example

Use Python 3.13.15 and install the separate dependencies in `code/requirements.txt` to match the recorded environment. NumPy and SciPy are distributed separately. [Python license](https://docs.python.org/3.13/license.html) · [NumPy license](https://numpy.org/doc/stable/license.html) · [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt).

Open a fresh PowerShell session in the release root. New outputs go to `scratch/`.

```powershell
$env:PYTHONPATH = (Resolve-Path code).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest -v test_spectral_experiment
python code/spectral_experiment.py --output scratch/replay --repeats 5
python code/replay_and_time.py --archived data/archived-results.csv --replayed scratch/replay/results.csv --output scratch/audit
```

The validation run reported 9 passing tests and 126 matching case keys. Both demonstration inputs had `ordinary_ritz=accept` and `cluster=accept`. The ground-state control had `single=accept` and the mixture had `single=abstain`. Timings vary by run and host. The archived CSV is read only to compare completed decisions. It supplies neither a candidate nor a ground-truth input to the replayed check.

## Recorded evidence

- [Validation tests](data/tests.log), [archived cases](data/archived-results.csv), [replayed cases](data/replayed-results.csv), [two demonstration inputs](data/two-case-results.csv), and [decision counts](data/decision_counts.csv).
- [Replay settings and summary](data/summary.json), [command wall times](data/run-wall-times.json), [raw timing blocks](data/timing-blocks.csv), and [timing summary](data/timing-summary.json).

The timing comparison reuses the prepared references and inputs for both branches. The full path constructs the archival decision and diagnostic outputs. For each of 21 paired blocks, each branch processes the same two candidates 500 times and the leading branch alternates. The paired time difference is calculated within each block before taking its median. Reference and grid setup are measured separately.
