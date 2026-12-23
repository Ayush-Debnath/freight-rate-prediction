# Reproduce the freight predictions

Run the commands from the repository root with Git and uv installed. The project pins Python 3.11.18 and uses `uv.lock`. The two CSVs and the chart are local outputs. Spotter calculates validation accuracy after submission.

## Start with a fresh clone

Use a checkout that contains [the runner](../scripts/reproduce.py). Place the original assessment materials at the paths below. Keep the supplied files outside version control.

| Location | Purpose |
|---|---|
| `data/train_test.csv` | 48,000 labeled shipments from January through October 2025 |
| `data/validation.csv` | 12,000 unlabeled shipments from November and December |
| `data/validation_predictions_template.csv` | Required load IDs and ordering |
| `data/december_chart_inputs.csv` | Fixed shipment for 31 December dates |
| `score.py` | Original local scorer supplied by Spotter |
| `requirements.txt` | Optional copy of the supplied dependency list. uv uses the project lockfile. |

Keep the original CSV bytes intact. The integrity check compares them with the [dataset manifest](../configs/dataset_manifest.yaml). Leave the generated output directories empty except for tracked `.gitkeep` files. Do not copy a previous run's models or metrics.

```powershell
uv sync --locked
uv run --locked python scripts/reproduce.py
```

To preview the command sequence before running it, use `uv run --locked python scripts/reproduce.py --plan`.

## What the runner does

| Steps | Work |
|---|---|
| 1–3 | Check source data, schemas, frozen assignments and holdout policy. |
| 4–15 | Rebuild six benchmark families, inspect extreme errors, regenerate the shortlist and verify candidate forecasts on development folds. |
| 16–20 | Measure input drift, check the prediction strategy, refit both models on 48,000 rows, save them and compare them with an independent refit. |
| 21–24 | Generate both CSVs, audit the prices and run the supplied scorer. |
| 25–27 | Verify predictions and check all three SHA-256 fingerprints. |

The runner reproduces the [submission pipeline](final_predictions.md). It skips exploratory FR-009 through FR-011 model searches. September–October labels enter the final refit after selection. The runner does not repeat holdout scoring.

## Check an existing run

Use this mode in a trusted, completed working directory with its original inputs, generated metrics, fitted pipelines and all three exports. Only load model bundles you trust.

```powershell
uv run --locked python scripts/reproduce.py --verify
```

These eight checks validate the inputs, assignments, selection, drift summaries, predictions and fingerprints. They do not refit models or rerun the scorer. A successful run returns exit code 0.

If a rebuild reports `Preserving validation_predictions.csv`, a previous export exists. Use verification mode for a completed run. For a fresh rebuild, use another clean clone. A failed step stops the runner and retains partial results. Correct the failing prerequisite before starting again in a clean checkout.

## Expected workstation outputs

| Path | Bytes | SHA-256 |
|---|---:|---|
| `validation_predictions.csv` | 214,068 | `f8a5fa720efe2e1e5d48c41b59bf06177b6fdd39b0db798e93b3d69b7baddb3d` |
| `scorer_results/december_predictions.csv` | 1,829 | `bcd58f612f702d5dff4be2bbdfa4de39d1c86f62de7913ccb94b1003e5a5c743` |
| `scorer_results/candidate_december.png` | 92,109 | `0ac541816057ea174568c9308ea415f60460d3bfc5c1426aee78e0072130b4a3` |

The [fingerprint check](../scripts/check_calibration_protocol.py) requires exact bytes for all three files. Rendering libraries or fonts can change a PNG across machines. If the chart alone differs, verify the two CSVs first, then compare the chart and environment. Preserve the original hashes during investigation.

## Verification record

On 23 December 2026, a fresh Windows checkout of `5734f43` with the FR-012 runner and its tests copied in before commit completed all 27 steps in **17 minutes 52 seconds** after dependency installation. The run used CPython 3.11.18 and uv 0.13.15. The registry replay checked 175,332 model-shipment predictions. The scorer accepted 12,000 validation rows and 31 December rows. All three files matched the original workstation fingerprints. The second rebuild attempt stopped before overwriting the first export.

A separate manual clean-clone comparison checked 44 artifacts on the same workstation. Timing columns and the model manifest creation timestamp were excluded where applicable. Random Forest prediction differences reached USD 2.73 × 10⁻¹², below the absolute tolerance of 10⁻⁹ with zero relative tolerance. All 409,108 prediction rows in the tree benchmark agreed at cent precision. Both final model binaries matched byte-for-byte. The runner checks the three final fingerprints directly. The broader 44-artifact comparison was a separate QA exercise.

## Regression checks

The test suite can run without the assessment files. Run these commands after dependency installation.

```powershell
uv run --locked pytest -q
uv run --locked ruff check src scripts tests notebooks
uv run --locked ruff format --check src scripts tests notebooks
uv lock --check
uv pip check
```
