# Release Git Plan

This plan was prepared from a read-only audit of the frozen research workspace. It does not authorize changing experiment results, and no files have been staged, committed, deleted, reverted, or pushed.

## Repository Status Snapshot

- Repository: `QRT-DETR-exp`
- Branch: `master`
- Tracked modifications before this plan: 1
  - `mixed_precision/allocator.py`
- Untracked files before this plan: 57 files, displayed by `git status` as 40 path entries because directories are collapsed.
- Ignored Exp04/Exp05 files: 147 files, approximately 650 MB.
- All required top-level documents and final summary were found.
- No obvious machine-specific absolute path was found in the untracked source, config, JSON, or text files inspected.

After creation, this plan is itself an additional untracked release document.

## Tracked Modification Review

### `mixed_precision/allocator.py`

Diff summary:

- 102 insertions and 8 deletions.
- Replaces the original small `allocate_by_rank()` helper with a complete Exp03 v1 allocation generator.
- Adds CSV ranking input, INT8/INT6/INT4 assignment, average-bit calculation, JSON serialization, command-line arguments, and allocation summary output.
- Generates `experiments/exp03_mixed_precision/bit_allocation_v1.json` using the `sensitivity_rank_v1` schema.

Dependency assessment:

- The final evaluation scripts consume the generated allocation JSON; they do not import `allocator.py` at runtime.
- The current repository has no caller of the removed `allocate_by_rank()` function.
- The modified script is the reproducible source of the Exp03 v1 allocation and is therefore research code, not temporary debug code.
- It is required for complete Exp03 provenance, although it is not required to execute the final Exp05 B3 reconstruction result once the allocation files already exist.

Recommendation: **keep the modification rather than revert it**, then review the following points before committing:

- The previous public helper `allocate_by_rank()` was removed. Confirm that backward compatibility is not required, or restore a compatible wrapper in a separate reviewed change.
- `bottom_count` is accepted by `assign_bits()` but is not used to bound the INT4 group.
- The stored rule label says `bottom50_active_layers`, while the 104-layer v1 allocation assigns the remaining 54 layers to INT4 after 10 INT8 and 40 INT6 layers. Preserve the frozen JSON and results; clarify only the implementation or documentation if approved.
- Git reports that LF may be converted to CRLF when the file is next touched. Review line-ending policy before commit.

## A. Required Release Files

### Final documents

Commit the completed project and release documentation:

- `FINAL_REPORT.md`
- `PROJECT_SUMMARY.md`
- `RELEASE_CHECKLIST.md`
- `GIT_RELEASE_NOTES.md`
- `RELEASE_GIT_PLAN.md`
- `experiments/exp04_task_aware_sensitivity/README.md`
- `experiments/exp05_task_aware_mixed_precision/README.md`

### Core mixed-precision and Exp03 source

Commit the source needed to reproduce the Exp03 allocations and evaluations:

- `mixed_precision/allocator.py`, after the review above
- `mixed_precision/allocator_v2.py`
- `mixed_precision/allocator_ablation.py`
- `mixed_precision/analyze_v1_allocation.py`
- `mixed_precision/mixed_quant.py`
- `mixed_precision/plot_exp03_tradeoff.py`
- `mixed_precision/run_mixed_precision.py`
- `mixed_precision/run_mixed_precision_reconstruction.py`
- `mixed_precision/run_mixed_precision_v2_reconstruction.py`
- `mixed_precision/run_mixed_precision_v3_reconstruction.py`
- `mixed_precision/run_mixed_precision_v4_reconstruction.py`
- `mixed_precision/test_int6_baseline_eval.py`
- `mixed_precision/test_int6_reconstruction_eval.py`

Commit the Exp03 allocation configs and compact evidence:

- `experiments/exp03_mixed_precision/bit_allocation_v1.json`
- `experiments/exp03_mixed_precision/bit_allocation_v2.json`
- `experiments/exp03_mixed_precision/bit_allocation_v3_70.json`
- `experiments/exp03_mixed_precision/bit_allocation_v4_85.json`
- `experiments/exp03_mixed_precision/exp03_paper_table.csv`
- `experiments/exp03_mixed_precision/exp03_summary.md`
- Formal `command.txt` files and compact reconstruction result text files under the Exp03 experiment directories
- `experiments/exp03_mixed_precision/mixed_v1_result.txt`
- `experiments/exp03_mixed_precision/v1_allocation_analysis.txt`
- `experiments/exp03_mixed_precision/v2_allocation_analysis.txt`

### Exp04 source and compact result summaries

Commit all Exp04 Python scripts and its README:

- `experiments/exp04_task_aware_sensitivity/*.py`
- `experiments/exp04_task_aware_sensitivity/README.md`

The following compact artifacts are currently ignored by the broad `results/` rule but are important for reproducing the documented conclusions. Include only these selected text artifacts, not the full results directory:

- `results/module_mapping.json`
- Analysis `command.txt`, score CSV, and summary JSON files under `results/analysis*`
- Collection manifest CSV files, without the associated `.pt` tensors
- `results/validation/command.txt`
- `results/validation/validation_result.csv`
- `results/validation/ranking_correlation.txt`
- Baseline and candidate `candidate_config.json`, `metrics.json`, and `quantization_verification.json` where present

Paths above are relative to `experiments/exp04_task_aware_sensitivity/`.

### Exp05 source, configs, and compact result summaries

Commit:

- `experiments/exp05_task_aware_mixed_precision/scripts/*.py`
- `experiments/exp05_task_aware_mixed_precision/configs/*.yml`
- `experiments/exp05_task_aware_mixed_precision/README.md`
- Allocation candidate JSON files under `results/`
- `results/final_summary.csv`
- For Strategy B, B2, B3, and B3 reconstruction: `command.txt`, config YAML/JSON, `metrics.json`, `result.txt`, and `quantization_verification.json`
- Reconstruction configuration for B3 reconstruction

These result summaries are also ignored by the broad `results/` rule. Include them through a narrowly reviewed allow-list or explicit per-file inclusion. Do not add the complete directory recursively.

## B. Temporary or Regenerable Files to Ignore

Keep the following out of the release commit:

- Python caches: `__pycache__/`, `*.pyc`, `.pytest_cache/`, and similar tool caches.
- Runtime logs: `*.log` and experiment `log.txt` files, especially reconstruction and evaluation logs.
- Collected tensor payloads: all Exp04 `.pt` files. The ignored tensor collection occupies most of the approximately 473 MB of `.pt` data.
- Evaluation/model artifacts: all `.pth` files, including `eval.pth`. The ignored Exp04/Exp05 evaluation files occupy approximately 176 MB.
- Dataset, checkpoint, output, and environment directories already covered by `.gitignore`.
- `experiments/exp03_mixed_precision/int6_recon_smoke/result.txt`, which is a smoke-test output rather than a final metric.
- Generated Exp03 PNG/PDF plots, unless they are deliberately selected as release figures. They are reproducible from `plot_exp03_tradeoff.py` and are not referenced by the audited final Markdown documents.

Do not weaken the existing ignore rules for `*.pt`, `*.pth`, caches, or logs.

## Files Requiring Review

Review these items before staging anything:

1. `mixed_precision/allocator.py`: keep it, but resolve or explicitly accept the API, unused `bottom_count`, rule-label, and line-ending concerns described above.
2. Ignored result summaries: decide between narrow `.gitignore` exceptions and explicit per-file inclusion. Never force-add the entire Exp04 or Exp05 `results/` tree.
3. Smoke-test source files:
   - `mixed_precision/test_int6_reconstruction_smoke.py`
   - `mixed_precision/test_mixed_calibration.py`
   - `mixed_precision/test_mixed_quant.py`
   These are source code rather than caches, but they should be included only if the release intends to publish diagnostic workflows.
4. Generated Exp03 figures: include only if they are intentional release assets; otherwise regenerate them locally when needed.
5. `AGENTS.md`: its recorded baseline AP is `0.420`, while the frozen final documents use the later controlled INT6 PTQ and reconstruction results. Review this documentation mismatch separately without changing experiment results.
6. Curated result paths: verify that no selected JSON, command, or config contains private dataset locations, local credentials, or machine-specific paths immediately before staging.

## Recommended Commit Order

Use small, reviewable commits in this order:

1. **Mixed-precision infrastructure**
   - Reviewed allocator change, allocation helpers, `mixed_quant.py`, and reusable analysis/evaluation utilities.
2. **Exp03 naive mixed-precision study**
   - Exp03 run scripts, allocation JSON files, commands, compact result summaries, and analysis table.
3. **Exp04 task-aware sensitivity study**
   - Exp04 scripts, README, module mapping, score summaries, manifests, and compact validation evidence.
4. **Exp05 task-aware leaf-level quantization**
   - Exp05 scripts, configs, allocation definitions, compact B2/B3/reconstruction metrics, and `final_summary.csv`.
5. **Project and release documentation**
   - Final report, project summary, release checklist, release notes, and this Git plan.

Before each commit, inspect the exact staged diff and confirm that no `.pt`, `.pth`, cache, dataset, checkpoint, large log, or unrelated local file is staged. Commit and push only after explicit user approval.
