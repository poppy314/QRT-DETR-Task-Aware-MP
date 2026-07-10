# AGENTS.md

## Project Role

This repository is the editable QRT-DETR research workspace.

## Hard Rules

- Only edit files inside `QRT-DETR-exp`.
- Do not modify `QRT-DETR-original`.
- Do not modify `QRT-DETR-master`.
- Do not commit datasets, model weights, generated outputs, or large logs.
- Keep every experiment traceable to code version, config, command, logs, metrics, notes, and model artifacts.

## Current Baseline

- Model: RT-DETR-R18
- Quantization: INT6 PTQ
- AP: 0.420
- Baseline config copy: `configs/baseline_int6.yml`

## Next Research Direction

Implement layer sensitivity analysis before mixed precision allocation.

Expected sensitivity output fields:

- layer_name
- quant_error
- sensitivity_score
- rank
