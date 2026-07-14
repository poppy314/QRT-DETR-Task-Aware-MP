# Release Checklist

This checklist records the remaining manual verification required before releasing the frozen QRT-DETR research package. An unchecked item indicates pending sign-off, not necessarily a missing artifact.

## Experiment Integrity

- [ ] All experiments have recorded:
  - [ ] Config or config snapshot
  - [ ] Full execution command
  - [ ] Execution log
  - [ ] Metrics or result artifact
- [ ] Frozen experiment code, configurations, and result files remain unchanged after final evaluation.
- [ ] Baselines and final candidates are verified against their source result artifacts:
  - [ ] INT6 PTQ
  - [ ] INT6 Reconstruction
  - [ ] B3 PTQ
  - [ ] B3 Reconstruction

## Reproducibility

- [ ] Environment information is documented, including Python, PyTorch, CUDA, MQBench, and key dependency versions.
- [ ] Dataset paths are documented for calibration and COCO validation data.
- [ ] Checkpoint information is documented, including checkpoint path and model variant.
- [ ] Random seeds are documented for each reproducible experiment command.

## Research Documents

- [ ] `FINAL_REPORT.md` is present and reviewed against the final result artifacts.
- [ ] `PROJECT_SUMMARY.md` is present and reviewed against the final report.
- [ ] Experiment READMEs are present and consistent with the frozen Exp01-Exp05 results.

## Final Result

Final method: **B3 + Reconstruction**

| Metric | Value |
|---|---:|
| Average Bit | 5.366466 |
| AP | 0.426982 |
| AP50 | 0.590016 |
| AP75 | 0.464434 |

- [ ] The values above match the frozen B3 reconstruction metrics and final summary.

## Known Limitations

- Reconstruction has a high time cost and adds substantial optimization overhead to the PTQ workflow.
- Average Bit is a parameter-weighted bit-width metric; it does not directly measure storage layout, operator cost, or end-to-end deployment performance.
- Validation is limited to a single model configuration, RT-DETR-R18, so the conclusions have not been established for larger RT-DETR variants.
- The sensitivity analysis is static and tensor-based; it does not completely represent downstream AP degradation or dynamic task behavior.

This release reports quantization bit-width and COCO accuracy evidence only. It makes no claim of measured real-hardware speedup, latency improvement, or energy improvement.
