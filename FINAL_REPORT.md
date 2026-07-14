# QRT-DETR Task-aware Mixed Precision Quantization Research

## 1. Research Objective

This project investigates post-training quantization for RT-DETR-R18 object detection. The objective is to reduce quantization cost while preserving COCO detection accuracy, without changing the RT-DETR architecture or retraining the full model.

The primary efficiency measure is the parameter-weighted average bit-width of all `QuantConv2d` and `QuantLinear` leaves:

```text
Average Bit = sum(layer bit × layer parameter count) / sum(layer parameter count)
```

This measure captures the precision assigned to quantized parameters. It is an analytical cost proxy rather than a direct measurement of deployment latency, memory bandwidth, or hardware energy consumption.

The research progressed from uniform INT6 PTQ and feature-level sensitivity analysis to task-aware leaf-level mixed precision and reconstruction recovery. The final result uses an average bit-width of 5.366466 and reaches AP 0.426982, compared with AP 0.429043 for the uniform INT6 reconstruction baseline.

## 2. Experimental Timeline

### Exp01: Baseline reproduction

Exp01 reproduced the RT-DETR quantization baseline and established a fixed checkpoint, model configuration, calibration path, COCO validation pipeline, and reconstruction workflow. These components were retained in the later experiments to support controlled comparisons.

### Exp02: Layer sensitivity analysis

Exp02 measured quantization sensitivity from intermediate feature and output differences. It provided a layer ranking that could be used for mixed-precision allocation.

The main finding was that simple reconstruction or feature-error sensitivity is insufficient for detection. Numerical feature drift does not directly represent the downstream effects on object-query processing, classification confidence, box refinement, or COCO AP.

### Exp03: Naive mixed precision

Exp03 converted the conventional sensitivity ranking into several manual INT8/INT6/INT4 allocations. These experiments showed that naive mixed precision did not reliably preserve detection accuracy. The best Exp03 configuration, v4_85 with reconstruction, reached AP 0.400834 at an average bit-width of 5.9038, below the uniform INT6 reconstruction baseline AP of 0.429043.

This result motivated a detection-task-aware sensitivity study rather than further manual tuning of feature-error rankings.

### Exp04: Task-aware sensitivity

Exp04 collected matched FP32 and INT6 tensors from the backbone, encoder, decoder hidden states, decoder classification logits, and decoder boxes. These outputs were mapped to functional quantization groups and analyzed using feature, classification, localization, query, and decoder-depth signals.

Controlled INT6-to-INT4 perturbations produced three important observations:

- the decoder query and refinement pathway is sensitive to quantization;
- the bounding-box head is a critical precision bottleneck; and
- static tensor drift does not reliably predict module-level AP degradation.

The module-level validation also exposed a granularity problem. Large groups such as `encoder.memory` and backbone stages contain quantized leaves with heterogeneous task impact. Treating an entire low-scoring module as uniformly insensitive is therefore too coarse.

### Exp05: Leaf-level task-aware mixed precision

Exp05 translated the Exp04 conclusions into a leaf-layer allocation policy:

1. protect the bounding-box head and sensitive decoder layers with INT8;
2. retain medium-priority quantized leaves at INT6;
3. assign INT4 only to selected leaves inside lower-priority backbone and encoder groups; and
4. apply the existing two-stage reconstruction procedure to recover accuracy after aggressive bit reduction.

The conservative B2 allocation reached AP 0.414896 at 5.932125 average bits without reconstruction. The more aggressive B3 allocation reached AP 0.387109 at 5.366466 bits. Applying reconstruction to the unchanged B3 allocation increased AP to 0.426982.

## 3. Final Results Table

| Method | Average Bit | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| INT6 PTQ | 6.000000 | 0.344633 | 0.552506 | 0.356153 |
| INT6 Reconstruction | 6.000000 | **0.429043** | **0.604745** | **0.464640** |
| Exp03 best: v4_85 + Reconstruction | 5.903800 | 0.400834 | 0.559047 | 0.436088 |
| Module Strategy B | 5.647759 | 0.296328 | 0.420151 | 0.319886 |
| Layer B2 | 5.932125 | 0.414896 | 0.575737 | 0.449107 |
| Layer B3 | **5.366466** | 0.387109 | 0.539912 | 0.419508 |
| **B3 + Reconstruction** | **5.366466** | **0.426982** | **0.590016** | **0.464434** |

B3 + Reconstruction reduces average bit-width by 0.633534 bits, approximately 10.56%, relative to uniform INT6. Its AP is 0.039873 higher than B3 PTQ and only 0.002061 lower than the INT6 reconstruction baseline.

## 4. Main Contribution

### Contribution 1: Leaf-level task-aware mixed precision allocation

The project establishes a leaf-level allocation workflow that uses detection-task evidence to guide where high precision must be retained. Exp04 identifies sensitive functional pathways, while Exp05 avoids assigning one precision to every leaf inside a large module. This change in allocation granularity resolves the failure observed with module-level Strategy B.

### Contribution 2: Sensitive-layer protection with selective low-bit deployment

The final allocation protects the bounding-box head and decoder layers 0 and 1 at INT8. Medium-priority leaves remain INT6, while selected backbone and encoder leaves use INT4. This produces an interpretable allocation: task-critical query and localization paths receive precision protection, and low-bit deployment is restricted to selected leaves rather than whole modules.

B2 demonstrates the conservative form of this principle, reaching AP 0.414896 with only two INT4 leaves. B3 extends it to 16 INT4 leaves and lowers average bit-width to 5.366466 while retaining AP 0.387109 before reconstruction.

### Contribution 3: Reconstruction recovery under aggressive bit reduction

The existing two-stage reconstruction implementation is applied to the unchanged B3 allocation. It recovers 0.039873 AP and increases AP75 from 0.419508 to 0.464434 without increasing average bit-width.

The final B3 + Reconstruction result reaches AP 0.426982 at 5.366466 bits. It exceeds the best Exp03 result in both AP and average bit-width and nearly matches the uniform INT6 reconstruction baseline.

## 5. Ablation Summary

### Module-level versus leaf-level allocation

| Allocation | Average Bit | AP | Observation |
|---|---:|---:|---|
| Module Strategy B | 5.647759 | 0.296328 | Whole `encoder.memory` and P3 groups were assigned INT4; accuracy degraded severely. |
| Layer B2 | 5.932125 | 0.414896 | Only two backbone leaves used INT4; sensitive decoder/head leaves were protected. |
| Layer B3 | 5.366466 | 0.387109 | Sixteen selected leaves used INT4; AP remained above the INT6 PTQ baseline. |

Module Strategy B shows that a low module score cannot safely be applied to every quantized leaf inside that module. B3 has both lower average bit-width and higher AP than Module Strategy B, providing direct evidence for finer allocation granularity in this experimental setting.

### Without versus with reconstruction

| B3 variant | Average Bit | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| B3 PTQ | 5.366466 | 0.387109 | 0.539912 | 0.419508 |
| B3 + Reconstruction | 5.366466 | 0.426982 | 0.590016 | 0.464434 |

Reconstruction improves AP by 0.039873, AP50 by 0.050104, and AP75 by 0.044926 at the same allocation. The result demonstrates that reconstruction is the main accuracy-recovery stage for the aggressive B3 allocation.

### Task-aware versus naive allocation

| Method | Allocation basis | Average Bit | AP |
|---|---|---:|---:|
| Exp03 v4_85 + Reconstruction | Conventional sensitivity ranking with manual module protection | 5.903800 | 0.400834 |
| B3 + Reconstruction | Task-aware pathway protection with leaf-level INT4 selection | 5.366466 | 0.426982 |

Both rows use the existing two-stage reconstruction implementation. In this comparison, the Exp05 allocation improves AP by 0.026148 while lowering average bit-width by 0.537334. This supports the use of task-aware leaf-level allocation over the tested naive allocation strategies; it does not establish universal superiority beyond the evaluated RT-DETR-R18 configuration.

## 6. Limitations

- **Reconstruction cost:** The formal B3 reconstruction run required approximately 7,352 seconds and 4,160,000 per-layer optimizer iterations. This cost limits rapid allocation search.
- **Static sensitivity signal:** Exp04 improves the interpretation of quantization behavior, but its metrics are still based primarily on saved tensor drift. They do not fully capture nonlinear AP impact or query interactions.
- **Single model scale:** The experiments evaluate RT-DETR-R18 with three decoder layers. Results have not been validated on larger RT-DETR backbones or deeper decoders.
- **Inactive-layer logging:** Two quantized leaves did not produce cached reconstruction inputs/outputs in either reconstruction stage. Existing logs use local child labels for skipped layers rather than unambiguous full module names.
- **Cost proxy:** Parameter-weighted average bit-width does not directly measure activation memory, runtime latency, energy, or the availability of mixed-precision kernels on deployment hardware.

## 7. Future Work

- **Query-aware gradient sensitivity:** Combine object-query representations and detection losses with gradient- or Hessian-informed signals to estimate downstream task impact more directly than static tensor drift.
- **Dynamic bit allocation:** Develop a constrained allocation optimizer that selects leaf precision under an explicit bit, memory, or latency budget while preserving the sensitive decoder and localization pathways identified in Exp04 and Exp05.
- **Larger RT-DETR models:** Repeat the evaluation on larger backbones and deeper decoder configurations to test whether the same sensitive pathways and allocation rules remain valid.
- **QAT extension:** Use the B3 allocation as an initialization for quantization-aware training and evaluate whether limited fine-tuning can reduce reconstruction cost or close the remaining AP gap to the INT6 reconstruction baseline.

The completed experiments support one central conclusion for the evaluated model: RT-DETR mixed precision benefits from task-aware protection at leaf-layer granularity, and reconstruction can recover most of the accuracy lost under aggressive low-bit allocation.
