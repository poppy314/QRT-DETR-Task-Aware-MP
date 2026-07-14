# Exp04 Task-aware Sensitivity Study

## 1. Motivation

Conventional quantization sensitivity analysis usually ranks layers by feature reconstruction error, such as cosine distance or normalized mean squared error. This is useful for measuring numerical drift, but it does not directly measure degradation of an object detector's classification and localization behavior.

This distinction is especially important for RT-DETR. Its detection result is produced through a coupled pathway involving multi-scale backbone features, encoder memory, decoder object-query representations, classification heads, and iterative box refinement. A module may exhibit a relatively small tensor error while having a large effect on the final average precision (AP), and a large intermediate error does not necessarily imply a comparable AP loss.

Exp04 therefore studies **task-aware module sensitivity** rather than relying only on quantization-leaf-level feature error. Its goals are to:

1. compare representation drift with detection-related output drift;
2. identify sensitive functional groups in the RT-DETR inference pathway; and
3. validate static sensitivity rankings using controlled module-level precision perturbations.

## 2. Experiment pipeline

```text
FP32 model
    ↓
INT6 PTQ
    ↓
tensor collection
    ↓
module mapping
    ↓
task-aware analysis
    ↓
INT4 perturbation validation
```

The experiment keeps the RT-DETR architecture, MQBench implementation, baseline configuration, and post-training quantization workflow unchanged. Sensitivity is analyzed at the module-group level, while validation lowers only the mapped quantized leaves of one target group from INT6 to INT4.

## 3. Experiments

### Exp04-A Tensor Collection

Script: [`collect_task_tensors.py`](collect_task_tensors.py)

The collector records matched FP32 and INT6 tensors from the same inference inputs without introducing an additional model forward pass. The collected tensors include:

- backbone multi-scale features P3, P4, and P5;
- encoder memory;
- hidden states from decoder layers 0, 1, and 2;
- layer-specific decoder classification logits;
- layer-specific decoder bounding boxes; and
- final prediction logits and boxes for reference.

The layer-specific decoder predictions are important because they associate detection-output drift with the decoder stage that produced it. Final global predictions are not reused as the score of every module.

### Exp04-B Module Mapping

Mapping artifact: [`results/module_mapping.json`](results/module_mapping.json)

The analysis-level outputs were mapped to functional groups in the quantized model. The mapping contains **9 module groups** and **89 unique quantized layers**:

- backbone P3, P4, and P5 groups;
- HybridEncoder;
- decoder layers 0, 1, and 2;
- decoder classification heads; and
- decoder bounding-box heads.

Each group records its quantized leaf-layer names, quantized-layer count, and parameter count. This mapping bridges module/output-level analysis and controlled bit-width changes: perturbing a group means applying INT4 to all mapped quantized leaves in that group while leaving the remaining quantized model at INT6.

### Exp04-C Validation

Script: [`validate_module_sensitivity.py`](validate_module_sensitivity.py)

The validation uses a fresh INT6 PTQ model for each candidate, applies INT4 only to the selected module group, recalibrates through the existing calibration pipeline, and evaluates on COCO. Reconstruction is disabled.

The calibrated INT6 baseline used by this validation produced:

| Metric | Value |
|---|---:|
| AP | 0.344633 |
| AP50 | 0.552506 |
| AP75 | 0.356153 |

Selected module-level perturbation results include:

| Module group | AP drop | Interpretation |
|---|---:|---|
| `decoder.dec_bbox_head` | 0.062104 | Largest degradation; the box-refinement pathway is strongly precision-sensitive. |
| `decoder.decoder.layers.2` | 0.004404 | More AP-sensitive than its static task-score rank predicted. |
| `decoder.decoder.layers.0` | 0.001971 | Measurable but substantially smaller degradation than the bbox head. |

Across the original top-five candidates, the Spearman correlation between task-score ranking and actual AP-drop ranking was:

```text
rho = -0.6
```

The negative correlation shows that the current static ranking does not reliably predict real detection degradation. In particular, the bbox head had the largest AP and AP75 losses despite not being ranked first by the earlier score, while decoder layer 2 exhibited low hidden-state drift but a larger AP drop than decoder layers ranked above it.

The classification-head candidate also exposed an important validity issue: the perturbed quantized score heads were not the preserved head used for final inference. Its zero AP drop therefore cannot be treated as evidence that the active classification pathway is insensitive. Runtime activity must be verified before a module is included in a sensitivity ranking.

These results demonstrate that numerical error magnitude and downstream task impact are different quantities. Static tensors capture local drift, whereas COCO AP also depends on query selection, iterative refinement, confidence ordering, localization thresholds, and error propagation through later inference stages.

### Exp04-D/E Query-aware Analysis

Exp04-D introduced the v4 query-aware analysis in [`analyze_query_aware_score.py`](analyze_query_aware_score.py). It:

- retained feature-representation sensitivity;
- added decoder object-query representation drift;
- replaced box L1 error with IoU degradation;
- applied an interpretable decoder-depth prior; and
- excluded inactive classification modules.

V4 moved the bbox head to rank 1 and made decoder modules dominate the high-sensitivity region. Decoder layer 2 also moved upward relative to v3. This better matched the main qualitative observations from the existing perturbation results, especially the importance of box refinement and the decoder query pathway.

Exp04-E introduced the v5 task-coupled query analysis in [`analyze_task_coupled_query_score.py`](analyze_task_coupled_query_score.py). It combined hidden-state drift with prediction drift and used rank normalization to reduce domination by a single extreme raw metric. The bbox head remained rank 1, and decoder layers remained prominent.

However, v4 and v5 still operate on saved static tensors; they were not new AP-validation experiments. Neither formulation fully recovered the observed sensitivity of decoder layer 2. In v5, rank-normalized classification and localization components also provided limited separation among decoder layers. These limitations indicate that hand-designed combinations of static drift metrics cannot completely model nonlinear, stage-dependent effects on final detection AP.

## 4. Final conclusion

Exp04 establishes that task-aware analysis provides a more informative view of RT-DETR quantization than feature reconstruction error alone. The controlled perturbation results identify the bounding-box head as the most AP-sensitive tested module and show that the decoder object-query and refinement pathway is a critical precision bottleneck.

At the same time, static tensor drift alone cannot fully characterize quantization sensitivity or accurately predict module-level AP degradation. Runtime activity, decoder depth, query interactions, confidence ordering, iterative localization refinement, and evaluation thresholds all affect the final task impact.

The principal findings are therefore:

- detection heads, especially the bounding-box head, require strong precision protection;
- decoder query processing is highly relevant to quantization robustness;
- inactive or preserved modules must be excluded from sensitivity decisions; and
- task impact must ultimately be checked against controlled detection evaluation rather than inferred only from error magnitude.

These findings motivate the task-aware mixed-precision allocation strategy in Exp05, where bit allocation should protect the detection head and decoder pathway while using measured task impact—not static feature drift alone—as the guiding evidence.
