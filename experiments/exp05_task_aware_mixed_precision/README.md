# Exp05 Task-aware Mixed Precision Quantization

## 1. Motivation

Exp03 showed that naive mixed-precision allocation based on conventional feature sensitivity could not preserve RT-DETR detection accuracy. Its best mixed-precision result reached AP 0.400834 at an average bit-width of 5.9038, while the INT6 reconstruction baseline reached AP 0.429043.

Exp04 then studied task-aware and query-aware sensitivity. It identified the bounding-box head and decoder query pathway as important quantization bottlenecks, but controlled perturbation experiments also showed that static tensor drift does not reliably predict AP degradation. In particular, module-level groups such as the backbone stages and HybridEncoder contain quantized leaf layers with heterogeneous task impact.

Exp05 therefore moves from coarse module-level allocation to **leaf-layer task-aware mixed precision**. Sensitive decoder and prediction pathways are protected at higher precision, while INT4 is applied only to selected quantized leaves. Reconstruction is subsequently used to recover accuracy without changing the RT-DETR architecture or training the full model.

## 2. Method

```text
Task-aware analysis
        ↓
leaf-level allocation
        ↓
mixed precision quantization
        ↓
reconstruction recovery
```

The experiment uses the existing RT-DETR checkpoint, INT6 MQBench PTQ pipeline, EMAMSEObserver calibration, COCO validation pipeline, and two-stage reconstruction implementation. The model lifecycle is:

```text
FP32 checkpoint
        ↓
fresh INT6 quantized model
        ↓
apply leaf-level INT8/INT6/INT4 allocation
        ↓
calibration on calib32
        ↓
enable quantization
        ↓
optional two-stage reconstruction
        ↓
COCO val2017 evaluation
```

Average bit-width is weighted by the direct parameter count of every `QuantConv2d` and `QuantLinear` leaf:

```text
Average Bit = sum(layer bit × layer parameter count) / sum(layer parameter count)
```

The allocation covers 106 quantized leaves and 19,070,848 quantized parameters. Preserved FP32 modules are not included in this average.

## 3. Allocation strategy

### B2: conservative leaf-level allocation

B2 protects the following sensitive groups with INT8:

- `decoder.dec_bbox_head`
- `decoder.decoder.layers.0`
- `decoder.decoder.layers.1`

Only two selected backbone leaves use INT4:

- `backbone.res_layers.1.blocks.0.branch2b.conv` from P3
- `backbone.res_layers.3.blocks.0.branch2b.conv` from P5

All other quantized leaves remain INT6.

| Precision | Quantized leaves |
|---|---:|
| INT8 | 21 |
| INT6 | 83 |
| INT4 | 2 |

B2 achieved an average bit-width of **5.932125** and AP **0.414896** without reconstruction. It demonstrated that protecting the decoder and bounding-box pathway while lowering only selected leaves avoids the severe failure of module-level allocation.

### B3: parameter-reduction allocation with task-aware module prior

B3 keeps the same 21 sensitive decoder/head leaves at INT8, keeps 69 medium-priority leaves at INT6, and assigns INT4 to 16 selected leaves from lower-scoring backbone and encoder groups.

| Precision | Quantized leaves |
|---|---:|
| INT8 | 21 |
| INT6 | 69 |
| INT4 | 16 |

The selected INT4 leaves are:

Backbone P3:

- `backbone.res_layers.1.blocks.0.branch2b.conv`
- `backbone.res_layers.1.blocks.1.branch2a.conv.0`

Backbone P5:

- `backbone.res_layers.3.blocks.0.branch2b.conv`
- `backbone.res_layers.3.blocks.1.branch2a.conv.0`

HybridEncoder:

- `encoder.downsample_convs.0.conv`
- `encoder.downsample_convs.1.conv`
- `encoder.encoder.0.layers.0.linear1`
- `encoder.encoder.0.layers.0.linear2`
- `encoder.fpn_blocks.0.bottlenecks.0.conv1.conv`
- `encoder.fpn_blocks.0.bottlenecks.1.conv1.conv`
- `encoder.fpn_blocks.0.bottlenecks.2.conv1.conv`
- `encoder.fpn_blocks.1.bottlenecks.0.conv1.conv`
- `encoder.fpn_blocks.1.bottlenecks.1.conv1.conv`
- `encoder.fpn_blocks.1.bottlenecks.2.conv1.conv`
- `encoder.pan_blocks.0.bottlenecks.0.conv1.conv`
- `encoder.pan_blocks.0.bottlenecks.1.conv1.conv`

B3 achieved an average bit-width of **5.366466**. Without reconstruction it reached AP **0.387109**. With the existing two-stage reconstruction procedure, it reached AP **0.426982** without changing its allocation or average bit-width.

Parameter count is used as a deterministic reduction priority only within low-scoring module groups. It is not treated as a measured leaf-level task sensitivity score.

## 4. Results

| Method | Average Bit | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| INT6 PTQ | 6.000000 | 0.344633 | 0.552506 | 0.356153 |
| INT6 Reconstruction | 6.000000 | **0.429043** | **0.604745** | **0.464640** |
| Exp03 best: v4_85 + Reconstruction | 5.903800 | 0.400834 | 0.559047 | 0.436088 |
| Module Strategy B | 5.647759 | 0.296328 | 0.420151 | 0.319886 |
| B2 | 5.932125 | 0.414896 | 0.575737 | 0.449107 |
| B3 | **5.366466** | 0.387109 | 0.539912 | 0.419508 |
| **B3 + Reconstruction** | **5.366466** | **0.426982** | **0.590016** | **0.464434** |

B3 + Reconstruction reduces the parameter-weighted average bit-width by **0.633534 bits**, or approximately **10.56%**, relative to INT6. Reconstruction recovers **0.039873 AP** over B3 PTQ. The final AP is only **0.002061** below the INT6 reconstruction baseline while using substantially lower precision.

The formal B3 reconstruction used 20,000 optimization iterations per successfully reconstructed layer per stage. It completed reconstruction for 104 leaves in each of two stages, corresponding to 4,160,000 optimizer iterations. The Stage 2 mean final per-layer MSE was 0.0003099562, and the complete experiment required approximately 7,352 seconds.

## 5. Analysis

The module-level Strategy B lowered all leaves inside `encoder.memory` and P3 to INT4. It produced AP 0.296328, showing that a low module-level score does not imply that every leaf inside the module is safe at low precision. Large functional groups contain layers with different parameter scales, computational roles, and downstream error propagation.

Leaf-level allocation resolves this problem. B2 changes only two backbone leaves to INT4 and protects the decoder and bounding-box head at INT8. Its AP of 0.414896 exceeds the no-reconstruction INT6 PTQ baseline, confirming that high-precision protection of the task-critical pathway can compensate for limited low-bit compression elsewhere.

B3 increases the number of INT4 leaves from 2 to 16 and lowers average bit-width from 5.932125 to 5.366466. Its PTQ AP decreases by 0.027788 relative to B2 but remains 0.042476 above INT6 PTQ. This is a substantially better accuracy–precision tradeoff than the module-level allocation and the naive Exp03 allocations.

Reconstruction is essential for the final recovery. At the same B3 allocation and average bit-width, it raises AP from 0.387109 to 0.426982 and AP75 from 0.419508 to 0.464434. The resulting model nearly matches the INT6 reconstruction baseline and exceeds the best Exp03 mixed-precision result with both lower average bit-width and higher AP.

The main conclusion of Exp05 is that **task-aware protection must be combined with leaf-level allocation**. Module-level decisions are too coarse for RT-DETR, while selective low-bit leaves plus reconstruction provide an effective path to reducing quantization cost without sacrificing detection accuracy.

## 6. Limitations

- Reconstruction is computationally expensive. The formal B3 run required approximately two hours and performed more than four million per-layer optimizer iterations.
- The task-aware prior is still derived from static tensor and module-level analysis. The selected leaf layers do not yet have independently measured AP-degradation scores.
- Two of the 106 quantized leaves did not produce cached reconstruction inputs/outputs in either stage. Existing reconstruction logging records only local labels for these skipped layers, so inactive or non-executed quantization paths require cleaner full-name logging.
- Average bit-width is a parameter-weighted proxy. It does not directly measure hardware latency, memory bandwidth, activation cost, or deployment-specific kernel efficiency.
- The final allocation was validated on the current RT-DETR-R18 COCO configuration. Generalization to other decoder depths, backbones, datasets, and calibration-set sizes remains to be tested.

