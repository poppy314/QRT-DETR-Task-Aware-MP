# Exp02 Layer Output Sensitivity Analysis

STATUS: COMPLETE

## 1. Experiment Purpose

This experiment analyzes which layers in QRT-DETR are most sensitive to INT6 post-training quantization.

The goal is to provide evidence for sensitivity-guided mixed precision quantization. Instead of manually assuming that some modules are more important, this experiment measures how much each layer output changes after INT6 quantization.

The evidence chain is:

```text
INT6 quantization
-> FP32 vs INT6 output deviation
-> layer sensitivity ranking
-> module sensitivity aggregation
-> sensitivity-guided mixed precision motivation
```

## 2. Baseline Configuration

The baseline model is QRT-DETR-R18 with INT6 post-training quantization.

Configuration:

- Backbone: ResNet18
- Dataset: COCO
- Quantization method: MQBench PTQ
- Weight precision: INT6
- Activation precision: INT6
- Observer: EMAMSEObserver
- Fake quantizer: FixedFakeQuantize

The INT6 baseline AP is:

```text
AP = 0.420
```

## 3. Method

Two models are constructed from the same checkpoint:

- FP32 model: original RT-DETR-R18 model.
- INT6 model: copied from the FP32 model and quantized with MQBench using INT6 PTQ.

For each matched layer, forward hooks record the layer output from both models using the same input batch.

Only layers captured by both FP32 and INT6 hooks are used for scoring.

Matched layers:

```text
106
```

Active layers:

```text
104
```

The sensitivity score is normalized L2 error:

```text
S_i = ||Y_fp - Y_int6||_2 / (||Y_fp||_2 + 1e-8)
```

The output-based sensitivity metric is selected because the final detection accuracy depends on the feature representation transmitted between network blocks. Compared with only measuring weight or activation quantization error, layer output deviation directly reflects information distortion introduced into subsequent detection stages.

The final ranking is saved in:

```text
experiments/exp02_sensitivity/layer_rank_calib32.csv
```

## 4. Stability Verification

The original quick run and the calib32 run produced highly consistent Top20 sensitive layers.

| Experiment | Dataset | Top20 overlap |
| --- | --- | --- |
| Quick validation | val batch | - |
| Stability test | calib32 | 20/20 |

The exact order changed slightly, but the same set of layers remained in the Top20. This indicates that the sensitivity ranking is stable enough to guide the next mixed precision experiment.

## 5. Module-Level Analysis

Module statistics are saved in:

```text
experiments/exp02_sensitivity/module_statistics.csv
```

Summary:

| Module group | Layer count | Active-layer ratio | Mean sensitivity | Max sensitivity |
| --- | ---: | ---: | ---: | ---: |
| bbox_head | 12 | 11.5% | 0.80092912 | 1.55449119 |
| decoder | 24 | 23.1% | 0.63357100 | 1.13929736 |
| encoder | 45 | 43.3% | 0.36270413 | 0.50840572 |
| backbone | 22 | 21.2% | 0.29862045 | 0.41603511 |
| score_head | 1 | 1.0% | 0.06324228 | 0.06324228 |
| other | 0 | 0.0% | 0.00000000 | 0.00000000 |

The most sensitive module group is `bbox_head`, followed by `decoder`.

Although `bbox_head` contains only 12 active layers, it exhibits the highest average sensitivity, indicating that prediction heads are disproportionately affected by low-bit quantization.

The `decoder` also shows high sensitivity, especially in cross-attention projection and detection-related layers. In contrast, the `encoder` and `backbone` have lower average sensitivity, suggesting that they may tolerate lower precision more easily.

## 6. Conclusion

The experiment shows that quantization sensitivity is not uniformly distributed across QRT-DETR.

The `bbox_head` and `decoder` layers produce much larger FP32-vs-INT6 output deviations than the `encoder` and `backbone`. Therefore, using the same bit-width for every layer is unlikely to be optimal.

The results demonstrate that uniform INT6 quantization ignores the non-uniform quantization robustness of different network components. Therefore, allocating precision according to layer sensitivity is expected to achieve a better accuracy-compression trade-off.

This motivates sensitivity-guided mixed precision quantization:

- keep highly sensitive layers, especially `bbox_head` and key `decoder` layers, at higher precision;
- keep moderately sensitive layers at INT6;
- consider lower precision for less sensitive backbone or encoder layers.

This provides a clear experimental basis for the next stage: mixed precision allocation based on layer sensitivity ranking.
