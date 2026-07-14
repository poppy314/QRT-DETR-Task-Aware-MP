# Exp03 Mixed Precision Reconstruction Summary

## Purpose

Exp03 evaluates whether sensitivity-guided mixed precision quantization can reduce the average bit-width below uniform INT6 while preserving the accuracy of the QRT-DETR INT6 reconstruction baseline.

The baseline is:

- Model: QRT-DETR / RT-DETR-R18
- Quantization: INT6 PTQ
- Optimization: two-stage reconstruction
- Baseline AP: 0.429043

## Method

All mixed precision experiments reuse the same evaluation flow:

```text
FP32 model
-> deepcopy
-> quant_model(INT6)
-> apply_mixed_precision(allocation)
-> calibration
-> enable_quantization
-> reconstruction Stage One
-> reconstruction Stage Two
-> solver.val()
```

The only changing variable is the bit allocation JSON.

## Main Results

| Method | Avg Bit | INT8 | INT6 | INT4 | AP | AP50 | AP75 | AP Drop vs INT6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INT6 + Reconstruction | 6.0000 | 0 | 106 | 0 | 0.429043 | 0.604745 | 0.464640 | 0.000000 |
| Mixed v1 + Reconstruction | 5.1538 | 10 | 42 | 54 | 0.357508 | 0.498914 | 0.389975 | -0.071535 |
| Mixed v2 + Reconstruction | 5.3269 | 10 | 49 | 45 | 0.362590 | 0.504918 | 0.395933 | -0.066453 |
| Mixed v3_70 + Reconstruction | 5.5962 | 10 | 63 | 31 | 0.373573 | 0.519602 | 0.407176 | -0.055470 |
| Mixed v4_85 + Reconstruction | 5.9038 | 10 | 81 | 15 | 0.400834 | 0.559047 | 0.436088 | -0.028209 |

## Analysis

Mixed v1 aggressively assigns INT4 to many layers and causes a large AP drop. Mixed v2 protects decoder, bbox_head, and score_head from INT4, which improves AP slightly but remains far below the INT6 baseline.

The ablation results show a clear trend: reducing the INT4 ratio improves detection accuracy. Mixed v4_85 is currently the best trade-off point, reaching AP 0.400834 with an average bit-width of 5.9038.

## Conclusion

Sensitivity-guided mixed precision is feasible, but the INT4 ratio must be conservative for QRT-DETR. The best current Exp03 setting is Mixed v4_85, which keeps the average bit below 6 while recovering much more AP than v1/v2/v3.

This supports the research conclusion that module protection and conservative INT4 allocation are necessary for detector-friendly mixed precision quantization.
