# exp02_sensitivity

Status:
next

Goal:
Measure layer sensitivity and rank layers by quantization impact.

Expected output:

```text
rank,layer_name,quant_error,sensitivity_score
1,decoder.linear1,0.98,0.98
2,sampling_offsets,0.95,0.95
3,attention_weights,0.91,0.91
```
