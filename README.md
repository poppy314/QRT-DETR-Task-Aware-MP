# QRT-DETR Experiment Workspace

## Current Status

Baseline completed.

## Next

Layer sensitivity analysis.

## Environment

Python:
3.9

PyTorch:
2.0.1+cu117

Environment file:
`D:\01_Projects\QRT-DETR-Research\environments\rtdetr_environment.yml`

## Baseline

Model:
RT-DETR-R18

Quant:
INT6 PTQ

AP:
0.420

AP50:
0.600

AP75:
0.451

## Run

```bash
python main.py --test-only --amp -r pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth
```

## Experiment Management

```text
experiments/
鈹溾攢鈹€ exp01_baseline
鈹溾攢鈹€ exp02_sensitivity
鈹溾攢鈹€ exp03_mixed_precision
鈹斺攢鈹€ exp04_long_tail
```

Only modify this directory for research development:

`D:\01_Projects\QRT-DETR-Research\QRT-DETR-exp`

Do not modify:

- `D:\01_Projects\QRT-DETR-Research\QRT-DETR-original`
- `D:\01_Projects\QRT-DETR-Research\QRT-DETR-master`
