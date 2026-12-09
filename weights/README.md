# Released checkpoints

| File | Model | Run | Selection |
|---|---|---|---|
| `egsa-yolo11s_second-best.pt` | EGSA-YOLO | `logs/full_s1` | second-best of five seeds by validation mAP@50:95 |
| `yolo11s-baseline_best.pt` | YOLO11s baseline, same recipe | `logs/baseline_s3` | best of five seeds by validation mAP@50:95 |

The best EGSA-YOLO checkpoint will be released after acceptance of the paper. Both files are stripped checkpoints (no optimizer state):

```python
from ultralytics import YOLO          # run from the repository root
model = YOLO("weights/egsa-yolo11s_second-best.pt")
model.predict("image.jpg", imgsz=640, conf=0.25)
```

SHA-256:
8c1e314f9097546a8cb898fb6efe1afed23b8d82c68816df240de0724d34e502  egsa-yolo11s_second-best.pt
d4e09833ec57c16cd2e2f3b0f349cef35e96f78dadbcf61f49191b06062eb2e5  yolo11s-baseline_best.pt
