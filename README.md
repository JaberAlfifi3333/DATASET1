# Defect Watch — Damage Detection & Maintenance Alert System

Detects whether an inspected item is **damaged** or **undamaged**, automatically
captures the image, and pushes it into a maintenance dashboard so staff can
see the latest flagged items and act before a small defect becomes a failure.

## How it works

```
 camera / photo upload
        │
        ▼
 ┌───────────────┐      damaged?      ┌──────────────────────┐
 │  CNN classifier│ ───── yes ───────▶ │ auto-capture + log    │
 │ (MobileNetV2)  │                    │ shown on dashboard for│
 └───────────────┘ ───── no  ───────▶ │ maintenance staff     │
        │                              └──────────────────────┘
        ▼
  logged either way (for the damaged/undamaged distribution stats)
```

## 1. Add your images

Since you only have a small dataset, put your raw images here (any amount, even a few dozen per class is fine — augmentation will multiply them):

```
data/
  damaged/      <- photos of damaged/defective items
  undamaged/    <- photos of normal/healthy items
```

## 2. Augment the dataset

```bash
pip install -r requirements.txt
python augment_data.py --input data --output data_augmented --per_image 15
```

This applies rotation, flips, zoom/crop, brightness/contrast/color jitter,
blur/noise, and random cutout to each image, multiplying your dataset size
(default: 1 original + 15 augmented copies per image = 16x more data).

## 3. Train the model

```bash
python train_model.py --data data_augmented --epochs 15 --fine_tune
```

Uses **transfer learning** (MobileNetV2 pretrained on ImageNet, backbone frozen,
small classifier head trained on top) — this is the right approach for small
datasets, since training a CNN from scratch would just memorize/overfit.
`--fine_tune` adds a second pass unfreezing the last ~30 backbone layers at a
low learning rate for a small accuracy boost once the head has converged.

Outputs:
- `model/defect_model.h5` — trained model
- `model/labels.json` — class index mapping
- `model/training_history.png` — accuracy/loss curves to sanity-check training

## 4. Run the app

```bash
python app.py
```

Open **http://localhost:5000** — this is the maintenance console:
- Drop/upload an image to simulate a camera capture
- The model scores it; if it's classified **damaged**, it's auto-saved and
  pinned to the top of the capture feed with a pulsing alert border
- Every scan (damaged or undamaged) is logged so the dashboard's
  damaged/undamaged distribution bars stay accurate
- Maintenance staff can click **Mark reviewed** once they've acted on a
  flagged capture

## Wiring in a real camera feed (next step)

Right now images come in via the upload/drop UI. To make this fully automatic:
- Point a script at your camera/CCTV snapshot folder or RTSP feed
- On each new frame, POST it to `/predict` the same way the UI does:
  ```python
  import requests
  requests.post("http://localhost:5000/predict", files={"image": open("frame.jpg","rb")})
  ```
- Add a notification step in `app.py`'s `/predict` route (e.g. email, Slack
  webhook, SMS) right where `is_damaged` is computed, so staff get pinged
  immediately instead of only seeing it next time they open the dashboard

## Notes on the small-dataset problem

- 15-20 real images per class + augmentation (this pipeline) is workable for
  a proof-of-concept / graduation demo, but for a production system aim for
  100+ real images per class if possible — augmentation helps generalization
  but can't invent damage patterns you've never shown the model
- Watch `training_history.png`: if train accuracy keeps climbing while
  validation accuracy plateaus/drops, that's overfitting — add more real
  images, increase dropout, or reduce epochs
