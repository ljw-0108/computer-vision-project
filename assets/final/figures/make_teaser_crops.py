"""Make the three Figure 1 panels from existing report images (same frame, same field region).

Inputs (already in the repo): assets/final/reviewed_labels.jpg (1920x1080, test frame 0 pilot labels),
assets/final/baseline_errors.jpg and finetune_errors.jpg (960x1080; top half = detection stage of frame 0).
Run from the repository root:  python assets/final/figures/make_teaser_crops.py
"""
from pathlib import Path
from PIL import Image

final = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parent
box = (600, 340, 1800, 840)  # field region in 1920x1080 coordinates

Image.open(final / 'reviewed_labels.jpg').crop(box).save(out / 'p_gt.jpg', quality=93)
for name in ('baseline', 'finetune'):
    detection_half = Image.open(final / f'{name}_errors.jpg').crop((0, 0, 960, 540))
    detection_half.resize((1920, 1080), Image.LANCZOS).crop(box).save(out / f'p_{name}.jpg', quality=93)
