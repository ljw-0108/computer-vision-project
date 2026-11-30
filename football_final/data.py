"""Extract raw frames and export only reviewed annotations to YOLO format."""
from pathlib import Path
import json
import re
import shutil
import cv2
from .common import (digest, save_json, load_dataset, select, validate_clip,
                     check_images, split_audit, image_path)


def prepare(video, dataset, clip_id, source_id, split, start, end, every=1):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', clip_id):
        raise ValueError('Use letters, numbers, - and _ for clip ID')
    if every < 1 or start < 0 or end <= start or (split == 'test' and every != 1):
        raise ValueError('Invalid interval; test clips must use every=1')
    dataset, video = Path(dataset).resolve(), Path(video).resolve()
    data = json.loads(dataset.read_text()) if dataset.exists() else {'schema_version': 1, 'clips': []}
    if any(c['id'] == clip_id for c in data['clips']):
        raise ValueError('Clip already exists; refusing to overwrite annotations')
    # Known stored overlays are never acceptable raw data.
    if 'tracking_preview' in video.name or 'annotated' in video.name or 'results' in video.parts:
        raise ValueError('Use an original unannotated video, not a tracking output')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open raw video {video}')
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    if fps <= 0 or end > total:
        cap.release()
        raise ValueError('Interval exceeds video or FPS is invalid')
    folder = dataset.parent / 'images' / clip_id
    folder.mkdir(parents=True, exist_ok=False)
    clip = dict(id=clip_id, source_id=source_id, split=split, video=str(video),
                video_sha256=digest(video), width=w, height=h, fps=fps,
                start_frame=start, end_frame=end, frames=[])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for idx in range(start, end):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {idx}')
            if (idx - start) % every:
                continue
            target = folder / f'{idx:06d}.jpg'
            if not cv2.imwrite(str(target), image):
                raise ValueError('Could not save frame')
            clip['frames'].append(dict(frame=idx, image=str(target.relative_to(dataset.parent)),
                                       sha256=digest(target), reviewed=False, objects=[]))
        validate_clip(clip)
        data['clips'].append(clip)
        warnings = split_audit(data)
        save_json(dataset, data)
    except Exception:
        shutil.rmtree(folder)
        raise
    finally:
        cap.release()
    return {'clip': clip_id, 'frames': len(clip['frames']), 'reviewed': 0, 'warnings': warnings}


def export_yolo(dataset, output, allow_temporal=False, coco_names=None):
    data, root = load_dataset(dataset)
    warnings = split_audit(data)
    if warnings and not allow_temporal:
        raise ValueError('Same-source splits: use --allow-temporal-pilot explicitly; not an independent evaluation')
    clips = select(data, 'train') + select(data, 'val')
    for clip in clips:
        validate_clip(clip, reviewed=True)
        # YOLO detection training cannot express ignored regions. Do not silently label them background.
        if any(o['role'] == 'ignore' for f in clip['frames'] for o in f['objects']):
            raise ValueError('Training/val ignore boxes unsupported by YOLO: resolve ambiguity or exclude this frame before export')
    check_images(root, clips)
    for split in ('train', 'val'):
        if not any(o['role'] == 'player' for c in select(data, split) for f in c['frames'] for o in f['objects']):
            raise ValueError(f'No reviewed player boxes in {split}')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    roles = {'player': 0, 'referee': 1, 'other': 2} if coco_names is None else {'player': 0}
    if coco_names is not None and (len(coco_names) != 80 or coco_names.get(0) != 'person'):
        raise ValueError('COCO head preservation requires the original 80 classes with person=0')
    for clip in clips:
        for f in clip['frames']:
            name = f"{clip['id']}_{f['frame']:06d}"
            img = output / 'images' / clip['split'] / (name + '.jpg')
            label = output / 'labels' / clip['split'] / (name + '.txt')
            img.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_path(root, f), img)
            lines = []
            for obj in f['objects']:
                if obj['role'] not in roles:
                    continue
                x1, y1, x2, y2 = obj['bbox']
                vals = ((x1 + x2) / (2 * clip['width']), (y1 + y2) / (2 * clip['height']),
                        (x2 - x1) / clip['width'], (y2 - y1) / clip['height'])
                lines.append(str(roles[obj['role']]) + ' ' + ' '.join(f'{v:.8f}' for v in vals))
            label.write_text('\n'.join(lines) + ('\n' if lines else ''))
    # Absolute JSON-quoted path is also a valid YAML string.
    (output / 'data.yaml').write_text('path: ' + json.dumps(str(output)) + '\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: referee\n  2: other\n')
    if coco_names is not None:
        import yaml
        names = dict(coco_names)
        names[0] = 'player'
        (output / 'data.yaml').write_text(yaml.safe_dump({'path': str(output), 'train': 'images/train', 'val': 'images/val', 'names': names}, sort_keys=False))
    save_json(output / 'provenance.json', {'head_mode': 'roles_3_classes' if coco_names is None else 'retained_coco_80_player_target', 'negative_policy': 'Explicit referee/other classes' if coco_names is None else 'Referee/other boxes omitted as non-player background; no referee classifier trained', 'dataset_sha256': digest(dataset), 'warnings': warnings,
                                         'classes': roles, 'test_exported': False})
    return output / 'data.yaml'
