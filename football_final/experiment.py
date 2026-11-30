"""Same frames/settings for all detector variants, with auditable artifacts."""
import csv
import importlib.metadata
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
import yaml
from .common import (canonical, check_images, digest, fingerprint, image_path,
                     load_dataset, save_json, select, split_audit)
from .detector import Detector

COLUMNS = ['clip', 'frame', 'track_id', 'confidence', 'x1', 'y1', 'x2', 'y2']


def write_csv(path, rows, fields=COLUMNS):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(dataset, config_path, model_id, output, split='test'):
    import ultralytics
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    common = config['common']
    required = {'conf', 'nms_iou', 'imgsz', 'device', 'max_det', 'threads', 'tracker', 'tracker_frame_rate'}
    if set(common) != required:
        raise ValueError(f'Common settings must contain exactly {sorted(required)}')
    if not (0 <= common['conf'] <= 1 and 0 < common['nms_iou'] <= 1 and common['threads'] >= 1):
        raise ValueError('Invalid common settings')
    if common['device'] != 'cpu':
        raise ValueError('This reproducible runner currently supports CPU only; use identical CPU settings for all models')
    if common['tracker'] not in ('bytetrack', 'botsort'):
        raise ValueError('Unsupported tracker')
    models = [m for m in config['models'] if m['id'] == model_id]
    if len(models) != 1:
        raise ValueError('Model ID missing or duplicated')
    spec = models[0]
    if spec['target_name'] not in ('person', 'player'):
        raise ValueError('Target must explicitly be person (COCO) or player (finetuned)')
    weights = (config_path.parent / spec['weights']).resolve()
    if not weights.is_file():
        raise ValueError(f'Missing weights: {weights}. Train/download first; no automatic substitute.')
    data, root = load_dataset(dataset)
    warnings = split_audit(data)
    clips = select(data, split)
    # Tracking over sparse frames changes motion and buffer semantics.
    for c in clips:
        indices = [f['frame'] for f in c['frames']]
        if indices != list(range(c['start_frame'], c['end_frame'])):
            raise ValueError('Inference/tracking requires dense consecutive frames')
    check_images(root, clips)
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Output already exists; use a fresh run directory')
    torch.set_num_threads(common['threads'])
    cv2.setNumThreads(1)
    detector = Detector(weights, spec['target_name'], common, spec.get('pitch_filter', False))
    cfg_path = Path(ultralytics.__file__).parent / 'cfg/trackers' / (common['tracker'] + '.yaml')
    tracker_cfg = yaml.safe_load(cfg_path.read_text())
    if tracker_cfg.get('with_reid'):
        raise ValueError('Appearance ReID is outside this controlled detector experiment')
    tracker_class = BYTETracker if common['tracker'] == 'bytetrack' else BOTSORT
    out.mkdir(parents=True)
    detections, raw_detections, tracks, timings = [], [], [], []
    started = time.perf_counter()
    for clip in clips:
        tracker = tracker_class(SimpleNamespace(**tracker_cfg), frame_rate=common['tracker_frame_rate'])
        detector.predict(np.zeros((clip['height'], clip['width'], 3), dtype=np.uint8))
        writer = cv2.VideoWriter(str(out / f"{clip['id']}.mp4"), cv2.VideoWriter_fourcc(*'mp4v'),
                                 clip['fps'], (clip['width'], clip['height']))
        if not writer.isOpened():
            raise ValueError('Cannot write output MP4')
        try:
            for entry in clip['frames']:
                image = cv2.imread(str(image_path(root, entry)))
                if image is None or image.shape[:2] != (clip['height'], clip['width']):
                    raise ValueError('Cannot decode frame or dimensions differ')
                begin = time.perf_counter()
                raw, boxes, fallback = detector.predict(image)
                after_detector = time.perf_counter()
                # Explicitly advance state even when boxes is empty.
                linked = tracker.update(boxes, image)
                after_tracker = time.perf_counter()
                for container, values in ((raw_detections, raw), (detections, boxes)):
                    for box, confidence in zip(values.xyxy, values.conf):
                        container.append(dict(clip=clip['id'], frame=entry['frame'], track_id='',
                                              confidence=float(confidence), **dict(zip(COLUMNS[4:], map(float, box)))))
                for t in linked:
                    x1, y1, x2, y2, tid, confidence = t[:6]
                    tracks.append(dict(clip=clip['id'], frame=entry['frame'], track_id=int(tid),
                                       confidence=float(confidence), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 180, 0), 2)
                    cv2.putText(image, f'ID {int(tid)}', (int(x1), max(14, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 180, 0), 1)
                cv2.putText(image, f"{model_id} | frame {entry['frame']} | image coordinates", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                writer.write(image)
                timings.append(dict(clip=clip['id'], frame=entry['frame'], detector_ms=(after_detector-begin)*1000,
                                    tracker_ms=(after_tracker-after_detector)*1000, pitch_fallback=int(fallback)))
        finally:
            writer.release()
    write_csv(out / 'raw_detections.csv', raw_detections)
    write_csv(out / 'detections.csv', detections)
    write_csv(out / 'tracks.csv', tracks)
    write_csv(out / 'timing.csv', timings, ['clip', 'frame', 'detector_ms', 'tracker_ms', 'pitch_fallback'])
    versions = {k: importlib.metadata.version(k) for k in ('torch', 'torchvision', 'ultralytics', 'opencv-python', 'numpy', 'scipy')}
    # Written last: a partial/failed run cannot masquerade as completed.
    metadata = {'status': 'completed', 'model_id': model_id, 'model_spec': spec, 'weights_sha256': digest(weights),
                'data_fingerprint': fingerprint(clips), 'split': split, 'clips': [c['id'] for c in clips],
                'common': common, 'tracker_config': tracker_cfg, 'warnings': warnings,
                'implementation_sha256': canonical({name: digest(Path(__file__).parent/name) for name in ('common.py', 'detector.py', 'experiment.py')}),
                'versions': versions, 'python': platform.python_version(), 'frame_count': len(timings),
                'model_parameters': sum(p.numel() for p in detector.model.model.parameters()),
                'environment': {'platform': platform.platform(), 'machine': platform.machine(), 'cuda': torch.cuda.is_available()},
                'detector_tracker_seconds': sum(t['detector_ms']+t['tracker_ms'] for t in timings)/1000,
                'end_to_end_seconds': time.perf_counter()-started,
                'artifacts': {name: digest(out/name) for name in ('detections.csv', 'tracks.csv', 'raw_detections.csv', 'timing.csv')}}
    metadata['comparison_key'] = canonical({k: metadata[k] for k in ('data_fingerprint', 'split', 'common', 'tracker_config', 'versions', 'environment', 'python', 'implementation_sha256')})
    save_json(out / 'run.json', metadata)
    return metadata


def train(dataset, weights, output, epochs=20, imgsz=640, batch=2, freeze=10, allow_temporal=False, warmup_epochs=3.0, warmup_bias_lr=0.1, head_mode='roles'):
    from ultralytics import YOLO
    from .data import export_yolo
    weights, output = Path(weights).resolve(), Path(output).resolve()
    if not weights.is_file() or output.exists():
        raise ValueError('Use existing pretrained weights and a fresh output directory')
    if epochs < 1 or imgsz < 32 or batch < 1 or freeze < 0 or warmup_epochs < 0 or warmup_bias_lr < 0:
        raise ValueError('Invalid training settings')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if head_mode not in ('roles', 'coco-player'):
        raise ValueError('Unknown head mode')
    model = YOLO(str(weights))
    initial_parameters = {name: value.detach().clone() for name, value in model.model.named_parameters()}
    data_yaml = export_yolo(dataset, output / 'dataset', allow_temporal, dict(model.names) if head_mode == 'coco-player' else None)
    settings = dict(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device='cpu', workers=0,
                    seed=42, deterministic=True, freeze=freeze, optimizer='AdamW', lr0=.001,
                    patience=5, mosaic=0.0, mixup=0.0, fliplr=.5, amp=False, pretrained=True,
                    warmup_epochs=warmup_epochs, warmup_bias_lr=warmup_bias_lr, nbs=batch,
                    project=str(output), name='fit', exist_ok=False, plots=True, save=True)
    save_json(output / 'training_plan.json', {'weights_sha256': digest(weights), 'dataset_sha256': digest(dataset), 'settings': settings, 'head_mode': head_mode,
                                             'note': 'Only train/val labels exported; held-out test is not used for model selection.'})
    model.train(**settings)
    best = output / 'fit/weights/best.pt'
    if not best.is_file():
        raise RuntimeError('Training did not produce best.pt')
    updates = int(model.trainer.ema.updates) if model.trainer.ema is not None else 0
    trained_parameters = dict(YOLO(str(best)).model.named_parameters())
    changed = sum(name in trained_parameters and value.shape == trained_parameters[name].shape and not torch.equal(value, trained_parameters[name])
                  for name, value in initial_parameters.items())
    audit = {'optimizer_updates': updates, 'changed_matching_parameter_tensors': changed,
             'status': 'verified' if updates > 0 and changed > 0 else 'failed_no_parameter_updates'}
    save_json(output / 'training_audit.json', audit)
    if audit['status'] != 'verified':
        raise RuntimeError('Training produced no verified optimizer/parameter update; checkpoint is not a completed finetune')
    save_json(output / 'training_completed.json', {'best': str(best), 'sha256': digest(best), 'dataset_sha256': digest(dataset), **audit})
    return {'best': str(best), 'warning': 'Training completion alone is not evidence of improvement; run held-out evaluation.'}
