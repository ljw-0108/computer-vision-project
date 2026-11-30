"""Dataset contract: raw images, explicit review state, source-aware splits."""
import hashlib
import json
import math
import re
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_dataset(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or not data.get('clips'):
        raise ValueError('Expected schema_version=1 and nonempty clips')
    ids = [clip['id'] for clip in data['clips']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate clip ID')
    for clip in data['clips']:
        validate_clip(clip)
    return data, path.parent


def validate_clip(clip, reviewed=False):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', clip['id']):
        raise ValueError('Unsafe clip ID')
    if clip['split'] not in ('train', 'val', 'test'):
        raise ValueError('Invalid split')
    if not clip.get('source_id') or not clip.get('video_sha256'):
        raise ValueError('Source identity and original video hash are required')
    if clip['fps'] <= 0 or clip['width'] <= 0 or clip['height'] <= 0:
        raise ValueError('Invalid video dimensions/FPS')
    frames = clip['frames']
    indices = [f['frame'] for f in frames]
    if not indices or indices != sorted(set(indices)):
        raise ValueError('Frames must be nonempty, unique and ordered')
    if clip['split'] == 'test' and indices != list(range(clip['start_frame'], clip['end_frame'])):
        raise ValueError('Tracking test clips require every consecutive frame')
    for f in frames:
        if not clip['start_frame'] <= f['frame'] < clip['end_frame']:
            raise ValueError('Frame outside clip range')
        if reviewed and f.get('reviewed') is not True:
            raise ValueError(f"Unreviewed frame: {clip['id']}:{f['frame']}")
        seen = set()
        for obj in f['objects']:
            role = obj['role']
            if role not in ('player', 'referee', 'other', 'ignore'):
                raise ValueError('Unknown object role')
            box = obj['bbox']
            if len(box) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in box):
                raise ValueError('Box must contain four finite pixel coordinates')
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= clip['width'] and 0 <= y1 < y2 <= clip['height']):
                raise ValueError('Box outside image or has zero area')
            if role == 'player':
                tid = obj.get('id')
                if not isinstance(tid, int) or isinstance(tid, bool) or tid < 1 or tid in seen:
                    raise ValueError('Each player needs a unique positive integer GT ID within the frame')
                seen.add(tid)


def select(data, split):
    clips = [c for c in data['clips'] if c['split'] == split]
    if not clips:
        raise ValueError(f'No {split} clips')
    return clips


def image_path(root, entry):
    root = Path(root).resolve()
    path = (root / entry['image']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Image must be below dataset directory')
    return path


def check_images(root, clips):
    for clip in clips:
        for f in clip['frames']:
            if digest(image_path(root, f)) != f['sha256']:
                raise ValueError(f"Image changed: {f['image']}")


def split_audit(data):
    """Never infer independence from different file names alone."""
    warnings = []
    clips = data['clips']
    for i, left in enumerate(clips):
        for right in clips[i + 1:]:
            if left['split'] == right['split']:
                continue
            same_video = left['video_sha256'] == right['video_sha256']
            shared_images = {f['sha256'] for f in left['frames']} & {f['sha256'] for f in right['frames']}
            overlap = same_video and max(left['start_frame'], right['start_frame']) < min(left['end_frame'], right['end_frame'])
            if overlap or shared_images:
                raise ValueError(f"Split leakage (overlap/duplicate images): {left['id']} / {right['id']}")
            if same_video or left['source_id'] == right['source_id']:
                warnings.append(f"{left['id']} / {right['id']}: same source, temporal pilot only")
    return warnings


def fingerprint(clips):
    keys = ('id', 'source_id', 'video_sha256', 'fps', 'width', 'height', 'start_frame', 'end_frame', 'split')
    return canonical([{**{k: c[k] for k in keys}, 'frames': [{'frame': f['frame'], 'sha256': f['sha256']} for f in c['frames']]} for c in clips])
