"""Import SportsMOT player GT without pretending visual review is complete."""
import configparser
import csv
import json
import math
from pathlib import Path
import re
import shutil
import cv2
from .common import canonical, digest, save_json, split_audit, validate_clip


def import_sportsmot(sequence, dataset, clip_id, source_id, split, start=0, end=None, every=1):
    sequence, dataset = Path(sequence).resolve(), Path(dataset).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', clip_id):
        raise ValueError('Unsafe clip ID')
    info = configparser.ConfigParser()
    if not info.read(sequence/'seqinfo.ini') or 'Sequence' not in info:
        raise ValueError('Missing seqinfo.ini / Sequence')
    seq = info['Sequence']
    total, w, h = seq.getint('seqLength'), seq.getint('imWidth'), seq.getint('imHeight')
    fps = seq.getfloat('frameRate')
    end = total if end is None else end
    if not (0 <= start < end <= total) or every < 1 or (split == 'test' and every != 1):
        raise ValueError('Invalid frame interval; test must be dense')
    images = (sequence/seq.get('imDir', 'img1')).resolve()
    if not images.is_relative_to(sequence):
        raise ValueError('Image directory escapes sequence')
    extension = seq.get('imExt', '.jpg')
    if extension not in ('.jpg', '.jpeg', '.png'):
        raise ValueError('Unsupported image extension')
    gt = sequence/'gt/gt.txt'
    if not gt.is_file():
        raise ValueError('No public GT found; benchmark test images alone are insufficient')
    data = json.loads(dataset.read_text()) if dataset.exists() else {'schema_version': 1, 'clips': []}
    if any(c['id'] == clip_id for c in data['clips']):
        raise ValueError('Clip ID already exists')
    objects, raw_ids = {}, set()
    clipped_count = 0
    with gt.open(newline='') as stream:
        for number, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) < 9:
                raise ValueError(f'GT row {number}: expected SportsMOT 9-column format')
            frame, external_id = int(row[0])-1, int(row[1])
            x, y, bw, bh, confidence, category, visibility = map(float, row[2:9])
            values = (x, y, bw, bh, confidence, category, visibility)
            if not all(math.isfinite(v) for v in values) or not 0 <= frame < total or bw <= 0 or bh <= 0:
                raise ValueError(f'Invalid GT row {number}')
            if confidence > 0 and (category != 1 or external_id < 0):
                raise ValueError('Expected player-only SportsMOT class=1, nonnegative identity; other MOT schemas need explicit class mapping')
            if not start <= frame < end or (frame-start) % every:
                continue
            original = [x, y, x+bw, y+bh]
            box = [max(0., x), max(0., y), min(float(w), x+bw), min(float(h), y+bh)]
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError('GT box is wholly outside image; inspect original labels')
            clipped_count += int(box != original)
            role = 'player' if confidence > 0 else 'ignore'
            objects.setdefault(frame, []).append(dict(role=role, id=None, bbox=box, external_id=external_id,
                                                       source_bbox=original, visibility=visibility))
            if role == 'player':
                raw_ids.add(external_id)
    # External MOT identities can start at zero; internal IDs must be positive.
    id_map = {external: i+1 for i, external in enumerate(sorted(raw_ids))}
    # Use full sequence content for overlap identity, independent of selected range and GT edits.
    source_hashes = []
    for index in range(total):
        path = images/f'{index+1:06d}{extension}'
        source_hashes.append(digest(path))
    folder = dataset.parent/'images'/clip_id
    folder.mkdir(parents=True, exist_ok=False)
    clip = dict(id=clip_id, source_id=source_id, split=split, video_sha256=canonical(source_hashes),
                width=w, height=h, fps=fps, start_frame=start, end_frame=end, frames=[],
                provenance={'dataset': 'SportsMOT', 'media_type': 'raw_image_sequence', 'sequence': sequence.name,
                            'gt_sha256': digest(gt), 'external_id_mapping': id_map,
                            'review_status': 'imported_public_gt_not_visually_reviewed'})
    try:
        for index in range(start, end, every):
            source = images/f'{index+1:06d}{extension}'
            image = cv2.imread(str(source))
            if image is None or image.shape[:2] != (h, w):
                raise ValueError('Frame cannot be decoded or differs from seqinfo dimensions')
            target = folder/f'{index:06d}{extension}'
            shutil.copyfile(source, target)
            for obj in objects.get(index, []):
                if obj['role'] == 'player':
                    obj['id'] = id_map[obj['external_id']]
            clip['frames'].append(dict(frame=index, image=str(target.relative_to(dataset.parent)),
                                       sha256=digest(target), reviewed=False, objects=objects.get(index, [])))
        validate_clip(clip)
        data['clips'].append(clip)
        warnings = split_audit(data)
        save_json(dataset, data)
    except Exception:
        shutil.rmtree(folder)
        raise
    return dict(clip=clip_id, frames=len(clip['frames']), reviewed=0,
                imported_player_boxes=sum(o['role'] == 'player' for f in clip['frames'] for o in f['objects']),
                clipped_boxes=clipped_count, warnings=warnings,
                note='Public labels imported, not visually reviewed. Verify boxes and ID transitions before training/evaluation.')
