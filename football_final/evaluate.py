"""Frame-level IoU evaluation with inspectable false detections and ID changes.

This is an explicitly defined small-sample protocol, not HOTA/IDF1/mAP.
"""
import csv
import html
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .common import (canonical, check_images, digest, fingerprint, image_path,
                     load_dataset, save_json, select, validate_clip)
from .experiment import write_csv


def iou_matrix(left, right):
    a, b = np.asarray(left, dtype=float).reshape(-1, 4), np.asarray(right, dtype=float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    aa = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    bb = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)


def ignored_overlap(box, regions, threshold=.5):
    """Ignore coverage is intersection / prediction area, not region IoU."""
    if not regions:
        return False
    a = np.asarray(box, dtype=float)
    b = np.asarray([o['bbox'] for o in regions], dtype=float)
    intersection = np.maximum(np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2]), 0).prod(axis=1)
    return bool(np.any(intersection / ((a[2]-a[0])*(a[3]-a[1])) >= threshold))


def assign(matrix, threshold):
    """Maximum cardinality of valid matches first, then maximum total IoU."""
    if not matrix.size:
        return []
    valid = matrix >= threshold
    cost = -valid.astype(float) - matrix * valid / (min(matrix.shape) + 1)
    left, right = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(left, right) if valid[i, j]]


def match(players, predictions, threshold, previous=None):
    overlaps = iou_matrix([o['bbox'] for o in players], [p['bbox'] for p in predictions])
    pairs = []
    # Preserve a valid immediately previous assignment for tracking, as CLEAR-style matching does.
    if previous:
        for i, obj in enumerate(players):
            for j, pred in enumerate(predictions):
                if previous.get(obj['id']) == pred['id'] and overlaps[i, j] >= threshold:
                    pairs.append((i, j))
    li = [i for i in range(len(players)) if i not in {p[0] for p in pairs}]
    rj = [j for j in range(len(predictions)) if j not in {p[1] for p in pairs}]
    pairs += [(li[i], rj[j]) for i, j in assign(overlaps[np.ix_(li, rj)], threshold)]
    return pairs


def score_clip(clip, predictions, threshold=.5, tracking=False):
    """All annotated players; ignore boxes suppress unmatched predictions only.

    GT IDs persist within a clip. IDSW compares the last matched predicted ID,
    including across misses. Continuity preference applies only to the previous
    frame. A fragment requires at least one visible, labelled missed frame.
    """
    validate_clip(clip, reviewed=True)
    counts = dict(tp=0, fp=0, fn=0, gt=0, ignored_predictions=0, id_switches=0, fragments=0,
                  referee_fp=0, other_fp=0, small_gt=0, small_fn=0)
    events, frame_scores, associations = [], [], []
    previous, last_match, missed = {}, {}, set()
    for entry in clip['frames']:
        frame = entry['frame']
        players = [o for o in entry['objects'] if o['role'] == 'player']
        ignores = [o for o in entry['objects'] if o['role'] == 'ignore']
        negatives = [o for o in entry['objects'] if o['role'] in ('referee', 'other')]
        preds = predictions.get(frame, [])
        pairs = match(players, preds, threshold, previous if tracking else None)
        matched_gt, matched_pred = {i for i, _ in pairs}, {j for _, j in pairs}
        score = dict(frame=frame, tp=len(pairs), fp=0, fn=len(players)-len(pairs), gt=len(players),
                     id_switches=0, fragments=0, ignored_predictions=0, referee_fp=0, other_fp=0,
                     small_gt=sum(o['bbox'][3]-o['bbox'][1] < 64 for o in players),
                     small_fn=sum(o['bbox'][3]-o['bbox'][1] < 64 for i, o in enumerate(players) if i not in matched_gt))
        current = {}
        for i, j in pairs:
            obj, pred = players[i], preds[j]
            associations.append(dict(clip=clip['id'], frame=frame, gt_id=obj['id'], pred_id=pred['id'], iou=float(iou_matrix([obj['bbox']], [pred['bbox']])[0, 0])))
            if tracking:
                gid, pid = obj['id'], pred['id']
                current[gid] = pid
                if gid in last_match and last_match[gid][0] != pid:
                    score['id_switches'] += 1
                    events.append(dict(kind='IDSW', frame=frame, gt_id=gid, pred_id=pid,
                                       previous_pred_id=last_match[gid][0], previous_frame=last_match[gid][1], bbox=obj['bbox']))
                if gid in missed and gid in last_match:
                    score['fragments'] += 1
                last_match[gid] = (pid, frame)
                missed.discard(gid)
        for i, obj in enumerate(players):
            if i not in matched_gt:
                missed.add(obj['id'])
                events.append(dict(kind='FN', frame=frame, gt_id=obj['id'], pred_id=None, bbox=obj['bbox']))
        for j, pred in enumerate(preds):
            if j in matched_pred:
                continue
            if ignored_overlap(pred['bbox'], ignores):
                score['ignored_predictions'] += 1
                continue
            reason = 'unmatched'
            if negatives:
                overlaps = iou_matrix([pred['bbox']], [o['bbox'] for o in negatives])[0]
                k = int(np.argmax(overlaps))
                if overlaps[k] >= threshold:
                    reason = negatives[k]['role']
                    score[reason + '_fp'] += 1
            score['fp'] += 1
            events.append(dict(kind='FP', reason=reason, frame=frame, gt_id=None, pred_id=pred['id'], bbox=pred['bbox']))
        for key in counts:
            counts[key] += score[key]
        frame_scores.append(dict(clip=clip['id'], **score))
        previous = current
    counts['precision'] = counts['tp'] / (counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else None
    counts['recall'] = counts['tp'] / counts['gt'] if counts['gt'] else None
    return counts, [dict(clip=clip['id'], **e) for e in events], frame_scores, associations


def read_predictions(path, clips, tracking):
    allowed = {c['id']: {f['frame'] for f in c['frames']} for c in clips}
    result = defaultdict(lambda: defaultdict(list))
    seen = set()
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            cid, frame = row['clip'], int(row['frame'])
            if cid not in allowed or frame not in allowed[cid]:
                raise ValueError('Prediction refers to an unselected frame')
            box = [float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')]
            if not all(np.isfinite(box)) or not (box[0] < box[2] and box[1] < box[3]):
                raise ValueError('Invalid predicted box')
            pid = int(row['track_id']) if tracking else None
            if tracking and (pid < 1 or (cid, frame, pid) in seen):
                raise ValueError('Duplicate/invalid predicted ID in a frame')
            seen.add((cid, frame, pid))
            result[cid][frame].append({'bbox': box, 'id': pid})
    return result


def evaluate(dataset, run_folder, output, threshold=.5, evidence_limit=60):
    if not 0 < threshold <= 1:
        raise ValueError('IoU threshold must be in (0, 1]')
    data, root = load_dataset(dataset)
    folder, out = Path(run_folder), Path(output)
    run = json.loads((folder/'run.json').read_text())
    if run['status'] != 'completed':
        raise ValueError('Run is incomplete')
    clips = select(data, run['split'])
    if run['data_fingerprint'] != fingerprint(clips):
        raise ValueError('Run used different input frames or clip definitions')
    for clip in clips:
        validate_clip(clip, reviewed=True)
    check_images(root, clips)
    if not any(o['role'] == 'player' for c in clips for f in c['frames'] for o in f['objects']):
        raise ValueError('No reviewed player ground truth in selected split; cannot measure player recall')
    if run['frame_count'] != sum(len(c['frames']) for c in clips):
        raise ValueError('Incomplete frame coverage')
    for name, expected in run['artifacts'].items():
        if digest(folder/name) != expected:
            raise ValueError('Run artifact changed after completion: ' + name)
    inputs = {mode: read_predictions(folder/name, clips, mode == 'tracking') for mode, name in (('detection', 'detections.csv'), ('tracking', 'tracks.csv'))}
    out.mkdir(parents=True, exist_ok=False)
    report, all_events, all_frames, all_matches = {}, [], [], []
    for mode, predictions in inputs.items():
        per_clip, events, frames, matches = {}, [], [], []
        for clip in clips:
            metrics, errors, scores, linked = score_clip(clip, predictions[clip['id']], threshold, mode == 'tracking')
            per_clip[clip['id']] = metrics
            events += [dict(mode=mode, **e) for e in errors]
            frames += [dict(mode=mode, **s) for s in scores]
            matches += [dict(mode=mode, **m) for m in linked]
        summed = {k: sum(m[k] for m in per_clip.values()) for k in next(iter(per_clip.values())) if k not in ('precision', 'recall')}
        summed['precision'] = summed['tp']/(summed['tp']+summed['fp']) if summed['tp']+summed['fp'] else None
        summed['recall'] = summed['tp']/summed['gt'] if summed['gt'] else None
        summed['fn_rate'] = summed['fn']/summed['gt'] if summed['gt'] else None
        report[mode] = {'total': summed, 'per_clip': per_clip}
        all_events += events
        all_frames += frames
        all_matches += matches
    report.update(model_id=run['model_id'], input_fingerprint=run['data_fingerprint'], annotation_sha256=digest(dataset),
                  iou_threshold=threshold, warnings=run['warnings'], protocol='IoU one-to-one; tracking continuity; IDSW against last matched ID within clip, including misses',
                  note='These are fixed-threshold small-sample metrics, not mAP, HOTA or IDF1.',
                  detector_tracker_fps=run['frame_count']/run['detector_tracker_seconds'] if run['detector_tracker_seconds'] > 0 else None)
    save_json(out/'metrics.json', report)
    save_json(out/'events.json', all_events)
    write_csv(out/'frames.csv', all_frames, list(all_frames[0]))
    write_csv(out/'associations.csv', all_matches, ['mode', 'clip', 'frame', 'gt_id', 'pred_id', 'iou'])
    render_errors(root, clips, inputs, all_events, out, evidence_limit)
    return report


def render_errors(root, clips, inputs, events, out, limit):
    images = []
    groups = defaultdict(list)
    for e in events:
        groups[(e['clip'], e['frame'])].append(e)
    lookup = {(c['id'], f['frame']): (c, f) for c in clips for f in c['frames']}
    # Include ID switches first, then the earliest other error frames.
    keys = sorted(groups, key=lambda k: (not any(e['kind'] == 'IDSW' for e in groups[k]), k))[:limit]
    # A switch review needs the previous matched frame as well as the new one.
    for key in list(keys):
        for e in groups[key]:
            prev = (e['clip'], e.get('previous_frame'))
            if e['kind'] == 'IDSW' and prev in lookup and prev not in keys:
                keys.append(prev)
    for cid, frame in keys:
        clip, entry = lookup[(cid, frame)]
        original = cv2.imread(str(image_path(root, entry)))
        panels = []
        for mode in ('detection', 'tracking'):
            image = original.copy()
            for obj in entry['objects']:
                if obj['role'] != 'player':
                    continue
                x1, y1, x2, y2 = map(int, obj['bbox'])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 180, 0), 2)
                cv2.putText(image, f"GT {obj['id']}", (x1, max(15, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 180, 0), 1)
            for p in inputs[mode][cid].get(frame, []):
                x1, y1, x2, y2 = map(int, p['bbox'])
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 130, 0), 1)
                if mode == 'tracking':
                    cv2.putText(image, f"P {p['id']}", (x1, min(clip['height']-4, y2+13)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 130, 0), 1)
            for e in groups.get((cid, frame), []):
                if e['mode'] != mode:
                    continue
                color = {'FN': (0, 0, 255), 'FP': (220, 0, 220), 'IDSW': (0, 150, 255)}[e['kind']]
                x1, y1, x2, y2 = map(int, e['bbox'])
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
                label = f"{e['kind']} G{e['gt_id']} P{e['pred_id']}"
                if e['kind'] == 'IDSW':
                    label += f" prev P{e['previous_pred_id']} @f{e['previous_frame']}"
                cv2.putText(image, label, (x1, max(15, y1-18)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            cv2.putText(image, f'{cid} f={frame} | {mode}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            panels.append(cv2.resize(image, (960, max(1, round(960*clip['height']/clip['width'])))))
        name = f'{cid}_{frame:06d}.jpg'
        if not cv2.imwrite(str(out/name), np.vstack(panels)):
            raise RuntimeError('Cannot save evidence image')
        caption = json.dumps(groups.get((cid, frame), []), ensure_ascii=False)
        images.append(f'<figure><img src="{name}" style="max-width:100%"><figcaption>{html.escape(caption)}</figcaption></figure>')
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Error review</title><h1>Manual error review</h1><p>GT green; prediction blue; FN red; FP magenta; ID switch orange. Top: detection. Bottom: tracking. Errors use IoU matching; verify ambiguous cases manually. Full events are in events.json. Evidence images are capped, counts are not.</p>' + ''.join(images), encoding='utf-8')


def compare(dataset, runs, output, threshold=.5):
    if len(runs) < 2:
        raise ValueError('Need at least two runs')
    metadata = [json.loads((Path(r)/'run.json').read_text()) for r in runs]
    keys = ('data_fingerprint', 'split', 'common', 'tracker_config', 'versions', 'environment', 'python', 'implementation_sha256')
    signatures = [canonical({k: m[k] for k in keys}) for m in metadata]
    if len(set(signatures)) != 1 or any(m['comparison_key'] != sig for m, sig in zip(metadata, signatures)):
        raise ValueError('Unfair comparison: input frames, settings, tracker, dependency versions or machine differ')
    if len({m['model_id'] for m in metadata}) != len(metadata):
        raise ValueError('Duplicate model ID; label runs distinctly')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (folder, meta) in enumerate(zip(runs, metadata)):
        result = evaluate(dataset, folder, out/f'run_{index}', threshold)
        d, t = result['detection']['total'], result['tracking']['total']
        rows.append(dict(model=meta['model_id'], precision=d['precision'], recall=d['recall'], fn=d['fn'], fp=d['fp'],
                         referee_fp=d['referee_fp'], tracking_fn=t['fn'], id_switches=t['id_switches'],
                         fragments=t['fragments'], detector_tracker_fps=result['detector_tracker_fps']))
    write_csv(out/'comparison.csv', rows, list(rows[0]))
    plot_comparison(rows, out)
    save_json(out/'comparison.json', {'status': 'measured', 'annotation_sha256': digest(dataset), 'iou': threshold,
                                      'warnings': metadata[0]['warnings'], 'rows': rows, 'note': 'Single-run speed includes detector, filtering and tracker, excludes decoding/rendering. No confidence intervals or generalization claim.'})
    return rows


def plot_comparison(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import textwrap
    fig, axes = plt.subplots(1, 3, figsize=(max(15, len(rows)*2.7), 5))
    names = [textwrap.fill(r['model'].replace('_', ' '), width=14, break_long_words=False) for r in rows]
    for ax, key, ylabel, color in zip(axes, ('fn', 'fp', 'id_switches'),
                                     ('Missed player boxes (count)', 'False player boxes (count)', 'ID changes (count)'),
                                     ('#d34b40', '#9562bb', '#da941d')):
        ax.bar(names, [r[key] for r in rows], color=color)
        ax.set(xlabel='Model / module variant', ylabel=ylabel)
        ax.tick_params(axis='x', rotation=0, labelsize=8)
    fig.suptitle('Same labelled frames; lower counts are better on this sample only')
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=150)
    plt.close(fig)
