import copy
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from football_final.common import (canonical, digest, fingerprint, save_json, split_audit, validate_clip)
from football_final.data import export_yolo, prepare
from football_final.detector import pitch_keep
from football_final.evaluate import assign, score_clip, compare, evaluate
from football_final.experiment import write_csv


def player(gid=1, box=None):
    return {'role': 'player', 'id': gid, 'bbox': box or [10, 10, 30, 70]}


def clip(frames=None, split='test'):
    entries = frames or [{'frame': 0, 'image': 'x.jpg', 'sha256': 'x', 'reviewed': True, 'objects': [player()]}]
    return dict(id='test', split=split, source_id='match1', video_sha256='original', fps=25,
                width=160, height=100, start_frame=0, end_frame=len(entries), frames=entries)


def pred(pid=10, box=None):
    return {'id': pid, 'bbox': box or [10, 10, 30, 70]}


def test_matching_maximizes_valid_pairs_not_ungated_iou():
    # A raw IoU Hungarian assignment chooses .99 + .49, leaving only one valid
    # match after gating; this must choose .51 + .50, preserving two true positives.
    assert set(assign(np.array([[.99, .51], [.50, .49]]), .5)) == {(0, 1), (1, 0)}


def test_misses_switch_after_gap_and_fragments():
    frames = [{'frame': f, 'reviewed': True, 'objects': [player(), player(2, [50, 10, 70, 70])]} for f in range(3)]
    c = clip(frames)
    predictions = {0: [pred(), pred(90, [80, 10, 90, 70])],
                   1: [pred(20, [50, 10, 70, 70])],
                   2: [pred(11), pred(20, [50, 10, 70, 70])]}
    counts, events, _, _ = score_clip(c, predictions, tracking=True)
    assert (counts['tp'], counts['fn'], counts['fp'], counts['id_switches'], counts['fragments']) == (4, 2, 1, 1, 1)
    switch = next(e for e in events if e['kind'] == 'IDSW')
    assert (switch['gt_id'], switch['previous_pred_id'], switch['pred_id'], switch['previous_frame']) == (1, 10, 11, 0)


def test_ignore_region_never_hides_matching_player_and_referee_is_fp():
    c = clip()
    c['frames'][0]['objects'] += [{'role': 'ignore', 'id': None, 'bbox': [0, 0, 75, 100]},
                                 {'role': 'referee', 'id': None, 'bbox': [80, 10, 95, 70]}]
    result, events, _, _ = score_clip(c, {0: [pred(), pred(22, [40, 30, 50, 40]), pred(33, [80, 10, 95, 70])]})
    assert (result['tp'], result['fp'], result['ignored_predictions'], result['referee_fp']) == (1, 1, 1, 1)
    assert next(e for e in events if e['kind'] == 'FP')['reason'] == 'referee'


def test_duplicate_prediction_is_fp_and_zero_predictions_is_all_fn():
    c = clip()
    result, *_ = score_clip(c, {0: [pred(), pred(11)]}, tracking=True)
    assert (result['tp'], result['fp']) == (1, 1)
    result, *_ = score_clip(c, {})
    assert result['fn'] == 1 and result['recall'] == 0 and result['precision'] is None


def test_unreviewed_or_sparse_test_is_rejected():
    c = clip()
    c['frames'][0]['reviewed'] = False
    with pytest.raises(ValueError, match='Unreviewed'):
        score_clip(c, {})
    c['end_frame'] = 3
    with pytest.raises(ValueError, match='consecutive'):
        validate_clip(c)


def test_source_overlap_and_duplicate_image_guards():
    a, b = clip(split='train'), clip(split='val')
    b.update(id='val', start_frame=10, end_frame=11)
    b['frames'][0].update(frame=10, sha256='different')
    assert 'temporal pilot' in split_audit({'clips': [a, b]})[0]
    b['start_frame'], b['end_frame'], b['frames'][0]['frame'] = 0, 1, 0
    with pytest.raises(ValueError, match='leakage'):
        split_audit({'clips': [a, b]})
    b['video_sha256'], b['source_id'], b['frames'][0]['sha256'] = 'new', 'match2', 'x'
    with pytest.raises(ValueError, match='duplicate'):
        split_audit({'clips': [a, b]})


def test_pitch_gate_recomputes_and_fails_open_on_non_green():
    image = np.zeros((180, 320, 3), np.uint8)
    image[40:160] = (0, 120, 0)
    boxes = np.array([[100, 60, 120, 130], [50, 0, 70, 15]], dtype=float)
    keep, fallback = pitch_keep(image, boxes)
    assert keep.tolist() == [True, False] and not fallback
    keep, fallback = pitch_keep(np.zeros_like(image), boxes)
    assert keep.all() and fallback


def test_raw_video_prepare_never_marks_frames_reviewed(tmp_path):
    video = tmp_path/'raw.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25, (160, 100))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((100, 160, 3), i*40, np.uint8))
    writer.release()
    manifest = tmp_path/'dataset.json'
    info = prepare(video, manifest, 'test', 'match1', 'test', 0, 4)
    assert info['frames'] == 4 and info['reviewed'] == 0
    with pytest.raises(ValueError, match='already exists'):
        prepare(video, manifest, 'test', 'match1', 'test', 0, 4)


def dataset_with_images(tmp_path):
    c = clip()
    image = tmp_path/'x.jpg'
    cv2.imwrite(str(image), np.zeros((100, 160, 3), np.uint8))
    c['frames'][0]['sha256'] = digest(image)
    path = tmp_path/'dataset.json'
    save_json(path, {'schema_version': 1, 'clips': [c]})
    return path, c


def fake_run(tmp_path, c, name, box=None):
    folder = tmp_path/name
    folder.mkdir()
    row = dict(clip='test', frame=0, track_id=10, confidence=.9, **dict(zip(['x1', 'y1', 'x2', 'y2'], box or [10, 10, 30, 70])))
    for filename in ('detections.csv', 'tracks.csv'):
        write_csv(folder/filename, [row])
    meta = {'status': 'completed', 'model_id': name, 'split': 'test', 'data_fingerprint': fingerprint([c]),
            'frame_count': 1, 'detector_tracker_seconds': .1, 'warnings': [],
            'implementation_sha256': 'test-code', 'common': {'imgsz': 640}, 'tracker_config': {}, 'versions': {}, 'environment': {}, 'python': 'test',
            'artifacts': {f: digest(folder/f) for f in ('detections.csv', 'tracks.csv')}}
    meta['comparison_key'] = canonical({k: meta[k] for k in ('data_fingerprint', 'split', 'common', 'tracker_config', 'versions', 'environment', 'python', 'implementation_sha256')})
    save_json(folder/'run.json', meta)
    return folder


def test_evaluation_exports_inspectable_errors_and_compares_only_same_settings(tmp_path):
    dataset, c = dataset_with_images(tmp_path)
    good = fake_run(tmp_path, c, 'baseline')
    bad = fake_run(tmp_path, c, 'variant', [80, 10, 95, 70])
    rows = compare(dataset, [good, bad], tmp_path/'comparison')
    assert rows[0]['recall'] == 1 and rows[1]['recall'] == 0
    assert (tmp_path/'comparison/run_1/review.html').exists()
    assert (tmp_path/'comparison/comparison.png').exists()
    metadata = json.loads((bad/'run.json').read_text())
    metadata['common']['imgsz'] = 1280
    save_json(bad/'run.json', metadata)
    with pytest.raises(ValueError, match='Unfair'):
        compare(dataset, [good, bad], tmp_path/'unfair')


def test_modified_predictions_and_images_are_rejected(tmp_path):
    dataset, c = dataset_with_images(tmp_path)
    run = fake_run(tmp_path, c, 'baseline')
    with (run/'tracks.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='artifact changed'):
        evaluate(dataset, run, tmp_path/'evaluation')
    (tmp_path/'x.jpg').write_bytes(b'modified')
    with pytest.raises(ValueError, match='Image changed'):
        evaluate(dataset, run, tmp_path/'evaluation2')


def test_export_is_review_gated_and_excludes_test(tmp_path):
    dataset, c = dataset_with_images(tmp_path)
    data = json.loads(dataset.read_text())
    for split, value in [('train', 50), ('val', 100)]:
        new = copy.deepcopy(c)
        new.update(id=split, split=split, source_id=split, video_sha256=split)
        path = tmp_path/f'{split}.jpg'
        cv2.imwrite(str(path), np.full((100, 160, 3), value, np.uint8))
        new['frames'][0].update(image=path.name, sha256=digest(path), reviewed=False)
        data['clips'].append(new)
    save_json(dataset, data)
    with pytest.raises(ValueError, match='Unreviewed'):
        export_yolo(dataset, tmp_path/'reject')
    for c in data['clips']:
        c['frames'][0]['reviewed'] = True
    save_json(dataset, data)
    yaml = export_yolo(dataset, tmp_path/'export')
    assert yaml.exists()
    assert not (yaml.parent/'images/test').exists()
    label = (yaml.parent/'labels/train/train_000000.txt').read_text().strip().split()
    assert int(label[0]) == 0 and [float(x) for x in label[1:]] == [.125, .4, .125, .6]


def test_path_uses_original_fps_and_predicted_id_is_per_clip(tmp_path):
    from football_final.plot import plot_track
    dataset, c = dataset_with_images(tmp_path)
    run = fake_run(tmp_path, c, 'baseline')
    result = plot_track(dataset, run, 'test', 10, tmp_path/'plot')
    assert result['observations'] == 1 and result['observed_seconds'] == 1/25
    assert (tmp_path/'plot/path_heatmap.png').exists()
    values = np.loadtxt(tmp_path/'plot/path.csv', delimiter=',', skiprows=1)
    assert values.tolist() == [0, 0, 20, 70]
    with pytest.raises(ValueError, match='No observations'):
        plot_track(dataset, run, 'test', 999, tmp_path/'empty')


def test_real_tracker_advances_through_empty_detection_frames():
    from types import SimpleNamespace
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    args = SimpleNamespace(track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
                           track_buffer=30, match_thresh=.8, fuse_score=True)
    tracker = BYTETracker(args, frame_rate=30)
    observed = Boxes(np.array([[10, 10, 30, 70, .9, 0]], dtype=np.float32), (100, 160))
    empty = Boxes(np.empty((0, 6), dtype=np.float32), (100, 160))
    first = tracker.update(observed)
    assert len(first) == 1
    assert len(tracker.update(empty)) == 0
    assert len(tracker.update(empty)) == 0 and tracker.frame_id == 3
    recovered = tracker.update(observed)
    assert len(recovered) == 1 and recovered[0, 4] == first[0, 4]


def test_coco_head_mode_retains_class_dimensions_and_excludes_nonplayers(tmp_path):
    import yaml
    dataset, original = dataset_with_images(tmp_path)
    data = json.loads(dataset.read_text())
    for split, value in [('train', 60), ('val', 130)]:
        c = copy.deepcopy(original)
        c.update(id=split, split=split, source_id=split, video_sha256=split)
        image = tmp_path/f'{split}.jpg'
        cv2.imwrite(str(image), np.full((100, 160, 3), value, np.uint8))
        c['frames'][0].update(image=image.name, sha256=digest(image))
        c['frames'][0]['objects'] += [{'role':'referee','id':None,'bbox':[80,10,95,70]},
                                      {'role':'other','id':None,'bbox':[110,10,125,70]}]
        data['clips'].append(c)
    save_json(dataset, data)
    names = {i: ('person' if i==0 else f'original_class_{i}') for i in range(80)}
    output = export_yolo(dataset, tmp_path/'retained', coco_names=names)
    config = yaml.safe_load(output.read_text())
    assert len(config['names']) == 80 and config['names'][0] == 'player'
    assert config['names'][79] == names[79]
    rows=(output.parent/'labels/train/train_000000.txt').read_text().splitlines()
    assert len(rows)==1 and rows[0].startswith('0 ')
    provenance=json.loads((output.parent/'provenance.json').read_text())
    assert 'background' in provenance['negative_policy']


@pytest.mark.parametrize('updates,changed,accepted', [(0,True,False),(3,False,False),(3,True,True)])
def test_training_completion_requires_real_updates(tmp_path, monkeypatch, updates, changed, accepted):
    import torch
    import ultralytics
    from types import SimpleNamespace
    from football_final.experiment import train
    dataset, original = dataset_with_images(tmp_path)
    data = json.loads(dataset.read_text())
    for split, value in [('train',70),('val',150)]:
        c=copy.deepcopy(original);c.update(id=split,split=split,source_id=split,video_sha256=split)
        image=tmp_path/f'{split}.jpg';cv2.imwrite(str(image),np.full((100,160,3),value,np.uint8))
        c['frames'][0].update(image=image.name,sha256=digest(image));data['clips'].append(c)
    save_json(dataset,data)
    weights=tmp_path/'initial.pt';weights.write_bytes(b'fixture')
    class Model:
        def __init__(self,path):
            self.model=torch.nn.Linear(1,1,bias=False)
            self.model.weight.data.fill_(2 if Path(path).name=='best.pt' and changed else 1)
        def train(self,**settings):
            assert settings['nbs']==settings['batch']==2
            best=Path(settings['project'])/settings['name']/'weights/best.pt'
            best.parent.mkdir(parents=True);best.write_bytes(b'checkpoint fixture')
            self.trainer=SimpleNamespace(ema=SimpleNamespace(updates=updates))
    monkeypatch.setattr(ultralytics,'YOLO',Model)
    output=tmp_path/'training'
    if accepted:
        train(dataset,weights,output,epochs=1,warmup_epochs=0)
        done=json.loads((output/'training_completed.json').read_text())
        assert done['status']=='verified' and done['optimizer_updates']==updates
    else:
        with pytest.raises(RuntimeError,match='no verified optimizer'):
            train(dataset,weights,output,epochs=1,warmup_epochs=0)
        assert not (output/'training_completed.json').exists()
        assert json.loads((output/'training_audit.json').read_text())['status']=='failed_no_parameter_updates'
