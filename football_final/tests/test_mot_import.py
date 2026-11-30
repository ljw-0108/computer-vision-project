import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from football_final.mot import import_sportsmot
from football_final.common import load_dataset, validate_clip


def sequence(root):
    folder = root/'v_example_c001'
    (folder/'img1').mkdir(parents=True)
    (folder/'gt').mkdir()
    (folder/'seqinfo.ini').write_text('[Sequence]\nname=v_example_c001\nimDir=img1\nframeRate=25\nseqLength=2\nimWidth=160\nimHeight=100\nimExt=.jpg\n')
    for i in range(1, 3):
        cv2.imwrite(str(folder/f'img1/{i:06d}.jpg'), np.full((100,160,3), i*30, np.uint8))
    (folder/'gt/gt.txt').write_text('1,0,10,10,20,60,1,1,1\n2,0,11,10,20,60,1,1,1\n')
    return folder


def test_native_gt_has_explicit_frame_and_identity_conversion_but_no_fake_review(tmp_path):
    src = sequence(tmp_path)
    path = tmp_path/'imported/dataset.json'
    summary = import_sportsmot(src, path, 'sample', 'source-video', 'test')
    data, _ = load_dataset(path)
    clip = data['clips'][0]
    assert summary['reviewed'] == 0 and summary['imported_player_boxes'] == 2
    assert [f['frame'] for f in clip['frames']] == [0, 1]
    assert all(f['objects'][0]['id'] == 1 and f['objects'][0]['external_id'] == 0 for f in clip['frames'])
    assert clip['frames'][1]['objects'][0]['bbox'] == [11,10,31,70]
    assert clip['provenance']['review_status'] == 'imported_public_gt_not_visually_reviewed'
    with pytest.raises(ValueError, match='Unreviewed'):
        validate_clip(clip, reviewed=True)
    with pytest.raises(ValueError, match='already exists'):
        import_sportsmot(src, path, 'sample', 'source-video', 'test')


def test_missing_gt_and_wrong_class_are_not_fabricated(tmp_path):
    src = sequence(tmp_path)
    gt = src/'gt/gt.txt'
    gt.unlink()
    with pytest.raises(ValueError, match='No public GT'):
        import_sportsmot(src, tmp_path/'none.json', 'sample', 'source', 'test')
    gt.write_text('1,0,10,10,20,60,1,2,1\n')
    with pytest.raises(ValueError, match='player-only'):
        import_sportsmot(src, tmp_path/'bad.json', 'sample', 'source', 'test')


def test_clipped_box_is_preserved_for_inspection_and_ignore_kept_explicit(tmp_path):
    src = sequence(tmp_path)
    (src/'gt/gt.txt').write_text('1,0,-2,10,20,60,1,1,1\n2,-1,40,10,20,60,0,1,1\n')
    path = tmp_path/'imported/dataset.json'
    summary = import_sportsmot(src, path, 'sample', 'source-video', 'test')
    assert summary['clipped_boxes'] == 1
    data = json.loads(path.read_text())
    assert data['clips'][0]['frames'][0]['objects'][0]['source_bbox'] == [-2,10,18,70]
    assert data['clips'][0]['frames'][1]['objects'][0]['role'] == 'ignore'
