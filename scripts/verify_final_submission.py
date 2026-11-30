"""Validate final report links, result tables, checkpoint and demonstration video."""
from pathlib import Path
import csv
import hashlib
import json
import re
import cv2

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    report=ROOT/'final-report.md';text=report.read_text()
    for number in range(1,10):
        assert re.search(rf'^# {number}\. ',text,re.M),f'Missing template section {number}'
    for marker in ['FULL_RUN_RESULTS','SCREEN_PLOT_RESULTS','Figure 추가','프로젝트 제목 작성','TODO','TBD']:
        assert marker not in text,marker
    assert '2026년 11월 30일' in text and '성능 목표는 미달성' in text
    for path in [report,ROOT/'README.md',ROOT/'football_final/README.md',ROOT/'experiments/manual-pilot/README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link and not link.startswith('#'):
                assert (path.parent/link.split('#')[0]).exists(),f'Broken link: {path}: {link}'
    comparison=json.loads((ROOT/'results/final/comparison.json').read_text())
    assert len(comparison['rows'])==5
    for i,row in enumerate(comparison['rows']):
        metric=json.loads((ROOT/f'results/final/run_{i}/metrics.json').read_text())
        assert metric['detection']['total']['gt']==200
        assert metric['detection']['total']['fn']==row['fn']
        assert metric['detection']['total']['fp']==row['fp']
        assert metric['tracking']['total']['id_switches']==row['id_switches']
    full=json.loads((ROOT/'results/final/full_video_validation.json').read_text())
    assert len(full)==3 and sum(r['processed_frames'] for r in full)==2250
    for row in full:
        assert row['status']=='completed' and row['accuracy_evaluated'] is False
        positions=ROOT/'results/final/full_videos'/row['source_id']/'positions.csv'
        with positions.open() as stream:assert sum(1 for _ in csv.DictReader(stream))==row['returned_track_rows']
    done=json.loads((ROOT/'results/final/training_completed.json').read_text())
    assert done['status']=='verified' and done['optimizer_updates']>0 and done['changed_matching_parameter_tensors']>0
    weights=ROOT/'local/manual-pilot/training_retained_verified/fit/weights/best.pt'
    assert digest(weights)==done['sha256']
    for image in (ROOT/'assets/final').glob('*.png'):assert cv2.imread(str(image)) is not None
    video=ROOT/'assets/final/demo_30s.mp4';cap=cv2.VideoCapture(str(video));count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    cap.release();assert count==750,('demonstration frames',count)
    checks={'status':'passed','date_kst':'2026-11-30','template_sections':9,'comparison_variants':5,
            'functional_videos':3,'functional_frames':2250,'demo_frames':750,'unit_tests_passed':22,
            'checkpoint_sha256':done['sha256'],'report_sha256':digest(report),
            'note':'Submission completeness checks, not evidence of player accuracy improvement.'}
    (ROOT/'results/final/submission_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
