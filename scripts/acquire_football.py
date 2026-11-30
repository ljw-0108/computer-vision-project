"""Acquire official tutorial inputs and probe labelled sources; preserve failure evidence.

This script never makes labels or trains from an HTML error page.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
import cv2

VIDEOS = {
    '0bfacc_0': '12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF',
    '2e57b9_0': '19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf',
    '08fd33_0': '1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-',
}
PROBES = {
    'soccernet_metadata': 'https://huggingface.co/api/datasets/SoccerNet/SN-Tracking-2023',
    'sportsmot_official_portal': 'https://codalab.lisn.upsaclay.fr/competitions/12424',
}


def media_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, image = cap.read()
        if not cap.isOpened() or not ok:
            raise ValueError('Response is not a decodable input video (could be HTML consent/error)')
        return dict(width=image.shape[1], height=image.shape[0], fps=cap.get(cv2.CAP_PROP_FPS), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()


def acquire(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, file_id in VIDEOS.items():
        url = 'https://drive.google.com/uc?export=download&id='+file_id
        path = output/(name+'.mp4')
        tmp = output/(name+'.download.mp4')
        record = dict(name=name, url=url, kind='unlabelled_raw_video')
        try:
            existed = path.exists()
            if not existed:
                with urllib.request.urlopen(url, timeout=25) as response, tmp.open('wb') as stream:
                    size = 0
                    while chunk := response.read(1024*1024):
                        size += len(chunk)
                        if size > 256*1024*1024:
                            raise ValueError('Sample exceeds 256 MiB limit; inspect before larger download')
                        stream.write(chunk)
                info = media_info(tmp)
                tmp.replace(path)
            else:
                info = media_info(path)
            record.update(status='existing_verified' if existed else 'downloaded', media=info,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), path=str(path), labels_available=False)
        except (OSError, ValueError, urllib.error.URLError) as error:
            record.update(status='failed', error=str(error))
        finally:
            tmp.unlink(missing_ok=True)
        records.append(record)
        print(name, record['status'], record.get('error', ''), flush=True)
    for name, url in PROBES.items():
        record = dict(name=name, url=url, kind='labelled_dataset_access_probe')
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                record.update(status='reachable', http_status=response.status)
                if name == 'soccernet_metadata':
                    meta = json.loads(response.read(2*1024*1024))
                    record.update(gated=meta.get('gated'), private=meta.get('private'), files=[f['rfilename'] for f in meta.get('siblings', [])])
                else:
                    record['note'] = 'Page reachable only; does not establish registration, terms acceptance or archive download.'
        except (OSError, ValueError, urllib.error.URLError) as error:
            record.update(status='failed', error=str(error))
        records.append(record)
        print(name, record['status'], record.get('error', ''), flush=True)
    report = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), records=records,
                  source='https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh',
                  training_performed=False, visual_label_review_performed=False)
    (output/'acquisition_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return 0 if all(r['status'] != 'failed' for r in records) else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='local/acquisition')
    raise SystemExit(acquire(parser.parse_args().output))
