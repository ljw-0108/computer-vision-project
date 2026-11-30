"""Restore reviewed pilot labels and exact frames from the downloaded raw samples.

Run acquisition first. Existing user edits or different images are never overwritten.
"""
import json
from pathlib import Path
import cv2
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_final.common import digest, save_json


def main():
    repository=Path(__file__).resolve().parents[1]
    source=repository/'experiments/manual-pilot/annotations.json'
    root=repository/'local/manual-pilot'
    data=json.loads(source.read_text())
    target=root/'dataset.json'
    if target.exists() and json.loads(target.read_text()) != data:
        raise SystemExit('Existing pilot annotations differ; preserve your edits and choose another output manually.')
    root.mkdir(parents=True,exist_ok=True)
    for clip in data['clips']:
        video=repository/'local/acquisition'/(clip['source_id']+'.mp4')
        if digest(video)!=clip['video_sha256']:
            raise SystemExit('Raw video differs: '+str(video))
        cap=cv2.VideoCapture(str(video))
        try:
            for entry in clip['frames']:
                path=(root/entry['image']).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError('Frame path escapes pilot directory')
                if path.exists():
                    if digest(path)!=entry['sha256']:
                        raise ValueError('Existing frame differs: '+str(path))
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,entry['frame'])
                ok,image=cap.read()
                if not ok:raise ValueError('Frame decoding failed')
                path.parent.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(path),image):raise ValueError('Cannot save image')
                if digest(path)!=entry['sha256']:
                    raise ValueError('Decoder/JPEG output differs from recorded hash; inspect before new experiment')
        finally:
            cap.release()
    if not target.exists():save_json(target,data)
    print('Pilot annotations and all 18 exact frames verified:',target)


if __name__=='__main__':
    main()
