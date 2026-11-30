from pathlib import Path
import csv
import json
import cv2
import numpy as np
import pandas as pd
import pytest
from football_final.workflow import analyze_video


def raw_video(path):
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),25,(160,100))
    assert writer.isOpened()
    for i in range(2):writer.write(np.full((100,160,3),40+i*30,np.uint8))
    writer.release()


@pytest.mark.parametrize('wrong_count',[False,True])
def test_video_workflow_preserves_frames_coordinates_and_no_fake_accuracy(tmp_path,monkeypatch,wrong_count):
    import football_final.workflow as workflow
    video=tmp_path/'raw.mp4';raw_video(video)
    weights=tmp_path/'model.pt';weights.write_bytes(b'fixture')
    def run(dataset,config,model_id,out):
        out.mkdir(parents=True)
        writer=cv2.VideoWriter(str(out/'video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(160,100))
        for _ in range(1 if wrong_count else 2):writer.write(np.zeros((100,160,3),np.uint8))
        writer.release()
        pd.DataFrame([dict(clip='video',frame=f,track_id=8,confidence=.8,x1=10,y1=20,x2=30,y2=70) for f in range(2)]).to_csv(out/'tracks.csv',index=False)
        return {'detector_tracker_seconds':1,'weights_sha256':'fixture'}
    def plot(dataset,folder,cid,tid,out):
        assert cid=='video' and tid==8
        out.mkdir();return {}
    monkeypatch.setattr(workflow,'run',run);monkeypatch.setattr(workflow,'plot_track',plot)
    out=tmp_path/'result'
    if wrong_count:
        with pytest.raises(RuntimeError,match='frame count'):
            analyze_video(video,out,weights)
        assert not (out/'summary.json').exists()
    else:
        result=analyze_video(video,out,weights)
        assert result['processed_frames']==2 and result['accuracy_evaluated'] is False
        positions=pd.read_csv(out/'positions.csv')
        assert positions.time_s.tolist()==[0,.04]
        assert positions.foot_x.tolist()==[20,20] and positions.foot_y.tolist()==[70,70]
        assert all(not f['reviewed'] for c in json.loads((out/'input/dataset.json').read_text())['clips'] for f in c['frames'])
        with pytest.raises(ValueError,match='fresh output'):
            analyze_video(video,out,weights)
