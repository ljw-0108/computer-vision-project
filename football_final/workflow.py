"""One-command video analysis for the final deliverable, without accuracy claims."""
from pathlib import Path
import csv
import cv2
import pandas as pd
from .common import save_json
from .data import prepare
from .experiment import run
from .plot import plot_track


def video_info(video):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {video}')
        result = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=cap.get(5), total_frames=int(cap.get(7)))
        if min(result.values()) <= 0:
            raise ValueError('Video has invalid dimensions, FPS or frame count')
        return result
    finally:
        cap.release()


def decoded_frames(video):
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode output video')
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def analyze_video(video, output, weights=None, target='person', tracker='bytetrack', pitch_filter=False,
                  limit=0, threads=2, track_id=None):
    video, output = Path(video).resolve(), Path(output).resolve()
    if limit < 0 or threads < 1 or target not in ('person', 'player') or tracker not in ('bytetrack','botsort'):
        raise ValueError('Invalid analysis settings')
    if not video.is_file() or output.exists():
        raise ValueError('Provide an existing raw video and a fresh output directory')
    weights = Path(weights).resolve() if weights else Path(__file__).resolve().parents[1]/'local/weights/yolo11s.pt'
    if not weights.is_file():
        raise ValueError('Model missing; run python scripts/download_weights.py first')
    info = video_info(video)
    count = min(info['total_frames'], limit) if limit else info['total_frames']
    output.mkdir(parents=True)
    dataset = output/'input/dataset.json'
    prepare(video, dataset, 'video', video.stem, 'test', 0, count)
    config = {'common':dict(conf=.1,nms_iou=.7,imgsz=640,device='cpu',max_det=300,threads=threads,
                             tracker=tracker,tracker_frame_rate=30),
              'models':[dict(id='selected_detector',weights=str(weights),target_name=target,pitch_filter=pitch_filter)]}
    save_json(output/'config.json',config)
    result = run(dataset,output/'config.json','selected_detector',output/'analysis')
    if decoded_frames(output/'analysis/video.mp4') != count:
        raise RuntimeError('Output video frame count differs from input interval')
    tracks = pd.read_csv(output/'analysis/tracks.csv')
    positions = tracks.copy()
    positions['time_s']=positions.frame/info['fps']
    positions['foot_x']=(positions.x1+positions.x2)/2
    positions['foot_y']=positions.y2
    positions['center_x']=positions.foot_x
    positions['center_y']=(positions.y1+positions.y2)/2
    positions.to_csv(output/'positions.csv',index=False)
    rows=[]
    for tid, group in tracks.groupby('track_id'):
        frames=group.frame.sort_values()
        rows.append(dict(track_id=int(tid),observations=len(group),first_frame=int(frames.min()),last_frame=int(frames.max()),
                         internal_gap_frames=int((frames.diff().dropna()-1).clip(lower=0).sum())))
    fields=['track_id','observations','first_frame','last_frame','internal_gap_frames']
    with (output/'track_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    selected = track_id
    if rows and selected is None:
        selected=sorted(rows,key=lambda r:(-r['observations'],r['track_id']))[0]['track_id']
    if selected is not None:
        plot_track(dataset,output/'analysis','video',selected,output/'selected')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame_counts=tracks.groupby('frame').size().reindex(range(count),fill_value=0)
    fig,ax=plt.subplots(figsize=(10,3.5))
    ax.plot(frame_counts.index/info['fps'],frame_counts.values,color='#26709a',lw=1)
    ax.set(xlabel='Original video time (s)',ylabel='Returned person-track boxes / frame',
           title='Tracking output count; not player count or accuracy')
    fig.tight_layout();fig.savefig(output/'observations.png',dpi=150);plt.close(fig)
    summary={'status':'completed','video':info,'source':str(video),'processed_frames':count,
             'returned_track_rows':len(tracks),'unique_predicted_ids':len(rows),'selected_predicted_id':selected,
             'processing_fps':count/result['detector_tracker_seconds'],
             'model_sha256':result['weights_sha256'],'common':config['common'],
             'accuracy_evaluated':False,'reviewed_ground_truth':False,
             'note':'Outputs are person/player candidates. Counts and gaps are not accuracy or ID switches. Selected identity is unverified; coordinates include camera motion.'}
    save_json(output/'summary.json',summary)
    save_json(output/'metadata.json',{'video':info,'accuracy_evaluated':False})
    return summary
