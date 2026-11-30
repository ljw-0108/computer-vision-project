"""Auxiliary image-coordinate paths: never pitch activity, speed or distance."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import digest, fingerprint, load_dataset, save_json, select
from .evaluate import read_predictions


def plot_track(dataset, run_folder, clip_id, track_id, output):
    data, _ = load_dataset(dataset)
    run_folder, output = Path(run_folder), Path(output)
    run = json.loads((run_folder/'run.json').read_text())
    clips = select(data, run['split'])
    if run['status'] != 'completed' or fingerprint(clips) != run['data_fingerprint']:
        raise ValueError('Incomplete run or different input data')
    if digest(run_folder/'tracks.csv') != run['artifacts']['tracks.csv']:
        raise ValueError('Tracks changed after run')
    found = [c for c in clips if c['id'] == clip_id]
    if len(found) != 1:
        raise ValueError('Unknown clip')
    clip = found[0]
    rows = []
    for frame, predictions in read_predictions(run_folder/'tracks.csv', clips, True)[clip_id].items():
        for pred in predictions:
            if pred['id'] == track_id:
                x1, _, x2, y2 = pred['bbox']
                rows.append((frame, frame/clip['fps'], (x1+x2)/2, y2))
    if not rows:
        raise ValueError('No observations for this predicted ID in this clip')
    values = np.array(sorted(rows))
    output.mkdir(parents=True, exist_ok=False)
    np.savetxt(output/'path.csv', values, delimiter=',', header='frame,time_s,foot_x,foot_y', comments='')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    groups = np.split(values, np.flatnonzero(np.diff(values[:, 0]) > 1)+1)
    for part in groups:
        axes[0].plot(part[:, 2], part[:, 3], color='#2a71a4', lw=1)
    sc = axes[0].scatter(values[:, 2], values[:, 3], c=values[:, 1], cmap='viridis', s=12,
                         vmin=clip['start_frame']/clip['fps'], vmax=clip['end_frame']/clip['fps'])
    fig.colorbar(sc, ax=axes[0], label='Original video time (s)')
    hist, _, _ = np.histogram2d(values[:, 2], values[:, 3], bins=[48, 27], range=[[0, clip['width']], [0, clip['height']]])
    im = axes[1].imshow(hist.T/clip['fps'], extent=[0, clip['width'], clip['height'], 0], cmap='magma', aspect='auto')
    fig.colorbar(im, ax=axes[1], label='Observed time (s / screen bin)')
    for ax in axes:
        ax.set(xlim=(0, clip['width']), ylim=(clip['height'], 0), xlabel='Image x (px)', ylabel='Image y (px)')
    axes[0].set_title('Foot-point path; gaps not joined')
    axes[1].set_title('Screen occupancy, not pitch activity')
    fig.suptitle(f'{clip_id}, predicted ID {track_id}; camera motion is included')
    fig.tight_layout()
    fig.savefig(output/'path_heatmap.png', dpi=150)
    plt.close(fig)
    result = dict(clip=clip_id, predicted_id=track_id, observations=len(rows), observed_seconds=len(rows)/clip['fps'],
                  warning='Predicted ID may contain switches. Image coordinates include camera motion; not metric pitch coordinates.')
    save_json(output/'plot.json', result)
    return result
