"""Run from repository root: python -m football_final --help."""
import argparse
import json
from pathlib import Path
from .common import load_dataset, validate_clip, split_audit, check_images


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    analyze = sub.add_parser('analyze-video', help='Raw MP4 to tracks, CSV, path and screen heatmap; no labels required and no accuracy claim')
    analyze.add_argument('--video', required=True)
    analyze.add_argument('--output', required=True)
    analyze.add_argument('--weights')
    analyze.add_argument('--target', choices=['person','player'], default='person')
    analyze.add_argument('--tracker', choices=['bytetrack','botsort'], default='bytetrack')
    analyze.add_argument('--pitch-filter', action='store_true')
    analyze.add_argument('--limit', type=int, default=0)
    analyze.add_argument('--threads', type=int, default=2)
    analyze.add_argument('--track-id', type=int)
    prep = sub.add_parser('prepare', help='Extract clean frames, initially UNREVIEWED')
    prep.add_argument('--video', required=True)
    prep.add_argument('--dataset', required=True)
    prep.add_argument('--clip-id', required=True)
    prep.add_argument('--source-id', required=True, help='Same match/source must use the same identity')
    prep.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    prep.add_argument('--start', type=int, required=True, help='0-based inclusive original frame')
    prep.add_argument('--end', type=int, required=True, help='Exclusive original frame')
    prep.add_argument('--every', type=int, default=1)
    mot = sub.add_parser('import-sportsmot', help='Import public player GT; keep reviewed=false')
    mot.add_argument('--sequence', required=True)
    mot.add_argument('--dataset', required=True)
    mot.add_argument('--clip-id', required=True)
    mot.add_argument('--source-id', required=True, help='Use the original source video/match identity across its clips')
    mot.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    mot.add_argument('--start', type=int, default=0)
    mot.add_argument('--end', type=int)
    mot.add_argument('--every', type=int, default=1)
    check = sub.add_parser('validate', help='Validate annotations and split leakage')
    check.add_argument('--dataset', required=True)
    check.add_argument('--require-reviewed', action='store_true')
    export = sub.add_parser('export-yolo')
    export.add_argument('--dataset', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--allow-temporal-pilot', action='store_true')
    train = sub.add_parser('train', help='Train on reviewed train/val ONLY')
    train.add_argument('--dataset', required=True)
    train.add_argument('--weights', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--epochs', type=int, default=20)
    train.add_argument('--imgsz', type=int, default=640)
    train.add_argument('--batch', type=int, default=2)
    train.add_argument('--freeze', type=int, default=10)
    train.add_argument('--warmup-epochs', type=float, default=3.0, help='Use 0 for a tiny run where the upstream minimum 100 warmup iterations would exceed all training steps')
    train.add_argument('--warmup-bias-lr', type=float, default=.1)
    train.add_argument('--head-mode', choices=['roles', 'coco-player'], default='roles', help='coco-player retains the 80-class COCO head, trains only player target 0, and treats referee/other as background')
    train.add_argument('--allow-temporal-pilot', action='store_true')
    run = sub.add_parser('run', help='Identical inputs and common settings; no labels needed for inference')
    run.add_argument('--dataset', required=True)
    run.add_argument('--config', required=True)
    run.add_argument('--model', required=True)
    run.add_argument('--output', required=True)
    run.add_argument('--split', choices=['test', 'val'], default='test')
    ev = sub.add_parser('evaluate')
    ev.add_argument('--dataset', required=True)
    ev.add_argument('--run', required=True)
    ev.add_argument('--output', required=True)
    ev.add_argument('--iou', type=float, default=.5)
    comp = sub.add_parser('compare', help='Reject different frames/settings before comparison')
    comp.add_argument('--dataset', required=True)
    comp.add_argument('--runs', nargs='+', required=True)
    comp.add_argument('--output', required=True)
    comp.add_argument('--iou', type=float, default=.5)
    plot = sub.add_parser('plot', help='Auxiliary screen-coordinate path, not pitch activity')
    plot.add_argument('--dataset', required=True)
    plot.add_argument('--run', required=True)
    plot.add_argument('--clip', required=True)
    plot.add_argument('--id', type=int, required=True)
    plot.add_argument('--output', required=True)
    a = p.parse_args()
    try:
        if a.command == 'analyze-video':
            from .workflow import analyze_video
            result = analyze_video(a.video,a.output,a.weights,a.target,a.tracker,a.pitch_filter,a.limit,a.threads,a.track_id)
        elif a.command == 'prepare':
            from .data import prepare
            result = prepare(a.video, a.dataset, a.clip_id, a.source_id, a.split, a.start, a.end, a.every)
        elif a.command == 'import-sportsmot':
            from .mot import import_sportsmot
            result = import_sportsmot(a.sequence, a.dataset, a.clip_id, a.source_id, a.split, a.start, a.end, a.every)
        elif a.command == 'validate':
            data, root = load_dataset(a.dataset)
            for clip in data['clips']:
                validate_clip(clip, a.require_reviewed)
            check_images(root, data['clips'])
            result = {'clips': len(data['clips']), 'frames': sum(len(c['frames']) for c in data['clips']),
                      'reviewed': sum(f.get('reviewed') is True for c in data['clips'] for f in c['frames']), 'warnings': split_audit(data)}
        elif a.command == 'export-yolo':
            from .data import export_yolo
            result = {'data_yaml': str(export_yolo(a.dataset, a.output, a.allow_temporal_pilot))}
        elif a.command == 'train':
            from .experiment import train
            result = train(a.dataset, a.weights, a.output, a.epochs, a.imgsz, a.batch, a.freeze, a.allow_temporal_pilot, a.warmup_epochs, a.warmup_bias_lr, a.head_mode)
        elif a.command == 'run':
            from .experiment import run
            result = run(a.dataset, a.config, a.model, a.output, a.split)
        elif a.command == 'plot':
            from .plot import plot_track
            result = plot_track(a.dataset, a.run, a.clip, a.id, a.output)
        elif a.command == 'evaluate':
            from .evaluate import evaluate
            result = evaluate(a.dataset, a.run, a.output, a.iou)
        else:
            from .evaluate import compare
            result = compare(a.dataset, a.runs, a.output, a.iou)
    except (ValueError, FileNotFoundError, KeyError) as e:
        p.exit(2, f'ERROR: {e}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
