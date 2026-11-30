"""Package the reviewed source, evidence, exact pilot data and demo dependencies."""
from pathlib import Path
import hashlib
import json
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'submission/computer-vision-project-final-2026-11-30.zip'


def main():
    subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/verify_final_submission.py')],check=True,cwd=ROOT)
    listed=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    files=set()
    for relative in listed:
        if not relative:continue
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():continue
        if path.suffix=='.mp4' and relative!='assets/final/demo_30s.mp4':continue
        files.add(path)
    extras=['local/weights/yolo11s.pt',
            'local/manual-pilot/training_retained_verified/fit/weights/best.pt',
            'local/manual-pilot/dataset.json','local/manual-pilot/training_retained_verified.log',
            'local/acquisition/08fd33_0.mp4']
    data=json.loads((ROOT/'local/manual-pilot/dataset.json').read_text())
    extras += ['local/manual-pilot/'+f['image'] for c in data['clips'] for f in c['frames']]
    for relative in extras:
        path=(ROOT/relative).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(),relative
        files.add(path)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(DEST,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(files):archive.write(path,ROOT.name+'/'+path.relative_to(ROOT).as_posix())
        manifest={'date_kst':'2026-11-30','files':len(files),
                  'exclusions':'virtual environment, caches, bulk extracted video frames, two downloadable raw videos, downloadable YOLOv8s weights, old intermediate checkpoints',
                  'note':'Fine-tuned checkpoint is a rejected experiment, not the recommended model.'}
        archive.writestr(ROOT.name+'/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(DEST) as archive:assert archive.testzip() is None
    h=hashlib.sha256()
    with DEST.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    result={'archive':str(DEST),'size_bytes':DEST.stat().st_size,'files':len(files)+1,'sha256':h.hexdigest(),'crc_verified':True}
    DEST.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
