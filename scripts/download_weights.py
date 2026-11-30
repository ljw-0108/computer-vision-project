"""Fetch official pretrained weights with TLS and pinned SHA256; never a finetune."""
import hashlib
from pathlib import Path
import urllib.request

MODELS = {
    'yolo11s.pt': '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5',
    'yolov8s.pt': '1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a',
}


def main():
    root = Path(__file__).resolve().parents[1] / 'local/weights'
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in MODELS.items():
        path = root / name
        if not path.exists():
            temporary = path.with_suffix('.download')
            try:
                urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/' + name, temporary)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise ValueError('Downloaded model checksum mismatch: ' + name)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Existing model checksum mismatch; inspect before replacing: ' + str(path))
        print(name, 'verified')


if __name__ == '__main__':
    main()
