"""Recover the exact original sample cited by the historical experiment."""
import hashlib
from pathlib import Path
import urllib.request
import urllib.error

URL = 'https://drive.google.com/uc?export=download&id=1t6agoqggZKx6thamUuPAIdN_1zR9v9S_'
EXPECTED = '077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57'


def main():
    root = Path(__file__).resolve().parents[1] / 'local'
    root.mkdir(exist_ok=True)
    path = root / 'sample.mp4'
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
            raise SystemExit('Existing sample differs from historical hash; refusing to overwrite. Use your own --video path for a new experiment.')
        print('Original sample already verified:', path)
        return
    temporary = path.with_suffix('.download')
    try:
        urllib.request.urlretrieve(URL, temporary)
        actual = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if actual != EXPECTED:
            raise SystemExit('Download is not the historical sample (possibly an HTML consent page). Obtain the original file in a browser; do not disable the checksum check.')
        temporary.replace(path)
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f'Cannot download sample: {error}. Check environment access to drive.google.com and drive.usercontent.google.com, or place the original at {path}.') from error
    finally:
        temporary.unlink(missing_ok=True)
    print('Original sample verified:', path)


if __name__ == '__main__':
    main()
