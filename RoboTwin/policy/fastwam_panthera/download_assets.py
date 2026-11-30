"""Download and verify the frozen Wan encoders needed by the Panthera export."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3] / 'checkpoints/Wan2.2-TI2V-5B'
FILES = {
    'Wan2.2_VAE.pth': (2818839170, '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36'),
    'models_t5_umt5-xxl-enc-bf16.pth': (11361920418, '7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d'),
    'google/umt5-xxl/spiece.model': (4548313, 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458'),
    'google/umt5-xxl/tokenizer.json': (16837417, '6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b'),
    'google/umt5-xxl/tokenizer_config.json': (61728, None),
    'google/umt5-xxl/special_tokens_map.json': (6623, None),
}


def download(item):
    name, (size, expected_hash) = item
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://hf-mirror.com/Wan-AI/Wan2.2-TI2V-5B/resolve/main/' + name + '?download=true'
    temporary = target.with_suffix(target.suffix + '.incomplete')
    if not target.exists():
        for attempt in range(5):
            try:
                offset = temporary.stat().st_size if temporary.exists() else 0
                headers = {'User-Agent': 'huggingface_hub/0.35.0'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                    append = offset > 0 and response.status == 206
                    if response.status == 206:
                        content_range = response.headers.get('Content-Range', '')
                        if not content_range.startswith(f'bytes {offset}-'):
                            raise ValueError(f'Unexpected range: {content_range}')
                    with temporary.open('ab' if append else 'wb') as handle:
                        done = offset if append else 0
                        last = time.monotonic()
                        while block := response.read(8 * 1024 * 1024):
                            handle.write(block)
                            done += len(block)
                            if time.monotonic() - last > 25:
                                print(f'{name}: {done}/{size} bytes', flush=True)
                                last = time.monotonic()
                if temporary.stat().st_size != size:
                    raise ValueError(f'Incomplete {name}: {temporary.stat().st_size}/{size}')
                temporary.rename(target)
                break
            except Exception as exc:
                print(f'{name}: attempt {attempt + 1}: {exc!r}', flush=True)
                if attempt == 4:
                    raise
                time.sleep(2)
    digest = hashlib.sha256()
    with target.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    actual_hash = digest.hexdigest()
    if target.stat().st_size != size or (expected_hash and actual_hash != expected_hash):
        raise ValueError(f'Integrity check failed for {target}')
    print(f'VERIFIED {name} {size} {actual_hash}', flush=True)
    return name, dict(size=size, sha256=actual_hash, source=url)


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = dict(pool.map(download, FILES.items()))
    (ROOT / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
