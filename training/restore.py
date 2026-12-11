import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
ROOT_TOKEN = '{ct2_project_root}'


def restore(project_root, destination):
    with gzip.open(HERE / 'preflight.json.gz', 'rt', encoding='utf-8') as stream:
        records = json.load(stream)
    destination = Path(destination).resolve()
    files = []
    for record in records:
        path = (destination / record['path']).resolve()
        if not path.is_relative_to(destination):
            raise ValueError('Invalid extraction path')
        if 'asset' in record:
            asset = (HERE / record['asset']).resolve()
            if not asset.is_relative_to(HERE):
                raise ValueError('Invalid source asset')
            value = asset.read_bytes()
        else:
            value = record['template'].replace(ROOT_TOKEN, project_root.rstrip('/')).encode('utf-8')
        if hashlib.sha256(value).hexdigest() != record['sha256']:
            raise ValueError(f"Original file hash mismatch for {record['path']}. Check the historical project root.")
        if path.exists() and path.read_bytes() != value:
            raise FileExistsError(path)
        files.append((path, value))
    for path, value in files:
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(value)
        try:
            try:
                os.link(temp, path)
            except FileExistsError:
                if path.read_bytes() != value:
                    raise
        finally:
            temp.unlink(missing_ok=True)
    return len(files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('project_root', help='Original absolute project root recorded by the training run')
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(restore(args.project_root, args.destination))
