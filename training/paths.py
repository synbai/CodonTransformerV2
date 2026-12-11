from pathlib import Path
import os


def project_root():
    return Path(os.environ.get('CT2_PROJECT_ROOT', Path.cwd())).resolve()


def tokenizer_path(repo):
    source = Path(repo) / 'source'
    path = source / 'tokenizer.json'
    return path if path.is_file() else source / 'CodonTransformerTokenizer.json'
