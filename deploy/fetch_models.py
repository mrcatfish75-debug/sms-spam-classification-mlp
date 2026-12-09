"""Fetch the exact published release and extract only frozen inference assets."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = ('https://github.com/mrcatfish75-debug/sms-spam-classification-mlp/'
       'releases/download/uas-models-r01/SMS-Spam-UAS-Models-R01-PORTABLE.zip')
RELEASE_SHA = '3b38890b568ecd82507cda0e7a17011616fbae27a8a5254cd9c15a955046f104'
LOCK_PATH = 'outputs/reports/uas_final_protocol_lock.json'
LOCK_HASHES = {
    'e63f11e6088885b1d32b5b03cc12251e81a4c594bd12dec26e1c3926811d8853',
    '079b456912029c43e20be3632ecbcce06b40ffa23a1ceb49bf3d9f566d428120',
}
FILES = (
    'models/mlp_baseline.keras',
    'models/tfidf_vectorizer.joblib',
    'models/gru_attention_tuned.keras',
    'models/gru_attention_tuned_reader.keras',
    'models/sequence_vocabulary.json',
    'models/sequence_tokenizer_config.json',
    'outputs/reports/uas_tuning_selection.json',
)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def extract_verified(blob, root=ROOT):
    if sha(blob) != RELEASE_SHA:
        raise RuntimeError('Release SHA-256 mismatch; deployment stopped.')
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        def get(path):
            matches = [n for n in archive.namelist()
                       if n == path or n.endswith('/' + path)]
            if len(matches) != 1:
                raise RuntimeError(f'Expected one release entry for {path}: {matches}')
            return archive.read(matches[0])
        lock = get(LOCK_PATH)
        if sha(lock) not in LOCK_HASHES:
            raise RuntimeError('Protocol lock differs from the original research lock.')
        expected = json.loads(lock)['input_sha256']
        verified = {LOCK_PATH: lock}
        for name in FILES:
            data = get(name)
            if sha(data) != expected.get(name):
                raise RuntimeError(f'Frozen artifact SHA-256 mismatch: {name}')
            verified[name] = data
        for name, data in verified.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != data:
                raise RuntimeError(f'Refusing to overwrite different artifact: {name}')
            path.write_bytes(data)
            print('SHA256 PASS:', name)
    print('R04 RELEASE AND FROZEN ARTIFACTS: PASS')

if __name__ == '__main__':
    request = urllib.request.Request(URL, headers={'User-Agent': 'SMS-Spam-R04-Deployment'})
    with urllib.request.urlopen(request, timeout=120) as response:
        blob = response.read(5_202_246)
    if len(blob) != 5_202_245:
        raise RuntimeError('Unexpected release archive size.')
    extract_verified(blob)
