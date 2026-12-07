"""Freeze official AAAI DMMR code and SEED-IV session-1 DE_LDS sequences."""
from pathlib import Path
import ast, hashlib, json, subprocess, argparse
import numpy as np
import requests
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
OUT = ROOT
PARSER=argparse.ArgumentParser(description='Build official session-1 DE_LDS windows without copying the dataset to GitHub')
PARSER.add_argument('--features-root',type=Path,required=True,help='Path to eeg_feature_smooth, containing subdirectory 1')
ARGS=PARSER.parse_args()
FEATURES=ARGS.features_root.resolve()

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    official = OUT / 'official'
    official.mkdir(exist_ok=True)
    meta_path = OUT / 'official_manifest.json'
    if not meta_path.exists():
        response = requests.get('https://api.github.com/repos/CodeBreathing/DMMR/commits/main', timeout=40)
        if response.ok:
            revision = response.json()['sha']
        else:
            revision = subprocess.check_output(['git', 'ls-remote', 'https://github.com/CodeBreathing/DMMR.git', 'HEAD'], text=True, timeout=60).split()[0]
        assert len(revision) == 40
        hashes = {}
        for name in ['main.py', 'model.py', 'preprocess.py', 'train.py', 'test.py', 'Readme.md']:
            response = requests.get(f'https://raw.githubusercontent.com/CodeBreathing/DMMR/{revision}/{name}', timeout=40)
            response.raise_for_status()
            (official / name).write_bytes(response.content)
            hashes[name] = sha(official / name)
        meta_path.write_text(json.dumps(dict(repo='https://github.com/CodeBreathing/DMMR', revision=revision, sha256=hashes), indent=2))
    official_meta = json.loads(meta_path.read_text())
    for name in ['GradientReverseLayer.py']:
        if name not in official_meta['sha256']:
            response = requests.get(f"https://raw.githubusercontent.com/CodeBreathing/DMMR/{official_meta['revision']}/{name}", timeout=40)
            response.raise_for_status()
            (official / name).write_bytes(response.content)
            official_meta['sha256'][name] = sha(official / name)
    meta_path.write_text(json.dumps(official_meta, indent=2))
    for name, digest in official_meta['sha256'].items():
        assert sha(official / name) == digest
    labels = {1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3], 2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1], 3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0]}
    # Require exact label agreement with the author's published preprocessing.
    official_tree = ast.parse((official / 'preprocess.py').read_text())
    fn = next(n for n in official_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_number_of_label_n_trial')
    official_labels = next(ast.literal_eval(n.value) for n in fn.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'label_seed4' for t in n.targets))
    assert list(labels[1]) == official_labels[0]
    data_dir = OUT / 'data'
    data_dir.mkdir(exist_ok=True)
    files = []
    for p in sorted((FEATURES / '1').glob('*.mat')):
        sid = int(p.name.split('_')[0]); raw = loadmat(p)
        keys = [k for k in raw if k.startswith('de_LDS')]
        assert keys == ['de_LDS' + str(i) for i in range(1, 25)], keys
        rows, ys, trials, starts = [], [], [], []
        offset = 0
        for trial, k in enumerate(keys, 1):
            v = raw[k]
            assert v.ndim == 3 and v.shape[0] == 62 and v.shape[2] == 5 and v.shape[1] >= 10
            x = v.transpose(1, 0, 2).reshape(-1, 310)
            assert np.isfinite(x).all()
            rows.append(x.astype(np.float32))
            starts.extend(range(offset, offset + len(x) - 9))
            ys.extend([labels[1][trial - 1]] * (len(x) - 9))
            trials.extend([trial] * (len(x) - 9))
            offset += len(x)
        dest = data_dir / f'subject_{sid:02d}.npz'
        np.savez_compressed(dest, frames=np.concatenate(rows), starts=np.array(starts), labels=np.array(ys), trials=np.array(trials))
        files.append(dict(subject=sid, file=dest.name, sha256=sha(dest), original_file=p.name, original_sha256=sha(p), frames=offset, windows=len(ys), test_retained=(len(ys)//256)*256))
    assert sorted(f['subject'] for f in files) == list(range(1, 16))
    manifest = dict(dataset='SEED-IV', session=1, classes=4, feature='de_LDS', channels=62, bands=5, time_steps=10, stride=1,
                    trial_boundaries_respected=True, official_revision=official_meta['revision'], files=files,
                    normalization='Official per-subject float32 MinMax over all windows independently at each time-position and feature, INCLUDING target subject; labels unused',
                    normalization_guard='Constant-range coordinates map to zero; official unguarded output checked for finiteness before training',
                    sample_unit='Overlapping DE feature windows; physical frame duration not yet independently verified; not raw EEG frequency spectrum',
                    evaluation='Official drop_last=True batch256, target-best epoch; full-window and equal-trial secondary metrics also saved')
    (OUT / 'data_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(prepared=True, subjects=15, windows=sum(f['windows'] for f in files), revision=official_meta['revision'], bytes=sum(p.stat().st_size for p in data_dir.glob('*.npz')))))

if __name__ == '__main__':
    main()
