"""Download third-party code at its pinned revision; do not redistribute it here."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parent
def main():
    manifest=json.loads((ROOT/'official_manifest.json').read_text())
    dest=ROOT/'official';dest.mkdir(exist_ok=True)
    for name,digest in manifest['sha256'].items():
        p=dest/name
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
            continue
        url=f"https://raw.githubusercontent.com/CodeBreathing/DMMR/{manifest['revision']}/{name}"
        with urllib.request.urlopen(url,timeout=45) as r:data=r.read()
        assert hashlib.sha256(data).hexdigest()==digest,name
        p.write_bytes(data)
    print('Pinned DMMR dependencies downloaded and SHA256 verified.')
if __name__=='__main__':main()
