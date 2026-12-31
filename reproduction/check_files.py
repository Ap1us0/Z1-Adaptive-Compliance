from pathlib import Path
import hashlib
r=Path(__file__).resolve().parents[1]
items=(r/'SHA256SUMS').read_text(encoding='utf8').splitlines()
bad=[]
for item in items:
    digest,rel=item.split('  ',1)
    f=r/rel
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:bad.append(rel)
if bad:raise SystemExit('Missing or changed: '+str(bad))
print('SHA256 OK:',len(items),'files')

