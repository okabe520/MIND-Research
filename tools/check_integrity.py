import hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 data=json.loads((P/'docs/file_integrity.json').read_text());bad=[]
 for n,h in data['files'].items():
  p=P/n
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:bad.append(n)
 if bad:raise SystemExit('Integrity mismatch: '+repr(bad))
 print('Verified '+str(len(data['files']))+' included file hashes')
