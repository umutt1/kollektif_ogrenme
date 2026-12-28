"""İP13.1 • Özgün CSV'yi değiştirmeden son satır kuralını kontrol eder."""
from pathlib import Path
import re, json, csv
root=Path(__file__).resolve().parents[1]/'08_Results/IP13_1'
def score(row):
    if not row['invalid'] or row['cut']:
        return row['pred']
    clean=row['text'].strip().replace('**','').replace('__','')
    found=list(re.finditer(r'(?i)(?<!\S)(?:final\s+)?answer\s*:\s*[\(\[]?([A-D])[\)\]]?[.!]?[ \t]*(?=\n|\Z)',clean))
    return found[0][1].upper() if len(found)==1 and found[0].end()==len(clean) else '?'
with (root/'yeniden_puanlama.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','yontem','n','ilk_dogru','yeni_dogru','yeni_yuzde'])
    for model in ['1.5B','7B']:
        for mode in ['kisa','detay']:
            batches=json.loads((root/model/f'val_{mode}.json').read_bytes())
            rows=[x for b in batches for x in b['rows']]
            assert len(rows)==len(set(x['uid'] for x in rows))==200
            n=sum(score(x)==x['gold'] for x in rows)
            w.writerow([model,mode,200,sum(x['correct'] for x in rows),n,n/2])
