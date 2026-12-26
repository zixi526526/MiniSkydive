"""Replay only the original OSWorld SQLite metric on the unmodified evaluator export."""
import ast,hashlib,json,sqlite3,sys
from pathlib import Path
from typing import Dict,Any
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
i=8
r=json.loads(Path('runs/base/08/result.json').read_text())
assert r['idx']==i and r['error_class']=='OperationalError' and r['failed_phase']=='evaluate'
file=Path('upstream/evaluation_examples/examples/thunderbird',r['id']+'.json')
assert sha(file)==r['config_sha256']
e=json.loads(file.read_text())['evaluator']
assert e['func']=='run_sqlite3' and e['expected']['type']=='rule'
p=Path('cache',r['id'],e["result"]["dest"])
s=sha(p)
m=Path('upstream/desktop_env/evaluators/metrics/general.py')
text=m.read_text()
fn,=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==e['func']]
code=ast.get_source_segment(text,fn)
ns=dict(sqlite3=sqlite3,Dict=Dict,Any=Any)
exec(compile(code,str(m),'exec'),ns)
val=ns[e['func']](str(p),e['expected']['rules'])
assert s==sha(p)
print(json.dumps(dict(idx=i,id=r['id'],config_sha256=sha(file),file_sha256=s,metric_source=sha(m),function=hashlib.sha256(code.encode()).hexdigest(),sqlite=sqlite3.sqlite_version,python=sys.version.split()[0],score=val,base_result=sha(Path('runs/base/08/result.json')))))
