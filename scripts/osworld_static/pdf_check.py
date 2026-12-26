"""Check for whitespace-only differences after scoring. Does not change scores."""
import json,hashlib,unicodedata
from pathlib import Path
from collections import Counter
import pymupdf
from rapidfuzz import fuzz
def extract(p):
    with pymupdf.open(p) as doc:
        text="".join(page.get_text() for page in doc).strip()
        return text,dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pages=len(doc),chars=len(text))
t=json.load(open("manifest.json"))[14]
dirpath=Path("cache")/t["id"]
a,da=extract(dirpath/'Constitution_Template_With_Guidelines_1.pdf')
b,db=extract(dirpath/'Constitution_Template_With_Guidelines_Gold_1.pdf')
compact=lambda s:"".join(s.split())
aa,bb=compact(a),compact(b)
print(json.dumps(dict(actual=da,expected=db,score=fuzz.ratio(a,b)/100,no_ws_equal=aa==bb,normalized=unicodedata.normalize("NFKC",aa)==unicodedata.normalize("NFKC",bb),extra=(Counter(aa)-Counter(bb)).total(),missing=(Counter(bb)-Counter(aa)).total())))
