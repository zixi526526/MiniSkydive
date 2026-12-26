"""Verify the two local document exports from the cross-application task, off the inference path."""
from pathlib import Path
from collections import Counter
import json,hashlib
from docx import Document
case=json.load(open("manifest.json"))[5]
folder=Path("cache")/case['id']
def paragraphs(name):
    f=folder/name
    d=Document(f)
    a=[q.text for q in d.paragraphs if q.text.strip()]
    compact=["".join(line.split()) for line in a]
    return {"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"nonempty":len(a),"characters":sum(map(len,a))},compact
if (folder/'script.docx').exists():
    doc,a=paragraphs("script.docx");ref,b=paragraphs("script_Gold.docx")
    src=Counter("".join(a));gold=Counter("".join(b))
    print(json.dumps(dict(generated=doc,reference=ref,missing_paragraphs=sum((Counter(b)-Counter(a)).values()),missing_chars=sum((gold-src).values()),extra_chars=sum((src-gold).values()))))
