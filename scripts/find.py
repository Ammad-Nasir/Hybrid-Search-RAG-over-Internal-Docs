"""Grep the cleaned corpus: python scripts/find.py 'regex' [context_chars]  (used to author the eval set)."""
import re
import sys

sys.path.insert(0, ".")
from rag.ingest import read_docs

pat, ctx = re.compile(sys.argv[1], re.I), int(sys.argv[2]) if len(sys.argv) > 2 else 160
for d in read_docs():
    for m in pat.finditer(d.text):
        a, b = max(0, m.start() - ctx), min(len(d.text), m.end() + ctx)
        print(f"== {d.doc_id} @{m.start()}\n{' '.join(d.text[a:b].split())}\n")
