import json
import sys
import urllib.request
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
request = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/cards/draft",
    data=json.dumps({"source_text": text}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=600) as response:
    print(json.dumps(json.load(response), ensure_ascii=False, indent=2))