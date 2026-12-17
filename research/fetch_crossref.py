"""Fetch bibliographic metadata from Crossref for DOIs extracted from the locally provided PDFs."""
import json, sys, time, urllib.request
dois = json.load(open(sys.argv[1])); out = {}
for k, doi in dois.items():
    try:
        r = urllib.request.urlopen(urllib.request.Request(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": "thesis-bibliography-check/1.0"}), timeout=30)
        m = json.load(r)["message"]; out[k] = dict(doi=doi, title=" ".join(m.get("title", [""])), year=(m.get("issued", {}).get("date-parts", [[None]])[0] or [None])[0],
            journal=" ".join(m.get("container-title", [""])), publisher=m.get("publisher"), volume=m.get("volume"), issue=m.get("issue"), pages=m.get("page") or m.get("article-number"),
            authors=[f"{a.get('family','')}, {a.get('given','')}" for a in m.get("author", [])], type=m.get("type"))
    except Exception as e:
        out[k] = dict(doi=doi, error=str(e)[:100])
    time.sleep(0.3)
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(sum("error" not in v for v in out.values()), "ok of", len(out))
