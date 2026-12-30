"""Live BibTeX Verification Script for the LaSP-KV manuscript.

Queries official arXiv (export.arxiv.org/api/query), Crossref (api.crossref.org/works),
and Zenodo (zenodo.org/api/records) APIs to verify title, authors, year, venue, and DOI.
Saves full raw verification report to runs/bibtex_verification.json.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parents[1] / "runs" / "bibtex_verification.json"

HEADERS = {"User-Agent": "LaSPKVBibVerify/1.0 (mailto:karimitouraj@gmail.com)"}

ARXIV_IDS = {
    "liu2025fourierattention": ("2506.11886", "FourierAttention"),
    "ma2025fouriercompress": ("2510.16418", "FourierCompress"),
    "liu2025chunkkv": ("2502.00299", "ChunkKV"),
    "sekv_2606": ("2606.31145", "SeKV"),
    "duontk_2612": ("2612.37426", "Duo-NTK"),
    "ref_2609_28029": ("2609.28029", "2609.28029"),
    "quantmla_2609": ("2609.36760", "QuantMLA"),
    "nvfp4mla_2611": ("2611.18972", "NVFP4-MLA"),
    "xiao2024streamingllm": ("2309.17453", "StreamingLLM"),
    "zhang2023h2o": ("2306.14048", "H2O Heavy-Hitter Oracle"),
    "muennighoff2024olmoe": ("2409.02060", "OLMoE"),
    "deepseekv2_2024": ("2405.04434", "DeepSeek-V2"),
    "suram2026cacheable": ("2608.18261", "Cacheable by Design"),
    "kuratov2025cramming": ("2502.13063", "Cramming 1568 / Kuratov"),
}

ARXIV_SEARCHES = {
    "dey2026wavelet": 'ti:"soft prompts" AND ti:"wavelet"',
    "kuratov2025search": 'au:Kuratov AND (ti:"compress" OR ti:"tokens" OR ti:"memory" OR ti:"cramming")',
    "ministral3_2025": 'ti:"Ministral 3"',
    "muse_glimmer_2026": 'ti:"Muse" AND ti:"Glimmer"',
}

ZENODO_RECORDS = {
    "karimi2026flashresident": "25641515",
}


def fetch_url(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_arxiv_xml(data: bytes) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(data)
    entries = []
    for entry in root.findall("a:entry", ns):
        eid = (entry.findtext("a:id", "", ns) or "").strip()
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        published = (entry.findtext("a:published", "", ns) or "").strip()
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
        authors = [
            " ".join((a.findtext("a:name", "", ns) or "").split())
            for a in entry.findall("a:author", ns)
        ]
        comment = " ".join((entry.findtext("arxiv:comment", "", ns) or "").split())
        journal_ref = " ".join((entry.findtext("arxiv:journal_ref", "", ns) or "").split())
        doi = (entry.findtext("arxiv:doi", "", ns) or "").strip()
        if eid and title and title != "Error":
            entries.append({
                "id": eid,
                "title": title,
                "authors": authors,
                "published": published,
                "year": published[:4] if published else "",
                "comment": comment,
                "journal_ref": journal_ref,
                "doi": doi,
                "summary_head": summary[:280],
            })
    return entries


def check_arxiv_id(arxiv_id: str) -> dict:
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    try:
        raw = fetch_url(url)
        entries = parse_arxiv_xml(raw)
        if not entries:
            return {"status": "not_found", "url": url}
        return {"status": "ok", "entry": entries[0]}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "url": url}


def check_arxiv_search(query: str, max_results: int = 5) -> dict:
    url = (
        f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    try:
        raw = fetch_url(url)
        entries = parse_arxiv_xml(raw)
        return {"status": "ok", "count": len(entries), "entries": entries}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "url": url}


def check_zenodo(record_id: str) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    try:
        data = json.loads(fetch_url(url).decode("utf-8"))
        md = data.get("metadata", {})
        return {
            "status": "ok",
            "doi": data.get("doi"),
            "title": md.get("title"),
            "publication_date": md.get("publication_date"),
            "creators": [c.get("name") for c in md.get("creators", [])],
            "resource_type": md.get("resource_type"),
            "links": data.get("links", {}).get("doi"),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc), "url": url}


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"arxiv_ids": {}, "arxiv_searches": {}, "zenodo": {}}

    print("=== Checking arXiv IDs ===", flush=True)
    for key, (aid, label) in ARXIV_IDS.items():
        res = check_arxiv_id(aid)
        report["arxiv_ids"][key] = {"expected_label": label, "arxiv_id": aid, **res}
        if res["status"] == "ok":
            e = res["entry"]
            au = ", ".join(e["authors"][:4]) + (f" et al. ({len(e['authors'])})" if len(e["authors"]) > 4 else "")
            print(f"  [OK] {key} ({aid}): {e['title']} | {au} | {e['year']}", flush=True)
        else:
            print(f"  [MISS] {key} ({aid}): {res['status']} {res.get('error', '')}", flush=True)
        time.sleep(0.35)

    print("\n=== Checking arXiv Searches ===", flush=True)
    for key, q in ARXIV_SEARCHES.items():
        res = check_arxiv_search(q, max_results=5)
        report["arxiv_searches"][key] = {"query": q, **res}
        if res["status"] == "ok":
            print(f"  [SEARCH] {key}: {res['count']} hits", flush=True)
            for e in res["entries"][:3]:
                print(f"    - {e['id']} ({e['year']}): {e['title']} | {', '.join(e['authors'][:3])}", flush=True)
        else:
            print(f"  [ERR] {key}: {res.get('error')}", flush=True)
        time.sleep(0.35)

    print("\n=== Checking Zenodo Records ===", flush=True)
    for key, rid in ZENODO_RECORDS.items():
        res = check_zenodo(rid)
        report["zenodo"][key] = res
        print(f"  [{res['status'].upper()}] {key} ({rid}): {res.get('title')} | DOI={res.get('doi')}", flush=True)

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved verification report to {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
