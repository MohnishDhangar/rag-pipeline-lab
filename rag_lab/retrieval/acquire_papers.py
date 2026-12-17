"""Acquire version-pinned open-access PDFs and record download provenance."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


def acquire(manifest, papers, registry):
    import requests
    from pypdf import PdfReader
    additions=json.loads(Path(manifest).read_text())
    destination=Path(papers)
    destination.mkdir(parents=True,exist_ok=True)
    registry=Path(registry)
    entries=json.loads(registry.read_text())
    by_id={p['short_id']:p for p in entries}
    acquired=[]
    for paper in additions:
        url=paper['pdf_url']
        if urlparse(url).scheme!='https' or urlparse(url).hostname!='arxiv.org':
            raise ValueError('Acquisition currently accepts official HTTPS arXiv PDFs only')
        name=paper['file']
        if Path(name).name!=name or not name.endswith('.pdf'):
            raise ValueError('Expected a PDF basename')
        target=destination/name
        recorded=by_id.get(paper['short_id'])
        if target.exists():
            actual=hashlib.sha256(target.read_bytes()).hexdigest()
            if not recorded or recorded.get('sha256')!=actual or recorded.get('pdf_url')!=url:
                raise FileExistsError(f'Unverified existing download: {target}')
            acquired.append(recorded)
            continue
        if recorded:
            raise ValueError(f'Registry ID already exists: {paper["short_id"]}')
        temp=target.with_suffix('.pdf.part')
        with requests.get(url,stream=True,timeout=(20,180)) as response:
            response.raise_for_status()
            with temp.open('wb') as f:
                for block in response.iter_content(1024*1024):
                    f.write(block)
            final_url=response.url
        with temp.open('rb') as f:
            if f.read(5)!=b'%PDF-':
                raise ValueError(f'Download is not a PDF: {url}')
        pages=len(PdfReader(temp).pages)
        if pages<1:
            raise ValueError(f'Empty PDF: {url}')
        record={**paper,'sha256':hashlib.sha256(temp.read_bytes()).hexdigest(),
                'pdf_pages':pages,'downloaded_at':datetime.now(timezone.utc).isoformat(),
                'download_url':final_url}
        temp.replace(target)
        entries.append(record)
        by_id[paper['short_id']]=record
        temporary=registry.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n')
        os.replace(temporary,registry)
        acquired.append(record)
        print(f"Stored {paper['short_id']}: {pages} pages, {target.stat().st_size} bytes",flush=True)
    return acquired


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--papers',default='data/papers')
    p.add_argument('--registry',default='config/papers.json')
    a=p.parse_args()
    acquire(a.manifest,a.papers,a.registry)


if __name__=='__main__':main()
