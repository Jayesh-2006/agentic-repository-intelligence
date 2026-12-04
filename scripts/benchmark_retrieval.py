"""Measure cold BM25 setup separately from warm text queries; no model calls."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.indexing.core.index import RepositoryIndex
from src.retrieval.search import search


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repositories',type=Path,default=ROOT/'data/evaluations/repositories.json')
    parser.add_argument('--query',default='configuration inputs outputs')
    parser.add_argument('--samples',type=int,default=30)
    parser.add_argument('--output',type=Path,default=ROOT/'data/evaluations/retrieval-phase1.json')
    args=parser.parse_args()
    if args.samples<1:
        parser.error('--samples must be positive')
    records=json.loads(args.repositories.read_text(encoding='utf-8'))
    results={}
    for name,record in records.items():
        started=perf_counter();index=RepositoryIndex.load(Path(record['snapshot']));load=perf_counter()-started
        started=perf_counter();hits=search(index,args.query);cold=perf_counter()-started
        samples=[]
        for _ in range(args.samples):
            started=perf_counter();search(index,args.query);samples.append(perf_counter()-started)
        results[name]={'revision':record['revision'],'query':args.query,'snapshot_load_seconds':load,
                       'cold_index_seconds':record['cold_index_seconds'],'first_search_seconds':cold,
                       'warm_search_median_seconds':statistics.median(samples),'samples':args.samples,
                       'top_paths':[hit.path for hit in hits[:3]]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
