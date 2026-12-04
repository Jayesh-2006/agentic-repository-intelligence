"""Summarize measured runs, retaining explicit unreviewed quality assessments."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'data/evaluations/runs/phase1')
    parser.add_argument('--output',type=Path,default=ROOT/'data/evaluations/summary-phase1.json')
    args=parser.parse_args()
    rows=[]
    for path in sorted(args.runs.glob('*.json')):
        result=json.loads(path.read_text(encoding='utf-8'))
        rows.append({key:result.get(key) for key in ('id','revision','model','error','provider_failure','metrics','assessment')})
    summary={'attempted':len(rows),'provider_failures':sum(bool(r['provider_failure']) for r in rows),
             'questions':rows,'limitations':[
                 'Model review is not independent proof of correctness or coverage.',
                 'Unreviewed answers and provider failures are unscored.',
                 'No general speed or quality advantage is inferred from these runs.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
