"""Evaluate fixed questions against text snapshots; --live enables Gemini requests."""
import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def json_value(value):
    if hasattr(value,'model_dump'):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value,Path):
        return str(value)
    raise TypeError(type(value).__name__)


def visible_source(prompt,schema):
    """Count actual excerpt characters in the known prompt packets, excluding JSON escapes."""
    if schema.__name__=='Draft':
        packet=json.loads(prompt.split('Captured source excerpts (JSON):\n',1)[1].split('\n\nPrevious evidence review:',1)[0])
        return sum(len(re.sub(r'(?m)^\d+\| ','',item['numbered_text'])) for item in packet)
    if schema.__name__=='Decision':
        packet=json.loads(prompt.split('Investigation data:\n',1)[1])
        return sum(len(item['text']) for item in packet['investigation']['evidence'])
    if schema.__name__=='Review':
        packet=json.loads(prompt.rsplit('\n\n',1)[1])
        return sum(len(item['text']) for item in packet['excerpts'])
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repositories',type=Path,default=ROOT/'data/evaluations/repositories.json')
    parser.add_argument('--questions',type=Path,default=ROOT/'scripts/evaluation_questions.json')
    parser.add_argument('--output',type=Path,default=ROOT/'data/evaluations/runs/phase1')
    parser.add_argument('--only',nargs='*')
    parser.add_argument('--model')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    questions=json.loads(args.questions.read_text(encoding='utf-8'))
    repositories=json.loads(args.repositories.read_text(encoding='utf-8')) if args.repositories.exists() else {}
    if args.only:
        questions=[q for q in questions if q['id'] in args.only]
    if not args.live:
        for item in questions:
            print(item['id'], 'ready' if item['repo'] in repositories else 'repository not prepared')
        return
    from src.indexing.core.index import RepositoryIndex
    from src.agent.workflow import investigate
    from src.llm.client import GeminiClient, ModelError
    from src.retrieval.tools import validate_excerpt
    indices,states={},{}
    args.output.mkdir(parents=True,exist_ok=True)

    class MeasuredModel:
        def __init__(self):
            self.client=GeminiClient(args.model)
            self.prompts=[]
        def generate(self,prompt,schema):
            self.prompts.append({'schema':schema.__name__,'prompt_chars':len(prompt),
                                 'source_chars':visible_source(prompt,schema)})
            return self.client.generate(prompt,schema)

    for question in questions:
        identifier=question['id']; repository=question['repo']
        if repository not in repositories:
            print(identifier,'skipped: repository not prepared',flush=True)
            continue
        output=args.output/(identifier+'.json')
        if output.exists() and not args.force:
            print(identifier,'already recorded; use --force to rerun',flush=True)
            continue
        if repository not in indices:
            started=perf_counter()
            index=RepositoryIndex.load(Path(repositories[repository]['snapshot']))
            indices[repository]=(index,perf_counter()-started)
        index,load=indices[repository]
        history=[states[question['after']]] if question.get('after') in states else []
        if question.get('after') and not history:
            print(identifier,'skipped: preceding turn must be run in this invocation',flush=True)
            continue
        run={'question':question['question'],'repository':index.identity};error=None;provider_error=None
        model=MeasuredModel();started=perf_counter()
        try:
            for event in investigate(index,model,question['question'],history=history):
                run.update(event.update)
        except (ValueError,OSError) as exc:
            error=str(exc)
            if isinstance(exc,ModelError):
                provider_error=error
        finally:
            model.client.close()
        elapsed=perf_counter()-started
        evidence=run.get('evidence',[]);valid=True
        for item in evidence:
            try:
                validate_excerpt(index,item.excerpt)
                valid &= item.repository==index.identity
            except ValueError:
                valid=False
        ids={item.id for item in evidence};draft=run.get('draft')
        references=bool(draft) and all(c.evidence_ids and set(c.evidence_ids)<=ids for c in draft.claims)
        provider=provider_error or (run.get('stop_reason') if 'Gemini' in str(run.get('stop_reason')) else None)
        result={'id':identifier,'revision':repositories[repository]['revision'],
                'source_fingerprint':repositories[repository]['source_fingerprint'],
                'model':model.client.model,'error':error,'provider_failure':provider,'run':run,
                'metrics':{**model.client.metrics,'wall_seconds':elapsed,'snapshot_load_seconds':load,
                           'tool_calls':len(run.get('observations',[])),
                           'discovery_calls':sum(o.decision.tool in {'files','search','references'} for o in run.get('observations',[])),
                           'captured_source_chars':sum(len(e.excerpt.text) for e in evidence),
                           'model_visible_source_chars':sum(p['source_chars'] for p in model.prompts),
                           'prompt_chars_total':sum(p['prompt_chars'] for p in model.prompts),
                           'requests':model.prompts,'citation_integrity':valid and references},
                'assessment':{'status':'unverified_provider_failure' if provider else 'needs_manual_review',
                              'checks':question['checks'],'correctness':None,'coverage':None,
                              'actionability':None,'unsupported_claims':None}}
        output.write_text(json.dumps(result,default=json_value,ensure_ascii=False,indent=2),encoding='utf-8')
        states[identifier]=run
        print(identifier,'recorded',error or 'review required',flush=True)


if __name__=='__main__':
    main()
