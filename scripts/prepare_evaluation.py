"""Prepare format-5 evaluation snapshots without modifying the active repository."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.persistence import list_saved_indices, snapshot_source
from src.indexing.core.workspace import LocalRepository


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',action='append',default=[],metavar='NAME=PATH',
                        help='Existing source snapshot to rebuild; repeat for multiple repositories')
    parser.add_argument('--output',type=Path,default=ROOT/'data/evaluations/repositories.json')
    args=parser.parse_args()
    sources=[]
    for value in args.snapshot:
        if '=' not in value:
            parser.error('--snapshot requires NAME=PATH')
        name,path=value.split('=',1)
        if not name or name in {item[0] for item in sources}:
            parser.error('Evaluation names must be nonempty and unique')
        sources.append((name,Path(path)))
    if not sources:
        seen=set()
        for path,_ in list_saved_indices(ROOT/'data/indices'):
            root,revision=snapshot_source(path)
            identity=revision.identity if revision else str(root)
            if identity not in seen:
                name={'vqa-multimodal-system':'vqa','bplustree_c':'bptree','tinyxml2':'tinyxml2'}.get(root.name.lower(),root.name)
                if revision:
                    name={'vqa-multimodal-system':'vqa','bplustree_c':'bptree','tinyxml2':'tinyxml2'}.get(revision.slug.split('/')[-1],name)
                sources.append((name,path));seen.add(identity)
    records={}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    storage=args.output.parent/'snapshots';storage.mkdir(exist_ok=True)
    from tempfile import mkdtemp
    for name,baseline in sources:
        root,revision=snapshot_source(baseline)
        # Captured GitHub sources are reused only if every eligible file still
        # matches the old capture. Use a fresh pinned import to include new files.
        if revision:
            from src.indexing.core.github_importer import import_github_repo
            root=import_github_repo(revision.slug,repos_dir=args.output.parent/'repos',ref=revision.commit).root
        started=perf_counter()
        index=RepositoryIndex.build(LocalRepository.open(root),github=revision)
        cold=perf_counter()-started
        directory=Path(mkdtemp(prefix='text-',dir=storage));index.save(directory)
        records[name]={'baseline_snapshot':str(baseline.resolve()),'snapshot':str(directory),
                       'revision':revision.commit if revision else None,'root':str(root),
                       'identity':index.identity,'cold_index_seconds':cold,
                       'files':len(index.files),'chunks':len(index.chunks),'skipped':len(index.skipped),
                       'source_fingerprint':hashlib.sha256(json.dumps(
                           {p:f.sha256 for p,f in sorted(index.files.items())},sort_keys=True).encode()).hexdigest()}
        print(name,len(index.files),'files',len(index.chunks),'chunks',flush=True)
    args.output.write_text(json.dumps(records,indent=2),encoding='utf-8')
    if not records:
        print('No source snapshots found; import a repository first.')


if __name__=='__main__':
    main()
