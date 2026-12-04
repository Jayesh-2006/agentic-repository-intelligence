"""Language-independent ingestion, offsets, snapshot and boundary regressions."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.agent.decision import Decision, ToolArguments
from src.agent.answer import Claim, Draft, _insert_source_quotes
from src.agent.evidence import Evidence
from src.agent.inspect import inspect, ToolResult
from src.agent.run import record_inspection
from src.indexing.core.index import INDEX_VERSION, RepositoryIndex
from src.indexing.core.persistence import (active_index_path, activate_index, list_saved_indices,
                                         save_active_index, snapshot_source)
from src.indexing.core.text import text_chunks, position, line_starts
from src.indexing.core.workspace import LocalRepository
from src.retrieval.search import search
from src.retrieval.tools import find_references, read_excerpt, validate_excerpt


class TextIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'repo'; self.root.mkdir()

    def write(self,path,text):
        target=self.root/path; target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(text.encode('utf-8'))

    def build(self):
        return RepositoryIndex.build(LocalRepository.open(self.root))

    def test_arbitrary_extensions_extensionless_unicode_and_invalid_syntax(self):
        source='नमस्ते café 🐍\r\nnot valid syntax!\n'
        for name in ('module.py','module.cpp','module.java','notes.md','custom.zzz','LICENSE','日本語'):
            self.write(name,source)
        index=self.build()
        self.assertEqual(len(index.files),7)
        for path,file in index.files.items():
            self.assertEqual(file.source,source)
            self.assertFalse(hasattr(file,'symbols'))
            chunk=next(c for c in index.chunks if c.file==path)
            self.assertEqual((chunk.text,chunk.start_offset,chunk.end_offset),(source,0,len(source)))
            excerpt=read_excerpt(index,path,2,2)
            self.assertEqual(excerpt.text,'not valid syntax!\n')
            self.assertEqual(excerpt.start_column,1)

    def test_chunks_are_bounded_exact_and_overlap_without_gaps(self):
        for source in ('word '*3000, 'paragraph\n\n'*1200, 'x'*19000, 'a\r\nb\r'*2000):
            with self.subTest(content=source[:20]):
                chunks=text_chunks('any',source)
                self.assertEqual(chunks[0].start_offset,0)
                self.assertEqual(chunks[-1].end_offset,len(source))
                for chunk in chunks:
                    self.assertLessEqual(len(chunk.text),3000)
                    self.assertEqual(chunk.text,source[chunk.start_offset:chunk.end_offset])
                    self.assertEqual((chunk.start_line,chunk.start_column),position(line_starts(source),chunk.start_offset))
                for first,second in zip(chunks,chunks[1:]):
                    self.assertEqual(first.end_offset-second.start_offset,300)
                    self.assertGreater(second.start_offset,first.start_offset)
        self.assertEqual(text_chunks('empty',' \n\t'*5000),[])

    def test_utf8_bom_and_line_endings_are_not_removed_from_captured_source(self):
        source='\ufefffirst\r\nनमस्ते\n'
        self.write('with-bom',source)
        index=self.build()
        self.assertEqual(index.files['with-bom'].source,source)
        excerpt=read_excerpt(index,'with-bom',2,2)
        self.assertEqual(excerpt.start_offset,len('\ufefffirst\r\n'))
        self.assertEqual(excerpt.text,'नमस्ते\n')

    def test_whitespace_boundaries_and_parameter_validation(self):
        source='a'*1800+'\n\n'+'b'*2400
        self.assertEqual(text_chunks('text',source)[0].end_offset,1802)
        for separator in ('\t', '\u00a0'):
            source='a'*1800+separator+'b'*2400
            self.assertEqual(text_chunks('text',source)[0].end_offset,1801)
        for size,overlap in ((0,0),(1,1),(10,-1),(True,0),(10,False)):
            with self.assertRaises(ValueError):
                text_chunks('x','abc',size=size,overlap=overlap)

    def test_long_single_line_reads_and_search_near_end(self):
        source='{"values":['+'1,'*12000+'"needle_end_λ"]}'
        self.write('data.unusual',source)
        index=self.build()
        hits=search(index,'needle_end_λ')
        self.assertTrue(hits)
        hit=hits[0]
        self.assertIn('needle_end_λ',hit.text)
        self.assertEqual(hit.start_line,1)
        self.assertGreater(hit.start_offset,20000)
        excerpt=read_excerpt(index,hit.path,start_offset=hit.start_offset,end_offset=hit.end_offset)
        self.assertIn('needle_end_λ',excerpt.text)
        self.assertEqual(excerpt.start_column,hit.start_offset+1)
        validate_excerpt(index,excerpt)
        with self.assertRaisesRegex(ValueError,'6000'):
            read_excerpt(index,hit.path,1,1)

    def test_binary_undecodable_oversize_and_protected_files_record_reasons(self):
        self.write('good','plain text')
        for name,data in (('binary',b'a\0b'),('invalid.utf8',b'\xff\xfe'),('control',b'a\x01b'),
                          ('book.pdf',b'%PDF-1.0'),('archive.docx',b'PK\x03\x04'),
                          ('huge.txt',b'a'*(1024*1024+1))):
            (self.root/name).write_bytes(data)
        for name in ('.env','.env.local','secrets.toml','credentials.json','id_rsa','private.pem'):
            self.write(name,'dummy-protected-value')
        self.write('ordinary.txt','-----BEGIN '+'PRIVATE KEY-----\nnot-a-key')
        for name in ('build','node_modules','.git','__pycache__'):
            self.write(name+'/generated','excluded')
        index=self.build()
        self.assertEqual(set(index.files),{'good'})
        self.assertEqual(len(index.skipped),13)
        self.assertTrue(all(index.skipped.values()))
        self.assertIn('Protected',index.skipped['.env'])
        with patch('pathlib.Path.open',side_effect=AssertionError('Protected file must never be opened')):
            with self.assertRaisesRegex(ValueError,'Protected'):
                LocalRepository.open(self.root).read_text('.env')

    def test_read_validation_and_repository_boundary(self):
        self.write('readme','first\r\nsecond\rthird\n')
        index=self.build()
        self.assertEqual(read_excerpt(index,'readme',2,2).text,'second\r')
        self.assertEqual(read_excerpt(index,'readme',3,3).start_offset,14)
        for path in ('../outside','/absolute','a/../readme','C:/private','.git/config','.env','readme:stream'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                LocalRepository.open(self.root).read_text(path)
        for args in ({'start_line':1,'end_line':1,'start_offset':0,'end_offset':3},
                     {'start_offset':0}, {'start_offset':True,'end_offset':3},
                     {'start_offset':-1,'end_offset':1},{'start_offset':0,'end_offset':100},
                     {'start_line':0,'end_line':1},{'start_line':4,'end_line':4}):
            with self.subTest(args=args),self.assertRaises(ValueError):
                read_excerpt(index,'readme',**args)

    def test_references_are_literal_overlapping_and_have_precise_positions(self):
        self.write('source','α\r\naaaa\ncall(f); call(f);')
        index=self.build()
        refs=find_references(index,'aa')
        self.assertEqual([(r.line,r.column) for r in refs],[(2,1),(2,2),(2,3)])
        refs=find_references(index,'call(f)')
        self.assertEqual([r.column for r in refs],[1,10])
        result=inspect(index,Decision(tool='references',arguments=ToolArguments(text='call(f)')))
        self.assertIn('Candidate literal text references',result.summary)
        self.assertIsNone(result.excerpt)

    def test_snapshot_roundtrip_validates_complete_chunks_and_source(self):
        self.write('text','hello world\n'*500)
        original=self.build()
        folder=Path(self.temp.name)/'snapshot'; original.save(folder)
        self.assertEqual({p.name for p in folder.iterdir()},{'files.json','chunks.json'})
        self.assertEqual(json.loads((folder/'files.json').read_text())['version'],INDEX_VERSION)
        self.assertEqual(RepositoryIndex.load(folder),original)
        chunks=json.loads((folder/'chunks.json').read_text())
        chunks.pop()
        (folder/'chunks.json').write_text(json.dumps(chunks))
        with self.assertRaisesRegex(ValueError,'complete captured source'):
            RepositoryIndex.load(folder)

    def test_source_hash_tampering_is_rejected(self):
        self.write('file','original')
        folder=Path(self.temp.name)/'snapshot'; self.build().save(folder)
        data=json.loads((folder/'files.json').read_text());data['files']['file']['source']='modified'
        (folder/'files.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'hash'):
            RepositoryIndex.load(folder)

    def test_existing_snapshots_require_rebuilding_and_remain_unchanged(self):
        self.write('text','hello')
        storage=Path(self.temp.name)/'indices'; old=storage/'old';old.mkdir(parents=True)
        data={'version':4,'root':str(self.root),'identity':str(self.root),'files':{},'github':None}
        for name,content in (('symbols.json',json.dumps(data)),('graph.json','{}'),('chunks.json','[]')):
            (old/name).write_text(content)
        before={p.name:p.read_bytes() for p in old.iterdir()}
        self.assertIn('rebuild required',list_saved_indices(storage)[0][1])
        with self.assertRaisesRegex(ValueError,'Rebuild'):
            RepositoryIndex.load(old)
        self.assertEqual(snapshot_source(old),(self.root,None))
        fresh=save_active_index(self.build(),storage)
        self.assertEqual(active_index_path(storage),fresh)
        self.assertEqual({p.name:p.read_bytes() for p in old.iterdir()},before)
        activate_index(fresh,storage)
        self.assertEqual(RepositoryIndex.load(fresh).files,self.build().files)

    def test_ranker_is_reused_only_within_a_snapshot(self):
        self.write('any','some search words')
        first=self.build(); ranker=first.ranker
        self.assertIs(first.ranker,ranker)
        search(first,'search')
        second=self.build()
        self.assertIsNot(first.ranker,second.ranker)

    def test_independent_excerpts_and_tampered_metadata(self):
        self.write('file','first\nsecond\nthird\n')
        index=self.build()
        first=read_excerpt(index,'file',1,1);second=read_excerpt(index,'file',3,3)
        state={'repository':index.identity,'evidence':[],'observations':[],
               'decision':Decision(tool='read',arguments=ToolArguments(path='file',start_line=1,end_line=1))}
        result=record_inspection(state,ToolResult('captured',excerpts=(first,second)),8,index)
        self.assertEqual(len(result['evidence']),2)
        for changed in ({'text':'forged'},{'start_column':2},{'sha256':'bad'},{'url':'https://example.com'},
                        {'start_offset':1},{'end_line':9}):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                validate_excerpt(index,replace(first,**changed))

    def test_quotes_preserve_partial_lines_and_unicode_separators(self):
        self.write('text', 'uncaptured prefix|captured\u2028words|uncaptured suffix')
        index=self.build()
        excerpt=read_excerpt(index,'text',start_offset=18,end_offset=32)
        evidence=Evidence('E1',index.identity,excerpt)
        claim=Claim(text='[[source:E1:1-1]]\n\nExplanation.',evidence_ids=['E1'])
        result=_insert_source_quotes(Draft(claims=[claim],gaps=[]),[evidence])
        self.assertFalse(result.quote_errors)
        self.assertIn(excerpt.text,result.claims[0].text)
        self.assertNotIn('uncaptured',result.claims[0].text)

    def test_duplicate_source_blocks_are_rendered_once(self):
        self.write('text','exact source\n')
        index=self.build()
        evidence=Evidence('E1',index.identity,read_excerpt(index,'text',1,1))
        claim=Claim(text='[[source:E1:1-1]]\n\nExplained.',evidence_ids=['E1'])
        result=_insert_source_quotes(Draft(claims=[claim,claim],gaps=[]),[evidence])
        self.assertEqual(sum(c.text.count('exact source') for c in result.claims),1)

    def test_status_detects_edits_additions_and_deletions(self):
        self.write('first','original');self.write('second','original')
        index=self.build()
        self.write('first','changed');(self.root/'second').unlink();self.write('added.anything','new')
        status=index.status()
        self.assertEqual(status.modified,['first']);self.assertEqual(status.removed,['second'])
        self.assertEqual(status.added,['added.anything'])


if __name__=='__main__':
    unittest.main()
