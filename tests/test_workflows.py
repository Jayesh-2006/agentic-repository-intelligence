"""Pinned import and CLI integration checks without external network or Gemini."""
from contextlib import redirect_stdout, redirect_stderr
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.indexing.core.github_importer import GitHubImportError, GitHubRevision, import_github_repo
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.persistence import active_index_path
from src.indexing.core.workspace import LocalRepository
from src.interfaces.cli import main
from src.retrieval.tools import read_excerpt


class WorkflowTests(unittest.TestCase):
    def archive(self):
        archive=BytesIO()
        with ZipFile(archive,'w') as output:
            output.writestr('repository/LICENSE','Public fixture\n')
            output.writestr('repository/module.custom','α = 42\n')
        archive.seek(0)
        return archive

    def test_full_commit_import_skips_metadata_api_and_roundtrips(self):
        with TemporaryDirectory() as temp:
            with patch('src.indexing.core.github_importer._request',return_value=self.archive()) as request, \
                 patch('src.indexing.core.github_importer._resolve_revision',side_effect=AssertionError('No metadata request')):
                imported=import_github_repo('Owner/Repo',ref='a'*40,repos_dir=Path(temp))
            self.assertEqual(request.call_count,1)
            self.assertIn('/zip/'+'a'*40,request.call_args.args[0])
            index=RepositoryIndex.build(LocalRepository.open(imported.root),github=imported.revision)
            snapshot=Path(temp)/'index';index.save(snapshot)
            reopened=RepositoryIndex.load(snapshot)
            excerpt=read_excerpt(reopened,'module.custom',1,1)
            self.assertEqual(excerpt.text,'α = 42\n')
            self.assertEqual(excerpt.url,'https://github.com/owner/repo/blob/'+'a'*40+'/module.custom#L1')

    def test_branch_import_resolves_and_pins_revision(self):
        with TemporaryDirectory() as temp:
            metadata=BytesIO(json.dumps({'sha':'b'*40}).encode())
            with patch('src.indexing.core.github_importer._request',side_effect=[metadata,self.archive()]) as request:
                imported=import_github_repo('owner/repo',ref='main',repos_dir=Path(temp))
            self.assertEqual(imported.revision.commit,'b'*40)
            self.assertIn('/commits/main',request.call_args_list[0].args[0])
            self.assertIn('/zip/'+'b'*40,request.call_args_list[1].args[0])

    def test_unsafe_import_paths_are_rejected(self):
        archive=BytesIO()
        with ZipFile(archive,'w') as output:
            output.writestr('repository/../outside','unsafe')
        archive.seek(0)
        with TemporaryDirectory() as temp:
            with patch('src.indexing.core.github_importer._request',return_value=archive):
                with self.assertRaises(GitHubImportError):
                    import_github_repo('owner/repo',ref='a'*40,repos_dir=Path(temp))
            self.assertFalse(list(Path(temp).iterdir()))

    def test_cli_index_search_references_reads_and_reopening(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)/'repo';root.mkdir()
            (root/'README').write_text('Start here\nUsage commands\n',encoding='utf-8')
            (root/'custom').write_text('x'*7000+' target_token',encoding='utf-8')
            storage=Path(temp)/'indices'
            output=StringIO()
            with patch('src.interfaces.cli.INDEX_DIR',storage),redirect_stdout(output),redirect_stderr(output):
                for arguments in (['index',str(root)],['files'],['search','Usage'],
                                  ['references','target_token'],['read','README','2'],
                                  ['read','custom','--start-offset','6998','--end-offset','7013'],['status']):
                    self.assertEqual(main(arguments),0,output.getvalue())
                self.assertEqual(main(['read','custom','1']),1)
                self.assertEqual(main(['read','../outside','1']),1)
            self.assertIn('Candidate literal text references',output.getvalue())
            self.assertIn('target_token',output.getvalue())
            self.assertIn('Snapshot matches',output.getvalue())
            self.assertEqual(len(RepositoryIndex.load(active_index_path(storage)).files),2)


if __name__=='__main__':
    unittest.main()
