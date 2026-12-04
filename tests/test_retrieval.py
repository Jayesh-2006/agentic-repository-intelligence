"""Exercise retrieval against a pinned, offline ItsDangerous snapshot."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.indexing.core.github_importer import GitHubRevision
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.workspace import LocalRepository
from src.retrieval.search import search
from src.retrieval.tools import find_files, find_references, read_excerpt, validate_excerpt


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "itsdangerous-2.2.0"
COMMIT = "096c8d42545d3b68ea21a4f890fb2b2d8979c0bd"
ENCODING = "src/itsdangerous/encoding.py"
URL_SAFE = "src/itsdangerous/url_safe.py"
SERIALIZER = "src/itsdangerous/serializer.py"
TIMED = "src/itsdangerous/timed.py"
DOCS = "docs/url_safe.rst"
LOAD_PAYLOAD = "URLSafeSerializerMixin.load_payload"


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repository = LocalRepository.open(FIXTURE)
        revision = GitHubRevision("pallets/itsdangerous", COMMIT)
        index = RepositoryIndex.build(repository, github=revision)

        project = Path(__file__).resolve().parents[1]
        storage = (project / ".ari").resolve()
        if not storage.is_relative_to(project):
            raise ValueError("Test snapshot storage must stay inside the project.")
        storage.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="retrieval-tests-", dir=storage) as tmp:
            directory = Path(tmp).resolve()
            if directory.parent != storage:
                raise ValueError("Test snapshot directory must stay inside test storage.")
            index.save(directory)
            cls.index = RepositoryIndex.load(directory)

    def test_file_pattern_finds_code_and_documentation(self):
        modules = find_files(self.index, "src/itsdangerous/*.py")
        self.assertIn(ENCODING, modules)
        self.assertIn(URL_SAFE, modules)
        self.assertNotIn(DOCS, modules)
        self.assertIn(DOCS, find_files(self.index, "docs/*.rst"))

    def test_search_finds_code_and_documentation(self):
        code_hits = search(self.index, "base64_decode")
        self.assertTrue(any(
            hit.path == ENCODING and hit.text.startswith("def base64_decode(")
            for hit in code_hits
        ), code_hits)

        phrase = "limited set of characters available"
        doc_hits = search(self.index, phrase, limit=5)
        self.assertTrue(any(hit.path == DOCS and phrase in hit.text for hit in doc_hits), doc_hits)

    def test_candidate_references_cover_declarations_imports_and_calls(self):
        references = find_references(self.index, "base64_decode")
        self.assertIn(ENCODING, {item.path for item in references})
        self.assertIn(URL_SAFE, {item.path for item in references})
        for item in references:
            excerpt = read_excerpt(self.index,item.path,start_offset=item.start_offset,end_offset=item.end_offset)
            self.assertEqual(excerpt.text,"base64_decode")
            validate_excerpt(self.index,excerpt)
        filtered = find_references(self.index,"base64_decode",pattern=URL_SAFE,limit=1)
        self.assertEqual(len(filtered),1)
        self.assertEqual(filtered[0].path,URL_SAFE)

    def test_excerpt_preserves_source_and_commit_pinned_range(self):
        source = (FIXTURE / ENCODING).read_bytes()
        lines = source.decode("utf-8").splitlines(keepends=True)
        excerpt = read_excerpt(self.index, ENCODING, 1, 4)
        self.assertEqual((excerpt.path, excerpt.start_line, excerpt.end_line), (ENCODING, 1, 4))
        self.assertEqual(excerpt.text, "".join(lines[:4]))
        self.assertEqual(excerpt.sha256, hashlib.sha256(source).hexdigest())
        self.assertEqual(excerpt.url, f"https://github.com/pallets/itsdangerous/blob/{COMMIT}/{ENCODING}#L1-L4")

    def test_missing_and_out_of_range_queries(self):
        self.assertEqual(find_files(self.index, "missing/*.py"), [])
        self.assertEqual(find_references(self.index, "nonexistent_retrieval_token"), [])
        self.assertEqual(search(self.index, "nonexistentretrievaltoken"), [])
        with self.assertRaisesRegex(ValueError, "absent from the index"):
            read_excerpt(self.index, "missing.py", 1, 1)
        with self.assertRaisesRegex(ValueError, "past the end"):
            read_excerpt(self.index, ENCODING, 500, 501)
