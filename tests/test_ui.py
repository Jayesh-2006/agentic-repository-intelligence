"""Two-turn Streamlit regression checks without model/network access."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.agent.answer import Claim, Draft
from src.agent.decision import Decision
from src.agent.grading import ClaimReview, CriterionReview, Review
from src.agent.planning import Plan, PlannedCheck, RequestDescription
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.workspace import LocalRepository


class UIModel:
    prompts=[]
    metrics={}
    def __init__(self,*args,**kwargs):
        pass
    def close(self):
        pass
    def generate(self,prompt,schema):
        self.prompts.append(prompt)
        if schema is Plan and 'Trigger provider failure' in prompt:
            from src.llm.client import ModelError
            raise ModelError('Gemini request failed (HTTP 503).')
        if schema is Plan:
            return Plan(request=RequestDescription(goal='Explain work',task='code',criteria=['Explain the return value']),
                        steps=[PlannedCheck(title='Inspect work',description='Explain work',paths=['tiny.py'],query='work')])
        if schema is Decision:
            return Decision(tool='draft',completed_step_ids=[1],completion_evidence=['E1'])
        if schema is Draft:
            return Draft(claims=[Claim(text='## Work\n\n```python\n[[source:E1:1-2]]\n```\n\nThe function returns 42.',evidence_ids=['E1'])],gaps=[])
        if schema is Review:
            return Review(claims=[ClaimReview(claim=1,status='supported',explanation='Matches source')],answered_parts=['Return'],unanswered_parts=[],missing_evidence=[],
                          criteria=[CriterionReview(criterion=1,status='satisfied',evidence_ids=['E1'],explanation='Explained')])
        raise AssertionError(schema)


class UITests(unittest.TestCase):
    def test_text_controls_and_long_line_explorer(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(dir=root/'.ari') as folder:
            repo = Path(folder)/'repo'; repo.mkdir()
            source = 'hello Unicode नमस्ते ' + 'x'*7000
            (repo/'custom.extension').write_text(source,encoding='utf-8')
            snapshot = Path(folder)/'snapshot'
            RepositoryIndex.build(LocalRepository.open(repo)).save(snapshot)
            with patch('src.indexing.core.persistence.active_index_path',return_value=snapshot), \
                 patch('src.llm.client.configured_api_key',return_value=''):
                app=AppTest.from_file(str(root/'src/interfaces/streamlit_app.py')).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual({item.label for item in app.metric},
                                 {'Text files','Search chunks','Captured characters'})
                self.assertFalse(any('clangd' in item.label.lower() for item in app.text_input))
                app.segmented_control[0].set_value('Explore repository').run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.radio[0].value,'Characters')
                self.assertEqual(app.code[0].value,source[:3000])
                app.number_input[0].set_value(6500).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.code[0].value,source[6500:])
                self.assertFalse(any(item.label=='Symbol' for item in app.selectbox))

    def test_two_turns_keep_history_and_compact_citations(self):
        root=Path(__file__).resolve().parents[1]
        with TemporaryDirectory(dir=root/'.ari') as folder:
            repo=Path(folder)/'repo'; repo.mkdir()
            (repo/'tiny.py').write_text('def work():\n    return 42\n',encoding='utf-8')
            snapshot=Path(folder)/'snapshot'
            RepositoryIndex.build(LocalRepository.open(repo)).save(snapshot)
            UIModel.prompts=[]
            with patch('src.indexing.core.persistence.active_index_path',return_value=snapshot), \
                 patch('src.llm.client.GeminiClient',UIModel), \
                 patch('src.llm.client.configured_api_key',return_value='offline-test-key'):
                app=AppTest.from_file(str(root/'src/interfaces/streamlit_app.py')).run(timeout=30)
                self.assertFalse(app.exception)
                app.chat_input[0].set_value('Explain work').run(timeout=30)
                self.assertFalse(app.exception)
                app.chat_input[0].set_value('Explain that return in detail').run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state['ari_runs']),2)
                self.assertIn('Explain work',UIModel.prompts[-3])
                messages=[item.value for item in app.markdown]
                self.assertEqual(sum('## Work' in message for message in messages),2)
                self.assertTrue(any(r'[\[1\]](' in message for message in messages))
                self.assertFalse(any('[[source:' in message for message in messages))
                self.assertFalse(any('[tiny.py:' in message for message in messages))
                self.assertFalse(app.status)
                app.chat_input[0].set_value('Trigger provider failure').run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state['ari_runs']),3)
                self.assertEqual(sum('## Work' in item.value for item in app.markdown),2)
                self.assertTrue(any('HTTP 503' in item.value for item in app.error))


if __name__=='__main__':
    unittest.main()
