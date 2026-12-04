"""Serve the real UI with deterministic answers for browser rendering checks."""

from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agent.answer import Claim, Draft
from src.agent.decision import Decision
from src.agent.grading import ClaimReview, CriterionReview, Review
from src.agent.planning import Plan, PlannedCheck, RequestDescription
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.workspace import LocalRepository

folder = ROOT/'data/evaluations/browser-fixture'
repository = folder/'source'
repository.mkdir(parents=True, exist_ok=True)
(repository/'tiny.py').write_text('def work():\n    return 42\n', encoding='utf-8')
snapshot = folder/'snapshot-v5'
if not snapshot.is_dir():
    RepositoryIndex.build(LocalRepository.open(repository)).save(snapshot)


class BrowserModel:
    metrics = {'calls':0}
    def __init__(self,*args,**kwargs):
        self.question = ''
    def close(self):
        pass
    def generate(self,prompt,schema):
        if schema is Plan:
            self.question = prompt.split('Question:\n',1)[1].split('\nRepository context:',1)[0]
            return Plan(request=RequestDescription(goal=self.question,task='code',depth='detailed',
                        criteria=['Explain return value']),steps=[PlannedCheck(
                        title='Inspect the requested behavior',description='Explain the captured function',
                        paths=['tiny.py'],query='work')])
        if schema is Decision:
            return Decision(tool='draft',completed_step_ids=[1],completion_evidence=['E1'])
        if schema is Draft:
            heading = 'Detailed follow-up' if 'detail' in self.question.lower() else 'Function overview'
            return Draft(claims=[Claim(text=f'## {heading}\n\n[[source:E1:1-2]]\n\n'
                        'Calling `work()` returns the integer `42`. The return statement ends the function '
                        'and passes that value to its caller. This fixture verifies rendering without a provider request.',
                        evidence_ids=['E1'])],gaps=[])
        if schema is Review:
            return Review(claims=[ClaimReview(claim=1,status='supported',explanation='Matches captured source')],
                          criteria=[CriterionReview(criterion=1,status='satisfied',evidence_ids=['E1'],
                                    explanation='Return value and behavior explained')],answered_parts=['Return value'],
                          unanswered_parts=[],missing_evidence=[])
        raise AssertionError(schema)


with patch('src.indexing.core.persistence.active_index_path',return_value=snapshot), \
     patch('src.llm.client.GeminiClient',BrowserModel), \
     patch('src.llm.client.configured_api_key',return_value='offline-test-key'):
    runpy.run_path(str(ROOT/'src/interfaces/streamlit_app.py'),run_name='__main__')
