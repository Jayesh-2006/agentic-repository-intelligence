"""Regression checks for evidence coverage and bounded investigations."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.agent.answer import Claim, Draft, _insert_source_quotes
from src.agent.decision import Decision, ToolArguments
from src.agent.evidence import Evidence
from src.agent.grading import ClaimReview, CriterionReview, Review, grade_answer, reviewed_draft
from src.agent.planning import Plan, PlannedCheck, PlanStep, RequestDescription
from src.agent.run import advance_plan, prepare_history
from src.agent.workflow import investigate
from src.indexing.core.index import RepositoryIndex
from src.indexing.core.workspace import LocalRepository
from src.retrieval.tools import read_excerpt


class AgentQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / '.ari')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root/'late.py').write_text('# introduction\n'*180 + 'def target_function():\n    return 42\n', encoding='utf-8')
        for number in range(65):
            (root/f'a{number:02}.py').write_text(f'value = {number}\n', encoding='utf-8')
        self.index = RepositoryIndex.build(LocalRepository.open(root))
        self.request = RequestDescription(goal='Explain target_function', task='code', depth='detailed',
                                          criteria=['Explain the return value'])
        self.evidence = Evidence('E1', self.index.identity, read_excerpt(self.index, 'late.py',181,182))

    def test_file_presence_does_not_complete_a_step(self):
        state = {'plan':[PlanStep(1,'Explain code',paths=('late.py',))], 'observations':[], 'evidence':[self.evidence]}
        result = advance_plan(state,Decision(tool='draft',completed_step_ids=[1]))
        self.assertEqual(result[0].status,'pending')
        result = advance_plan(state,Decision(tool='draft',completed_step_ids=[1],completion_evidence=['E1']))
        self.assertEqual(result[0].evidence_ids,('E1',))

    def test_quotes_are_exact_and_not_nested(self):
        for fence in ('```','````','~~~'):
            draft = Draft(claims=[Claim(text=f'## Code\n\n{fence}python\n[[source:E1:181-182]]\n{fence}\n\nReturns 42.', evidence_ids=['E1'])],gaps=[])
            result = _insert_source_quotes(draft,[self.evidence])
            self.assertFalse(result.quote_errors)
            self.assertEqual(result.claims[0].text.count('```'),2)
            self.assertIn(self.evidence.excerpt.text.strip(),result.claims[0].text)

    def test_invalid_quotes_cannot_leak_markers(self):
        draft=Draft(claims=[Claim(text='Explanation.\n[[source:E1:1-200]]', evidence_ids=['E1'])],gaps=[])
        result=_insert_source_quotes(draft,[self.evidence])
        self.assertTrue(result.quote_errors)
        self.assertNotIn('[[source:',result.claims[0].text)

    def test_malformed_and_unclosed_markers_are_removed(self):
        for marker in ('[[source:E1:181-x]]','[[source:E1:181-182]','[[source:E1:181-182'):
            draft=Draft(claims=[Claim(text='Explanation.\n'+marker,evidence_ids=['E1'])],gaps=[])
            result=_insert_source_quotes(draft,[self.evidence])
            self.assertTrue(result.quote_errors)
            self.assertNotIn('[[source:',result.claims[0].text)

    def test_github_rebuild_rejects_modified_source_links(self):
        from src.indexing.core.github_importer import GitHubRevision
        from src.indexing.core.persistence import snapshot_source
        repository = LocalRepository.open(self.index.root)
        index = RepositoryIndex.build(repository,github=GitHubRevision('example/public','a'*40))
        with TemporaryDirectory(dir=self.index.root.parent) as storage:
            snapshot=Path(storage)/'snapshot'; index.save(snapshot)
            self.assertEqual(snapshot_source(snapshot)[0],index.root)
            (index.root/'late.py').write_text('changed\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'source changed'):
                snapshot_source(snapshot)

    def test_quotes_use_the_same_format_for_arbitrary_extensions(self):
        from src.indexing.core.index import _index_file
        index=replace(self.index,files={'worker.h':_index_file('worker.h','class Worker { public: void run() {} };\n')})
        evidence=Evidence('E1',index.identity,read_excerpt(index,'worker.h',1,1))
        draft=Draft(claims=[Claim(text='[[source:E1:1-1]]',evidence_ids=['E1'])],gaps=[])
        self.assertIn('```text',_insert_source_quotes(draft,[evidence]).claims[0].text)

    def test_missing_criterion_review_is_not_success(self):
        class Model:
            def generate(inner,prompt,schema):
                return Review(claims=[ClaimReview(claim=1,status='supported',explanation='Fact is true')],
                              answered_parts=['Return value'],unanswered_parts=[],missing_evidence=[])
        draft=Draft(claims=[Claim(text='Returns 42.',evidence_ids=['E1'])],gaps=[])
        review=grade_answer(Model(),'Explain the function',draft,[self.evidence],self.index,request=self.request)
        self.assertTrue(review.revision_needed)
        self.assertEqual(review.criteria[0].status,'unanswered')
        self.assertTrue(reviewed_draft(draft,review).gaps)

    def test_history_revalidates_sources_and_repository(self):
        turn={'question':'Old question','repository':self.index.identity,'answer':'Earlier answer','evidence':[self.evidence]}
        context,evidence=prepare_history(self.index,[turn])
        self.assertEqual(context[0]['question'],'Old question')
        self.assertEqual(evidence,[self.evidence])
        turn['evidence']=[replace(self.evidence,excerpt=replace(self.evidence.excerpt,text='changed'))]
        self.assertEqual(prepare_history(self.index,[turn])[1],[])
        turn['repository']='another repository'
        self.assertEqual(prepare_history(self.index,[turn]),([],[]))

    def test_late_file_range_and_single_revision(self):
        owner=self
        class Model:
            drafts=0
            reviews=0
            def generate(inner,prompt,schema):
                if schema is Plan:
                    return Plan(request=owner.request,steps=[PlannedCheck(title='Read target',description='Explain the returned value',paths=['late.py'],query='target_function')])
                if schema is Decision:
                    return Decision(tool='draft',completed_step_ids=[1],completion_evidence=['E1'])
                if schema is Draft:
                    inner.drafts+=1
                    return Draft(claims=[Claim(text='## Result\n\n[[source:E1:181-182]]\n\nThe function returns the integer 42 to its caller.',evidence_ids=['E1'])],gaps=[])
                if schema is Review:
                    inner.reviews+=1
                    return Review(claims=[ClaimReview(claim=1,status='supported',explanation='Exact source')],answered_parts=[],unanswered_parts=[],missing_evidence=[],
                                  criteria=[CriterionReview(criterion=1,status='partial' if inner.reviews==1 else 'satisfied',evidence_ids=['E1'],explanation='Develop the return-value explanation')])
                raise AssertionError(schema)
        model=Model()
        run={}
        for event in investigate(self.index,model,'Explain target_function in detail'):
            run.update(event.update)
        self.assertEqual(len(run['observations']),1)
        self.assertIn('target_function',run['evidence'][0].excerpt.text)
        self.assertGreaterEqual(run['evidence'][0].excerpt.end_line,182)
        self.assertIsNotNone(run['observations'][0].decision.arguments.start_offset)
        self.assertEqual(model.drafts,2)
        self.assertEqual(model.reviews,2)
        self.assertFalse(run['draft'].gaps)

    def test_exhausted_budget_reports_unmet_criteria_and_stops_after_two_reviews(self):
        owner = self
        class Model:
            reviews = 0
            def generate(inner,prompt,schema):
                if schema is Plan:
                    return Plan(request=owner.request, steps=[PlannedCheck(
                        title='Check target',description='Explain target',paths=['late.py'],query='target_function')])
                if schema is Decision:
                    return Decision(tool='files',step_id=1,arguments=ToolArguments(pattern='*.py'))
                if schema is Draft:
                    return Draft(claims=[Claim(text='Returns 42.',evidence_ids=['E1'])],gaps=[])
                if schema is Review:
                    inner.reviews += 1
                    return Review(claims=[ClaimReview(claim=1,status='supported',explanation='True but shallow')],
                                  answered_parts=[],unanswered_parts=['Explain the return value'],
                                  missing_evidence=['Inspect more context'],criteria=[CriterionReview(
                                      criterion=1,status='partial',evidence_ids=['E1'],explanation='Still incomplete')])
                raise AssertionError(schema)
        model, run = Model(), {}
        for event in investigate(self.index,model,'Explain the return value in detail'):
            run.update(event.update)
        self.assertEqual(len(run['observations']),8)
        self.assertEqual(model.reviews,2)
        self.assertIn('tool-call limit',run['answer'])
        self.assertIn('Explain the return value',run['answer'])

    def test_review_provider_failure_preserves_draft_and_names_provider_error(self):
        from src.llm.client import ModelError
        owner = self
        class Model:
            def generate(inner,prompt,schema):
                if schema is Plan:
                    return Plan(request=owner.request,steps=[PlannedCheck(
                        title='Inspect',description='Explain target',paths=['late.py'],query='target_function')])
                if schema is Decision:
                    return Decision(tool='draft')
                if schema is Draft:
                    return Draft(claims=[Claim(text='The function returns 42.',evidence_ids=['E1'])],gaps=[])
                raise ModelError('Gemini request failed (HTTP 503).')
        run={}
        for event in investigate(self.index,Model(),'Explain target_function'):
            run.update(event.update)
        self.assertIn('returns 42',run['answer'])
        self.assertIn('HTTP 503',run['answer'])


if __name__=='__main__':
    unittest.main()
