"""VM-runnable orchestration regressions; no model training or frozen inputs."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_retraining.workflow import REPORTS, run_plan


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / 'work/full_retraining'

    def command(self, name, code=0, override=None, raw=None, stale=False):
        if name == 'figures':
            return ['-c', "from pathlib import Path;Path('figure_was_generated').touch()"]
        relative, passed, difference = REPORTS[name]
        data = dict(status=passed if code == 0 else difference)
        if name == 'compare_published':
            data.update(relative_tolerance=1e-6, absolute_tolerance=1e-11,
                        comparison_only=True, reference_outputs_used_as_training_inputs=False,
                        csv=[{'status': 'PASS' if code == 0 else 'DIFFERENCES'}],
                        diagnostic=[{'status': 'PASS'}], sensitivity=[{'within_tolerance': True}])
        elif name == 'review_publication':
            data.update(strict_numeric_tolerances_changed=False, production_results_modified=False,
                        strict_numeric_comparison_status=REPORTS['compare_published'][1 if code == 0 else 2],
                        tables=[1], figures=[1], paired=[1], rankings=[1])
        else:
            data.update(counts={'regenerated_experimental_pdfs': 7}, checked_files=[1],
                        numerical_comparison_status=REPORTS['compare_published'][1 if code == 0 else 2],
                        strict_numerical_comparison_pass=code == 0,
                        frozen_reference_results_used_only_for_comparison=True)
        data.update(override or {})
        script = ('import json,time;from pathlib import Path;'
                  f'p=Path({str(self.out / relative)!r});p.parent.mkdir(parents=True,exist_ok=True);'
                  f'd={data!r};d["time"]={0 if stale else "time.time()"};'
                  + (f'p.write_text({raw!r});' if raw is not None else 'p.write_text(json.dumps(d));')
                  + f'raise SystemExit({code})')
        return ['-c', script]

    def plan(self, code=0):
        return [(name, [self.command(name, code)], True) for name in
                ('compare_published', 'figures', 'review_publication', 'audit_complete')]

    def run_plan(self, plan, **kwargs):
        return run_plan(self.root, self.out, plan, os.environ.copy(), ['0'], 1,
                        {'source': 'fixed'}, poll_seconds=.01, **kwargs)

    def summary(self):
        return json.loads((self.out / 'workflow_summary.json').read_text())

    def test_differences_finish_figures_and_audit_but_exit_two(self):
        self.assertEqual(self.run_plan(self.plan(2)), 2)
        self.assertTrue((self.root / 'figure_was_generated').exists())
        summary = self.summary()
        self.assertTrue(summary['execution_complete'])
        self.assertFalse(summary['strict_numeric_comparison_pass'])
        self.assertFalse(summary['publication_review_pass'])
        self.assertEqual(summary['status'], 'COMPLETED_WITH_DIFFERENCES')
        self.assertEqual(len(summary['difference_stages']), 3)

    def test_all_pass_exits_zero(self):
        self.assertEqual(self.run_plan(self.plan()), 0)
        self.assertEqual(self.summary()['status'], 'COMPLETED_PASS')
        self.assertTrue(self.summary()['strict_numeric_comparison_pass'])

    def test_non_audit_exit_two_stops(self):
        plan = [('training', [['-c', 'raise SystemExit(2)']], True)] + self.plan()
        self.assertEqual(self.run_plan(plan), 1)
        self.assertFalse((self.root / 'figure_was_generated').exists())
        self.assertEqual(self.summary()['failed_stage'], 'training')

    def test_crash_missing_report_stops(self):
        plan = self.plan(2)
        plan[0] = ('compare_published', [['-c', 'raise SystemExit(2)']], True)
        self.assertEqual(self.run_plan(plan), 1)
        self.assertFalse((self.root / 'figure_was_generated').exists())

    def test_stale_report_stops(self):
        plan = self.plan(2)
        plan[0] = ('compare_published', [self.command('compare_published', 2, stale=True)], True)
        self.assertEqual(self.run_plan(plan), 1)
        self.assertFalse(self.summary()['execution_complete'])

    def test_malformed_report_stops(self):
        plan = self.plan(2)
        plan[0] = ('compare_published', [self.command('compare_published', 2, raw='{bad')], True)
        self.assertEqual(self.run_plan(plan), 1)

    def test_contradictory_status_stops(self):
        plan = self.plan(2)
        plan[0] = ('compare_published', [self.command('compare_published', 2,
                   override={'status': REPORTS['compare_published'][1]})], True)
        self.assertEqual(self.run_plan(plan), 1)

    def test_tolerance_change_stops(self):
        plan = self.plan(2)
        plan[0] = ('compare_published', [self.command('compare_published', 2,
                   override={'relative_tolerance': .05})], True)
        self.assertEqual(self.run_plan(plan), 1)

    def test_coverage_failure_is_not_numeric_difference(self):
        plan = self.plan(2)
        plan[-1] = ('audit_complete', [self.command('audit_complete', 2,
                    override={'counts': {'regenerated_experimental_pdfs': 6}})], True)
        self.assertEqual(self.run_plan(plan), 1)
        self.assertEqual(self.summary()['failed_stage'], 'audit_complete')

    def test_resume_retains_difference_exit(self):
        plan = self.plan(2)
        self.assertEqual(self.run_plan(plan), 2)
        self.assertEqual(self.run_plan(plan, resume=True), 2)
        self.assertTrue(all(row['resumed'] for row in self.summary()['stages']))
        self.assertFalse(self.summary()['clean_start'])

    def test_resume_rejects_changed_report(self):
        plan = self.plan(2)
        self.run_plan(plan)
        path = self.out / REPORTS['compare_published'][0]
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'report changed'):
            self.run_plan(plan, resume=True)

    def test_resume_rejects_changed_source_context(self):
        self.run_plan(self.plan())
        with self.assertRaisesRegex(ValueError, 'identical source'):
            run_plan(self.root, self.out, self.plan(), os.environ.copy(), ['0'], 1,
                     {'source': 'changed'}, resume=True, poll_seconds=.01)

    def test_selected_stage_does_not_claim_full_workflow(self):
        self.assertEqual(self.run_plan([self.plan(2)[0]], full_workflow=False), 2)
        self.assertFalse((self.out / 'workflow_summary.json').exists())
        summary = json.loads((self.out / 'selected_stage_summary.json').read_text())
        self.assertFalse(summary['execution_complete'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
