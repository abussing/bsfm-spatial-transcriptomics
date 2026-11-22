"""Storage repair compatibility cannot admit a numerical source change."""
import unittest
from unittest.mock import patch
from bsfm.sampler.panel_run import authenticate_execution

class ExecutionTest(unittest.TestCase):
    def test_original_commit_still_requires_exact_clean_repository(self):
        with patch('bsfm.sampler.run.check_repository') as check, patch('subprocess.check_output') as git:
            p=authenticate_execution('experiment.json','a'*40)
            check.assert_called_once_with('experiment.json','a'*40)
            git.assert_not_called()
            self.assertEqual(p['execution_source_commit'],'a'*40)

    def test_storage_only_delta_records_both_commits(self):
        with patch('bsfm.sampler.run.check_repository'), patch('subprocess.check_output',return_value='src/bsfm/sampler/experiment_sessions.py\ndocs/sampler/EXPERIMENT_SESSIONS.md\n'):
            p=authenticate_execution('experiment.json','a'*40,'b'*40)
            self.assertEqual(p['original_source_commit'],'a'*40)
            self.assertEqual(p['execution_source_commit'],'b'*40)
            self.assertEqual(len(p['changed_paths']),2)

    def test_scientific_or_runtime_changes_are_rejected(self):
        for path in ['src/bsfm/sampler/panel_backend.py','src/bsfm/sampler/run_inputs.py','pyproject.toml']:
            with self.subTest(path=path),patch('bsfm.sampler.run.check_repository'),patch('subprocess.check_output',return_value=path+'\n'):
                with self.assertRaisesRegex(ValueError,'scientific/runtime'):
                    authenticate_execution('experiment.json','a'*40,'b'*40)
