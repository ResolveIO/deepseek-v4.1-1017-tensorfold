"""Service-free regression checks; no models, downloads or GPU allocations."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


launch = module('launch')
setup = module('setup')


class RecipeTests(unittest.TestCase):
    def config(self):
        c = json.loads((ROOT / 'config/pair.example.json').read_text())
        for r, n in enumerate(c['nodes']):
            n.update(interface=f'cx7-r{r}', hca=f'roce-r{r}')
        return c

    def test_own_node_interfaces_and_rank_boundaries(self):
        c = self.config()
        a = launch.command(c, 0, '')
        b = launch.command(c, 1, '')
        self.assertIn('NCCL_IB_HCA=roce-r0', a)
        self.assertIn('NCCL_IB_HCA=roce-r1', b)
        self.assertIn('--host', a)
        self.assertNotIn('--host', b)
        self.assertIn('/srv/deepseek-1017/engram-r1:/engram:ro', b)
        self.assertIn('--pull=never', a)

    def test_overrides_remove_pruning_and_approximate_prefill(self):
        text = 'TF_DSV41_EXPERT_TOPP=0.85\nTF_DSV41_EXPERT_MIN_K=3\nTF_DSV41_EXPERT_RENORM=kept\nTF_DSV41_PREFILL=replay\nTF_DSV41_MHC_FN=bf16\nTF_DSV41_PF_DENSE_TABLE=/absent\n'
        e = launch.runtime_env(text, 0, self.config())
        self.assertNotIn('TF_DSV41_EXPERT_TOPP', e)
        self.assertNotIn('TF_DSV41_EXPERT_MIN_K', e)
        self.assertNotIn('TF_DSV41_EXPERT_RENORM', e)
        self.assertNotIn('TF_DSV41_PF_DENSE_TABLE', e)
        self.assertEqual(e['TF_DSV41_PREFILL'], 'full')
        self.assertEqual(e['TF_DSV41_MHC_FN'], 'fp32')
        self.assertEqual(e['TF_DSV41_POOL_TOKENS'], '1048576')
        self.assertEqual(e['HF_HUB_OFFLINE'], '1')
        self.assertEqual(e['TF_DSV41_IMAGES'], 'native')

    def test_no_shell_evaluation(self):
        text = 'TF_DSV41_TEST="$(touch /tmp/should-not-exist)"\nOTHER=secret\n'
        e = launch.runtime_env(text, 0, self.config())
        self.assertEqual(e['TF_DSV41_TEST'], '$(touch /tmp/should-not-exist)')
        self.assertNotIn('OTHER', e)

    def test_invalid_config_rejected(self):
        c = self.config()
        for key, bad in [('parallel', 0), ('pool_tokens', True), ('context', -1)]:
            d = copy.deepcopy(c)
            d[key] = bad
            with self.assertRaises(ValueError):
                launch.command(d, 0, '')
        c['nodes'][0]['interface'] = 'REPLACE_WITH_REAL_INTERFACE'
        with self.assertRaises(ValueError):
            launch.command(c, 0, '')

    def test_cached_source_overlay_is_explicit_and_readonly(self):
        c = self.config()
        c['nodes'][0]['engine_source'] = '/existing/qualified/src'
        cmd = launch.command(c, 0, '')
        self.assertIn('/existing/qualified/src:/candidate:ro', cmd)
        self.assertIn('PYTHONPATH=/candidate', cmd)
        self.assertNotIn('PYTHONPATH=/candidate', launch.command(self.config(), 0, ''))

    def test_downloads_refused_without_explicit_flag(self):
        for action in ['sources', 'download', 'build']:
            r = subprocess.run([sys.executable, str(ROOT / 'scripts/setup.py'), action], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('Add --allow-downloads only after approval', r.stderr)

    def test_mismatched_template_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / 'upstream/resolveio-assets'
            assets.mkdir(parents=True)
            (assets / 'chat_template.jinja').write_text('new')
            (assets / 'LICENSE.MiaAI-Lab').write_text('license')
            model = root / 'model'
            model.mkdir()
            f = model / 'chat_template.jinja'
            f.write_text('existing')
            with patch.object(setup, 'ROOT', root), self.assertRaises(SystemExit):
                setup.install_template(model)
            self.assertEqual(f.read_text(), 'existing')

    def test_stop_preserves_foreign_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'pair.json'
            config.write_text(json.dumps(self.config()))
            argv = ['launch.py', '--config', str(config), '--rank', '0', '--stop', '--apply']
            with patch.object(sys, 'argv', argv), patch.object(launch.subprocess, 'check_output', return_value='{}'), patch.object(launch.subprocess, 'run') as run:
                with self.assertRaises(ValueError):
                    launch.main()
                run.assert_not_called()

    def test_stop_targets_only_labeled_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = self.config()
            config = Path(tmp) / 'pair.json'
            config.write_text(json.dumps(c))
            argv = ['launch.py', '--config', str(config), '--rank', '1', '--stop', '--apply']
            labels = json.dumps({launch.LABEL: c['name']})
            with patch.object(sys, 'argv', argv), patch.object(launch.subprocess, 'check_output', return_value=labels), patch.object(launch.subprocess, 'run') as run:
                launch.main()
                self.assertEqual(run.call_args_list[0].args[0], ['docker', 'stop', '--time', '60', c['name'] + '-r1'])
                self.assertEqual(run.call_args_list[1].args[0], ['docker', 'rm', c['name'] + '-r1'])

    def test_benchmark_receipts_match_claims(self):
        d = json.loads((ROOT / 'benchmarks/tensorfold-live-native.json').read_text())
        self.assertEqual([r['decode_tok_s'] for r in d['solo']], [44.85, 79.67])
        self.assertAlmostEqual(sum(r['tokens'] for r in d['concurrent']) / d['concurrent_wall_s'], 104.76, places=2)
        capacity = json.loads((ROOT / 'benchmarks/capacity.json').read_text())
        self.assertFalse(capacity['full_capacity_prefill_stress_tested'])


if __name__ == '__main__':
    unittest.main()
