"""Admission tests without GPU/PyMC imports or scientific sampling."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from bsfm.method_status import harmonic_components, registry, validate_harmonic_recipe
import bsfm


def declared(model='harmonic', alternative=False, extra=(), orbit=False):
    recipe = {'orbit_updates': orbit}
    if model == 'velocity':
        recipe['loading_prior'] = 'nugget_anchored' if alternative else 'original'
    cat, _ = registry()
    selected = harmonic_components(model, recipe, alternative=alternative, extra=extra)
    recipe['method_selection'] = dict(schema_version=1, intent='experiment',
        baseline_reference='fixed test baseline', purpose='test the specified intervention',
        experimental_components=[c for c in selected if cat['components'][c]['status']=='experimental'])
    return recipe


class MethodStatusTests(unittest.TestCase):
    def test_catalog_separates_correctness_from_benefit(self):
        cat, digest = registry()
        self.assertEqual(len(digest), 64)
        for row in cat['components'].values():
            self.assertIn(row['status'], ('established', 'experimental', 'rejected'))
            for key in ('scope', 'correctness', 'benefit'): self.assertTrue(row[key])
        self.assertEqual(cat['components']['loading_paint_orbits']['status'], 'experimental')
        self.assertEqual(cat['components']['px_alpha_refresh']['status'], 'established')

    def test_legacy_recipe_cannot_silently_reuse_experiment(self):
        with self.assertRaisesRegex(ValueError, 'Missing method_selection'):
            validate_harmonic_recipe({'orbit_updates': True}, 'harmonic')

    def test_enabling_orbits_requires_separate_declaration(self):
        recipe = declared()
        recipe['orbit_updates'] = True
        with self.assertRaisesRegex(ValueError, 'loading_paint_orbits'):
            validate_harmonic_recipe(recipe, 'harmonic')

    def test_disabling_orbits_rejects_stale_declaration(self):
        recipe = declared(orbit=True)
        recipe['orbit_updates'] = False
        with self.assertRaisesRegex(ValueError, 'unused='):
            validate_harmonic_recipe(recipe, 'harmonic')

    def test_alternative_prior_is_separately_acknowledged(self):
        with self.assertRaisesRegex(ValueError, 'nugget_anchored_prior'):
            validate_harmonic_recipe(declared(), 'harmonic', alternative=True)
        receipt = validate_harmonic_recipe(declared(alternative=True), 'harmonic', alternative=True)
        self.assertNotIn('physical_loading_prior', receipt['components'])

    def test_explicit_combination_emits_actual_inventory(self):
        extra = ('feature_device_backend', 'fixed_smoothing_diagnostic')
        recipe = declared(alternative=True, extra=extra, orbit=True)
        before = copy.deepcopy(recipe)
        receipt = validate_harmonic_recipe(recipe, 'harmonic', alternative=True, extra=extra)
        self.assertEqual(recipe, before)
        self.assertIn('loading_paint_orbits', receipt['components'])
        self.assertEqual(json.loads(json.dumps(receipt)), receipt)

    def test_flat_is_not_mislabeled_as_warped(self):
        receipt = validate_harmonic_recipe(declared(model='flat'), 'flat')
        self.assertNotIn('harmonic_warp', receipt['components'])
        self.assertIn('variance_nugget_split', receipt['components'])

    def test_velocity_model_declares_its_own_warp(self):
        receipt = validate_harmonic_recipe(declared(model='velocity'), 'velocity')
        self.assertIn('velocity_warp', receipt['components'])
        self.assertNotIn('harmonic_warp', receipt['components'])
        with self.assertRaisesRegex(ValueError, 'velocity_warp'):
            validate_harmonic_recipe(dict(declared(model='harmonic'), loading_prior='original'), 'velocity')

    def test_velocity_loading_prior_is_required_and_matches_implementation(self):
        recipe = declared(model='velocity', alternative=True)
        receipt = validate_harmonic_recipe(recipe, 'velocity', alternative=True)
        self.assertIn('nugget_anchored_prior', receipt['components'])
        self.assertNotIn('physical_loading_prior', receipt['components'])
        for choice in (None, 'A', 'original', False):
            bad = dict(recipe, loading_prior=choice)
            with self.assertRaisesRegex(ValueError, 'loading_prior'):
                validate_harmonic_recipe(bad, 'velocity', alternative=True)
        del recipe['loading_prior']
        with self.assertRaisesRegex(ValueError, 'loading_prior'):
            validate_harmonic_recipe(recipe, 'velocity', alternative=True)

    def test_torus_engine_requires_separate_declaration(self):
        with self.assertRaisesRegex(ValueError, 'torus_features'):
            validate_harmonic_recipe(declared(model='velocity'), 'velocity', extra=('torus_features',))
        receipt = validate_harmonic_recipe(declared(model='velocity', extra=('torus_features',)), 'velocity',
                                           extra=('torus_features',))
        self.assertIn('torus_features', receipt['components'])

    def test_experimental_cannot_be_labeled_established(self):
        recipe = declared()
        recipe['method_selection']['intent'] = 'established'
        with self.assertRaisesRegex(ValueError, 'cannot be labeled established'):
            validate_harmonic_recipe(recipe, 'harmonic')

    def test_boolean_and_schema_are_strict(self):
        for bad in ('false', 0, 1, None):
            recipe = declared();recipe['orbit_updates'] = bad
            with self.assertRaisesRegex(ValueError, 'JSON boolean'):
                validate_harmonic_recipe(recipe, 'harmonic')
        for key, value in (('purpose', ''), ('schema_version', True), ('extra', True),
                           ('experimental_components', ['unknown']), ('intent','production')):
            recipe = declared();recipe['method_selection'][key] = value
            with self.assertRaises(ValueError): validate_harmonic_recipe(recipe, 'harmonic')

    def test_unknown_implementation_component_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'Unregistered'):
            validate_harmonic_recipe(declared(), 'harmonic', extra=('new_unreviewed_move',))

    def test_actual_runner_rejects_before_creating_output_or_reading_data(self):
        # Execute the actual constructor/class source, without importing heavy
        # numerical dependencies. The rejected recipe must fail before any of them.
        source = Path(bsfm.__file__).parent/'harmonic'/'run.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='Runner')
        ns = {'validate_harmonic_recipe': validate_harmonic_recipe, 'FactorTarget': object}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), ns)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);out = root/'not-created'
            with self.assertRaisesRegex(ValueError, 'Missing method_selection'):
                ns['Runner'](root,out,root/'missing-rule','flat',1,{'orbit_updates':True})
            self.assertFalse(out.exists())

    def test_subclass_components_are_derived_from_implementation(self):
        # These subclasses exist only on the integration branch. Exercise their
        # real hooks, independently of PyMC, and ensure inheritance composes them.
        folder=Path(bsfm.__file__).parent/'harmonic'
        if not (folder/'full_prior.py').exists(): self.skipTest('integration branch only')
        class Base:
            def method_components(self): return ()
        ns={'Runner': Base}
        for filename, name, parent in [('full_prior.py','FullPriorRunner','Runner'),
            ('feature_run.py','FeatureRunner','FullPriorRunner'),
            ('fixed_smoothing.py','FixedSmoothingRunner','FullPriorRunner')]:
            tree=ast.parse((folder/filename).read_text(encoding='utf-8'))
            original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
            hook=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='method_components')
            cls=ast.ClassDef(name=name,bases=[ast.Name(id=parent,ctx=ast.Load())],keywords=[],body=[hook],decorator_list=[])
            module=ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[]))
            exec(compile(module,filename,'exec'),ns)
        self.assertEqual(ns['FullPriorRunner']().method_components(),())
        self.assertEqual(ns['FeatureRunner']().method_components(),('feature_device_backend',))
        self.assertEqual(ns['FixedSmoothingRunner']().method_components(),('fixed_smoothing_diagnostic',))


if __name__ == '__main__': unittest.main()
