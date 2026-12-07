"""Method admission metadata, not a convergence certificate or job authorization.

This module deliberately has no numerical/GPU dependencies. The harmonic
runner validates the effective selection before opening data or creating output.
"""
import argparse
import hashlib
import json
from importlib.resources import files


def registry():
    raw = files('bsfm').joinpath('method-status.json').read_bytes()
    value = json.loads(raw)
    return value, hashlib.sha256(raw).hexdigest()


def velocity_loading_prior(recipe):
    """New velocity recipes must name their loading prior; never infer it."""
    choice = recipe.get('loading_prior')
    if choice not in ('original', 'nugget_anchored'):
        raise ValueError('Velocity recipe requires loading_prior: original or nugget_anchored')
    return choice


def harmonic_components(model, recipe, *, alternative=False, extra=()):
    """Derive choices from executed implementation/flags, not claimed status."""
    if model not in ('flat', 'harmonic', 'velocity'):
        raise ValueError('Unknown spatial model: ' + str(model))
    if model == 'velocity' and alternative != (velocity_loading_prior(recipe) == 'nugget_anchored'):
        raise ValueError('Velocity loading_prior disagrees with the implemented prior arm')
    if type(recipe.get('orbit_updates', False)) is not bool:
        raise ValueError('orbit_updates must be a JSON boolean')
    selected = ['canonical_conjugate_blocks', 'px_alpha_refresh',
                'harmonic_runner_schedule', 'variance_nugget_split',
                'nugget_anchored_prior' if alternative else 'physical_loading_prior']
    if model == 'harmonic':
        selected.append('harmonic_warp')
    if model == 'velocity':
        selected.append('velocity_warp')
    adaptation_start = recipe.get('adaptation_start', 'identity')
    if adaptation_start not in ('identity', 'previous'):
        raise ValueError('adaptation_start must be identity or previous')
    if adaptation_start == 'previous':
        if model != 'velocity':
            raise ValueError('Previous-metric adaptation is implemented only for velocity runs')
        selected.append('warm_started_adaptation')
    if recipe.get('orbit_updates', False):
        selected.append('loading_paint_orbits')
    return sorted(set(selected).union(extra))


def validate_selection(recipe, selected, *, implementation):
    catalog, digest = registry()
    components = catalog['components']
    unknown = set(selected) - components.keys()
    if unknown:
        raise ValueError('Unregistered components: ' + ', '.join(sorted(unknown)))
    rejected = [c for c in selected if components[c]['status'] == 'rejected']
    if rejected:
        raise ValueError('Rejected components cannot launch: ' + ', '.join(rejected))
    expected = sorted(c for c in selected if components[c]['status'] == 'experimental')
    declaration = recipe.get('method_selection')
    if not isinstance(declaration, dict):
        raise ValueError('Missing method_selection. Explicitly declare experimental_components: '
                         + ', '.join(expected) + '. See docs/METHOD_STATUS.md.')
    required = {'schema_version', 'intent', 'baseline_reference', 'purpose',
                'experimental_components'}
    if set(declaration) != required or type(declaration.get('schema_version')) is not int or declaration['schema_version'] != 1:
        raise ValueError('method_selection must use the documented schema version 1 fields')
    for field in ('baseline_reference', 'purpose'):
        if not isinstance(declaration[field], str) or not declaration[field].strip():
            raise ValueError('method_selection requires nonempty ' + field)
    if declaration['intent'] not in ('established', 'experiment'):
        raise ValueError('intent must be established or experiment')
    named = declaration['experimental_components']
    if (not isinstance(named, list) or any(not isinstance(x, str) for x in named)
            or len(set(named)) != len(named)):
        raise ValueError('experimental_components must be a list of distinct component IDs')
    if sorted(named) != expected:
        raise ValueError('Experimental selection mismatch; missing=' + str(sorted(set(expected)-set(named)))
                         + '; unused=' + str(sorted(set(named)-set(expected))))
    if expected and declaration['intent'] != 'experiment':
        raise ValueError('Experimental components cannot be labeled established')
    return dict(schema_version=1, registry_sha256=digest,
                implementation=implementation, selection=declaration,
                components={c: components[c] for c in sorted(selected)})


def validate_harmonic_recipe(recipe, model, *, alternative=False, extra=(), implementation='harmonic.Runner'):
    return validate_selection(recipe, harmonic_components(model, recipe, alternative=alternative, extra=extra),
                              implementation=implementation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', help='Preflight a resolved external harmonic recipe JSON')
    parser.add_argument('--model', choices=['flat', 'harmonic', 'velocity'], default='harmonic')
    parser.add_argument('--arm', choices=['O', 'A'])
    parser.add_argument('--feature-backend', action='store_true')
    parser.add_argument('--fixed-smoothing', action='store_true')
    parser.add_argument('--torus', action='store_true', help='velocity model with the torus feature engine')
    args = parser.parse_args()
    if not args.recipe:
        print(json.dumps(registry()[0], indent=2))
        return
    with open(args.recipe, encoding='utf-8') as stream:
        recipe = json.load(stream)
    extra = []
    if args.feature_backend: extra.append('feature_device_backend')
    if args.fixed_smoothing: extra.append('fixed_smoothing_diagnostic')
    if args.torus: extra.append('torus_features')
    alternative = (velocity_loading_prior(recipe) == 'nugget_anchored'
                   if args.model == 'velocity' and args.arm is None else args.arm == 'A')
    print(json.dumps(validate_harmonic_recipe(recipe, args.model, alternative=alternative, extra=extra), indent=2))


if __name__ == '__main__':
    main()
