"""robocoliseum.w34_profile='v4a': slimmer motion-option text, inert while the G2 motion switches are off.

Run with PYTHONPATH=tests (imports sibling fixtures by bare name).
"""
import json
import unittest

from auriga.core.config import Config, ConfigError, RoboColiseumConfig
from auriga.robot.backends.robocoliseum import motion_extensions as mx
from auriga.robot.backends.robocoliseum.wait_contract import wait_definition
from auriga.runtime.actions import robocoliseum as g2_tool
from auriga.runtime.dispatch_accounting import harness_class
from auriga.runtime.harness import Harness
from test_robocoliseum_motion_extensions import BackendCase, CartesianKinematics, IntegrationCase, eef_command


def rc(**values):
    return Config.from_dict({'backend': {'environment': 'robocoliseum'}, 'robocoliseum': values}).robocoliseum


def g2_config(**robocoliseum):
    return Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})


class ProfileSwitchTests(unittest.TestCase):
    def test_default_is_v3_and_choice_is_validated(self):
        self.assertEqual(RoboColiseumConfig().w34_profile, 'v3')
        with self.assertRaises(ConfigError):
            rc(w34_profile='v4')

    def test_v4a_alone_changes_no_catalogue_text_notes_or_harness(self):
        off, alone = g2_config(), g2_config(w34_profile='v4a')
        self.assertEqual(json.dumps(g2_tool.definition(alone.robocoliseum)), json.dumps(g2_tool.definition(None)))
        self.assertEqual(wait_definition(alone), wait_definition(off))
        self.assertEqual(harness_class(alone), (Harness, {}))
        self.assertEqual(mx.schema_properties(alone.robocoliseum), {})

    def test_settings_defaults_come_from_the_config_only(self):
        default, none = mx.Settings(RoboColiseumConfig()), mx.Settings(None)
        self.assertEqual(vars(default), vars(none))
        custom = mx.Settings(rc(ik_alternatives=True, ik_alternative_yaw_deg=[10.0]))
        self.assertEqual(custom.alternative_values['yaw_about_frame_z_deg'], (10.0,))


class AlternativesTests(BackendCase):
    def test_schema_keeps_only_max_alternatives_with_config_values(self):
        props = mx.schema_properties(rc(ik_alternatives=True, w34_profile='v4a', ik_alternative_tilt_deg=[12.0, -12.0]))
        self.assertEqual(list(props), ['max_alternatives'])
        text = props['max_alternatives']['description']
        self.assertIn('[0.03, 0.06, -0.03] m', text)
        self.assertIn('[12, -12] deg', text)
        self.assertIn('[20, -20, 40, -40] deg', text)
        v3 = mx.schema_properties(rc(ik_alternatives=True))
        self.assertEqual(set(v3), {'max_alternatives', *mx.ALTERNATIVE_FIELDS})
        self.assertLess(len(json.dumps(props)), len(json.dumps(v3)))

    def test_per_call_values_are_unavailable(self):
        settings = rc(ik_alternatives=True, w34_profile='v4a')
        base = dict(mode='preview', observation_id='o', command=eef_command([[.4, .2, .8, 0, 0, 0, 1]]))
        for name in mx.ALTERNATIVE_FIELDS:
            with self.assertRaisesRegex(ValueError, 'g2_' + name + '_unavailable'):
                mx.prepare(settings, dict(base, max_alternatives=2, **{name: [.01]}), 'preview')
        self.assertEqual(mx.prepare(settings, dict(base, max_alternatives=2), 'preview')[1]['max_alternatives'], 2)

    def test_receipt_drops_searched_families_and_keeps_the_rest(self):
        results = {}
        for profile in ('v3', 'v4a'):
            backend = self.backend(CartesianKinematics(reachable=lambda side, target, seed: target[2] >= .83),
                                   ik_alternatives=True, w34_profile=profile)
            results[profile] = backend.preview_motion(self.action(eef_command([[.4, .2, .78, 0, 0, 0, 1]]),
                                                                  motion_extension=dict(max_alternatives=4)))
        [v3], [v4a] = results['v3']['alternatives'], results['v4a']['alternatives']
        families = v3['searched'].pop('families')
        self.assertEqual(families['base_z_offset_m'], [.03, .06, -.03])
        self.assertEqual(v3, v4a)
        self.assertEqual(v4a['reachable'][0]['family'], 'base_z_offset_m')


class SeedTests(BackendCase):
    BASIN = staticmethod(lambda side, target, seed: abs(seed[1]-target[1]) < .6)
    ROWS = [[.4, -.5, .8, 0, 0, 0, 1]]

    def test_schema_is_a_short_opt_out_plus_the_bound(self):
        v4a, v3 = mx.schema_properties(rc(ik_seeds='multi', w34_profile='v4a')), mx.schema_properties(rc(ik_seeds='multi'))
        self.assertEqual(list(v4a), ['ik_seeds', mx.SEED_BOUND_FIELD])
        self.assertEqual(v4a['ik_seeds']['enum'], v3['ik_seeds']['enum'])
        self.assertEqual(v4a['ik_seeds']['default'], 'multi')
        self.assertLess(len(v4a['ik_seeds']['description']), len(v3['ik_seeds']['description']) * 2 // 3)
        self.assertIn("previous row's solution", v4a['ik_seeds']['description'])
        bound = v4a[mx.SEED_BOUND_FIELD]
        self.assertEqual((bound['minimum'], 'default' in bound), (mx.SEED_BOUND_RANGE[0], False))
        self.assertIn('rad', bound['description'])

    def test_without_bound_multi_behaves_as_in_v3(self):
        results = [self.backend(CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile=profile)
                   .preview_motion(self.action(eef_command(self.ROWS))) for profile in ('v3', 'v4a')]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1]['status'], 'admissible')

    def test_bound_refuses_a_larger_rescue_and_reports_it(self):
        backend = self.backend(CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile='v4a')
        # The only rescue (joint_limit_center) changes joint 1 by 0.7 rad.
        tight = backend.preview_motion(self.action(eef_command(self.ROWS),
                                                   motion_extension={mx.SEED_BOUND_FIELD: .5}))
        self.assertEqual(tight['status'], 'rejected')
        [refused] = tight['ik_seeding']['refused_after_seeds']
        self.assertEqual(refused['over_max_joint_change'], ['joint_limit_center'])
        self.assertEqual(tight['ik_seeding']['rows_from_alternate_seed'], [])
        loose = backend.preview_motion(self.action(eef_command(self.ROWS), motion_extension={mx.SEED_BOUND_FIELD: 1.}))
        self.assertEqual(loose['status'], 'admissible')
        self.assertAlmostEqual(loose['ik_seeding']['rows_from_alternate_seed'][0]['max_joint_change_rad'], .7)

    def test_bound_changes_the_chosen_seed_and_the_rescue_reports_it(self):
        # Wide limits so a solution can be inside the limits but outside the principal branch [-pi, pi].
        class Base:
            arm_limits = [(-4., 4.)]*14

            def solve(self, side, target, seed, iterations):
                if seed[0] == 2.9:  # chain seed: not converged (residual too large)
                    return list(seed), [9., 9., 9., 0., 0., 0., 1.]
                # 'far' lands on the principal branch (change 2.9); 'near' just outside it (change 0.4).
                q = [0.] + [0.]*6 if seed[0] == 1. else [3.3] + [0.]*6
                return q, list(target)
        knobs = dict(position_tolerance_m=.01, orientation_tolerance_rad=.05)
        seeds = [('far', [1.] + [0.]*13), ('near', [3.] + [0.]*13)]
        target, chain = [.4, 0., .8, 0., 0., 0., 1.], [2.9] + [0.]*6
        free = mx.SeededKinematics(Base(), knobs, seeds)
        free.solve('left', target, chain, 1)
        self.assertEqual(free.records[0]['seed'], 'far')
        bounded = mx.SeededKinematics(Base(), knobs, seeds, max_joint_change=1.)
        q, _ = bounded.solve('left', target, chain, 1)
        self.assertEqual((bounded.records[0]['seed'], q[0]), ('near', 3.3))
        [rescued] = mx._seeding_report(bounded.records, bounded.solves)['rows_from_alternate_seed']
        self.assertEqual((rescued['seed'], rescued['over_max_joint_change']), ('near', ['far']))
        [unbounded] = mx._seeding_report(free.records, free.solves)['rows_from_alternate_seed']
        self.assertNotIn('over_max_joint_change', unbounded)

    def test_bound_validation(self):
        base = dict(mode='preview', observation_id='o', command=eef_command(self.ROWS))
        for settings, extra, reason in (
                (rc(ik_seeds='multi'), {mx.SEED_BOUND_FIELD: .5}, 'unavailable'),
                (rc(ik_alternatives=True, w34_profile='v4a'), {mx.SEED_BOUND_FIELD: .5}, 'unavailable'),
                (rc(ik_seeds='multi', w34_profile='v4a'), {mx.SEED_BOUND_FIELD: 0.}, 'invalid_g2_ik_seed'),
                (rc(ik_seeds='multi', w34_profile='v4a'), {mx.SEED_BOUND_FIELD: .5, 'ik_seeds': 'single'},
                 'requires_ik_seeds_multi')):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, reason):
                mx.prepare(settings, dict(base, **extra), 'preview')
        clean, extension = mx.prepare(rc(ik_seeds='multi', w34_profile='v4a'), dict(base, **{mx.SEED_BOUND_FIELD: .5}),
                                      'preview')
        self.assertEqual(extension, {mx.SEED_BOUND_FIELD: .5})
        self.assertNotIn(mx.SEED_BOUND_FIELD, clean)

    def test_bound_passes_the_registry_schema_and_is_not_kept_for_execution(self):
        harness = IntegrationCase.make_harness(self, CartesianKinematics(self.BASIN), ik_seeds='multi', w34_profile='v4a')
        result = IntegrationCase.invoke(harness, dict(mode='preview', observation_id=harness.latest['observation_id'],
                                        command=eef_command(self.ROWS), **{mx.SEED_BOUND_FIELD: 1.}))
        self.assertEqual(result.data['preview']['status'], 'admissible')
        self.assertNotIn('motion_extension', json.dumps(result.data))


if __name__ == "__main__":
    unittest.main()
