"""Native restore boundary enforces the same contract used by typed sessions."""
import argparse
import json
from pathlib import Path
import unittest
import test_native_client as h


def member(name, kind, optional=False):
    return dict(key=dict(field=name, rank=0), kind=kind, optional=optional)


def row(name, kind, **kwargs):
    return dict(key=dict(field=name, rank=0), coverage=dict(kind=kind, **kwargs))


class RestoreBindingTest(unittest.TestCase):
    def test_staging_admission_uses_explicit_materialized_width(self):
        query = dict(prefix_end=64, max_end=96, stride=32, terminal_slots=6)
        self.assertEqual(json.loads(h.native.plan_checkpoint_staging(json.dumps(query))),
            dict(rows=7, anchor_slots=1, first_anchor=3, terminal_slots=6, max_end=96))
        for changes in (dict(terminal_slots=0), dict(terminal_slots=257),
                        dict(prefix_end=97), dict(stride=0), dict(max_end=True),
                        dict(ignored=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                h.native.plan_checkpoint_staging(json.dumps(query | changes))

    def test_reusable_staging_is_opt_in_and_independent_of_horizon(self):
        query = dict(prefix_end=0, max_end=1000000, stride=1, terminal_slots=6)
        with self.assertRaises(ValueError):
            h.native.plan_checkpoint_staging(json.dumps(query))
        plan = json.loads(h.native.plan_checkpoint_staging(json.dumps(query), bounded=True))
        self.assertEqual(plan['rows'], 18)
        self.assertEqual(plan['anchor_slots'], 12)
        self.assertEqual(plan['max_end'], 1000000)

    def test_metadata_then_physical_payload_validation(self):
        members = [member('prefix', 'prefix'), member('state', 'checkpoint'),
                   member('window', 'checkpoint'), member('unused', 'prefix', True)]
        rows = [row('prefix', 'prefix', end=12), row('state', 'checkpoints', ends=[4, 8]),
                row('window', 'checkpoints', ends=[4, 8, 12]), row('unused', 'not_applicable')]
        def select():
            return h.native.resolve_sequence_restore(json.dumps(dict(max_end=12, members=members, evidence=rows)))
        self.assertEqual(select(), 8)
        rows[1] = row('state', 'checkpoints', ends=[4])
        self.assertEqual(select(), 4)
        rows[3] = row('unused', 'unavailable')
        self.assertIsNone(select())
        rows[3] = row('unused', 'not_applicable')
        rows[1]['key']['rank'] = 1
        with self.assertRaises(ValueError):
            select()

    def test_interval_capture_plan_requires_all_crossed_mtp_boundaries(self):
        query = dict(policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                     previous_end=5, accepted_end=14, terminal=False)
        self.assertEqual(h.native.plan_sequence_capture(json.dumps(query)), [8, 12])
        query['terminal'] = True
        self.assertEqual(h.native.plan_sequence_capture(json.dumps(query)), [8, 12, 14])
        for changes in [dict(previous_end=15), dict(accepted_end=True),
                        dict(policy=dict(kind='interval_checkpoints', stride=0, save_terminal=True)),
                        dict(ignored=True), dict(policy=dict(kind='preserve_content'))]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                h.native.plan_sequence_capture(json.dumps(query | changes))
        with self.assertRaises(ValueError):
            h.native.plan_sequence_capture(' ' * 4097)

    def test_wire_rejects_ambiguous_or_unbounded_inputs(self):
        for query in [dict(max_end=True, members=[], evidence=[]),
                      dict(max_end=8, members=[], evidence=[], ignored=True),
                      dict(max_end=8, members=[member('a', 'prefix')],
                           evidence=[row('a', 'not_applicable')]),
                      dict(max_end=8, members=[member('a', 'prefix', True)],
                           evidence=[row('a', 'unavailable', end=8)])]:
            with self.assertRaises(ValueError):
                h.native.resolve_sequence_restore(json.dumps(query))
        with self.assertRaises(ValueError):
            h.native.resolve_sequence_restore(' ' * (1024 * 1024 + 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library.resolve(strict=True))
    unittest.main(argv=[__file__], verbosity=2)
