"""Exercise the file planner without a projector payload, web service or MPI launcher."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'runtime')]
from miphys import inputs, layout
from execution import assignment_end, local_assignment
from batch import report


def inventory(sizes, per_row=12):
    chunks = [dict(start=i, end=i+1, pairs=v, entries=per_row*v)
              for i, v in enumerate(sizes)]
    scanner = dict(detectorOperator='geometric', dimensions=dict(faces=16, axial=16,
                   tangential=8), incidentPairs=sum(sizes))
    manifest = dict(configuration=dict(grid=[64, 64, 16]), detectorCount=2048,
                    chunks=chunks, pairs=sum(sizes), entries=per_row*sum(sizes))
    return scanner, manifest


class LayoutTest(unittest.TestCase):
    def check_ranges(self, plan):
        current = 0
        for rank in plan['ranks']:
            current = assignment_end(rank, current, plan['incidentPairs'])
        self.assertEqual(current, plan['incidentPairs'])

    def test_allocate_once(self):
        folder = ROOT/'examples/files'
        scene = inputs.scanner(folder/'scanner.json')
        grid = dict(grid=[16, 16, 2], fovMm=[30, 30, 6], maxObliquityDeg=75)
        ram, desc, scanner = layout.onfly(scene['scene'], grid, scene['model'])
        self.assertEqual(desc['mpiRecipe'], scanner['geometryManifestSha256'])
        self.assertEqual(desc['modelSha256'], scene['model']['sha256'])
        self.assertEqual(ram['estimate']['configuration']['grid'], grid['grid'])
        self.assertFalse(scanner['parts'])
        other = layout.onfly(scene['scene'], dict(grid, maxObliquityDeg=70), scene['model'])
        self.assertNotEqual(desc['mpiRecipe'], other[1]['mpiRecipe'])
        args = dict(acquire=True, stages=3, randoms=True,
                    corrections=[dict(randoms=True, empiricalDetector=flag) for flag in (False, True)])
        plan = layout.execution(scanner, 1, 2, 4, **args)
        self.check_ranges(plan)
        self.assertEqual([c['generate'] for c in plan['mpiCosts']], [True, False, False])
        self.assertGreater(plan['mpiPairLimit'], plan['incidentPairs'])
        self.assertGreater(plan['mpiCosts'][1]['extra'], plan['mpiCosts'][2]['extra'])
        self.assertTrue(plan['memory']['planningOnly'])
        with self.assertRaisesRegex(ValueError, 'GiB'):
            layout.execution(scanner, 1, 2, 1, **args)

    def test_new_recon_layout_uses_resolved_counts(self):
        scanner, manifest = inventory([420, 0, 270, 230, 180, 100], per_row=0)
        with self.assertRaisesRegex(ValueError, 'resolved'):
            layout.execution(scanner, 1, 4, 8, acquire=False)
        for ranks in (1, 4, 7):
            plan = layout.execution(scanner, 1, ranks, 8, acquire=False, manifest=manifest)
            self.check_ranges(plan)
            self.assertFalse(plan['memory']['planningOnly'])
            self.assertEqual(len(plan['ranks']), ranks)
        with self.assertRaisesRegex(ValueError, 'GiB'):
            layout.execution(scanner, 1, 4, 1, acquire=False, manifest=manifest)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            layout.execution(scanner, 1, 4, 8, acquire=False, manifest=dict(manifest, pairs=1))

    def test_saved_chunks_and_streaming_limit(self):
        scanner, manifest = inventory([80000, 0, 70000, 70000, 50000, 30000, 50000], 500)
        manifest['configuration']['grid'] = [128, 128, 64]
        args = dict(acquire=True, manifest=manifest)
        conventional = layout.execution(scanner, 1, 2, 2, mode='conventional', **args)
        self.check_ranges(conventional)
        ultra = layout.execution(scanner, 1, 2, 8, mode='ultrafast', **args)
        self.check_ranges(ultra)
        self.assertEqual(ultra['ranks'][0]['cuts'], [0, 150000])
        groups = [local_assignment(dict(assignment=a.copy()))['assignment']['cuts']
                  for a in conventional['ranks']]
        self.assertEqual(groups[0][-1], 150000)
        self.assertGreater(sum(len(c)-1 for c in groups), 2)
        with self.assertRaisesRegex(ValueError, 'GiB'):
            layout.execution(scanner, 1, 2, 2, mode='ultrafast', **args)
        manifest['chunks'][0]['step1Verification'] = dict(
            planningEntryStride=30000, planningEntryOffsets=[400000, 500])
        with self.assertRaisesRegex(ValueError, 'prefix'):
            layout.execution(scanner, 1, 2, 8, mode='ultrafast', **args)

    def test_resident_coverage_matches_reviewed_intervals(self):
        # The uniform split would put the boundary at 5. The reviewed one is 4.
        rows = [dict(rank=i, lo=a, hi=b, host='node', pid=i, peakRankGiB=1, seconds=0)
                for i, (a, b) in enumerate(((0, 4), (4, 10)))]
        for row in rows:
            row.update(geometryLoads=1, geometryBytes=0, angularLoads=0, angularBytes=0,
                       angularBindings=0, pairLoads=1, attenuationLoads=0, timingPackets=0,
                       tableLoads=0, endpointPairsBuilt=0, scannerVectorBytes=0)
        plan = [dict(cuts=[r['lo'], r['hi']], retainEndpoints=True) for r in rows]
        w = SimpleNamespace(rank=0, size=2, lib=SimpleNamespace(stage_barrier=lambda: False),
                            hear=lambda i: memoryview(json.dumps(rows[i]).encode()))
        session = SimpleNamespace(name='example', finish=lambda: rows[0])
        job = dict(pairs=10, nodes=1, rpn=2)
        with TemporaryDirectory() as tmp:
            report(w, session, job, Path(tmp), [], plan)
            with self.assertRaisesRegex(ValueError, 'coverage'):
                report(w, session, job, Path(tmp), [])
            rows[1]['lo'] = 5
            with self.assertRaisesRegex(ValueError, 'coverage'):
                report(w, session, job, Path(tmp), [], plan)


if __name__ == '__main__':
    unittest.main()
