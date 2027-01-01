"""Partitioning detector entrances must preserve the serial accumulation order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime'))
from miphys_randoms_v104 import directional_singles


class Wire:
    def __init__(self, rank, queues):
        self.rank, self.size, self.queues = rank, len(queues), queues
        self.sent = 0

    def tell(self, data, peer):
        self.sent += 1
        self.queues[peer][self.rank].put(np.frombuffer(data, dtype='u1').copy())

    def hear(self, peer):
        return self.queues[self.rank][peer].get(timeout=10)


class Ring:
    nf, nt, nz, grid = 37, 1, 1, 1

    def __init__(self):
        angles = np.arange(self.nf) * (2 * np.pi / self.nf)
        normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(self.nf)))
        self.c = dict(ids=range(self.nf), blocks=np.arange(self.nf), centers=100 * normals,
                      boreNormals=normals, crystalSizeMm=[3., 4., 8.])

    def columns(self, i, directions, entry):
        # Neighbours wrap across rank boundaries. Offset +5 must be excluded.
        return {(i + offset) % self.nf: np.full(len(directions), chance)
                for offset, chance in ((-1, .15), (0, .5), (1, .25), (5, .1))}


class DirectionalSingles(unittest.TestCase):
    def test_uneven_ownership_preserves_both_vectors(self):
        rng = np.random.default_rng(149)
        points = rng.uniform(-12, 12, (513, 3))  # Cross a 512-point quadrature batch.
        args = (Ring(), points, rng.uniform(1, 1000, len(points)), .97,
                lambda p, b: np.exp(-.003 * np.linalg.norm(b - p, axis=1)), lambda event: None, True)
        incident, measured = directional_singles(*args, matched_9x9=True)
        self.assertTrue(np.all(incident > 0))
        np.testing.assert_allclose(measured, .15 * np.roll(incident, -1) + .5 * incident
                                   + .25 * np.roll(incident, 1), rtol=1e-13)
        for size in (2, 3, 5):
            with self.subTest(ranks=size), ThreadPoolExecutor(max_workers=size) as pool:
                queues = [[Queue() for _ in range(size)] for _ in range(size)]
                wires = [Wire(rank, queues) for rank in range(size)]
                jobs = [pool.submit(directional_singles, *args, matched_9x9=True, world=w) for w in wires]
                actual = [job.result() for job in jobs][0]
                self.assertTrue(all(w.sent for w in wires[1:]))
                self.assertTrue(np.array_equal(incident, actual[0]))
                self.assertTrue(np.array_equal(measured, actual[1]))
                self.assertTrue(all(q.empty() for row in queues for q in row))


if __name__ == '__main__':
    unittest.main()
