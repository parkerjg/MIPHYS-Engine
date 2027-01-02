# MIPHYS AC3 from the v2.9.2 Geant4 project exporter. Geant4 supplies transport.
"""Conditional exponential source times for fixed-duration Geant4 acquisitions."""
import math
import random
from functools import lru_cache

CONTRACT = 'miphys-ac3-timed-v1'


@lru_cache(maxsize=1)
def partition(n, seed, jobs):
    # For N sorted uniform draws the N+1 spacings have a Dirichlet(1,...,1)
    # distribution. Group these spacings at the Slurm boundaries. Every shard
    # reproduces the same boundaries without reading other shards' events.
    if not 1 <= jobs <= min(n, 10000):
        raise ValueError('Invalid AC3 shard count')
    base, extra = divmod(n, jobs)
    rng = random.Random('AC3-boundaries-v1/' + str(seed))
    widths = [rng.gammavariate(base + int(i < extra) + int(i == jobs-1), 1.) for i in range(jobs)]
    total = math.fsum(widths)
    bounds = {}
    cum = 0.
    for i,width in enumerate(widths):
        offset = i*base+min(i,extra)
        end = cum+width
        bounds[(offset,base+int(i<extra))]=(cum/total,end/total,i!=jobs-1)
        cum=end
    return bounds


def interval(receipt, seed, jobs, offset, count):
    bounds = partition(receipt['histories'], seed, jobs)
    if (offset,count) not in bounds:
        raise ValueError('AC3 history range does not match frozen partition')
    a,b,interior = bounds[(offset,count)]
    k = math.log(2)/receipt['halfLifeSeconds']
    duration = receipt['durationSeconds']
    mass = -math.expm1(-k*duration)
    def time(u):
        return -math.log1p(-u*mass)/k*1e9
    left = time(a)
    right = time(b) if interior else duration*1e9
    if not 0 <= left < right <= duration*1e9:
        raise ValueError('Invalid AC3 clock interval')
    return left, right, interior


class Clock:
    def __init__(self, receipt, seed, jobs, offset, count):
        self.start, self.end, boundary = interval(receipt, seed, jobs, offset, count)
        self.k = math.log(2)/receipt['halfLifeSeconds']
        self.duration = self.end-self.start
        self.last = offset
        self.limit = offset + count
        self.draws = self.limit-int(boundary)
        self.rng = random.Random('AC3-within-v1/%s/%s' % (seed, offset))
        self.t = 0.

    def at(self, index):
        if not self.last <= index <= self.limit:
            raise ValueError('AC3 history order')
        # Non-final shards end on a sampled event. The final shard ends on
        # the scan boundary, with no synthetic event forced there.
        while self.last < min(index, self.draws):
            m = self.draws-self.last
            mass = math.expm1(math.log1p(-self.rng.random())/m)*math.expm1(-self.k*((self.duration-self.t)*1e-9))
            self.t = min(self.duration, self.t-math.log1p(-mass)/self.k*1e9)
            self.last += 1
        if index > self.draws:
            self.last = index
            self.t = self.duration
        return self.t
