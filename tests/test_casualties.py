import sys, math, numpy as np
sys.path.insert(0, 'arhtmodelviewer/cpu/shim'); sys.path.insert(0, '.')
from arhtmodelviewer import swath as sw
def track(ef, n=45):
    return [[i * 20.0, 10000 + i * 300.0, 5000 + i * 60.0, ef, sw.EF_WIND[ef] + 4, (sw.EF_VROT_KT[ef] + 3) / 1.943844, 0.6, None, None, None] for i in range(n)]
city = [{"pop": 60000.0, "x": 10000 + 25 * 300.0, "y": 5000 + 25 * 60.0, "r": 2500.0}]
for ef in (1, 3, 4, 5):
    print(ef, sw.casualties(track(ef), city, False, 5), 'warned', sw.casualties(track(ef), city, True, 5))
big, small = sw.casualties(track(4), city, False, 5), sw.casualties(track(1), city, False, 5)
assert big[0] > small[0] and big[1] > small[1] >= 0
assert sw.casualties(track(4), city, True, 5)[1] <= big[1]                       # a warning saves lives
assert sw.casualties(track(4), [], False, 5) == (0, 0)                           # nobody there: nobody hurt
assert sw.casualties(track(4), city, False, 5) == big                            # the same track, the same count
part = [sw.casualties(track(4)[:k], city, False, 5) for k in (10, 20, 30, 45)]
assert all(b[0] >= a[0] and b[1] >= a[1] for a, b in zip(part, part[1:])), part   # it only grows with the track
print('ok')
