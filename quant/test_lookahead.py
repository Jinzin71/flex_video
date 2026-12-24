"""미래 데이터를 무작위로 망가뜨려도 그 이전 날짜의 수익률이 변하지 않아야 한다."""
import copy
import numpy as np
from strategy import *
import strategy
D = Data(); k = int(D.days.get_indexer([pd.Timestamp("2021-06-01")], method="bfill")[0]); orig = strategy._mat
rng = np.random.default_rng(0)
def bad(s):
    days, nb, M = orig(s); f = rng.uniform(.5, 2, (len(days), 1)) * (days >= D.days[k])[:, None] + (days < D.days[k])[:, None]
    return days, nb, [m * f for m in M]
strategy._mat = bad; E = Data()
for g in GRID[::97]:
    a, b = run(D, g), run(E, g); assert np.allclose(a[:k], b[:k]); assert not np.allclose(a[k:], b[k:])
assert np.allclose(D.vol[21:k], E.vol[21:k])
# 같은 날 안에서: 15:55 이후 종가를 바꿔도 마감 신호 x30 은 그대로
def late(s):
    days, nb, M = orig(s); M = [m.copy() for m in M]
    for m in M[3:]:
        for i in range(len(days)): m[i, nb[i]-1:] *= 1.0001
    return days, nb, M
strategy._mat = late; F = Data(); assert np.allclose(D.x30, F.x30, atol=1e-3)
print("OK: 미래 참조 없음")
