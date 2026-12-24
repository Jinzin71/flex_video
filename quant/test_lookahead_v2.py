"""미래 데이터를 훼손해도 과거 손익과 신호가 같은지 확인"""
import copy, numpy as np
from strategy import Data
from strategy_v2 import grid2, signals, GRID2
from strategy_v3 import G3
D = Data(); G = np.concatenate([GRID2[::1500], G3[::9]]); base, s0 = grid2(D, G), signals(D); rng = np.random.default_rng(0)
for cut in (800, 2000, 3500):
    X = copy.copy(D); X.n = cut; X.L, X.S = [m[:cut].copy() for m in D.L], [m[:cut].copy() for m in D.S]; X.nb, X.RL, X.RS, X.x30 = D.nb[:cut], D.RL[:cut], D.RS[:cut], D.x30[:cut]
    assert np.allclose(grid2(X, G), base[:, :cut])                       # 이후 날짜를 지워도 동일
    for M in (X.L, X.S):                                                  # 마지막 날 15:55 이후 봉을 훼손: 신호 불변
        for m in M: m[-1, X.nb[-1] - 5:] *= rng.uniform(.7, 1.3)
    assert (signals(X) == s0[:, :cut]).all()
print("OK: v2, v3 미래 참조 없음")
