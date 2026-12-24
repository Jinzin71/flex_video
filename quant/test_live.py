"""(1) 독립 시뮬레이터가 v2/v3 엔진과 같은지 (2) 명령줄 판단 함수가 백테스트 신호와 같은지"""
import numpy as np, pandas as pd
from strategy import Data
from strategy_v2 import grid2, signals
from live import *
import live
D = Data(); sg = signals(D)
for k, (sw, kp, s) in SLOT.items():
    g = grid2(D, np.array([[KL, KS, STL, STS, sw, kp, 0, s, 390.]]), .0005)[0]
    r, _, _ = account(*D.L, *D.S, D.nb, D.RL, D.RS, np.ones(D.n), np.ascontiguousarray(sg[[s] * 3]), np.array([[sw, kp]] * 3), .0005, 0., 0, 0)
    assert np.allclose(np.cumprod(1 + r), np.cumprod(1 + g), rtol=2e-2), k; print(k, "최대 일차이", np.abs(r - g).max())
I = np.arange(D.n); LO, LH, LL, LC = D.L; L = pd.DataFrame(dict(high=LH.max(1), low=LL.min(1), close=D.cL), D.days); S = pd.DataFrame(dict(high=D.S[1].max(1), low=D.S[2].min(1), close=D.S[3][I, D.nb - 1]), D.days); w = weight(D.vol); bad = 0
for i in range(300, D.n, 7):
    st = state(L.iloc[:i], S.iloc[:i]); m = D.nb[i] - 6; o, _ = decide(st, LC[i, m], LH[i, :m + 1].max(), LL[i, :m + 1].min(), LC[i, D.nb[i] - 31], None, dict(A="-", B="-", C="-"))
    assert abs(st["RL"] - D.RL[i]) < 1e-9 and abs(st["w"] - w[i]) < 1e-9
    for k, v in SLOT.items(): bad += o[k] != (sg[v[2], i] == 1)
assert bad == 0; print("OK: 엔진 일치, 실전 판단 함수 일치")
