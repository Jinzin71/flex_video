"""(1) 독립 시뮬레이터가 v2/v3 엔진과 같은지 (2) 명령줄 판단 함수가 백테스트 신호와 같은지"""
from strategy import Data
from strategy_v2 import grid2, signals
from live import *
D = Data(); sg = signals(D)
for kl, ks in zip(KL, KS):
    for k, (sw, kp, s) in SLOT.items():
        g = grid2(D, np.array([[kl, ks, STL, STS, sw, kp, 0, s, 390.]]), .0005)[0]
        r, _, _ = account(*D.L, *D.S, D.nb, D.RL, D.RS, np.ones(D.n), np.ascontiguousarray(sg[[s]]), np.array([[sw, kp]]), .0005, 0., 0, 0, np.array([kl]), np.array([ks]), np.ones(1), STL, STS)
        assert np.abs(r - g).max() < 1e-9, (kl, k)
I = np.arange(D.n); LO, LH, LL, LC = D.L; L = pd.DataFrame(dict(high=LH.max(1), low=LL.min(1), close=D.cL), D.days); S = pd.DataFrame(dict(high=D.S[1].max(1), low=D.S[2].min(1), close=D.S[3][I, D.nb - 1]), D.days); w = weight(D.vol)
for i in range(300, D.n, 7):
    st = state(L.iloc[:i], S.iloc[:i]); m = D.nb[i] - 6; o, _ = decide(st, LC[i, m], LH[i, :m + 1].max(), LL[i, :m + 1].min(), LC[i, D.nb[i] - 31])
    assert abs(st["RL"] - D.RL[i]) < 1e-9 and abs(st["w"] - w[i]) < 1e-9 and all(o[k] == sg[v[2], i] for k, v in SLOT.items())
assert not stay("A", 0, "L", 40, 41) and stay("B", 0, "L", 40, 41) and not stay("B", -1, "L", 42, 41) and stay("C", 1, "-", 1, np.inf) and not stay("A", 0, "S", 42, np.inf)
print("OK: 엔진 일치, 실전 판단 함수 일치")
