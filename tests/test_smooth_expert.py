"""SmoothExpert(저크 연속 기준 궤적) 엔진 — 시뮬 없이 계획만 검사한다 (2026-11-27).

지키려는 것 [사용자 11-27 "미래의 궤적만 갱신하면 흔들림이 적지 않아?" · "저크까지 프로파일이 부드럽게"]:
  - 구간 양끝이 지정한 위치·속도·가속도·저크와 맞는다 (경유점 이음매가 저크까지 연속)
  - 상한(속도·가속도·저크)을 지킨다
  - 다시 계획해도 그 스텝의 기준 상태가 그대로다 (미래만 바뀐다)
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from manibot.envs.scripted_expert import SmoothExpert, poly7_eval, poly7_fit

LIM_P = (0.015, 0.0015, 0.0003)
LIM_R = (np.radians(2.5), np.radians(0.3), np.radians(0.06))


def _expert(p=(0.0, 0.0, 1.0), R=None):
    ex = SmoothExpert(env=None, lim_pos=LIM_P, lim_rot=LIM_R)
    ex.set_rest(np.asarray(p, float), np.eye(3) if R is None else R)
    return ex


def _first_ok(Ts, c, ratio):
    ok = ratio <= 1.0
    q = int(np.argmax(ok))
    assert ok[q]
    return int(Ts[q]), c[:, q, :]


@pytest.mark.parametrize("seed", range(5))
def test_poly7_boundaries_and_limits(seed):
    rng = np.random.default_rng(seed)
    x0, x1 = rng.normal(0, 0.1, 3), rng.normal(0, 0.1, 3)
    v0, v1 = rng.normal(0, 0.004, 3), rng.normal(0, 0.004, 3)
    a0, j0 = rng.normal(0, 3e-4, 3), rng.normal(0, 5e-5, 3)
    T, c = _first_ok(*poly7_fit(x0, v0, a0, j0, x1, v1, LIM_P))
    s = poly7_eval(c, T, [0, T])
    for got, want in zip(s, (x0, v0, a0, j0)):
        np.testing.assert_allclose(got[0], want, atol=1e-10)
    for got, want in zip(s, (x1, v1, np.zeros(3), np.zeros(3))):
        np.testing.assert_allclose(got[1], want, atol=1e-10)
    fine = poly7_eval(c, T, np.linspace(0, T, 20 * T + 1))
    for k, lk in ((1, LIM_P[0]), (2, LIM_P[1]), (3, LIM_P[2])):
        lk = max(lk, 1.05 * np.linalg.norm([v0, a0, j0][k - 1]), 1.05 * np.linalg.norm(v1) if k == 1 else 0)
        assert np.linalg.norm(fine[k], axis=1).max() <= lk * 1.02


def test_go_passes_waypoints_with_zero_acc_jerk_and_stops():
    ex = _expert()
    R1 = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    wps = [dict(name="a", p=[0.10, 0.0, 0.95], v=0.006),
           dict(name="b", p=[0.15, 0.05, 0.90], R=R1, v=np.array([0.0, 0.0, -0.002])),
           dict(name="c", p=[0.15, 0.05, 0.88])]
    ex.go(0, wps, "test", -1.0, hold=5)
    tr = ex.track
    for i, (wp, e) in enumerate(zip(wps, ex.seg_end)):
        np.testing.assert_allclose(tr["P"][e], wp["p"], atol=1e-12)
        np.testing.assert_allclose(tr["A"][e], 0.0, atol=1e-12)
        np.testing.assert_allclose(tr["J"][e], 0.0, atol=1e-12)
    np.testing.assert_allclose(tr["V"][ex.seg_end[1]], [0.0, 0.0, -0.002], atol=1e-12)
    np.testing.assert_allclose(tr["R"][-1], R1, atol=1e-9)          # c 는 R 없음 -> b 의 자세 유지
    np.testing.assert_allclose(tr["V"][-6:], 0.0, atol=1e-12)        # 멈춘 뒤 hold 5 스텝
    assert ex.motion_done(ex.n_move) and not ex.motion_done(ex.n_move - 1)
    # 저크 상한 (이음매에서 0 인 것은 위에서 봤다 — 스텝 사이 저크 변화는 구간이 짧으면 커질 수 있어 보장하지 않는다)
    assert np.linalg.norm(tr["J"], axis=1).max() <= LIM_P[2] * 1.02
    # 회전 속도 상한
    w = np.linalg.norm(tr["W"], axis=1)
    assert w.max() <= LIM_R[0] * 1.05


def test_replan_keeps_reference_state_and_changes_only_future():
    ex = _expert()
    ex.go(0, [dict(name="a", p=[0.2, 0.0, 0.9])], "test", -1.0)
    m = ex.n_move // 2
    before = ex.ref(m)
    ex.go(m, [dict(name="a", p=[0.2, 0.03, 0.9])], "test", -1.0)    # 목표가 3 cm 옮겨졌다
    after = ex.ref(m)
    for k in ("P", "V", "A", "J", "R", "W"):
        np.testing.assert_allclose(after[k], before[k], atol=1e-12)
    np.testing.assert_allclose(ex.track["P"][-1], [0.2, 0.03, 0.9], atol=1e-12)
    # 바꾼 직후에도 저크가 튀지 않는다 — 새 구간 첫 스텝 저크 = 바꾸기 전 저크
    j_old_next = before["J"]
    assert np.linalg.norm(ex.ref(m + 1)["J"] - j_old_next) < 0.5 * LIM_P[2]


def test_start_while_moving_fast_is_allowed():
    """개입이 켜진 순간 정책이 상한보다 빨리 움직이고 있어도 계획이 나온다(그 속도에서 이어 감속)."""
    ex = SmoothExpert(env=None, lim_pos=LIM_P, lim_rot=LIM_R)
    ex.set_rest(np.zeros(3), np.eye(3), v=np.array([0.025, 0.0, 0.0]))
    ex.go(0, [dict(name="a", p=[0.1, 0.0, 0.0])], "test", -1.0)
    np.testing.assert_allclose(ex.track["V"][0], [0.025, 0.0, 0.0])
    np.testing.assert_allclose(ex.track["P"][-1], [0.1, 0.0, 0.0], atol=1e-12)
