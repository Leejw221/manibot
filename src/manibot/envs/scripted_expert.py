"""스크립트 전문가의 **움직이는 방식** — task 와 무관한 공통 부분.

[사용자 2026-10-04] "움직이는 방식은 scripted_expert.py 에 두고, task 특성에 맞춰 (물체 위치·각도 같은)
정보를 기반으로 궤적을 만드는 방식만 task 마다 다르게 한다."

움직이는 방식:
  1. 궤적을 **만들어 두고** 스텝마다 시간대로 따라간다. 실행 중에 다시 그리지 않는다 — 실제 위치·속도에서
     자꾸 다시 그리면 청크로 끊어 실행할 때 "실제 속도 -> 다음 계획" 되먹임으로 흔들렸다
     [측정 2026-10-03: square 청크 실행 42/50 · 포화 52% -> 이 방식 50/50].
  2. 물체와 닿는 상태가 바뀌는 **사건**(잡힘·놓임·정렬 등)에서만 남은 궤적을 새로 만든다 — 하위 클래스가
     `start(n)` · `update(n)` 에서 정한다.
  3. 행동 = "궤적의 다음 점 - 실제 eef" 에 이득을 곱한 delta (robosuite OSC_POSE delta 기준).

궤적 재료: `segments`(경유점을 멈추지 않고 지나는 5차 다항식 구간) · `cruise`(가속 -> 최고 속도 순항 ->
감속) · `hold`(지금 자세 유지 — 그리퍼를 여닫을 때).
수집기 인터페이스: `Expert(env, jitter=False)` · `act()` · `stage` · `done` · `aborted`.

움직이는 방식 2 — `SmoothExpert` (2026-11-27, 아래 끝): 저크 연속 기준 궤적을 **자기 상태에서 이어** 미래만 고치고,
행동은 사람 시연처럼 속도에 비례한다. 위 1·3 과 다른 점은 그 클래스 docstring 에. 위 `ScriptedExpert` 는
VIP 라운드(R1~R3) 수집에 쓴 판이라 그대로 둔다.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation


# ── 5차 다항식 · 시간 맞춤 (square_expert 연속 모드도 이걸 쓴다) ────────────────────
def quintic(x0, v0, xf, vf, T):
    """5차 다항식 계수 — 위치·속도는 양끝 조건대로, 가속도는 양끝 0. 반환 (x0, v0, c3, c4, c5).
    실물 Piper 보간과 같은 식(Cashier_policy-dp `robots/piper_robot.py:113` _quintic_coeffs)."""
    ds, dv = xf - x0 - v0 * T, vf - v0
    return (x0, v0, (20 * ds - 8 * dv * T) / (2 * T ** 3),
            (-30 * ds + 14 * dv * T) / (2 * T ** 4), (12 * ds - 6 * dv * T) / (2 * T ** 5))


def qeval(c, t):
    x0, v0, c3, c4, c5 = c
    return x0 + v0 * t + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5


def fit_T(x0, v0, xf, vf, v_max, t_min=3):
    """속도가 v_max 를 넘지 않는 가장 짧은 시간 T [step].

    정지->정지면 T = 1.875 x 거리 / v_max 지만, 이미 움직이는 중에 다시 계획하면 그만큼 길게
    잡을 이유가 없다 — 길게 잡으면 다시 계획할 때마다 감속해 이송이 느려졌다 [측정 2026-10-01].
    출발 속도가 이미 v_max 보다 빠르면 그 속도를 상한으로 본다.
    """
    lim = max(v_max, float(np.linalg.norm(v0))) * 1.02
    T = max(t_min, float(np.linalg.norm(xf - x0)) / v_max)
    for _ in range(40):
        _, _, c3, c4, c5 = quintic(x0, v0, xf, vf, T)
        t = np.linspace(0.0, T, 17)[:, None]
        if np.linalg.norm(v0 + 3 * c3 * t ** 2 + 4 * c4 * t ** 3 + 5 * c5 * t ** 4, axis=1).max() <= lim:
            return T
        T *= 1.1
    return T


# 회전은 float64(scipy)로 — robosuite mat2quat 은 float32 라 0.03° 아래 회전이 0 이 된다 [실측 2026-10-03]
def rvec(R):
    return Rotation.from_matrix(R).as_rotvec()


def rmat(v):
    return Rotation.from_rotvec(np.asarray(v, float)).as_matrix()


Z3 = np.zeros(3)
# SmoothExpert.takeover 감속 길이 [step] = 마지막 정책 행동의 축별 최대 |a| x BRAKE_PER_UNIT, [MIN, MAX] 로 자름 (12-01 [내 선택])
BRAKE_PER_UNIT, BRAKE_MIN, BRAKE_MAX = 10, 4, 12


class ScriptedExpert:
    """궤적을 만들어 두고 따라가는 전문가의 공통 부분. 하위 클래스는 `start(n)` · `update(n)` 만 정한다.

    act() 는 env.step **직전에** 한 번 부른다: 처음이면 start, 아니면 update 로 사건을 보고 필요하면
    `self.set(...)` 으로 남은 궤적을 바꾼 뒤, 이번 스텝이 겨냥할 점으로 행동을 낸다.
    """

    def __init__(self, env, v_max=0.013, w_max=np.radians(5.0), t_min=3, kp=6.0, kr=2.0,
                 pos_scale=0.05, rot_scale=0.5, grip_moved=0.003, grip_still=3, grip_eps=2e-4,
                 grip_budget=40):
        self.env = env
        self.v_max, self.w_max, self.t_min = v_max, w_max, t_min
        # 행동 변환: robosuite OSC_POSE delta 는 행동 1 = 위치 0.05 m · 회전 0.5 rad (output_max)
        self.kp, self.kr, self.pos_scale, self.rot_scale = kp, kr, pos_scale, rot_scale
        self.grip_moved, self.grip_still, self.grip_eps = grip_moved, grip_still, grip_eps
        self.grip_budget = grip_budget
        self.n = 0
        self.log = []                  # (step, 단계) — 언제 궤적을 새로 만들었나
        self.traj = None
        self.phase = "init"
        self.done = False
        self.aborted = False

    # ── 하위 클래스가 정한다 ──
    def start(self, n):
        raise NotImplementedError

    def update(self, n):
        raise NotImplementedError

    # ── 따라가기 ──
    @property
    def stage(self):
        return self.phase

    @property
    def sim(self):
        return self.env.sim            # hard_reset 이면 리셋마다 sim 객체가 바뀐다 — 캐시하지 않는다

    def act(self):
        if self.traj is None:
            self.start(0)
        else:
            self.update(self.n)
        pos, R, grip = self.target(self.n)
        self.n += 1
        return self.action(pos, R, grip)

    def target(self, n, k=0):
        """step n+k 의 행동이 겨냥할 자세 = 궤적에서 시각 n+k+1 의 점. 끝나면 마지막 점을 유지."""
        return self.traj[min(max(n - self.t0 + k, 0), len(self.traj) - 1)]

    def set(self, traj, n, phase, wait=None):
        """남은 궤적을 바꾼다. wait = 궤적 끝의 대기 칸 수(그 앞까지가 움직임)."""
        self.traj, self.t0, self.phase, self.wait = traj, n, phase, wait
        self.log.append((n, phase))

    def motion_done(self, n):
        return n - self.t0 >= len(self.traj) - (self.wait or 0)

    def action(self, pos, R, grip):
        p, Rc = self.eef()
        a = np.zeros(self.env.action_dim)
        a[:3] = np.clip(self.kp * (pos - p) / self.pos_scale, -1.0, 1.0)
        a[3:6] = np.clip(self.kr * rvec(R @ Rc.T) / self.rot_scale, -1.0, 1.0)
        a[-1] = grip
        return a

    # ── 로봇 상태 (robosuite 한 팔) ──
    def eef(self):
        r = self.env.robots[0]
        s = r.eef_site_id[r.arms[0]]
        return (np.array(self.sim.data.site_xpos[s]), np.array(self.sim.data.site_xmat[s]).reshape(3, 3))

    def gripper_q(self):
        r = self.env.robots[0]
        return np.array(self.sim.data.qpos[r._ref_gripper_joint_pos_indexes[r.arms[0]]])

    # ── 궤적 재료 ──
    def segments(self, p0, R0, wps, grip, v0=None):
        """(p0, R0) 에서 속도 v0(없으면 정지)로 출발해 경유점들을 지나 마지막에서 멈추는 궤적.

        wps: [(pos, R, v_max | None)]. 반환: 스텝마다 (pos, R, grip) — 첫 원소가 출발 다음 스텝의 목표다.
        경유점 끝속도는 다음 경유점 쪽으로 min(0.5 v_max, 거리/t_min), 시간은 속도 상한을 넘지 않는
        가장 짧은 값(fit_T)을 스텝 단위로 올림."""
        out = []
        p, R, v = np.asarray(p0, float), R0, (Z3.copy() if v0 is None else np.asarray(v0, float))
        for i, (pt, Rt, vl) in enumerate(wps):
            pt, vl = np.asarray(pt, float), vl or self.v_max
            vf = Z3.copy()
            if i < len(wps) - 1:
                d = np.asarray(wps[i + 1][0], float) - pt
                nd = np.linalg.norm(d)
                if nd > 1e-6:
                    vf = d / nd * min(0.5 * vl, nd / self.t_min)
            r = rvec(Rt @ R.T)
            T = int(np.ceil(max(fit_T(p, v, pt, vf, vl, self.t_min), fit_T(Z3, Z3, r, Z3, self.w_max, self.t_min))))
            cp, cr = quintic(p, v, pt, vf, T), quintic(Z3, Z3, r, Z3, T)
            out += [(qeval(cp, k), rmat(qeval(cr, k)) @ R, float(grip)) for k in range(1, T + 1)]
            p, R, v = pt, Rt, vf
        return out

    def cruise(self, p0, R0, corner, end, Rt, grip, v_max=None, ramp=10, r_max=0.08):
        """p0 -> corner -> end 꺾인 경로를 **최고 속도로 달리는** 궤적 [사용자 2026-10-03].

        정지->정지 5차 구간은 평균 속도가 최고의 53% 라 먼 이동이 느리다(square 운반 39 cm 에 67 스텝 -> 49).
        ramp 스텝 동안 smoothstep 으로 가속 -> v_max 순항 -> ramp 스텝 감속(가속도도 이어진다).
        모서리는 2차 베지어로 깎는다 — 반경은 앞 구간의 절반 · 뒤 구간의 절반 · r_max 중 작은 값.
        회전은 전체 시간에 5차로 나눈다(최고 각속도 1.875 x 평균 <= w_max)."""
        v_max = v_max or self.v_max
        p0, c, e = (np.asarray(x, float) for x in (p0, corner, end))
        d1, d2 = c - p0, e - c
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        r = min(0.5 * l1, 0.5 * l2, r_max)
        a, b = c - d1 / max(l1, 1e-9) * r, c + d2 / max(l2, 1e-9) * r
        u = np.linspace(0, 1, 200)[:, None]
        pts = np.vstack([p0 + (a - p0) * u, (1 - u) ** 2 * a + 2 * u * (1 - u) * c + u ** 2 * b, b + (e - b) * u])
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = sl[-1]
        rv = rvec(Rt @ R0.T)
        T = max(int(np.ceil(ramp + L / v_max)), 2 * ramp, int(np.ceil(1.875 * np.linalg.norm(rv) / self.w_max)))
        v = L / (T - ramp)

        def s_of(t):
            if t <= ramp:
                x = t / ramp
                return v * ramp * (x ** 3 - x ** 4 / 2)
            if t >= T - ramp:
                y = (T - t) / ramp
                return L - v * ramp * (y ** 3 - y ** 4 / 2)
            return v * ramp / 2 + v * (t - ramp)

        cr = quintic(Z3, Z3, rv, Z3, T)
        return [(np.array([np.interp(s_of(k), sl, pts[:, i]) for i in range(3)]),
                 rmat(qeval(cr, k)) @ R0, float(grip)) for k in range(1, T + 1)]

    def hold(self, n, phase, grip, steps=None):
        """**지금 실제 자세**를 유지하며 그리퍼만 여닫는다. 계획한 점(몇 mm 아래)을 계속 겨냥하면 손끝이
        눌린 채 걸려 손가락이 안 닫힌다 [측정 2026-10-03 square]. 끝나는 시점은 grip_done 으로 본다."""
        p, Rc = self.eef()
        steps = steps or self.grip_budget
        self.set([(p, Rc, float(grip))] * steps, n, phase, wait=steps)
        self.q0, self.still, self.prev = None, 0, None

    def grip_done(self):
        """손가락이 움직였다가 멈췄나. 명령 직후엔 아직 안 움직여서 멈춤만 보면 너무 일찍 끝난다."""
        q = self.gripper_q()
        if self.q0 is None:
            self.q0 = q
        self.still = self.still + 1 if self.prev is not None and np.abs(q - self.prev).max() < self.grip_eps else 0
        self.prev = q
        return np.abs(q - self.q0).max() > self.grip_moved and self.still >= self.grip_still


# ══ 움직이는 방식 2: 저크 연속 기준 궤적 + 속도 비례 행동 [사용자 2026-11-27] ═══════════════════════════
# 사용자: "어차피 시뮬레이션이니까 미래의 궤적만 갱신하면 흔들림이 적지 않아?" · "우리가 nero로 했던것처럼 저크까지
# 프로파일이 부드럽게 움직여야하지 않을까?" · "모든 숫자를 시연데이터와 유사하게 맞춰".

def _m7_inverse():
    """τ ∈ [0,1] 7차 다항식: [x, x', x'', x'''](0) · [x, x', x'', x'''](1) -> 계수 c0..c7 로 가는 행렬."""
    A = np.zeros((8, 8))
    for k in range(4):
        A[k, k] = math.factorial(k)
        for i in range(k, 8):
            A[4 + k, i] = math.factorial(i) / math.factorial(i - k)
    return np.linalg.inv(A)


_M7I = _m7_inverse()


def _basis7(tau, k):
    """k 계 도함수 기저 [len(tau), 8]: d^k/dτ^k τ^i = i!/(i-k)! τ^(i-k)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    B = np.zeros((len(tau), 8))
    for i in range(k, 8):
        B[:, i] = math.factorial(i) / math.factorial(i - k) * tau ** (i - k)
    return B


_TAU_CHECK = np.linspace(0.0, 1.0, 41)
_B_CHECK = [_basis7(_TAU_CHECK, k) for k in range(4)]


def poly7_fit(x0, v0, a0, j0, x1, v1, lim, t_min=4, t_max=400):
    """시작 (위치·속도·가속도·저크) -> 끝 (위치·속도, 가속도·저크 0) 을 잇는 7차 다항식 중 **상한을 다 지키는
    가장 짧은 정수 스텝 T** 와 그 계수 [8, d] 를 고른다. 단위는 스텝 (속도 = 1 스텝 이동량).

    lim = (속도·가속도·저크 상한, 벡터 크기 기준). 시작·끝 상태가 이미 상한을 넘으면(정책이 빨리 움직이던 중
    개입이 켜진 경우) 그 크기의 1.05 배까지 허용한다 — 아니면 어떤 T 도 안 된다.
    짧은 T 부터 고르는 이유: 시작 속도가 0 이 아니면 T 가 길수록 그 방향으로 더 나갔다 돌아온다(넘침).
    """
    x0, v0, a0, j0, x1, v1 = (np.atleast_1d(np.asarray(z, float)) for z in (x0, v0, a0, j0, x1, v1))
    lv = max(lim[0], 1.05 * np.linalg.norm(v0), 1.05 * np.linalg.norm(v1))
    la = max(lim[1], 1.05 * np.linalg.norm(a0))
    lj = max(lim[2], 1.05 * np.linalg.norm(j0))
    Ts = np.arange(t_min, t_max + 1, dtype=float)
    t = Ts[:, None]
    z = np.zeros((len(Ts), len(x0)))
    b = np.stack([z + x0, v0 * t, a0 * t ** 2, j0 * t ** 3, z + x1, v1 * t, z, z])     # [8, nT, d]
    c = np.einsum("ij,jtd->itd", _M7I, b)
    ratio = np.zeros(len(Ts))
    for k, lk in ((1, lv), (2, la), (3, lj)):
        val = np.einsum("si,itd->tsd", _B_CHECK[k], c) / Ts[:, None, None] ** k
        ratio = np.maximum(ratio, np.linalg.norm(val, axis=2).max(axis=1) / lk)
    return Ts, c, ratio            # ratio <= 1 이면 상한을 다 지킨다


def poly7_eval(c, T, ts):
    """계수 c [8, d] · 길이 T 인 구간을 스텝 ts 에서 -> (위치, 속도, 가속도, 저크) 각 [len(ts), d]."""
    tau = np.asarray(ts, float) / T
    return tuple(_basis7(tau, k) @ c / T ** k for k in range(4))


class SmoothExpert:
    """저크 연속 기준 궤적을 따라가는 전문가의 공통 부분 — 하위 클래스는 `start(n)` · `update(n)` 만 정한다.

    위 `ScriptedExpert` 와 다른 점:
      1. 다시 계획할 때 출발점 = **기준 궤적 자신의 상태**(위치·속도·가속도·저크, `ref(n)`). 측정값은 계획에
         안 들어가므로 10-03 의 "실제 속도 -> 다음 계획" 되먹임이 없다 — 그래서 목표(물체 위치)가 바뀌면 아무
         때나 **미래만** 고친다 (`go` 가 n 이후를 갈아끼운다. n 까지의 기준은 그대로).
      2. 구간 = 7차 다항식. 경유점은 가속도·저크 0 으로 지나고 회전은 경유점마다 멈추므로 이음매에서도 저크까지
         연속이다. 구간 시간 = 위치·회전 상한(속도·가속도·저크)을 다 지키는 가장 짧은 정수 스텝 (`poly7_fit`).
      3. 행동 = 사람 시연처럼 **기준 속도에 비례** + 기준과 실제 손끝 차이에 거는 작은 되먹임. 비례 계수는 PH50
         시연 최소제곱(위치 81.5 / m · 회전 8.6 / rad, `~/claude/r18_rounds/demo_stages.py` 11-27) — 사람
         행동은 그 스텝 손끝 이동량에 거의 비례한다. 위 방식(오차 x 6 / 0.05)은 오차가 8.3 mm 만 넘어도 ±1 에 붙었다.

    경유점 wps = [dict(name, p, R=None, v=None, vmax=None)]: v = 3 벡터(그 속도로 지남) · 스칼라(앞뒤 경유점 방향으로
    그 빠르기) · None(멈춤). 마지막은 늘 멈춘다. R=None 이면 직전 자세 유지. vmax · amax = 그 구간만의 속도 · 가속도 상한.
    """

    def __init__(self, env, lim_pos, lim_rot, ff_pos=81.5, ff_rot=8.6, k_pos=40.0, k_rot=2.0, t_min=4,
                 grip_moved=0.003, grip_still=3, grip_eps=2e-4):
        self.env = env
        self.lim_pos, self.lim_rot = tuple(lim_pos), tuple(lim_rot)
        self.ff_pos, self.ff_rot, self.k_pos, self.k_rot = ff_pos, ff_rot, k_pos, k_rot
        self.t_min = t_min
        self.grip_moved, self.grip_still, self.grip_eps = grip_moved, grip_still, grip_eps
        self.n = 0
        self.track = None
        self.t0 = 0
        self.n_move = 0
        self.wps, self.seg_end = [], []
        self.phase = "init"
        self.grip = -1.0
        self.done = False
        self.aborted = False
        self._brake = None             # takeover() 가 채운다 — (마지막 정책 행동, 감속 스텝 수, 지금 몇 번째)
        self.log = []                  # (step, 단계) — 언제 계획을 새로 만들었나

    # ── 하위 클래스가 정한다 ──
    def start(self, n):
        raise NotImplementedError

    def update(self, n):
        raise NotImplementedError

    @property
    def stage(self):
        return self.phase

    @property
    def sim(self):
        return self.env.sim

    # ── 기준 궤적 ──
    def set_rest(self, p, R, v=None, w=None):
        """기준 궤적을 한 점에서 시작한다 (개입 시작 · 처음). v·w = 그 순간 속도 [/step] — 없으면 정지."""
        z = np.zeros(3)
        self.track = dict(P=[np.asarray(p, float)], V=[z if v is None else np.asarray(v, float)], A=[z], J=[z],
                          R=[np.asarray(R, float)], W=[z if w is None else np.asarray(w, float)], WA=[z], WJ=[z])
        self.track = {k: np.asarray(x) for k, x in self.track.items()}
        self.t0, self.n_move = self.n, 0

    def ref(self, n):
        """step n 의 기준 상태. 궤적 끝을 넘으면 마지막 점에 멈춰 있다."""
        k = n - self.t0
        N = len(self.track["P"])
        if k < N:
            return {key: x[max(k, 0)] for key, x in self.track.items()}
        z = np.zeros(3)
        return dict(P=self.track["P"][-1], V=z, A=z, J=z, R=self.track["R"][-1], W=z, WA=z, WJ=z)

    def go(self, n, wps, phase, grip, hold=0, keep=None):
        """ref(n) 에서 출발해 경유점들을 지나 마지막에서 멈추고 hold 스텝 머문다 — n 이후 기준만 바꾼다.

        keep = (m, wp): n ~ m 은 지금 기준을 그대로 두고(지금 향하는 경유점 wp 까지의 구간) m 의 상태에서 wps 로
        잇는다. 모양만 잡는 경유점(들기 등)을 다시 잴 때마다 다시 겨냥하면 이미 지나친 점으로 되돌아가 맴돌았다
        [11-27 시뮬 demo_15: 봉까지 190 <-> 265 mm 왕복 400 스텝]."""
        keys = ("P", "V", "A", "J", "R", "W", "WA", "WJ")
        if keep is not None:
            m, wp_kept = keep
            out = {k: list(self.track[k][n - self.t0:m - self.t0 + 1]) for k in keys}
            s = {k: out[k][-1] for k in keys}
            seg_end, kept_wps = [m], [wp_kept]
        else:
            s = self.ref(n)
            out = {k: [s[k]] for k in keys}
            seg_end, kept_wps = [], []
        x, v, a, j = s["P"], s["V"], s["A"], s["J"]
        Rb, w, wa, wj = s["R"], s["W"], s["WA"], s["WJ"]
        prev, z = x, np.zeros(3)
        for i, wp in enumerate(wps):
            pt = np.asarray(wp["p"], float)
            Rt = Rb if wp.get("R") is None else np.asarray(wp["R"], float)
            v1 = self._pass_velocity(wps, i, prev)
            lim = (self.lim_pos[0] if wp.get("vmax") is None else min(self.lim_pos[0], wp["vmax"]),
                   self.lim_pos[1] if wp.get("amax") is None else min(self.lim_pos[1], wp["amax"]),
                   self.lim_pos[2])
            Ts, cp, rp = poly7_fit(x, v, a, j, pt, v1, lim, self.t_min)
            _, cr, rr_ = poly7_fit(z, w, wa, wj, rvec(Rt @ Rb.T), z, self.lim_rot, self.t_min)
            r = np.maximum(rp, rr_)
            # 다 지키는 T 가 없으면 가장 덜 넘는 T — 예전엔 최대(400)를 골라 400 스텝 갇혔다 [11-27 시뮬 demo_170 reopen]
            q = int(np.argmax(r <= 1.0)) if (r <= 1.0).any() else int(np.argmin(r))
            T = int(Ts[q])
            ts = np.arange(1, T + 1)
            pp = poly7_eval(cp[:, q, :], T, ts)
            rr = poly7_eval(cr[:, q, :], T, ts)
            for key, arr in zip(("P", "V", "A", "J"), pp):
                out[key] += list(arr)
            out["R"] += [rmat(r) @ Rb for r in rr[0]]
            for key, arr in zip(("W", "WA", "WJ"), rr[1:]):
                out[key] += list(arr)
            out["P"][-1], out["V"][-1], out["A"][-1], out["J"][-1] = pt, v1, z, z   # 끝을 정확히 맞춘다(반올림 제거)
            out["R"][-1], out["W"][-1], out["WA"][-1], out["WJ"][-1] = Rt, z, z, z
            x, v, a, j, Rb, w, wa, wj, prev = pt, v1, z, z, Rt, z, z, z, pt
            seg_end.append(n + len(out["P"]) - 1)
        n_move = len(out["P"]) - 1
        for _ in range(hold):
            for key in out:
                out[key].append(out[key][-1] if key in ("P", "R") else z)
        self.track = {k: np.asarray(vals) for k, vals in out.items()}
        self.t0, self.n_move = n, n_move
        self.wps, self.seg_end = kept_wps + list(wps), seg_end
        self.phase, self.grip = phase, float(grip)
        self.log.append((n, phase))

    def _pass_velocity(self, wps, i, prev):
        if i == len(wps) - 1 or wps[i].get("v") is None:
            return np.zeros(3)
        v = wps[i]["v"]
        if np.ndim(v) == 0:
            d = np.asarray(wps[i + 1]["p"], float) - np.asarray(prev, float)
            nd = np.linalg.norm(d)
            return d / nd * float(v) if nd > 1e-9 else np.zeros(3)
        return np.asarray(v, float)

    def stay(self, n, phase, grip, steps):
        """지금 기준 자세에 머문다. 움직이던 중이면 그 방향으로 부드럽게 서는 점까지 간 뒤 머문다."""
        s = self.ref(n)
        sp = float(np.linalg.norm(s["V"]))
        stop = s["P"] + s["V"] * max(self.t_min, 1.5 * sp / max(self.lim_pos[1], 1e-9)) / 2.0
        self.go(n, [dict(name="stay", p=stop)], phase, grip, hold=steps)

    def motion_done(self, n):
        return n >= self.t0 + self.n_move

    def seg_index(self, n):
        """지금 향하고 있는 경유점의 번호."""
        for i, e in enumerate(self.seg_end):
            if n < e:
                return i
        return len(self.seg_end) - 1

    # ── 넘겨받기 ──
    def takeover(self, action, steps=None):
        """정책에게서 넘겨받을 때 **정책의 마지막 행동에서 시작해 행동을 0 까지 부드럽게 줄여 멈춘 뒤** 계획한다.

        2026-12-01 사용자: "현재 있는 행동으로 부드럽게 정지하고 진행해야하는거 아니야?" — 예전엔 넘겨받는 순간
        실제 손끝의 위치·속도에서(가속도·저크는 0 으로) 곧바로 첫 경유점을 향해 계획해, 첫 행동이 정책의 마지막 행동과
        달랐다 [측정 11-30: 행동 변화 중앙 0.14 · ~/claude/r18_rounds/late_intv/out/probe_s0_base.json].
        감속 = 위치·회전 6 축에 7차 smoothstep 계수 s(x) = 1 - (35x⁴ - 84x⁵ + 70x⁶ - 20x⁷) 를 곱한다. s 는 양끝에서
        1~3 차 도함수가 0 이라 행동이 저크까지 이어지고, 첫 행동 = 마지막 정책 행동이다. robosuite OSC delta 는 행동이
        곧 이번 스텝 이동 명령이라 행동을 줄이면 팔이 그만큼 감속한다. 그리퍼는 마지막 명령 그대로(쥔 것을 놓지 않게).
        감속 길이 = 축별 최대 |행동| x BRAKE_PER_UNIT 스텝을 [BRAKE_MIN, BRAKE_MAX] 로 자른다 [내 선택]."""
        a = np.asarray(action, float).copy()
        if steps is None:
            steps = int(np.clip(np.ceil(BRAKE_PER_UNIT * np.abs(a[:6]).max()), BRAKE_MIN, BRAKE_MAX))
        self._brake = (a, int(steps), 0)
        self.phase = "brake"

    # ── 행동 ──
    def act(self):
        if self._brake is not None:
            a, T, k = self._brake
            x = k / T
            out = a.copy()
            out[:6] *= 1.0 - (35 * x ** 4 - 84 * x ** 5 + 70 * x ** 6 - 20 * x ** 7)
            self._brake = (a, T, k + 1) if k + 1 < T else None
            self.grip = float(a[-1])
            self.n += 1
            return out
        if self.track is None:
            self._init_ref()
            self.start(self.n)
        else:
            self.update(self.n)
        s0, s1 = self.ref(self.n), self.ref(self.n + 1)
        self.n += 1
        return self.action(s0, s1)

    def _init_ref(self):
        """지금 실제 손끝 자세·속도에서 기준을 시작한다 — 개입이 켜진 순간 팔이 움직이고 있을 수 있다."""
        p, R = self.eef()
        r = self.env.robots[0]
        name = self.sim.model.site_id2name(r.eef_site_id[r.arms[0]])
        dt = float(self.env.control_timestep)
        self.set_rest(p, R, v=np.asarray(self.sim.data.get_site_xvelp(name)) * dt,
                      w=np.asarray(self.sim.data.get_site_xvelr(name)) * dt)

    def action(self, s0, s1):
        """robosuite OSC_POSE delta: 위치 3 · 회전 3(월드 축각) · 그리퍼."""
        p, Rc = self.eef()
        a = np.zeros(self.env.action_dim)
        a[:3] = self.ff_pos * (s1["P"] - s0["P"]) + self.k_pos * (s0["P"] - p)
        a[3:6] = self.ff_rot * rvec(s1["R"] @ s0["R"].T) + self.k_rot * rvec(s0["R"] @ Rc.T)
        a[:6] = np.clip(a[:6], -1.0, 1.0)
        a[-1] = self.grip
        return a

    # ── 로봇 상태 (robosuite 한 팔) ──
    def eef(self):
        r = self.env.robots[0]
        s = r.eef_site_id[r.arms[0]]
        return (np.array(self.sim.data.site_xpos[s]), np.array(self.sim.data.site_xmat[s]).reshape(3, 3))

    def gripper_q(self):
        r = self.env.robots[0]
        return np.array(self.sim.data.qpos[r._ref_gripper_joint_pos_indexes[r.arms[0]]])

    def grip_reset(self):
        self.q0, self.still, self.prev = None, 0, None

    def grip_done(self):
        """손가락이 움직였다가 멈췄나 (ScriptedExpert.grip_done 과 같은 판정)."""
        q = self.gripper_q()
        if self.q0 is None:
            self.q0 = q
        self.still = self.still + 1 if self.prev is not None and np.abs(q - self.prev).max() < self.grip_eps else 0
        self.prev = q
        return np.abs(q - self.q0).max() > self.grip_moved and self.still >= self.grip_still
