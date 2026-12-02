"""Can(robosuite PickPlaceCan) 개입 전문가 — 캔을 집어 목표 칸에 놓는다. 움직이는 방식은 `scripted_expert.SmoothExpert`.

사용자 2026-12-02: "can은 5개로 진행해도 어느정도 성공률이 나오니까 빠르게 진행할 수 있을거야. 스크립트 짜는 것도 금방하고"
· "can 스크립트를 준비해볼래?" — square 의 "실패 상태 초반 개입"(SquareSmoothExpert)과 같은 수집을 Can 에서 하려고.

단계: pick(캔 위 접근점을 지나 파지점에 멈춤) -> close -> transport(들기 -> 목표 칸 위 -> 내리기) -> release(열고 들기).
실패(못 닿음·못 잡음·떨어뜨림·목표 밖에 놓임)는 reopen -> pick 으로 다시, 종류별 MAX_TRIES 를 넘으면 포기(aborted).
square 보다 단순하다 — 캔은 원기둥이라 위에서 잡는 손목 각을 고를 필요가 없다(지금 손목 yaw 를 그대로 쓰고 기울기만 편다).
높이는 can-ph50 시연(12-02 실측): 손끝 최저 0.861(= 캔이 놓인 중심 높이 0.86, 중심에서 잡는다) ·
에피소드별 최고 높이 중앙 1.107(옮기는 높이). 목표 칸 = env.target_bin_placements[object_id] (칸 가운데).
"""

import numpy as np

from manibot.envs.scripted_expert import SmoothExpert
from manibot.envs.square_expert import GRIP_EPS, LIM_POS0, LIM_ROT0

Z_UP = np.array([0.0, 0.0, 1.0])
GRASP_DZ = 0.0          # 파지점 = 캔 중심 높이 (시연 손끝 최저 0.861 ≈ 캔 중심 0.86)
OVER_DZ = 0.08          # 파지점 위 접근점 [m]
CLEAR_DZ = 0.06         # 손이 캔보다 이만큼 높지 않은데 옆에 있으면 먼저 든다 (손가락이 캔을 치지 않게)
CARRY_Z = 1.10          # 옮기는 손끝 높이 (시연 최고 높이 중앙 1.107)
PLACE_Z = 1.00          # 놓는 손끝 높이 — 시연은 높이 떨어뜨린다(놓는 순간 손끝 중앙 z 1.064, 10~90% 1.011~1.110).
                        # 처음엔 칸 가운데 0.93 까지 내렸는데 팔이 다 뻗어 멈췄다(12-02 시뮬 ep0: 손끝 0.884 에서 위로 못 감)
PLACE_DY = -0.06        # 놓는 점 = 목표 칸 가운데에서 로봇 쪽으로 6 cm (칸 y 0.28~0.525 · 가운데 0.4025). 시연 놓는 점 y 중앙 0.274
RETREAT_UP = 0.12       # 놓은 뒤 들기 — 성공 판정은 손끝이 캔에서 약 4 cm 넘게 떨어져야 난다(r_reach < 0.6)
V_OVER = 0.006          # 접근점을 지나며 내려가는 빠르기 [m/step] [내 선택]
V_PASS = 0.008          # 들기 경유점을 지나는 빠르기 [m/step] (square V_UP_PASS 와 같다)
V_LOWER = 0.008         # 목표 칸으로 내리는 최고 속도 [m/step]
UP_DXY = 0.10           # 들기 점을 갈 쪽으로 이만큼 앞에 둔다 [m] [내 선택] — 3 cm 는 지나는 속도에 비해 짧아 여전히 뒤로 뺐다(12-02)
V_CRUISE = 0.012        # 들기 점을 지나는 수평 빠르기 [m/step] [내 선택] — 긴 이송을 정지-정지 한 구간으로 하면 평균 속도가 최고속의 절반 아래다
ARRIVE_TOL = 0.03       # 파지점에서 이만큼 안이면 닫는다 [m] (square 와 같다 — 2 cm 는 캔 위 1.6 cm 에서 못 닫았다, 12-02 시뮬)
ARRIVE_WAIT = 15        # 기준이 끝난 뒤 실제 손끝을 기다리는 상한 [step]
S_GRIP_BUDGET = 30      # 그리퍼가 다 여닫히기를 기다리는 상한 [step] (square 와 같다)
S_WAIT = 20             # 놓은 뒤 캔이 자리 잡기를 기다리는 스텝
MAX_TRIES = 3           # 실패 종류별 재시도 상한 (square 와 같다)
CHECK_EVERY = 3         # 캔 위치를 다시 재는 주기 [step] (square 와 같다)
RETARGET_POS = 0.01     # 파지점이 이만큼 넘게 바뀌면 미래 궤적을 고친다 [m]
TIME_SCALE = 1.13       # 속도 상한 = square 상한(시연 최고속 16.6 mm/step 기준) x 이것 — can-ph50 시연 최고속 중앙 18.8 mm/step (12-02 실측)
WALL_NEAR = 0.07        # 캔이 통 벽에서 이만큼 안이면 손가락을 그 벽과 나란히 닫는다 [m] — 벌린 손가락 끝이 캔 중심에서 약 4 cm
LYING_TILT = np.radians(45)   # 캔 축이 이보다 누우면 손가락을 캔 축에 수직으로 닫는다
READY_P = np.array([-0.048, -0.098, 1.010])   # 못 닿으면 거쳐 가는 준비점 = 리셋 직후 손끝 (12-02 실측). square _to_ready 와 같은 생각 —
                                              # 무작위로 흔든 뒤 팔이 꼬여 먼 캔(x 0.20)에 15 cm 못 미쳤다(12-02 시뮬 random ep1·18)


def down_R(x_dir):
    """하향 파지 자세 — 접근축(z)이 월드 -z, 손가락이 닫히는 축(손끝 x, 12-02 실측: 두 손가락이 손끝 x 로 벌어진다)이 x_dir."""
    x = np.array(x_dir, float)
    x[2] = 0.0
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    z = -Z_UP
    return np.column_stack([x, np.cross(z, x), z])


class CanSmoothExpert(SmoothExpert):
    def __init__(self, env, jitter=False, time_scale=TIME_SCALE, **_):
        s = float(time_scale)
        super().__init__(env, lim_pos=(LIM_POS0[0] * s, LIM_POS0[1] * s ** 2, LIM_POS0[2] * s ** 3),
                         lim_rot=(LIM_ROT0[0] * s, LIM_ROT0[1] * s ** 2, LIM_ROT0[2] * s ** 3), grip_eps=GRIP_EPS)
        self.fails = dict(reach=0, grasp=0, drop=0, place=0)
        self.t_check = self.t_phase = 0
        self.t_done = None
        self.R_grasp = None
        self.go_ready = False          # 못 닿았다 — 열고 든 뒤 준비점을 거쳐 다시 잡는다

    # ── 상태 ──
    def _obj(self):
        return self.env.objects[self.env.object_id]

    def _can(self):
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[self._obj().name]])

    def _target(self):
        return np.array(self.env.target_bin_placements[self.env.object_id])

    def _close_dir(self, Rc):
        """손가락을 닫을 수평 방향. 12-02 시뮬: 리셋 자세는 손가락이 월드 y 로 닫혀, y 벽 가까운 캔에서 손가락이 벽에 걸려
        못 내려갔고(reach 실패) · 누운 캔은 손가락이 몸통에 걸렸다. 그래서 ① 누운 캔 = 캔 축에 수직 ② 벽 가까움 = 그 벽과 나란히
        ③ 그 밖 = 지금 손목 각 유지. 닫는 축은 앞뒤가 같으니 지금 손끝 x 와 가까운 부호를 고른다(손목을 덜 돌린다)."""
        cur = np.array(Rc[:, 0], float)
        cur[2] = 0.0
        q = self.sim.data.body_xquat[self.env.obj_body_id[self._obj().name]]
        w, x, y, z = q
        axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])   # 캔 몸 z 축(월드)
        c = self._can()
        want = None
        if np.arccos(min(1.0, abs(axis[2]))) > LYING_TILT:
            want = np.array([-axis[1], axis[0], 0.0])
        else:
            for pos, size in ((self.env.bin1_pos, self.env.bin_size), (self.env.bin2_pos, self.env.bin_size)):
                lo, hi = pos[:2] - size[:2] / 2, pos[:2] + size[:2] / 2
                if np.all(c[:2] > lo) and np.all(c[:2] < hi):
                    dx, dy = min(c[0] - lo[0], hi[0] - c[0]), min(c[1] - lo[1], hi[1] - c[1])
                    if min(dx, dy) < WALL_NEAR:
                        want = np.array([0.0, 1.0, 0.0]) if dx < dy else np.array([1.0, 0.0, 0.0])
        if want is None:
            return cur
        return want if float(want @ cur) >= 0 else -want

    def holding(self):
        return bool(self.env._check_grasp(gripper=self.env.robots[0].gripper, object_geoms=self._obj().contact_geoms))

    def _in_target(self):
        return not self.env.not_in_bin(self._can(), self.env.object_id)

    def _closed(self):
        q = self.gripper_q()
        return q[0] - q[1] < 0.05

    def _opened(self):
        q = self.gripper_q()
        return q[0] - q[1] > 0.07

    def _fail(self, kind, n):
        self.fails[kind] += 1
        if self.fails[kind] > MAX_TRIES:
            self.aborted = True
            self.stay(n, f"aborted_{kind}", self.grip, steps=0)
            return True
        return False

    # ── 단계 고르기 ──
    def start(self, n):
        self._decide(n)

    def _decide(self, n):
        """지금 상태로 할 단계 — 개입 시작 · 놓친 뒤 · 놓은 뒤 모두 같은 규칙."""
        p = self.eef()[0]
        c = self._can()
        if self.holding():
            self._transport(n)
        elif self._in_target():
            self._release(n)              # 이미 목표 칸 안 — 열고 비켜 준다
        elif self._closed() and np.linalg.norm(p[:2] - c[:2]) < 0.06 and p[2] < c[2] + CLEAR_DZ:
            self._reopen(n)               # 닫힌 손가락이 캔 옆 — 그 자리에서 열며 든다
        else:
            self._pick(n)

    def update(self, n):
        if self.aborted:
            return
        if self.env._check_success():
            self.done = True
            return
        ph = self.phase
        if ph == "pick":
            if self.motion_done(n):
                if np.linalg.norm(self.eef()[0] - self.wps[-1]["p"]) < ARRIVE_TOL:
                    self._close(n)
                elif self.t_done is None:
                    self.t_done = n
                elif n - self.t_done >= ARRIVE_WAIT:
                    self.t_done = None
                    if not self._fail("reach", n):
                        self.go_ready = True
                        self._reopen(n)
            else:
                self._retarget(n)
        elif ph == "close":
            q = self.gripper_q()
            if q[0] - q[1] < 0.01 or self.grip_done() or n - self.t_phase >= S_GRIP_BUDGET:
                if self.holding():
                    self._transport(n)
                elif not self._fail("grasp", n):
                    self._reopen(n)
        elif ph == "reopen":
            if self.motion_done(n) and (self._opened() or n - self.t_phase >= S_GRIP_BUDGET):
                if self.go_ready:
                    self.go_ready = False
                    self.go(n, [dict(name="ready", p=READY_P, R=down_R([0.0, 1.0, 0.0]))], "ready", -1.0)
                else:
                    self._pick(n)
        elif ph == "ready":
            if self.motion_done(n):
                self._decide(n)
        elif ph == "transport":
            if not self.holding():
                if self._in_target():
                    self._release(n)
                elif not self._fail("drop", n):
                    self._reopen(n)
            elif self.motion_done(n):
                self._release(n)
        elif ph == "release":
            if self.motion_done(n) and n - self.t_phase >= S_WAIT and not self._in_target():
                if not self._fail("place", n):
                    self._decide(n)

    # ── 단계별 경유점 ──
    def _pick_wps(self, n, first=False):
        R = self.R_grasp if self.R_grasp is not None else down_R(self._close_dir(self.ref(n)["R"]))
        grasp = self._can() + Z_UP * GRASP_DZ
        wps = [dict(name="over", p=grasp + Z_UP * OVER_DZ, R=R, v=-Z_UP * V_OVER), dict(name="grasp", p=grasp, R=R)]
        if first:
            p0 = self.ref(n)["P"]
            if np.linalg.norm(p0[:2] - grasp[:2]) > 0.03 and p0[2] < grasp[2] + CLEAR_DZ:
                wps.insert(0, dict(name="clear", p=np.r_[p0[:2], grasp[2] + CLEAR_DZ + OVER_DZ], v=V_PASS))
        return wps

    def _pick(self, n):
        self.R_grasp = None
        self.t_done = None
        wps = self._pick_wps(n, first=True)
        self.R_grasp = wps[-1]["R"]
        self.go(n, wps, "pick", -1.0)
        self.t_check = n

    def _retarget(self, n):
        """캔이 밀렸으면 남은 접근점·파지점을 지금 캔 위치로 고친다 — 미래만(SmoothExpert.go 는 n 이후만 바꾼다)."""
        if n - self.t_check < CHECK_EVERY or not self.wps:
            return
        self.t_check = n
        new = {w["name"]: w for w in self._pick_wps(n)}
        rest = [w for w in self.wps[self.seg_index(n):] if w["name"] in new]
        if rest and any(np.linalg.norm(np.asarray(new[w["name"]]["p"]) - np.asarray(w["p"])) > RETARGET_POS for w in rest):
            self.go(n, [new[w["name"]] for w in rest], "pick", -1.0)

    def _close(self, n):
        """닫는 동안은 실제 손끝 자세에 머문다 (square `_close` 와 같은 이유 — 기준을 겨냥하면 손끝이 바닥을 누른다)."""
        p, R = self.eef()
        self.go(n, [dict(name="settle", p=p, R=R)], "close", 1.0, hold=S_GRIP_BUDGET)
        self.grip_reset()
        self.t_phase = n

    def _reopen(self, n):
        """열면서 캔 위 CLEAR_DZ 까지 든다 — 움직이던 중이면 그 방향으로 서는 점 위로."""
        s = self.ref(n)
        stop = s["P"] + s["V"] * max(self.t_min, 1.5 * float(np.linalg.norm(s["V"])) / self.lim_pos[1]) / 2.0
        z = max(stop[2], self._can()[2] + CLEAR_DZ + OVER_DZ)
        self.go(n, [dict(name="up", p=np.r_[stop[:2], z])], "reopen", -1.0)
        self.grip_reset()
        self.t_phase = n

    def _transport(self, n):
        p = self.ref(n)["P"]
        tgt = self._target()
        xy = tgt[:2] + np.array([0.0, PLACE_DY])
        wps = []
        if p[2] < CARRY_Z - 0.02:
            # 들기 점을 **수평으로** 지난다 — 위로 비스듬히 지나면 그 점을 넘어 솟았다(square V_UP_PASS 와 같은 이유).
            # 들기 점은 갈 쪽으로 UP_DXY 앞 — 같은 xy 에서 앞으로 가는 속도로 지나게 하면 캔을 먼저 뒤로(벽 쪽으로) 뺐다(12-02 시뮬 ep0)
            h = xy - p[:2]
            u = h / np.linalg.norm(h) if np.linalg.norm(h) > 1e-3 else np.zeros(2)
            wps.append(dict(name="up", p=np.r_[p[:2] + u * min(UP_DXY, 0.5 * np.linalg.norm(h)), CARRY_Z], v=np.r_[u * V_CRUISE, 0.0]))
        # 목표 칸 위에서 한 번 선다 — 아래로 지나게 하면 긴 수평 구간이 위로 불룩 솟았다(1.2 m, 12-02 시뮬 ep0)
        wps += [dict(name="over", p=np.r_[xy, CARRY_Z]), dict(name="low", p=np.r_[xy, PLACE_Z], vmax=V_LOWER)]
        self.go(n, wps, "transport", 1.0)

    def _release(self, n):
        s = self.ref(n)
        self.go(n, [dict(name="retreat", p=s["P"] + Z_UP * RETREAT_UP, vmax=V_LOWER)], "release", -1.0, hold=S_WAIT)
        self.t_phase = n
