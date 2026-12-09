"""공유 백본 DP + STG 헤드 학습 데이터 — 같은 프레임을 BC 역할과 STG 역할로 나눠 쓴다.

희민 self-improving-gym 의 JointStgDataset·JointBatchSampler(projects/square_assembly/.../joint_stg_dataset.py,
2026-10-21 확인)와 같은 구성이다:
- 인덱스 i < N 은 BC 역할(디퓨전 손실), i >= N 은 같은 프레임 i-N 의 STG 역할(CE 손실).
- 배치 = BC 풀 bc_batch 개(epoch 마다 섞어 겹침 없이, drop_last) + STG 풀 stg_batch 개(복원 추출).
- epoch 길이는 BC 풀 기준.
- STG 라벨 = 에피소드 안 남은 스텝(길이 - 1 - t), num_bins - 1 에서 자른다.
- STG 풀에서 val_fraction 만큼의 에피소드를 뺀다(STG 정확도를 떼어 둔 에피소드로 재기 위해). BC 풀과는 무관하다.

라운드 학습(R1~)에서 더하는 것 (2026-10-22) — 노션 계획 페이지 결정 6·8·16 과 10-22 가중 정의.
결정 경위·사용자 발언은 scripts/train_vip_stg.py docstring 의 "라운드 학습 기록":
- round_pools: 시연 전부 · 개입 에피소드는 첫 개입부터 · 개입 없는 에피소드 전부. BC·STG 풀이 같다
  (intv_robot=true 면 BC 에만 intv_robot_pool 을 더한다).
- chunk_rates: 직전 라운드 STG 의 d 로 샘플 행동 창의 진척률(양 끝 / 할인). BC 배치 가중(policies/vip_stg.py)이 쓴다.
- linear_weights: 진척률을 샘플 가중으로(시연 1 · 개입 max(1,Δ) · robot max(0,Δ)) — 기본 방식(weighting=linear).
- sirius_weights: 같은 풀에 SIRIUS 클래스 상수 가중(weighting=sirius, 10-24 결정 22) — 가중 규칙만 바꾼 비교 조건.
- uniform_weights: 같은 풀에 모두 1(weighting=uniform, 12-08) — 비가중 비교군.
- intv_robot_pool: 개입 에피소드의 개입 전 robot 샘플을 BC 풀에 더할 때(intv_robot=true, 11-03) 행동 창 과반으로 클래스.
"""

import numpy as np
import torch

from manibot.utils.intervention_labels import LABEL_INTV, LABEL_PREINTV, LABEL_ROLLOUT, relabel_preintv


def steps_to_go(episode_data_index):
    """(N,) 프레임별 남은 스텝 = 에피소드 끝 프레임 - 지금 프레임."""
    starts = np.asarray(episode_data_index["from"])
    ends = np.asarray(episode_data_index["to"])
    out = np.empty(int(ends[-1]), dtype=np.int64)
    for s, e in zip(starts, ends):
        out[s:e] = np.arange(e - s - 1, -1, -1)
    return out


def stg_val_episodes(n_episodes, val_fraction, seed):
    """STG 풀에서 뺄 에피소드 번호 — RandomState(seed) 순열의 앞쪽 round(n * val_fraction) 개.
    원본 episode_split_by_name 은 데모 이름을 사전순으로 정렬한 뒤 같은 순열을 쓰므로, 같은 seed 여도 뽑히는 번호는 다르다."""
    if not val_fraction:
        return set()
    n_val = max(1, int(round(n_episodes * val_fraction)))
    return set(np.random.RandomState(seed).permutation(n_episodes)[:n_val].tolist())


def stg_pool(episode_data_index, val_episodes):
    """STG 역할로 쓸 프레임 = val 에피소드를 뺀 모든 프레임(시연 데이터는 전부 성공 구간이다)."""
    idx = []
    for ep, (s, e) in enumerate(zip(episode_data_index["from"], episode_data_index["to"])):
        if ep not in val_episodes:
            idx.extend(range(int(s), int(e)))
    return np.asarray(idx, dtype=np.int64)


def round_pools(episode_data_index, action_mode, n_demo):
    """라운드 데이터의 (keep, floor) — 둘 다 (N,) bool.
    keep  = 학습에 쓰는 프레임: 시연(앞 n_demo 에피소드) 전부 · 개입 에피소드는 첫 개입 프레임부터 끝까지 ·
            개입 없는 에피소드 전부. 개입 에피소드의 개입 전 robot 행동은 BC·STG 모두 쓰지 않는다(결정 6).
    floor = 시연·개입 샘플 — BC 배치 몫의 하한 1/B 를 받는다. 개입 없는 robot 샘플은 하한이 없다."""
    mode = np.asarray(action_mode).ravel()
    bad = set(np.unique(mode).tolist()) - {LABEL_ROLLOUT, LABEL_INTV}
    if bad:
        raise ValueError(f"action_mode 에 robot·개입 밖의 라벨 {sorted(bad)} — 풀 규칙이 없다")
    keep, floor = np.zeros(len(mode), bool), np.zeros(len(mode), bool)
    for ep, (s, e) in enumerate(zip(episode_data_index["from"], episode_data_index["to"])):
        s, e = int(s), int(e)
        intv = mode[s:e] == LABEL_INTV
        if ep < n_demo:
            if intv.any():
                raise ValueError(f"시연 에피소드 {ep} 에 개입 라벨 — n_demo_episodes 확인")
            keep[s:e] = floor[s:e] = True
        elif intv.any():
            on = s + int(np.argmax(intv))
            # 개입 뒤 robot 이 다시 조작하면 robot·개입이 섞인 청크가 생긴다 — 규칙을 정한 적 없으니 멈춘다(결정 6)
            if not intv[on - s:].all():
                raise ValueError(f"에피소드 {ep}: 개입 뒤 robot 복귀 — 섞인 청크 규칙이 없다")
            keep[on:e] = floor[on:e] = True
        else:
            keep[s:e] = True
    return keep, floor


def robot_episode_labels(labels, d, episode_data_index, action_mode, n_demo, how):
    """(N,) STG 정답 — 개입 없는 판(시연 뒤 · 개입 라벨 없음)만 직전 헤드 예측 d 로 바꾼다. 시연·개입 판은 그대로.
    사용자 12-02: "개입없는 에피소드 라벨을 stg로하면 어떨까" — 실제 남은 스텝은 정체·머뭇거림 중에도 1씩 줄어 같은 화면에
    다른 정답이 붙는다(같은 날 정체 분석: 헤드 입력을 늘려도 정체 가중이 안 내려감). 예측 d 는 화면으로 매기므로 정체에서 평평하다.
      actual = 지금 그대로(steps_to_go) · pred = round(d) · min = min(실제, round(d)) — 실제로 N 스텝에 끝냈으면 그 상태에서
      N 스텝 안에 끝낼 수 있다는 상한이라, 예측이 더 크면 실제를 남긴다(헤드보다 빨리 간 판의 정보는 버리지 않는다).
    대가: 그 판에서 헤드는 직전 헤드의 답을 다시 배운다(틀린 추정이 굳을 수 있다)."""
    if how == "actual":
        return labels
    if how not in ("pred", "min"):
        raise ValueError(f"robot_episode_label={how!r} — actual | pred | min")
    mode = np.asarray(action_mode).ravel()
    pred = np.maximum(np.rint(np.asarray(d, dtype=float)), 0).astype(labels.dtype)
    out = labels.copy()
    for ep, (s, e) in enumerate(zip(episode_data_index["from"], episode_data_index["to"])):
        s, e = int(s), int(e)
        if ep < n_demo or (mode[s:e] == LABEL_INTV).any():
            continue
        out[s:e] = pred[s:e] if how == "pred" else np.minimum(labels[s:e], pred[s:e])
    return out


def intv_robot_pool(episode_data_index, action_mode, n_demo, delta, k_preintv=15):
    """(add, add_intv) — 둘 다 (N,) bool. 개입 에피소드의 개입 전 샘플 중 BC 풀에 더할 것과, 그중 개입 클래스로 셀 것.
    사용자 11-03: "개입한 에피소드의 robot action 샘플도 학습하자 ... 다수결 방식으로 pre-intervention 샘플은 버리고"
    · "dp loss에만 적용해" — STG 풀은 round_pools 그대로 두고 이 샘플은 BC 에만 쓴다(호출하는 쪽).
    샘플 t 의 행동 창(delta, 에피소드 밖은 경계 프레임 — chunk_rates 와 같은 규칙) 라벨로 과반을 센다.
    라벨 = 개입 직전 k_preintv 프레임 preintv · 그 앞 robot · 개입 intv (k 15 = SIRIUS 코드, losses/sirius.py frame_labels).
    동률이면 preintv 가 아닌 쪽(losses/sirius.py majority 와 같다). preintv 과반 = 더하지 않음 · intv 과반 = 개입 클래스 ·
    robot 과반 = robot 클래스. 그래서 개입 과반 청크에 preintv 칸이 2~8개, robot 과반 청크에 1~8개 섞일 수 있다
    (창 16 · k 15 일 때 개입 시점 o 기준 o-7..o-1 · o-29..o-22 — 사용자가 다수결로 받아들인 섞임)."""
    mode = np.asarray(action_mode).ravel()
    delta = np.asarray(delta)
    add, add_intv = np.zeros(len(mode), bool), np.zeros(len(mode), bool)
    for ep, (s, e) in enumerate(zip(episode_data_index["from"], episode_data_index["to"])):
        s, e = int(s), int(e)
        intv = mode[s:e] == LABEL_INTV
        if ep < n_demo or not intv.any():
            continue
        on = int(np.argmax(intv))
        lab = relabel_preintv(mode[s:e], k=k_preintv)
        win = lab[np.clip(np.arange(on)[:, None] + delta, 0, e - s - 1)]          # (on, H) 개입 전 샘플의 행동 창
        cnt = np.stack([(win == c).sum(1) for c in (LABEL_ROLLOUT, LABEL_INTV, LABEL_PREINTV)], 1).astype(float)
        cnt[:, 2] -= 0.5                                                          # 동률이면 preintv 가 아닌 쪽
        cls = cnt.argmax(1)                                                       # 0 robot · 1 intv · 2 preintv
        add[s:s + on] = cls != 2
        add_intv[s:s + on] = cls == 1
    return add, add_intv


def chunk_rates(d, episode_data_index, delta, method, gamma, pad="fixed"):
    """(N,) 샘플 t 의 STG 진척률. d: (N,) 프레임별 남은 스텝 추정(score_stg) · delta: 행동 창 오프셋(t-1..t+14).
    창의 행동마다 r_k = d(o_j) - d(o_{j+1}) (j = t+delta[k], 그 행동 전후 관측). 창이 에피소드 밖이면 경계 프레임의 d 를
    쓴다 — 행동 패딩과 같은 규칙이라 끝 구간은 진척 0 칸이 섞인다.
      two  = sum_k r_k / H = (d_{t-1} - d_{t+15}) / H     양 끝 (결정 4)
      disc = sum_k gamma^k r_k / sum_k gamma^k              칸마다의 진척을 할인 평균 (10-22)
    pad = 창이 에피소드 밖으로 나간(패딩) 칸을 분모에 넣는가.
      fixed = 넣는다(결정 4, 분모 고정) — 끝 15 샘플은 STG 가 정확해도 (남은 칸+1)/16 로 깎인다.
      real  = 실제 칸만 합하고 실제 칸 수(disc 는 실제 칸의 gamma 합)로 나눈다 — 사용자 12-02: "padding한게 8이면,
              STG(8)-STG(1)을 8로 나눠서 그 샘플을 평가하자" · 안전장치 없이("전체 robot action class의 가중치를 샘플들이
              나눠갖는거니까"). 근거: R2 성공 판 끝 15 프레임(꽂기 마무리) STG 가중이 x0.48~0.54 로 행동 품질과 무관하게 깎였다
              (stage_weights.py). 실제 칸이 1~2 개인 맨 끝은 값이 튄다(R2 표준편차 2~6) — 받아들인 비용.
    STG 가 정확하고 정상 속도면 둘 다 1 이다(한 스텝에 남은 스텝 1 감소) — real 이면 끝 구간·첫 샘플도 1."""
    if pad not in ("fixed", "real"):
        raise ValueError(f"pad={pad!r} — fixed | real")
    delta = np.asarray(delta)
    if not np.array_equal(delta, np.arange(delta[0], delta[0] + len(delta))):
        raise ValueError(f"행동 창이 연속이 아니다: {delta.tolist()}")
    if method == "two":
        g = np.ones(len(delta))
    elif method == "disc":
        g = float(gamma) ** np.arange(len(delta))
    else:
        raise ValueError(f"rate={method!r} — two | disc")
    d = np.asarray(d, dtype=np.float64)
    offs = np.arange(delta[0], delta[-1] + 2)                  # 창 첫 행동 전 관측 .. 마지막 행동 뒤 관측 (H+1)
    out = np.empty(len(d))
    for s, e in zip(episode_data_index["from"], episode_data_index["to"]):
        s, e = int(s), int(e)
        idx = np.arange(s, e)[:, None] + offs
        w = d[np.clip(idx, s, e - 1)]
        r = (w[:, :-1] - w[:, 1:]) * g
        if pad == "fixed":
            out[s:e] = r.sum(1) / g.sum()
        else:
            inside = (idx >= s) & (idx <= e - 1)
            real = inside[:, :-1] & inside[:, 1:]              # 칸 앞뒤 관측이 둘 다 에피소드 안
            den = (real * g).sum(1)
            out[s:e] = np.where(den > 0, (r * real).sum(1) / np.where(den > 0, den, 1.0), 0.0)
    return out


def linear_weights(rate, kind):
    """(N,) 라운드 BC 샘플 가중 (weighting=linear, 사용자 10-22). kind: 0 시연 · 1 개입 · 2 robot · -1 제외.
    시연 1 고정 · 개입 max(1, Δ) · robot max(0, Δ) · 제외 0. 배치로 나누지 않고 손실에서 배치 크기로 평균한다 —
    그래서 각 샘플의 가중이 함께 뽑힌 샘플과 무관하고, 시연은 늘 비가중 BC 와 같은 1/B 를 받는다."""
    rate, kind = np.asarray(rate, dtype=np.float64), np.asarray(kind)
    w = np.where(kind == 0, 1.0, np.where(kind == 1, np.maximum(1.0, rate), np.maximum(0.0, rate)))
    return np.where(kind < 0, 0.0, w)


def sirius_weights(kind):
    """(N,) SIRIUS 클래스 상수 가중 (weighting=sirius, 사용자 10-24 — 계획 결정 22). kind: 0 시연 · 1 개입 · 2 robot · -1 제외.
    같은 공동 학습 시스템 안에서 가중 규칙만 SIRIUS 로 바꾼 비교 조건이라 풀·보조 손실·손실식((1/B)Σ w·l)은 linear 와 같다.
    w(c) = P*(c) / P(c), P 는 풀(kind >= 0) 안의 비율. 논문 §IV-D 의 P*: 시연 P(demo) · 개입 0.5 · preintv 0 · robot 나머지
    -> 시연 1 · 개입 0.5/P(intv) · robot max(0, 0.5 - P(demo)) / P(robot). 사용자 10-24: "논문 원문에 충실한 P*(c)=0".
    공개 코드의 preintv 0.002 항(manibot losses/sirius.py 는 그쪽을 따름)은 우리 풀에 개입 전 프레임이 없어(결정 6) 뺐다 —
    robot 식에서 0.002 를 빼든 말든 R1 풀에선 P(demo) 0.65 > 0.5 라 robot 이 어차피 0 이다(14차·B v2 와 같은 상황)."""
    kind = np.asarray(kind)
    n = np.array([(kind == k).sum() for k in (0, 1, 2)], dtype=np.float64)
    p = n / n.sum()
    table = np.array([1.0,
                      0.5 / p[1] if n[1] else 0.0,
                      max(0.0, 0.5 - p[0]) / p[2] if n[2] else 0.0])
    return np.where(kind < 0, 0.0, table[np.clip(kind, 0, 2)])


def sirius_stg_weights(rate, kind):
    """(N,) 결정 26 (2026-11-27 사용자): SIRIUS 클래스 몫은 그대로 두고, robot 클래스 몫만 STG 진척률 비율로 robot 샘플끼리 나눈다.
    사용자: "robot action만 STG로 평가해서 sirius방식에서 나눠갖는것" · "점수 s는 너의 이해가 맞아".
    시연 1 · 개입 0.5/P(intv) (sirius_weights 와 같다) · robot w_i = w_robot · s_i / mean(s),
      s = max(0, Δ) (직전 라운드 STG 의 양 끝 진척률, 결정 19) · w_robot = max(0, 0.5 - P(demo)) / P(robot) · mean = 풀 안 robot 전체.
    robot 클래스 합(Σ w_i)은 SIRIUS 와 같고 분배만 바뀐다 — 진척이 큰 robot 샘플이 몫을 더 가져간다. s 가 모두 0 이면 robot 은 0."""
    rate, kind = np.asarray(rate, dtype=np.float64), np.asarray(kind)
    w = sirius_weights(kind).astype(np.float64)
    robot = kind == 2
    if robot.any():
        s = np.maximum(0.0, rate[robot])
        m = s.mean()
        w[robot] = w[robot] * (s / m if m > 0 else 0.0)
    return w


def uniform_weights(kind):
    """(N,) 비가중 비교군 (weighting=uniform, 2026-12-08 사용자 — AI로봇 최종 발표 교수님 피드백 "normal data increased
    training 도 넣어서 SIRIUS·STG 둘 다 그보다 낫다는 것을 보여라"). 풀(kind >= 0)은 sirius·sirius_stg 와 같고 모두 1 —
    클래스 비율은 데이터에 있는 그대로다. 풀을 같게 둔 이유: PI 과반 청크 제외까지 바꾸면 SIRIUS 와 두 가지가 달라져
    가중 규칙의 효과만 떼어 볼 수 없다(사용자 12-08 "한 가지만"). 제외(-1)는 0."""
    return np.where(np.asarray(kind) < 0, 0.0, 1.0)


def robot_weights(rate, kind, mode, ep_success=None):
    """(N,) 개입 없는 자율 데이터 실험의 BC 가중 (2026-11-29 사용자: "STG로 샘플별 판단하는게 효과가 있다"를 본다).
    풀 = 시연 + 개입 없이 끝까지 굴린 정책 판(성공·실패 모두). 세 팔 모두 시연 1 · robot 평균 1(robot 총가중 = robot 샘플 수)
    로 맞춰 가중의 세기가 아니라 robot 안의 분배만 다르게 한다 — 계획 ~/claude/r18_rounds/sample_stg/plan_1129.md.
      robot_uniform = robot 모두 1 — 평가 없음(일반 BC 와 같다)
      robot_success = 성공 판 robot 은 같은 값, 실패 판 0 — 판 단위 평가(시뮬 성공 판정을 라벨로 쓴다). 가중 0 은 빼는 것과 같고
                      풀·스텝은 다른 팔과 같게 둔다(사용자 11-29 "가중치 0을 주면 거의 빼는거와 같잖아")
      robot_stg     = s_i / mean(s), s = max(0, Δ) — 샘플 단위 평가(라벨 없음, sirius_stg_weights 의 robot 분배와 같은 s)
      robot_success_stg = 성공 판 robot 은 (robot 수 / 성공 판 robot 수) · s_i / mean_성공판(s), 실패 판 0 (2026-11-30 사용자:
                      "성공한 에피소드로만 STG 학습을 했을 때도 어떻게 되는지 분석해야"). robot_success 와 판별 총가중이 같고
                      성공 판 안의 분배만 STG 로 다르다 — E 대 E+S 가 "성공 판정 위에 STG 가 보태나" 하나만 재게 하려고.
                      노션 「AI로봇 최종 발표 실험 구성」(428bd012de008132aa8ff24e2c0b476b).
    ep_success: (N,) bool — 그 프레임이 속한 판의 성공 여부(robot_success · robot_success_stg 가 쓴다).
    개입 라벨이 있으면 SIRIUS 클래스 규칙이 끼어야 해서 이 함수의 범위 밖이다 — 멈춘다."""
    rate, kind = np.asarray(rate, dtype=np.float64), np.asarray(kind)
    # 입력 검사 (11-29 Codex 검토: NaN 은 mean<=0 검사를 지나가고, 모르는 kind 는 조용히 0 이 된다)
    if rate.shape != kind.shape or rate.ndim != 1:
        raise ValueError(f"rate {rate.shape} · kind {kind.shape} — 같은 (N,) 이어야 한다")
    if not set(np.unique(kind).tolist()) <= {-1, 0, 2}:
        raise ValueError(f"kind {sorted(set(np.unique(kind).tolist()))} — 이 규칙은 -1 제외 · 0 시연 · 2 robot 만 (개입 없는 풀 전용)")
    w = np.where(kind == 0, 1.0, 0.0)
    robot = kind == 2
    if not robot.any():
        return w
    if mode == "robot_uniform":
        w[robot] = 1.0
    elif mode in ("robot_success", "robot_success_stg"):
        ok = np.asarray(ep_success, dtype=bool)
        if ok.shape != kind.shape:
            raise ValueError(f"ep_success {ok.shape} != kind {kind.shape}")
        good = robot & ok
        if not good.any():
            raise ValueError(f"성공 판 robot 샘플이 없다 — {mode} 를 정규화할 수 없다")
        w[good] = robot.sum() / good.sum()      # 실패 판이 없으면 U 와 같아진다
        if mode == "robot_success_stg":
            if not np.isfinite(rate[good]).all():
                raise ValueError("성공 판 robot 진척률에 비유한 값")
            s = np.maximum(0.0, rate[good])
            if s.mean() <= 0:
                raise ValueError("성공 판 robot 진척률이 모두 0 이하")
            w[good] *= s / s.mean()             # 성공 판 합은 robot_success 와 같다
    elif mode == "robot_stg":
        if not np.isfinite(rate[robot]).all():
            raise ValueError("robot 진척률에 비유한 값")
        s = np.maximum(0.0, rate[robot])
        if s.mean() <= 0:
            raise ValueError("robot 진척률이 모두 0 이하")
        w[robot] = s / s.mean()
    else:
        raise ValueError(f"robot_weights mode={mode!r} — robot_uniform | robot_success | robot_stg | robot_success_stg")
    # 세 팔 공통 불변식: 시연 합 = 시연 수 · robot 합 = robot 수 · 유한 · 음수 없음
    assert np.isfinite(w).all() and (w >= 0).all()
    assert np.isclose(w[kind == 0].sum(), (kind == 0).sum()) and np.isclose(w[robot].sum(), robot.sum())
    return w


class JointStgDataset(torch.utils.data.Dataset):
    def __init__(self, base, stg_idx, labels, num_bins, bc_rate=None, bc_floor=None, bc_weight=None):
        """bc_rate·bc_floor: (N,) 라운드 학습의 BC 샘플 진척률과 하한 대상 (weighting=batch_share).
        bc_weight: (N,) 미리 계산한 BC 샘플 가중 (weighting=linear). 주면 BC 역할 항목에 실어 보낸다."""
        self.base = base
        self.n = len(base)
        self._stg_set = set(np.asarray(stg_idx).tolist())
        self.labels = np.minimum(np.asarray(labels), num_bins - 1)
        if len(self.labels) != self.n:
            raise ValueError(f"STG 라벨 {len(self.labels)}개 != 프레임 {self.n}개")
        self.bc_rate, self.bc_floor = bc_rate, bc_floor
        if bc_rate is not None and not (len(bc_rate) == len(bc_floor) == self.n and np.isfinite(bc_rate).all()):
            raise ValueError("bc_rate·bc_floor 는 프레임 수만큼의 유한한 값이어야 한다")
        self.bc_weight = bc_weight
        if bc_weight is not None and not (len(bc_weight) == self.n and np.isfinite(bc_weight).all()
                                          and (np.asarray(bc_weight) >= 0).all()):
            raise ValueError("bc_weight 는 프레임 수만큼의 유한한 0 이상 값이어야 한다")

    @property
    def num_frames(self):
        return self.base.num_frames

    @property
    def num_episodes(self):
        return self.base.num_episodes

    def __len__(self):
        return 2 * self.n

    def __getitem__(self, index):
        frame, stg_role = index % self.n, index >= self.n
        item = self.base[frame]
        item["bc_mask"] = torch.tensor(not stg_role)
        item["stg_mask"] = torch.tensor(bool(stg_role and frame in self._stg_set))
        item["stg_label"] = torch.tensor(int(self.labels[frame]))
        if self.bc_rate is not None:
            item["bc_rate"] = torch.tensor(float(self.bc_rate[frame]), dtype=torch.float32)
            item["bc_floor"] = torch.tensor(bool(self.bc_floor[frame]))
        if self.bc_weight is not None:
            item["bc_weight"] = torch.tensor(float(self.bc_weight[frame]), dtype=torch.float32)
        return item


class StgBatchSampler:
    """STG 풀만 epoch 마다 섞어 배치로 — 헤드만 학습할 때(결정 29). 인덱스는 JointStgDataset 의 STG 역할(프레임 + n)."""

    def __init__(self, stg_idx, n_frames, batch, seed):
        self.stg_idx, self.n, self.batch = np.asarray(stg_idx), n_frames, batch
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return int(np.ceil(len(self.stg_idx) / self.batch))

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        perm = rng.permutation(self.stg_idx)
        for b in range(len(self)):
            yield [int(i) + self.n for i in perm[b * self.batch:(b + 1) * self.batch]]


class JointBatchSampler:
    def __init__(self, bc_idx, stg_idx, n_frames, bc_batch, stg_batch, seed):
        self.bc_idx, self.stg_idx = np.asarray(bc_idx), np.asarray(stg_idx)
        self.n, self.bc_batch, self.stg_batch = n_frames, bc_batch, stg_batch
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.bc_idx) // self.bc_batch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        bc = rng.permutation(self.bc_idx)
        for b in range(len(self)):
            stg = rng.choice(self.stg_idx, self.stg_batch) + self.n
            yield [int(i) for i in bc[b * self.bc_batch:(b + 1) * self.bc_batch]] + [int(i) for i in stg]
