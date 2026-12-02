"""배포 데이터 수집 — 정책을 굴리다 **사람이 트리거하면 스크립트가 교정**한다.

APO Algorithm 1 의 `Deployment(pi_theta, D_h)` 에 해당한다.  base policy 를 배포해
실패로 가는 상황을 사람이 보고 `i` 로 개입을 켠다.  교정 행동은 전문가(`sim.expert`)가
현재 상태에서 이어서 낸다 — VR 텔레오퍼가 없어도 되고 시드를 붙일 수 있다.

**저장 형식과 라벨은 실물(`manipulation_pipeline/flare/scripts/rollout_intervention.py`)과
같게 맞춘다** — 시뮬과 실물이 갈라지면 여기서 만든 것을 실물에 못 얹는다.
    LeRobotDataset (parquet + mp4) + 프레임마다 `action_mode`
    action_mode  0 = rollout(정책)  ·  1 = intervention(교정)
APO 의 c=0(개입 직전 K 프레임)은 **학습 직전에** `utils/intervention_labels.relabel_preintv`
로 만든다. 수집에 넣으면 K 를 바꿀 때마다 다시 수집해야 하고 실물 데이터와 형식이 갈린다.

키 (`teleoperators/keyboard_trigger.py`, LeRobot 규약 + i):
    i = 개입 토글 · →/n = 다음 에피소드 · ←/r = 다시 · s = 저장 · ESC/q = 중단

사용:
    python -m manibot.scripts.collect_intervention task=square_ph50 \\
        checkpoint_path=outputs/.../checkpoints/step_0000050000 n_episodes=50 \\
        repo_id=Leejungwook/square-deploy-round1

    # 학습용 zarr 로 (실물 데이터와 같은 경로).  ⚠ **--native 를 빼면 안 된다** —
    # 기본값이 240x320 으로 키우는데 robosuite 는 84x84 로 렌더하고 정책은 76x76 으로 크롭한다
    python src/manibot/scripts/convert.py --local-dir <root> --native -o data/<이름>_zarr
"""

import logging
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from manibot.policies.factory import make_policy
from manibot.rollout import make_predict_fn
from manibot.rollout.merger import make_merger
from manibot.utils.checkpoints import load_ema_weights, load_model_weights
from manibot.utils.dataset_utils import create_dataset_stats
from manibot.utils.viewer import SimViewer
from manibot.utils.logger import setup_logging
from manibot.utils.seeding import seed_sim_env
from manibot.utils.task_utils import derive_task_meta, make_eval_env, resolve

logger = logging.getLogger(__name__)

from manibot.utils.intervention_labels import LABEL_INTV, LABEL_ROLLOUT
# ⚠ 저장 형식은 eval 과 **같은 모듈**을 쓴다 — 따로 구현하면 또 갈라진다
from manibot.utils import deploy_dataset as dd


def _demo_frame_count(cfg):
    """base policy 가 학습한 시연 데이터의 총 프레임 수 — 라운드 목표의 기준이다.

    `mani_sim/scripts/collect.py:_demo_frame_count` 와 같은 개념이고, 실물
    `rollout_intervention.py` 의 계산과도 같다. 학습에 실제로 쓰인 zarr 를 먼저 보고,
    없으면 원본 hdf5 로 떨어진다.
    """
    root = cfg.task.get("dataset_root")
    if root and os.path.exists(root):
        import zarr
        return int(zarr.open(root, mode="r")["data"]["action"].shape[0])
    import h5py
    with h5py.File(cfg.task.hdf5_path, "r") as f:
        return int(sum(f["data"][k].attrs["num_samples"] for k in f["data"]))


def _raw(env):
    """lerobot 래퍼를 벗겨 robosuite env 를 꺼낸다 — 전문가와 기록이 이걸 쓴다."""
    e = env
    for _ in range(4):
        if hasattr(e, "robots"):
            return e
        e = getattr(e, "env", None)
        if e is None:
            break
    raise RuntimeError("robosuite env 를 못 찾았다")


@hydra.main(config_path="../configs", config_name="collect_intervention", version_base="1.3")
def collect(cfg: DictConfig):
    from manibot.teleoperators.keyboard_trigger import HELP, KeyboardTrigger

    # 로그는 데이터 폴더 **옆에** 둔다 (`<root>_collect.log`). 기본 output_dir 을 쓰면 데이터와
    # 무관한 세션 폴더가 생기고, 폴더 **안**에 두면 LeRobotDataset.create 가 "이미 있다"로 막힌다.
    _root = cfg.get("root")
    if _root:
        _r = Path(_root)
        setup_logging(save_dir=str(_r.parent), log_file=f"{_r.name}_collect.log", debug=cfg.debug)
    else:
        setup_logging(save_dir=cfg.log_dir, log_file="collect.log", debug=cfg.debug)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    dataset_meta, stats = create_dataset_stats(cfg)
    derive_task_meta(cfg.task, dataset_meta)
    policy, pre, post = make_policy(cfg, dataset_meta, stats)
    policy = policy.to(cfg.device)
    ckpt = cfg.checkpoint_path
    load_model_weights(policy, ckpt, cfg.device)
    used_ema = cfg.get("use_ema", True) and load_ema_weights(policy, ckpt, cfg.device)
    policy.eval()
    logger.info(f"체크포인트 {ckpt} (EMA {'적용' if used_ema else '없음'})")

    env = make_eval_env(cfg.task)
    raw = _raw(env)
    seed_sim_env(raw, cfg.seed)
    # 초기상태 고정 — **개입률 측정 전용**이다. 학습 데이터 수집은 무작위로 둔다(정책이
    # 어떤 상황에서 실패하는지 넓게 찾아야 한다) [사용자 결정 2026-09-15].
    # 시드만으로는 초기 상태가 재현되지 않으므로(gen_init_states 문서: 같은 시드로 두 번
    # 돌려 100개 중 35개만 일치) 상태를 통째로 되돌린다.
    # ⚠ 측정 집합은 평가 집합과 겹치면 안 된다.
    _init_states = None
    if cfg.get("init_states"):
        _init_states = list(np.load(cfg.init_states)["states"])
        logger.info(f"고정 초기상태 {len(_init_states)}개 사용: {cfg.init_states}")
    Expert = resolve(cfg.task.sim.get("intervention_expert") or cfg.task.sim.expert)
    logger.info(f"개입 전문가: {Expert.__module__}.{Expert.__name__}")
    low_dim = list(cfg.task.sim.state_from)
    # robosuite 카메라 이름 -> 우리 관측 이름. LeRobot 특징 이름이 이 매핑을 그대로 쓴다
    cams = OmegaConf.to_container(cfg.task.sim.cameras, resolve=True)
    predict_fn = make_predict_fn(policy, cfg, cfg.device, preprocessor=pre, postprocessor=post,
                                 full_chunk=cfg.get("full_chunk", False))
    off = predict_fn.anchor_offset      # 청크 첫 칸이 요청 step 보다 몇 칸 앞인가 (full_chunk 면 h-1)
    obs_h, act_h = cfg.policy.obs_horizon, cfg.policy.action_horizon

    trig = KeyboardTrigger()
    # Wayland 에서는 전역 키 캡처가 안 돼 **이 창이 곧 조작면**이다 (utils/viewer 참조)
    viewer = SimViewer(cams, res=cfg.view_res, fps=cfg.control_fps,
                       title="manibot deployment") if cfg.view else None

    # 실물과 같은 형식 — LeRobotDataset. 학습은 `scripts/convert.py --native` 로 zarr 화한다.
    # ⚠ finalize 전의 parquet 은 footer 가 없어 못 읽는다. 렌더러·인코더가 죽는 일이 있으므로
    # ① 있으면 이어받고 ② save_every 마다 finalize 해서 손실을 그만큼으로 묶는다.
    features = dd.make_features(raw._get_observations(), cams, low_dim, raw.action_dim,
                                cfg.use_videos)
    root = cfg.get("root")

    def _open():
        return dd.open_or_resume(cfg.repo_id, root, cfg.task.fps, features,
                                 cfg.task.sim.robots, cfg.use_videos)

    ds = _open()

    # 라운드 크기는 에피소드가 아니라 **프레임**으로 정한다 — SIRIUS/APO 두 조건에 같은
    # 데이터량을 주려는 규약이다 (`mani_sim/scripts/collect.py:341`). 목표를 넘는 분량은
    # 에피소드를 자르지 않으니 자연히 생긴다. 합친 데이터셋의 demo 비율 = 1/(1+ratio).
    # round_count: frames = 배포 프레임 전체로 센다 (mani_sim collect.py:343 과 같다)
    #              intv   = **개입 프레임**으로 센다 (이전 실로봇 실험 PDF 14쪽
    #                       "Cumulative intervention sample > demo sample x 1.5")
    count_intv = cfg.get("round_count", "frames") == "intv"
    round_threshold = None
    if cfg.get("round_size_ratio"):
        demo_frames = _demo_frame_count(cfg)
        round_threshold = int(demo_frames * cfg.round_size_ratio)
        logger.info(f"[라운드 목표] {'개입 ' if count_intv else ''}{round_threshold:,} 프레임 "
                    f"({cfg.round_size_ratio}x {demo_frames:,} demo 프레임)")
    ep_success = dd.read_success(ds.root)
    kept0 = len(ep_success)
    # 이어받기 — 기존 sim_states 를 읽어 길이를 맞춘다(없으면 None 으로 채운다).
    ep_init_states, ep_intv_states, ep_intv_steps, ep_init_idx = _read_states(ds.root, kept0)
    # 프레임별 sim 상태 · 제어 주체(expert 단계) · 반환 후보 step — 수집한 **그 상황**을 정확히
    # 복원해 다시 돌려보기 위한 것이다. init·intv 두 시점만으로는 U 구간 시작을 못 되살렸다
    # (기록된 행동 재생은 개입 시점에서 0.017~0.16 어긋났다) [2026-09-17]
    frame_store = _read_frames(ds.root)
    round_frames = int(getattr(ds, "num_frames", 0) or 0)     # 이어받은 분량부터 센다
    intv_frames = 0
    if kept0 and count_intv:                                   # 이어받은 분량의 개입도 센다
        intv_frames = int(np.sum(np.asarray(ds.hf_dataset["action_mode"]) == LABEL_INTV))
    logger.info(f"저장: {ds.root} (repo_id={cfg.repo_id})\n키: {HELP}")

    # 비동기 추론 — 재생하는 동안 다음 청크를 계산한다. 실물에는 추론 지연이 원래 있으므로
    # 시뮬도 같은 구조로 둔다. 지연은 없애지 않고 **흡수**한다: 청크를 시각에 앵커해 merger
    # 에서 꺼내므로 늦게 온 청크는 앞부분이 버려질 뿐, 실행되는 행동은 언제나 지금의 예측이다.
    pool = ThreadPoolExecutor(1) if cfg.async_infer else None
    merger = make_merger(cfg.merger, te_coeff=cfg.te_coeff, blend_steps=cfg.get("blend_steps", 5))
    request_period = int(cfg.get("request_period", 0))
    logger.info(f"정책 추론: merger={cfg.merger} · blend_steps={cfg.get('blend_steps', 5)} · "
                f"request_period={request_period} · full_chunk={cfg.get('full_chunk', False)}")

    from collections import deque
    kept = 0
    while not trig.events["stop_recording"]:
        counted = intv_frames if count_intv else round_frames
        if round_threshold is not None and counted >= round_threshold:
            logger.info(f"[라운드 종료] 목표 {'개입 ' if count_intv else ''}프레임 달성 "
                        f"({counted:,} >= {round_threshold:,})")
            break
        if kept0 + kept >= cfg.n_episodes:      # 안전 상한
            logger.info(f"[중단] 에피소드 상한 {cfg.n_episodes} 도달")
            break
        obs = env.reset()
        cur_idx = -1
        if _init_states is not None:
            # kept0+kept = 지금까지 **보관한** 에피소드 수 = 다음에 쓸 D 의 인덱스.
            # 폐기(r)해도 전진하지 않으므로 같은 상황을 다시 찍게 된다 — 라운드마다
            # D 를 똑같이 덮으려면 그래야 한다.
            cur_idx = (kept0 + kept) % len(_init_states)
            obs = env.reset_to({"states": _init_states[cur_idx]})
        trig.reset_episode()
        # 에피소드마다 sampling seed 를 준다 — 평가 하네스(에피소드별 seed)와 같은 규약.
        # 비동기 추론이라 타이밍이 끼어 완전 재현은 안 되지만, 앞 에피소드 길이가 뒤 noise 를
        # 바꾸는 것은 막는다
        torch.manual_seed(int(cfg.seed) * 1000 + kept0 + kept)
        # **초기 시뮬 상태**를 남긴다. 라운드 1 에는 이게 없어서 "수집했던 그 상황"에서
        # 다시 평가할 수가 없었고, 개입을 못 배운 것인지 그 상태에 도달을 못 한 것인지
        # 갈라내지 못했다 [2026-09-14]. 실패해도 수집은 계속한다.
        try:
            init_state = np.asarray(raw.sim.get_state().flatten(), dtype=np.float64)
        except Exception as e:                                   # noqa: BLE001
            init_state = None
            logger.warning(f"초기 상태 저장 실패: {e}")
        intv_state, intv_step = None, -1
        hist = deque([obs] * obs_h, maxlen=obs_h)
        if viewer is not None:
            viewer.reset_clock()
        expert, pending, last_action, step = None, None, None, 0
        last_req = None
        merger.clear()
        frames, f_states, f_ctrl, marks = [], [], [], []
        trig.pop_marks()
        success = False

        # 실물(`manipulation_pipeline`)의 배포 루프와 같은 구조다.
        while step < cfg.max_steps:
            if trig.events["exit_early"] or trig.events["stop_recording"]:
                break

            # ① 끝난 추론을 앵커에 맞춰 제출한다. 늦게 끝났으면 청크 앞부분이 버려질 뿐이다
            if pending is not None and pending[1].done():
                t_obs, fut = pending
                merger.submit(t_obs - off, np.asarray(fut.result()))
                pending = None
            # ② 요청이 비어 있으면 즉시 다음 것을 던진다 (continuous inference).
            #    request_period > 0 이면 직전 요청에서 그만큼 지난 뒤에만 (실물 --request-period)
            if (pending is None and pool is not None and not trig.intervening
                    and (request_period <= 0 or last_req is None or step - last_req >= request_period)):
                pending = (step, pool.submit(predict_fn, list(hist)))
                last_req = step

            if trig.intervening:
                # 개입 켠 순간 **현재 상태에서** 다시 계획한다 (전문가가 재진입한다)
                if expert is None:
                    if intv_state is None:                       # 첫 개입 시작 지점만
                        try:
                            intv_state = np.asarray(
                                raw.sim.get_state().flatten(), dtype=np.float64)
                            intv_step = step
                        except Exception:                        # noqa: BLE001
                            pass
                    # ⚠ 개입 교정에는 **다양성을 넣지 않는다**. 시연은 다양해야 정책이
                    # 넓게 배우지만, 교정은 확실해야 한다 — 실패한 교정이 c=2 로 들어가면
                    # "실패로 이어진 행동" 라벨이 오염된다.
                    expert = Expert(raw, jitter=False)
                    if last_action is not None and hasattr(expert, "takeover"):
                        # 2026-12-01 사용자 "현재 있는 행동으로 부드럽게 정지하고 진행" — 마지막 정책 행동에서 감속해 멈춘 뒤
                        # 전문가가 계획한다 (SmoothExpert.takeover). 예전 ScriptedExpert 계열은 그대로
                        expert.takeover(np.asarray(last_action))
                merger.clear()                     # 정책이 만들어 둔 예측은 버린다
                last_action = None
                action, mode = expert.act(), LABEL_INTV
            else:
                if expert is not None:             # 정책으로 돌아왔다
                    expert = None
                    merger.clear()
                    last_action = None
                action = merger.get_action(step)
                if action is None and pool is None:
                    # 동기 추론(async_infer=false) — 평가 하네스처럼 행동이 없을 때 그 자리에서 추론한다. 이 경로가 없으면
                    # 요청이 ②(pool 필요)에서 한 번도 안 나가 같은 step 을 무한히 돈다 (2026-11-29 개입 없는 자율 수집에서 발견)
                    merger.submit(step - off, np.asarray(predict_fn(list(hist))))
                    action = merger.get_action(step)
                if action is None and pending is not None:
                    # 콜드 스타트 — 첫 청크는 기다린다 (실물은 자세를 유지하며 기다린다)
                    t_obs, fut = pending
                    merger.submit(t_obs - off, np.asarray(fut.result()))
                    pending = None
                    action = merger.get_action(step)
                if action is None:
                    action = last_action           # STALL — 마지막 행동을 유지한다
                    if action is None:
                        continue
                last_action = action
                mode = LABEL_ROLLOUT

            if viewer is not None:
                on = trig.intervening
                trig.feed(viewer.show(
                    raw, f"ep{kept0+kept} step{step}  "
                         f"{'INTERVENING (i=off)' if on else 'policy (i=on)'}  "
                         f"[{expert.stage if expert else '-'}]", highlight=on))
            if trig.pop_marks() and mode == LABEL_INTV:
                marks.append(step)                 # 이 프레임의 상태에서 정책에 돌려줘 볼 만하다
            f_states.append(np.asarray(raw.sim.get_state().flatten(), dtype=np.float64))
            f_ctrl.append(expert.stage if mode == LABEL_INTV else "policy")
            frames.append(dd.make_frame(raw._get_observations(), cams, low_dim,
                                        action, mode, cfg.single_task))
            obs, _, _, _ = env.step(np.asarray(action))
            hist.append(obs)
            step += 1
            if raw._check_success():
                success = True
            if viewer is not None:
                viewer.pace()
            if success:
                break

        if trig.events["rerecord_episode"] or not frames:
            logger.info(f"  다시 찍기 — 버림 ({len(frames)} 프레임)")
            continue
        n_i = sum(1 for f in frames if int(f["action_mode"][0]) == LABEL_INTV)
        for fr in frames:
            ds.add_frame(fr)
        # parallel_encoding=True 는 카메라마다 ProcessPoolExecutor 를 띄우는데
        # (`lerobot/datasets/dataset_writer.py:344`), CUDA·MuJoCo·추론 스레드가 살아있는
        # 부모에서 fork 하는 구조라 워커가 죽는 일이 있다. False 면 풀 없이 차례로 인코딩한다.
        ds.save_episode(parallel_encoding=bool(cfg.parallel_encoding))
        ep_success.append(bool(success))
        ep_init_states.append(init_state)
        ep_intv_states.append(intv_state)
        ep_intv_steps.append(intv_step)
        ep_init_idx.append(cur_idx)
        k = f"ep{kept0 + kept:04d}"
        frame_store[f"{k}_state"] = np.stack(f_states)
        frame_store[f"{k}_ctrl"] = np.asarray(f_ctrl)
        frame_store[f"{k}_marks"] = np.asarray(marks, dtype=np.int64)
        kept += 1
        round_frames += len(frames)
        intv_frames += n_i
        prog = (f"개입 {intv_frames:,}/{round_threshold:,} 프레임" if round_threshold and count_intv
                else f"{round_frames:,}/{round_threshold:,} 프레임" if round_threshold
                else f"{kept0+kept}/{cfg.n_episodes} 에피소드")
        logger.info(f"  ep{kept0+kept-1}: {len(frames):4d} 프레임 · 개입 {n_i} · "
                    f"{'성공' if success else '실패'} · 반환후보 {len(marks)} · 누적 {prog} "
                    f"(개입 {intv_frames/max(round_frames,1):.0%})")
        if cfg.save_every > 0 and kept % cfg.save_every == 0:
            ds.finalize()                  # 여기까지는 죽어도 남는다
            # 성공 목록도 여기서만 쓴다 — 매번 쓰면 못 읽는 에피소드까지 세어 어긋난다
            dd.write_success(ds.root, ep_success)
            _write_states(ds.root, ep_init_states, ep_intv_states, ep_intv_steps,
                          ep_init_idx, cfg.get("init_states") or "")
            _write_frames(ds.root, frame_store)
            ds = _open()

    # finalize() 를 빠뜨리면 잘린 parquet 이 남는다 — save_episode 가 백그라운드로 쓴다.
    ds.finalize()
    dd.write_success(ds.root, ep_success)
    _write_states(ds.root, ep_init_states, ep_intv_states, ep_intv_steps,
                          ep_init_idx, cfg.get("init_states") or "")
    _write_frames(ds.root, frame_store)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
    trig.stop()
    if viewer is not None:
        viewer.close()
    logger.info(f"수집 완료: {kept} 에피소드 · 성공 {sum(ep_success)}/{len(ep_success)} "
                f"-> {ds.root}")



# ── 시뮬 상태 기록 ─────────────────────────────────────────────────────────
# `init` = env.reset() 직후 상태 — "같은 초기 상황"에서 재평가하려면 이게 필요하다.
# `intv` = **첫 개입 시작 직전** 상태 — 회복 구간만 떼어 평가하려면 init 만으로는 안 된다.
# LeRobotDataset 스키마는 안 건드린다 — 실물 데이터와 형식이 갈리면 안 되므로 별도 npz.

def _pack_states(xs):
    d = next((x.size for x in xs if x is not None), 0)
    if d == 0:
        return np.zeros((len(xs), 0)), np.zeros(len(xs), dtype=bool)
    a, ok = np.full((len(xs), d), np.nan), np.zeros(len(xs), dtype=bool)
    for i, x in enumerate(xs):
        if x is not None and x.size == d:
            a[i], ok[i] = x, True
    return a, ok


def _write_states(root, inits, intvs, steps, idxs, src=""):
    # init_idx = 고정 초기상태 파일에서 **몇 번째**를 썼는가 (고정을 안 쓰면 -1).
    # 상태 통째(init)는 이미 남기지만, 인덱스가 있어야 라운드끼리 "같은 순서를 밟았는가" 를
    # 대조할 수 있다. 인덱스만으론 어느 파일의 몇 번인지 모호하므로 파일 경로도 같이 남긴다.
    ia, iok = _pack_states(inits)
    va, vok = _pack_states(intvs)
    np.savez(Path(root) / "sim_states.npz", init=ia, init_ok=iok,
             intv=va, intv_ok=vok, intv_step=np.asarray(steps, dtype=np.int64),
             init_idx=np.asarray(idxs, dtype=np.int64), init_src=str(src))


def _read_states(root, n):
    """이어받기용. 길이가 n 이 되게 앞을 채워 돌려준다."""
    f = Path(root) / "sim_states.npz"
    if n == 0 or not f.exists():
        return [None] * n, [None] * n, [-1] * n, [-1] * n
    d = np.load(f)
    ini = [d["init"][i] if d["init_ok"][i] else None for i in range(len(d["init_ok"]))]
    itv = [d["intv"][i] if d["intv_ok"][i] else None for i in range(len(d["intv_ok"]))]
    stp = list(d["intv_step"])
    idx = list(d["init_idx"]) if "init_idx" in d else [-1] * len(ini)   # 이 필드 이전 데이터
    pad = n - len(ini)
    return ((ini + [None] * pad)[:n], (itv + [None] * pad)[:n],
            (stp + [-1] * pad)[:n], (idx + [-1] * pad)[:n])


# `sim_frames.npz` = 에피소드 i 마다 epXXXX_state (T, D) · epXXXX_ctrl (T,) "policy" 또는 expert
# 단계 이름 · epXXXX_marks (반환 후보 step).  state[t] 는 frame t 를 기록한 **그 순간**(행동 전)
# 의 상태라 LeRobot frame t 의 관측과 짝이 맞는다.

def _write_frames(root, store):
    np.savez(Path(root) / "sim_frames.npz", **store)


def _read_frames(root):
    f = Path(root) / "sim_frames.npz"
    if not f.exists():
        return {}
    d = np.load(f)
    return {k: d[k] for k in d.files}


def main():
    collect()


if __name__ == "__main__":
    main()
