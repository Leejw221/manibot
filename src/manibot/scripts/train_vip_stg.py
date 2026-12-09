"""공유 백본(VIP) DP + STG 헤드 학습 — policies/vip_stg.py · datasets/joint_stg.py.

train.py 의 PolicyTrainer 를 그대로 쓰고 두 가지만 덧붙인다(train.py 는 건드리지 않는다):
  1. 전처리기가 정책이 아는 키만 통과시키므로 bc_mask·stg_mask·stg_label 을 다시 붙인다.
  2. 매 스텝 stg_weight = weight * min(1, step / (warmup_ratio * steps)).
시작 때 VIP 가중치를 싣고, 학습 데이터 전체 프레임의 VIP 특징으로 카메라별 표준화 통계를 정한다.

사용:
    # lambda 측정 (학습 대신 measure_lambda 스텝 동안 BC 만 학습하며 두 손실의 인코더 그래디언트 크기를 잰다)
    python -m manibot.scripts.train_vip_stg task=square_ph50 policy=diffusion_vip_stg \
        seed=0 policy.vip_stg.weight=0 policy.vip_stg.measure_lambda=300 wandb.enable=false val.val_online_freq=0
    # 학습
    python -m manibot.scripts.train_vip_stg task=square_ph50 policy=diffusion_vip_stg seed=0 \
        policy.vip_stg.weight=<lambda> train.steps=50000 val.val_online_freq=0 wandb.project=<project>
    # 16GB GPU 는 policy.vip_stg.grad_checkpoint=true · 중단 뒤 이어서: resume=true session=<같은 이름>
    # STG 헤드만 (결정 29, 11-27): 학습이 끝난 일반 DP(policy=diffusion) 체크포인트를 고정하고 그 EMA 인코더 특징으로 헤드만
    python -m manibot.scripts.train_vip_stg task=square_ph50 policy=diffusion_r18_stg seed=0 \
        policy.vip_stg.head_only_from=<DP 체크포인트 폴더> policy.vip_stg.val_fraction=0 wandb.enable=false session=<이름>
    # 라운드 학습 (R1~): 직전 라운드 STG 로 채점(score_stg)한 뒤 그 점수로 풀·BC 가중을 만든다
    python -m manibot.scripts.train_vip_stg task=square_ph50_vip_r1 policy=diffusion_vip_stg seed=0 \
        +policy.drop_n_last_frames=0 policy.vip_stg.stg_scores=<npz> policy.vip_stg.rate=two \
        policy.vip_stg.weight=<lambda> policy.vip_stg.val_fraction=0 train.steps=<샘플 비례> ...

라운드 학습 기록 (2026-10-22 사용자·희민 결정. 정본 = 노션 계획 페이지
https://app.notion.com/p/400bd012de0081159d75c0a54b2b0f2a 의 결정 목록 — 코드의 "결정 N" 은 그 번호)
- 가중(처음 정의): 시연·개입 = max(1, 진척률), 성공한 무개입 robot = 진척률 그대로(음수는 0, 하한 없음). 사용자:
  "1.0은 일반 비가중치처럼 학습하는걸 얘기하는거야 최소한 그정도는 학습하자는거지". 이전 결정 5(robot 진척률 < 1 이면
  버림)를 대신한다 — robot 도 버리지 않고 진척률만큼 배운다.
- 가중을 손실에 넣는 방식 (10-22 밤 확정, weighting=linear 기본): 시연 1 고정 · 개입 max(1, Δ) · robot max(0, Δ) 를
  전체 샘플에 미리 계산해 곱하고 배치 크기로 평균한다 — 배치 합으로 나누지 않는다, 가중 상한 없음, grad clip 1.0 유지.
  · 시연 고정 — 사용자: "시연은 고정이 맞는거 같아. 어차피 샘플 개수의 비례해서 학습 step이 증가하면 이전과 비슷한
    정도로 demo는 볼테니까." (스텝이 샘플 수 비례라 시연 샘플당 노출 ≈ 450 회로 base 와 같다)
  · 배치 정규화 안 함 — 처음 구현한 (가)(batch_shares: 몫 = max(0,Δ)/배치 합, 시연·개입 하한 1/64)는 같은 샘플의
    가중이 함께 뽑힌 샘플에 따라 달라지고(기준이 Δ=1 이 아니라 배치 평균), 배치 안 가중 변동(유효 표본 수
    (Σw)²/Σw²)은 합으로 나눠도 그대로라 안정성 이득이 없다. 기존 연구 다수(AWR·CRR·IQL·SIRIUS 공식 코드·DPPO
    diffusion AWR)도 배치 크기 평균이다 — 조사: https://app.notion.com/p/401bd012de008170845dccbfb6194c99
    (가)는 weighting=batch_share 로 남겨 비교 실험 목록에 둔다(사용자: "비교 실험할 목록이라고 생각하고").
  · 가중 상한 없음 — 사용자: "clip없이 진행해보자". 가중이 Δ 에 선형이라 exp 처럼 폭발하지 않는다(97% ≤ 3, 최대 약 10).
  · B(SIRIUS) R1 도 정규화 없이(sirius_normalize=false, SIRIUS 원본) — 결정 20.
  · 처음 (가)로 돌린 R1 양 끝(vipstg-r1-two-s0)은 28K 에서 중단(10-22 23:4x) — 사용자 "지금 중단하고 우리가 수정한
    방식으로 다시 돌려주고".
- 진척률 두 방식을 R1 에서 둘 다 학습해 비교한다(사용자 "할인 방식하고 양끝 방식은 둘이 round 1에서 비교"):
  rate=two 양 끝(결정 4) · rate=disc 행동 칸마다 진척의 0.9 할인 평균(희민의 할인 반환을 청크 안으로).
  base STG 로 잰 시연(정답 1) 진척률 표준편차: two 0.50 · disc 0.59 (~/claude/logs/stg_score/summary.json).
- 채점 STG: 라운드 N 데이터는 라운드 N-1 모델의 STG(EMA) — R1 = base, R2 = R1 모델 (결정 7, 사용자 10-22 재확인).
  학습 중 재학습되는 같은 라운드 STG 로 채점하지 않는다: 자기가 배운 에피소드의 라벨(매 스텝 1씩 감소)에 맞춰져
  느린 구간도 진척률 1 로 읽힌다.
- 스텝 = BC 샘플 수 / 7,118 x 50K (결정 11). R1(시연 7,468 + 개입 2,588 + robot 1,390 = 11,446) -> 80K.
- 우선 seed 0 만 (사용자 10-22 "3개 seed 모두 돌리지말고 seed 0에서만").
- weighting=sirius (10-24, 결정 22 — 결정 1 의 "시스템 대 시스템"을 요인 분리로 다시 엶): 같은 공동 학습 시스템(VIP 공유
  백본 · STG 보조 손실 λ 그대로 · 같은 풀 · 같은 80K · 같은 seed) 에서 BC 샘플 가중만 SIRIUS 클래스 상수(시연 1 ·
  개입 0.5/P · robot 나머지, 논문 P*(preintv)=0)로 바꿔 STG 가중과 짝비교한다. 사용자: "우리는 sirius의 시스템에서
  가중치 산정 방식이 더 좋다는 것을 보이고 싶은거잖아" -> "공동 학습을 한 후 sirius 방식의 가중치도 학습해서 평가" ·
  보조 손실은 "똑같이 적용해야" (가중 규칙이 아니라 시스템 쪽 요소라 양쪽에 같이 둔다). 규칙은 datasets/joint_stg.py
  sirius_weights. R1 풀에선 개입 2.211 · robot 0 [손 계산 10-24].
- intv_robot=true (11-03, 사용자 — 기본 false = 결정 6 그대로): 개입 에피소드의 개입 전 robot 샘플도 BC(DP 손실)에 쓴다.
  행동 창 과반으로 클래스를 정해 preintv(개입 직전 15) 과반 청크만 버린다(datasets/joint_stg.py intv_robot_pool).
  STG 풀은 그대로 — 사용자 "dp loss에만 적용해". 목적 · 예상 [사용자 11-03]: "robot action도 똑같이 잘 안배울 필요는
  없는데, 이런 차이를 STG가 만들어줄 수 있다고 생각하거든. 그래서 라운드가 증가할수록 더 성능이 상승할거 같다".
  우선 seed 0 (사용자 "seed 는 우선 0으로 비교하자"). 배경: 자율 rollout counterfactual(~/claude/autoroll)에서 STG 가
  실패로 이끈 구간을 못 갈랐고, R1 의 무개입 robot 은 Δ≈1 이라 STG 가 가를 거리가 없었다 — 갈릴 거리가 있는 곳에 넣는다.
- weighting=robot_uniform | robot_success | robot_stg (2026-11-29, 사용자 "이 실험은 STG로 샘플별 판단하는게 효과가 있다를
  중심으로" · "코드 고칠거 고치고"): R1~R4 비교에서 STG 가 SIRIUS 대비 옮긴 가중이 전체의 6~7% 뿐이었고(같은 PC 짝에서도
  차이 없음), 문헌(SARM RA-BC·DWBC)은 품질이 섞인 데이터에 가중을 전체로 주고 비교했다. 그래서 풀을 시연 + 개입 없이 굴린
  base 정책 100 판(성공·실패 모두)으로 바꾸고 robot 분배만 바꾼다 — U 균등 · E 실패 판 0(판 단위) · S STG(샘플 단위).
  세 팔 모두 시연 1 · robot 평균 1. E 는 policy.vip_stg.episode_success(수집기의 episode_success.json)로 판 성공을 읽는다.
  뺀 것: S 의 가중을 판 안에서 섞는 대조(S-섞기) — 사용자 "S-섞기를 굳이 넣어여하나 싶네", 판 단위 대조는 E 로 둔다. 계획 ~/claude/r18_rounds/sample_stg/plan_1129.md.
"""

import json
import logging
import random
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from manibot.datasets.joint_stg import (
    JointBatchSampler,
    JointStgDataset,
    StgBatchSampler,
    chunk_rates,
    intv_robot_pool,
    linear_weights,
    robot_episode_labels,
    robot_weights,
    round_pools,
    sirius_stg_weights,
    sirius_weights,
    uniform_weights,
    stg_pool,
    stg_val_episodes,
    steps_to_go,
)
from manibot.policies.vip_stg import make_vip_stg_policy
from manibot.scripts.train import PolicyTrainer
from manibot.utils.checkpoints import get_latest_checkpoint
from manibot.utils.dataset_utils import (
    EpisodeAwareSampler,
    create_dataset,
    create_dataset_stats,
    cycle,
)
from manibot.utils.logger import setup_logging
from manibot.utils.task_utils import derive_task_meta, is_sim_task, make_eval_env

logger = logging.getLogger(__name__)

STG_KEYS = ("bc_mask", "stg_mask", "stg_label", "bc_rate", "bc_floor", "bc_weight")
# 개입 없는 자율 데이터 실험의 세 팔 (2026-11-29, datasets/joint_stg.py robot_weights)
ROBOT_MODES = ("robot_uniform", "robot_success", "robot_stg", "robot_success_stg")   # robot_success_stg 11-30


class VipStgTrainer(PolicyTrainer):
    def __init__(self, config, network, *args, **kwargs):
        super().__init__(config, network, *args, **kwargs)
        vs = config.policy.vip_stg
        self.stg_weight_final = float(vs.weight)
        self.stg_warmup_steps = max(1, int(round(float(vs.warmup_ratio) * config.train.steps)))
        pre = self.preprocessor

        def keep_stg_keys(batch):
            kept = {k: batch[k] for k in STG_KEYS if k in batch}
            out = pre(batch)
            out.update({k: v.to(self.device) for k, v in kept.items()})
            return out

        self.preprocessor = keep_stg_keys

    def train_step(self, batch):
        self.network.stg_weight = self.stg_weight_final * min(1.0, self.step_counter / self.stg_warmup_steps)
        out = super().train_step(batch)
        if self.config.train.log_freq > 0 and (self.step_counter + 1) % self.config.train.log_freq == 0:
            logger.info("  STG  " + "  ".join(f"{k}={v:.4g}" for k, v in out.items()))
        return out


@torch.no_grad()
def fit_feature_stats(policy, dataset, preprocessor, cfg, batch_size=128):
    """카메라별 VIP 특징 평균(차원별)과 크기(차원별 표준편차의 RMS 스칼라). 프레임마다 현재 관측(창의 마지막)만 센다."""
    enc = policy.diffusion.rgb_encoder
    was_training = enc.training
    enc.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=cfg.train.num_workers)
    keys = list(cfg.task.image_keys)
    s1 = torch.zeros(len(keys), enc.feat_mean.shape[1], dtype=torch.float64, device=cfg.device)
    s2 = torch.zeros_like(s1)
    n = 0
    for batch in loader:
        batch = preprocessor(batch)
        for c, k in enumerate(keys):
            f = enc.raw_features(batch[k][:, -1].to(cfg.device)).double()
            s1[c] += f.sum(0)
            s2[c] += (f * f).sum(0)
        n += len(batch[keys[0]])
    mean = s1 / n
    var = (s2 / n - mean * mean).clamp_min(0)
    rms_std = var.mean(dim=1, keepdim=True).sqrt()
    enc.feat_mean.copy_(mean.float())
    enc.feat_std.copy_(rms_std.float().expand_as(enc.feat_std))
    enc.train(was_training)
    logger.info(f"VIP 특징 통계: 프레임 {n}개 · 카메라별 크기(RMS std) "
                + ", ".join(f"{k.split('.')[-1]}={float(rms_std[c]):.4f}" for c, k in enumerate(keys)))
    return {"n_frames": n, "rms_std": rms_std.squeeze(1).tolist()}


def round_weights(cfg, base, edi):
    """라운드 학습의 풀·진척률 — 직전 라운드 STG 점수(score_stg)에서 만든다. 분석 재료는 log_dir/round_weights.npz."""
    import zarr
    from lerobot.utils.constants import ACTION

    vs = cfg.policy.vip_stg
    if cfg.policy.get("drop_n_last_frames") != 0:
        raise ValueError("라운드 학습은 에피소드 끝 프레임까지 샘플로 쓴다(결정 16) — +policy.drop_n_last_frames=0")
    # 기본값 0.2 가 남으면 STG 풀에서만 에피소드가 조용히 빠진다 — BC·STG 풀은 같아야 한다(결정 8·9)
    if vs.val_fraction:
        raise ValueError("라운드 학습은 STG 검증 분할이 없다(결정 9) — policy.vip_stg.val_fraction=0")
    sc = np.load(vs.stg_scores)
    if len(sc["d"]) != len(base) or not np.array_equal(sc["episode_ends"], edi["to"]):
        raise ValueError(f"점수 파일의 프레임·에피소드 구성이 데이터셋과 다르다: {vs.stg_scores}")
    n_demo = int(vs.n_demo_episodes)
    mode = zarr.open(str(cfg.task.dataset_root), "r")["data"]["action_mode"][:]
    keep, floor = round_pools(edi, mode, n_demo)
    stg_keep = keep                                    # STG 풀은 intv_robot 과 무관하다(사용자 11-03 "dp loss에만")
    if vs.intv_robot:
        add, add_intv = intv_robot_pool(edi, mode, n_demo, base.delta_indices[ACTION])
        keep, floor = keep | add, floor | add_intv
    rate = chunk_rates(sc["d"], edi, base.delta_indices[ACTION], vs.rate, vs.gamma, vs.get("rate_pad", "fixed"))
    ep = np.repeat(np.arange(len(edi["to"])), edi["to"] - edi["from"])
    kind = np.where(~keep, -1, np.where(ep < n_demo, 0, np.where(floor, 1, 2)))   # -1 제외 · 0 시연 · 1 개입 · 2 robot
    if vs.weighting not in ("linear", "batch_share", "sirius", "sirius_stg", "uniform") + ROBOT_MODES:
        raise ValueError(f"policy.vip_stg.weighting={vs.weighting!r} — linear | batch_share | sirius | sirius_stg | uniform | "
                         + " | ".join(ROBOT_MODES))
    ep_success = None
    if vs.weighting in ("robot_success", "robot_success_stg") or vs.get("stg_success_only"):
        # 판별 성공은 수집기가 LeRobot 폴더 옆 episode_success.json 에 둔다(zarr 로 안 넘어간다) — 시연 뒤 판 순서 그대로
        succ = np.asarray(json.loads(Path(vs.episode_success).read_text()), dtype=bool)
        if len(succ) != len(edi["to"]) - n_demo:
            raise ValueError(f"episode_success {len(succ)}개 != 시연 뒤 에피소드 {len(edi['to']) - n_demo}개")
        ep_success = np.r_[np.ones(n_demo, bool), succ][ep]
    if vs.get("stg_success_only"):
        # 2026-11-30 사용자 "STG는 라운드마다 재학습": STG 정답은 "판 끝까지 남은 스텝"이라 성공 판(·시연)에서만 맞는 정답이다.
        # 개입 없는 풀의 실패 판 끝은 목표가 아니므로 STG 풀에서 뺀다(BC 풀은 그대로). 노션 「AI로봇 최종 발표 실험 구성」.
        stg_keep = stg_keep & ep_success
    weight = {"sirius": lambda: sirius_weights(kind), "sirius_stg": lambda: sirius_stg_weights(rate, kind),
              "uniform": lambda: uniform_weights(kind),
              **{m: (lambda m=m: robot_weights(rate, kind, m, ep_success)) for m in ROBOT_MODES}}.get(
        vs.weighting, lambda: linear_weights(rate, kind))()
    actual = steps_to_go(edi)
    how = str(vs.get("robot_episode_label", "actual"))
    labels = robot_episode_labels(actual, sc["d"], edi, mode, n_demo, how)
    changed = labels != actual
    info = {"stg_scores": str(vs.stg_scores), "scored_by": str(sc["checkpoint"]), "rate": str(vs.rate),
            "rate_pad": str(vs.get("rate_pad", "fixed")), "gamma": float(vs.gamma), "weighting": str(vs.weighting), "excluded_frames": int((~keep).sum()),
            "intv_robot": bool(vs.intv_robot), "stg_excluded_frames": int((~stg_keep).sum()),
            "stg_success_only": bool(vs.get("stg_success_only")),
            "robot_episode_label": how, "relabeled_frames": int((changed & stg_keep).sum()),
            "relabel_mean_shift": float((labels - actual)[changed & stg_keep].mean()) if (changed & stg_keep).any() else 0.0}
    if ep_success is not None:
        info["episode_success"] = {"file": str(vs.episode_success),
                                   "robot_frames_success": int((ep_success & (kind == 2)).sum()),
                                   "robot_frames_fail": int((~ep_success & (kind == 2)).sum())}
    for k, name in enumerate(("demo", "intv", "robot")):
        r, w = rate[kind == k], weight[kind == k]
        info[name] = {"n": int(len(r)), "rate_mean": float(r.mean()) if len(r) else None,
                      "rate_le0": float((r <= 0).mean()) if len(r) else None,
                      "w_mean": float(w.mean()) if len(w) else None, "w_max": float(w.max()) if len(w) else None}
    np.savez(Path(cfg.log_dir) / "round_weights.npz", rate=rate, keep=keep, floor=floor, kind=kind, d=sc["d"],
             weight=weight, stg_keep=stg_keep, stg_label=labels)
    return {"keep": keep, "stg_keep": stg_keep, "floor": floor, "rate": rate, "weight": weight, "info": info,
            "labels": labels}


def measure_lambda(trainer, steps, every):
    """BC 만 학습하며(stg_weight=0, warmup 시작과 같다) every 스텝마다 두 손실이 인코더(학습 가능한 층)에 주는
    그래디언트 크기를 따로 잰다. lambda = |g_BC| / |g_STG| 의 뒤쪽 절반 중앙값을 제안값으로 낸다."""
    policy = trainer.network
    params = [p for p in policy.diffusion.rgb_encoder.parameters() if p.requires_grad]
    trainer.stg_weight_final = 0.0
    dl_iter = cycle(trainer.train_dataloader)
    rows = []
    for step in range(steps):
        batch = next(dl_iter)
        if step % every == 0:
            b = {k: (v.to(trainer.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            b = trainer.preprocessor(b)
            policy.train()
            with torch.autocast("cuda", dtype=trainer.amp_dtype, enabled=trainer.use_amp):
                sb = policy._stack_images(b)
                gc = policy.diffusion._prepare_global_conditioning(sb)
                bc, stg = sb["bc_mask"].bool(), sb["stg_mask"].bool()
                bc_loss = policy.diffusion.bc_loss(gc[bc], sb["action"][bc], sb["action_is_pad"][bc])
                stg_loss = torch.nn.functional.cross_entropy(
                    policy._stg_logits(gc[stg]), sb["stg_label"][stg].long())   # image_only 면 카메라 구간만 (11-25)
            g_bc = torch.autograd.grad(bc_loss, params, retain_graph=True, allow_unused=True)
            g_stg = torch.autograd.grad(stg_loss, params, allow_unused=True)
            norm = lambda gs: float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None)))  # noqa: E731
            nb, ns = norm(g_bc), norm(g_stg)
            rows.append({"step": step, "bc_loss": float(bc_loss), "stg_loss": float(stg_loss),
                         "g_bc": nb, "g_stg": ns, "ratio": nb / max(ns, 1e-12)})
            logger.info(f"[lambda] step {step}: bc={rows[-1]['bc_loss']:.4f} stg={rows[-1]['stg_loss']:.4f} "
                        f"|g_bc|={nb:.4g} |g_stg|={ns:.4g} ratio={rows[-1]['ratio']:.4g}")
        trainer.train_step(batch)
        trainer.step_counter += 1
    tail = [r["ratio"] for r in rows[len(rows) // 2:]]
    return {"rows": rows, "lambda": float(np.median(tail)), "rule": "median |g_bc|/|g_stg| over the later half"}


def load_dp_into(policy, ckpt, device):
    """일반 DP 체크포인트(policy=diffusion)의 학습 가중치와 **EMA** 를 이 모델에 싣는다 — STG 헤드만 빠진다.

    encoder=resnet18 모델은 인코더·UNet 의 이름·모양이 policy=diffusion 과 같고 다른 것은 stg_head 뿐이다
    (test_resnet18_encoder_is_base_dp_plus_stg_head). DP 의 EMA shadow_params 는 DP 의 parameters() 순서라,
    이 모델의 parameters() 에서 헤드를 뺀 순서와 같아야 한다(헤드가 맨 끝) — 다르면 멈춘다."""
    from safetensors.torch import load_file
    ckpt = Path(ckpt)
    sd = load_file(str(ckpt / "model.safetensors"))
    # 12-02: 헤드 입력이 바뀌면(head_state_dims) 체크포인트의 (학습 안 된) 헤드 가중치와 모양이 다르다 — 그때만 그 키를 버리고
    # 헤드를 새로 초기화한다(헤드만 학습하는 모드라 어차피 처음부터 배운다). 모양이 같으면 예전과 똑같이 싣는다.
    own = policy.state_dict()
    sd = {k: v for k, v in sd.items() if not (k.startswith("diffusion.stg_head.") and k in own and own[k].shape != v.shape)}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    # 일반 DP(헤드 키 없음) 또는 라운드 정책(train_vip_stg, STG 가중 0 이라 헤드 키는 있지만 학습 안 된 값) 둘 다 받는다
    if unexpected or any(not k.startswith("diffusion.stg_head.") for k in missing):
        raise ValueError(f"정책 체크포인트 키가 안 맞는다 — 남는 키 {list(unexpected)[:5]} · 빠진 키 {list(missing)[:5]}")
    shadow = torch.load(ckpt / "training_state.pt", map_location=device, weights_only=False)["ema"]["shadow_params"]
    head = {id(p) for p in policy.diffusion.stg_head.parameters()}
    params = list(policy.parameters())
    body = [p for p in params if id(p) not in head]
    if params[:len(body)] != body:
        raise ValueError("STG 헤드가 parameters() 의 끝이 아니다 — EMA 순서를 맞출 수 없다")
    shadow = shadow[:len(body)] if len(shadow) == len(params) else shadow     # 라운드 정책이면 헤드 몫은 버린다
    if len(shadow) != len(body) or any(tuple(s_.shape) != tuple(p.shape) for s_, p in zip(shadow, body)):
        raise ValueError("정책 EMA 와 파라미터가 순서·모양으로 안 맞는다")
    with torch.no_grad():
        for s_, p in zip(shadow, body):
            p.copy_(s_.to(p.device, dtype=p.dtype))


def head_only_step(policy, batch, optimizer, clip=1.0):
    """헤드 한 스텝. 특징은 고정 정책에서 기울기 없이 — 기울기는 헤드 안에서만 흐른다."""
    with torch.no_grad():
        gc = policy.diffusion._prepare_global_conditioning(policy._stack_images(batch))
    loss = torch.nn.functional.cross_entropy(policy._stg_logits(gc), batch["stg_label"].long())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(policy.diffusion.stg_head.parameters(), clip)
    optimizer.step()
    return float(loss.detach()), float(gn)


def train_head_only(cfg, policy, pre, dataset, stg_idx, n_frames, info):
    """결정 29 (2026-11-27 사용자): STG 는 정책(비전 인코더 + UNet) 학습이 끝난 뒤, 그 정책을 고정하고 헤드만 학습한다.

    사용자: "확실한건 정책을 파괴하지 않으면서 진행하면 좋을거 같은데" · "head는 완료된 비전 인코더를 기준으로 잘 예측하도록
    학습해야지 그 라운드에서의 학습인거 같아서". 공동 학습(BC + λ·STG)은 ResNet18 에서 인코더 기울기가 끝 무렵 BC : STG =
    1 : 126 으로 기울고, 전체 clip 에 헤드 기울기(125)가 섞여 정책 갱신까지 줄였다(노션 실행 기록 11-27). 여기서는
    - 정책 = 일반 DP 체크포인트의 EMA 가중치 그대로(rollout · 채점(score_stg: EMA · eval)과 같은 가중치)
    - eval 모드(센터 크롭) — 채점 때와 같은 특징. 헤드만 requires_grad · 헤드만 옵티마이저 · 헤드만 clip
    - λ · warmup 없음(손실이 CE 하나). 길이 = head_epochs x ceil(STG 풀 / stg_batch)
    저장은 score_stg 가 그대로 읽는 형식: model.safetensors(전체 키) + training_state.pt 의 ema.shadow_params = 지금 가중치."""
    vs = cfg.policy.vip_stg
    device = cfg.device
    load_dp_into(policy, vs.head_only_from, device)
    head = list(policy.diffusion.stg_head.parameters())
    for p in policy.parameters():
        p.requires_grad_(False)
    for p in head:
        p.requires_grad_(True)
    policy.eval()
    frozen = {k: v.detach().clone() for k, v in policy.state_dict().items() if ".stg_head." not in k}

    sampler = StgBatchSampler(stg_idx, n_frames, vs.stg_batch, seed=cfg.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.train.num_workers,
                                         pin_memory=True, persistent_workers=cfg.train.num_workers > 0)
    steps = int(vs.head_epochs) * len(sampler)
    opt = torch.optim.AdamW(head, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    logger.info(f"STG 헤드만: {vs.head_only_from} 고정 · STG 풀 {len(stg_idx)} · {len(sampler)} 배치/epoch x "
                f"{vs.head_epochs} = {steps} 스텝 · lr {cfg.optimizer_lr}")
    step, ema_loss = 0, None
    while step < steps:
        for batch in loader:
            kept = {k: batch[k] for k in STG_KEYS if k in batch}
            b = pre({k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()})
            b.update({k: v.to(device) for k, v in kept.items()})
            loss, gn = head_only_step(policy, b, opt)
            sched.step()
            step += 1
            ema_loss = loss if ema_loss is None else 0.98 * ema_loss + 0.02 * loss
            if step % max(cfg.train.log_freq, 1) == 0 or step == steps:
                logger.info(f"step:{step} stg_ce:{loss:.4f} (평활 {ema_loss:.4f}) grad_norm:{gn:.3f} "
                            f"lr:{sched.get_last_lr()[0]:.2e}")
            if step >= steps:
                break
    changed = [k for k, v in policy.state_dict().items() if ".stg_head." not in k and not torch.equal(v, frozen[k])]
    if changed:
        raise RuntimeError(f"헤드만 학습했는데 정책 가중치가 바뀌었다: {changed[:5]}")
    out = Path(cfg.checkpoint_dir) / f"step_{steps:010d}"
    out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out)
    torch.save({"ema": {"shadow_params": [p.detach().clone() for p in policy.parameters()]}, "step": steps,
                "head_only_from": str(vs.head_only_from)}, out / "training_state.pt")
    info.update({"head_only_from": str(vs.head_only_from), "head_epochs": int(vs.head_epochs), "head_steps": steps,
                 "head_final_ce_smoothed": ema_loss})
    (Path(cfg.log_dir) / "joint_stg_info.json").write_text(json.dumps(info, indent=1, default=str))
    logger.info(f"저장 {out} · 정책 가중치 변화 0 (확인)")


@hydra.main(config_path="../configs", config_name="default_policy", version_base="1.3")
def main(cfg: DictConfig):
    if cfg.wandb.enable and not cfg.wandb.project:
        raise SystemExit("wandb.project 를 지정해 주세요 (train.py 와 같은 확인)")
    setup_logging(save_dir=cfg.log_dir, debug=cfg.debug)
    vs = cfg.policy.vip_stg
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=Path(cfg.log_dir) / f"train_config_{datetime.now():%Y%m%d%H%M}.yaml")

    meta, stats = create_dataset_stats(cfg)
    derive_task_meta(cfg.task, meta)
    policy, pre, post = make_vip_stg_policy(cfg, meta, stats)
    vip = policy.diffusion.encoder_type == "vip"    # resnet18 은 base DP 처럼 scratch — 싣을 가중치·특징 통계 없음 (결정 25)
    if vip:
        policy.diffusion.rgb_encoder.load_vip(vs.weights)
    policy = policy.to(cfg.device)
    n_all = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    logger.info(f"{policy.diffusion.encoder_type}+STG 정책: 파라미터 {n_all / 1e6:.1f}M · 학습 {n_train / 1e6:.1f}M")

    base = create_dataset(policy, cfg)
    edi = {k: np.asarray(v) for k, v in base.episode_data_index.items()}
    rnd = round_weights(cfg, base, edi) if vs.get("stg_scores") else None
    # 특징 통계는 학습에 쓰는 프레임으로 — 라운드면 풀 밖(개입 전 robot) 프레임을 뺀다
    feat = fit_feature_stats(
        policy, base if rnd is None else torch.utils.data.Subset(base, np.flatnonzero(rnd["keep"])), pre, cfg) if vip else None

    # BC 풀 = 기존 base 와 같은 샘플(create_dataloader 의 drop_n_last_frames 규칙)
    drop_last = cfg.policy.get("drop_n_last_frames",
                               cfg.policy.pred_horizon - cfg.policy.action_horizon - cfg.policy.obs_horizon + 1)
    bc_idx = EpisodeAwareSampler(base.episode_data_index, episode_indices_to_use=base.episodes,
                                 drop_n_last_frames=drop_last).indices
    val_eps = stg_val_episodes(len(edi["from"]), vs.val_fraction, vs.split_seed)
    stg_idx = stg_pool(edi, val_eps)
    labels = steps_to_go(edi) if rnd is None else rnd["labels"]    # 라운드면 robot_episode_label 규칙을 거친 정답
    if rnd is not None:
        bc_idx = np.asarray(bc_idx)                      # EpisodeAwareSampler.indices 는 list
        bc_idx, stg_idx = bc_idx[rnd["keep"][bc_idx]], stg_idx[rnd["stg_keep"][stg_idx]]
    if rnd is None:
        bc_extra = {}
    elif vs.weighting in ("linear", "sirius", "sirius_stg", "uniform") + ROBOT_MODES:   # 모두 미리 계산한 샘플 가중을 (1/B)Σ w·l 로
        bc_extra = {"bc_weight": rnd["weight"]}
    else:
        bc_extra = {"bc_rate": rnd["rate"], "bc_floor": rnd["floor"]}
    dataset = JointStgDataset(base, stg_idx, labels, vs.num_bins, **bc_extra)
    sampler = JointBatchSampler(bc_idx, stg_idx, len(base), vs.bc_batch, vs.stg_batch, seed=cfg.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.train.num_workers,
                                         pin_memory=True, persistent_workers=cfg.train.num_workers > 0)
    info = {"bc_frames": len(bc_idx), "stg_frames": len(stg_idx), "stg_val_episodes": sorted(val_eps),
            "max_label": int(labels.max()), "clipped_labels": int((labels >= vs.num_bins).sum()),
            "steps_per_epoch": len(sampler), "feature_stats": feat,
            **({"round": rnd["info"]} if rnd is not None else {})}
    logger.info(f"joint STG: {json.dumps({k: v for k, v in info.items() if k != 'feature_stats'})}")
    (Path(cfg.log_dir) / "joint_stg_info.json").write_text(json.dumps(info, indent=1))

    eval_env_factory = None
    if cfg.val.val_online_freq > 0 and is_sim_task(cfg.task):
        eval_env_factory = lambda: make_eval_env(cfg.task)  # noqa: E731

    if vs.get("head_only_from"):
        train_head_only(cfg, policy, pre, dataset, stg_idx, len(base), info)
        return

    if vs.measure_lambda:
        trainer = VipStgTrainer(cfg, policy, device=cfg.device, train_dataloader=loader,
                                preprocessor=pre, postprocessor=post)
        res = measure_lambda(trainer, int(vs.measure_lambda), int(vs.measure_every))
        (Path(cfg.log_dir) / "lambda_measure.json").write_text(json.dumps(res, indent=1))
        logger.info(f"lambda 제안값 = {res['lambda']:.4g} ({res['rule']})")
        return

    trainer = VipStgTrainer(cfg, policy, device=cfg.device, train_dataloader=loader,
                            eval_env_factory=eval_env_factory, preprocessor=pre, postprocessor=post)
    start_step = 0
    if cfg.resume:
        # 체크포인트가 가중치·feat 통계(버퍼)·옵티마이저·EMA 를 되돌린다. 배치 순서(epoch)는 처음부터 다시 센다.
        ckpt = Path(cfg.checkpoint_path) if cfg.checkpoint_path else get_latest_checkpoint(cfg.checkpoint_dir)
        if ckpt:
            start_step = trainer.load_checkpoint(ckpt)
            logger.info(f"이어서 학습 <- {ckpt} (step {start_step})")
    trainer.train(num_steps=cfg.train.steps, start_step=start_step)
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
