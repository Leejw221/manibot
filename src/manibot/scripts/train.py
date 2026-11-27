"""Training entry point.

The loop lives here rather than in a separate runners/ package: LeRobot keeps
its training loop in scripts/lerobot_train.py, and a single file is one fewer
place for the sim and real paths to drift apart — which is the whole reason
this repository exists.
"""

import os
import time
import random
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from manibot.policies.factory import make_policy
from manibot.utils.checkpoints import get_latest_checkpoint, load_model_weights
from manibot.utils.dataset_utils import (
    create_dataloader,
    create_dataset,
    create_dataset_stats,
    cycle,
    log_dataset_image_resolution,
)
from manibot.rollout import make_predict_fn
from manibot.utils.eval import eval_policy
from manibot.utils.logger import TrainLogger, setup_logging
from manibot.utils.logging_utils import AverageMeter, MetricsTracker
from manibot.utils.task_utils import derive_task_meta, is_sim_task, make_eval_env

logger = logging.getLogger(__name__)



def _build_optimizer(policy, cfg):
    """LeRobot 정책은 get_optim_params() 로 파라미터만 주고, 우리 이전 정책들은
    스스로 옵티마이저를 만든다(ACT 는 백본에 다른 lr 을 쓴다)."""
    if hasattr(policy, "get_optimizer"):
        return policy.get_optimizer()
    return torch.optim.AdamW(
        policy.get_optim_params(),
        lr=cfg.optimizer_lr, betas=tuple(cfg.optimizer_betas),
        eps=cfg.optimizer_eps, weight_decay=cfg.optimizer_weight_decay,
    )


def _build_scheduler(policy, optimizer, num_steps, cfg):
    if hasattr(policy, "get_scheduler"):
        return policy.get_scheduler(optimizer, num_steps)
    from diffusers.optimization import get_scheduler
    return get_scheduler(
        cfg.scheduler_name, optimizer,
        num_warmup_steps=cfg.scheduler_warmup_steps, num_training_steps=num_steps,
    )


def _build_finetune_loss(cfg, network, dataset=None):
    """finetune.enabled 면 손실 객체를, 아니면 None 을 돌려준다(기존 경로 그대로)."""
    ft = cfg.get("finetune", None)
    if ft is None or not ft.get("enabled", False):
        return None

    # bc = APO 를 전부 뺀 대조군. 손실 객체를 만들지 않으면 train_step 이 정책의 기본
    # BC(network.forward)로 돌아간다. theta_init 초기화와 balanced 샘플러는 그대로
    # 쓰이므로 **개입 데이터 유무만 다른 짝**을 만들 수 있다 — 그 차이가 개입 데이터의 효과다.
    if ft.loss == "bc":
        return None

    # sirius = SIRIUS 공개 코드 그대로. 프레임 라벨 -> 시점별 고정 가중 w=P*(c)/P(c).
    # APO 의 청크 점수(labels npz 의 S)는 쓰지 않는다 — 판정 단위가 달라 클래스 비율이 바뀐다.
    # 원문에 없는 두 장치(balanced 배치 · n_t 다중 추첨)는 여기서 막는다.
    if ft.loss == "sirius":
        from manibot.losses.sirius import LABELS, SiriusLoss, action_windows, frame_labels
        assert not ft.get("balanced"), "sirius 는 자연 분포 — finetune.balanced=null 로"
        assert ft.get("n_demo_episodes"), "sirius 는 finetune.n_demo_episodes 가 필요하다"
        n_demo = int(ft.n_demo_episodes)
        use_preintv = bool(ft.get("sirius_preintv", True))
        fl, ep = frame_labels(cfg.task.dataset_root, n_demo, use_preintv)
        act_idx = action_windows(dataset, ep)
        chunk_label = ft.get("sirius_chunk_label", "first")
        if chunk_label == "majority":
            # P 를 학습 샘플로 센다 — 위 act_idx 는 데이터셋 전체이므로 샘플러도 전체여야 같다
            assert cfg.policy.get("drop_n_last_frames") == 0, \
                "sirius_chunk_label=majority 는 +policy.drop_n_last_frames=0 과 함께 (모든 프레임이 샘플)"
        # preintv 를 안 떼면 그 클래스가 없으므로 목표비도 0 — 원문식의 -0.002 가 rollout 몫을 깎지 않게
        loss_fn = SiriusLoss(fl, act_idx, p_star_preintv=0.002 if use_preintv else 0.0,
                             chunk_mean=bool(ft.get("sirius_chunk_mean", True)),
                             normalize=bool(ft.get("sirius_normalize", True)),
                             p_star_robot=ft.get("sirius_p_star_robot"),
                             chunk_label=chunk_label,
                             p_star_auto=ft.get("sirius_p_star_auto"))
        logger.info(f"SIRIUS 가중 (클래스={chunk_label})  " + "  ".join(
            f"{c}: n={loss_fn.n[c]} P={loss_fn.P[c]:.4f} w={loss_fn.w_cls[c]:.3f}"
            for c in LABELS))
        return loss_fn

    # sample_weight = 샘플마다 고정 가중 (build_sample_weights 의 npz). 가중은 직전 라운드 정책의
    # 재현 오차에서 오고, 클래스는 PI 샘플을 배치에서 빼는 데만 쓴다 (PolicyTrainer 의 제외 블록).
    if ft.loss == "sample_weight":
        from manibot.losses.sample_weight import SampleWeightLoss, judge_slots
        from manibot.losses.sirius import action_windows, frame_labels
        # assert 가 아니라 raise — python -O 에서 사라지면 끝 프레임이 빠진 다른 학습이 조용히 돈다
        if ft.get("balanced"):
            raise ValueError("sample_weight 는 자연 분포 — finetune.balanced=null 로")
        if not (ft.get("sample_weights") and ft.get("n_demo_episodes")):
            raise ValueError("sample_weight 는 finetune.sample_weights · finetune.n_demo_episodes 가 필요하다")
        if cfg.policy.get("drop_n_last_frames") != 0:
            raise ValueError("가중이 모든 프레임에 있다 — +policy.drop_n_last_frames=0 과 함께")
        if not ft.get("sirius_drop_preintv_min"):
            raise ValueError("PI 샘플은 배치에서 뺀다 — finetune.sirius_drop_preintv_min 을 "
                             "가중 파일의 drop_preintv_min 과 같게")
        fl, ep = frame_labels(cfg.task.dataset_root, int(ft.n_demo_episodes))
        loss_fn = SampleWeightLoss(ft.sample_weights, fl, action_windows(dataset, ep), ep,
                                   ft.n_demo_episodes, ft.sirius_drop_preintv_min, *judge_slots(dataset, ep))
        keep = loss_fn.w[~loss_fn.drop]
        logger.info(f"샘플 가중 <- {ft.sample_weights}  학습 샘플 {len(keep)} · PI 제외 {int(loss_fn.drop.sum())}"
                    f"  w 평균 {keep.mean():.3f} 범위 [{keep.min():.3f}, {keep.max():.3f}]")
        return loss_fn

    # wbc = 가중 BC. SIRIUS 의 구조(가중 모방)에 APO 의 적응 가중을 넣고 undesirable 은
    # **밀지 않고 가중만 낮춘다**. sign 을 곱하지 않으므로 U 의 발산 항이 없다.
    # ref 정책도 z0 도 필요 없다 — l~ 가 theta 자기 오차라서.
    if ft.loss == "wbc":
        import numpy as np
        import torch as _torch

        from manibot.losses.weighted_bc import WeightedBCLoss
        lab = np.load(ft.labels)
        a = ft.apo
        n_demo_log = ft.get("n_demo_episodes", None) or a.get("n_demo_log", 0)
        chunk_is_demo = None
        if n_demo_log:
            import zarr
            ep_all = np.asarray(zarr.open(str(cfg.task.dataset_root), "r")["data"]["episode_index"]).ravel()
            chunk_is_demo = ep_all[:len(lab["S"])] < int(n_demo_log)
        logger.info(f"가중 BC: beta_d={a.beta_d} · lam_u_fixed={a.get('lam_u_fixed', 0.002)}")
        return WeightedBCLoss(
            m_t=_torch.from_numpy(np.load(ft.t_stats)).float(),
            chunk_S=lab["S"],
            chunk_has=lab["has_intv"] if a.expert_desirable else None,
            beta_d=a.beta_d, n_t=a.n_t,
            lam_u_fixed=a.get("lam_u_fixed", 0.002),
            expert_mag=a.expert_mag, use_mag=a.get("use_mag", True),
            chunk_is_demo=chunk_is_demo)

    import numpy as np

    from manibot.losses.apo_loss import APOLoss
    from manibot.utils.checkpoints import build_ref_policy
    from manibot.utils.dataset_utils import create_dataset_stats
    from manibot.utils.task_utils import derive_task_meta

    assert ft.loss == "apo", f"finetune.loss={ft.loss!r} 미지원 (apo | bc | wbc | sirius | sample_weight)"
    for k in ("ref_checkpoint", "labels", "t_stats"):
        assert ft.get(k), f"finetune.{k} 를 지정해야 한다"

    device = next(network.parameters()).device
    meta, stats = create_dataset_stats(cfg)
    derive_task_meta(cfg.task, meta)
    ref, used_ema = build_ref_policy(cfg, meta, stats, ft.ref_checkpoint, device)
    logger.info(f"pi_ref = {ft.ref_checkpoint} (EMA {'적용' if used_ema else '없음'})")

    a = ft.apo
    if a.ref_mode == "epoch_frozen" and not a.bc_weight:
        raise ValueError(
            "ref_mode=epoch_frozen(A1) 은 r 이 상수라 utility 로 gradient 가 안 간다 — "
            "bc_weight > 0 이어야 학습이 된다.")
    lab = np.load(ft.labels)
    # 그룹별 wandb 지표용 — 시연/롤아웃을 가르려면 청크의 에피소드 번호가 필요하다.
    # 샘플러(dataset_utils)가 풀을 나눌 때 쓰는 것과 **같은 규칙**으로 만든다.
    # 샘플러의 n_demo_episodes 와 **별개**다 — 그쪽은 풀을 4개로 쪼개 배치 구성을 바꾸지만
    # 이건 지표를 가르는 데만 쓴다. 섞으면 "로그를 보려다 실험 조건이 바뀌는" 일이 생긴다.
    n_demo_log = ft.get("n_demo_episodes", None) or a.get("n_demo_log", 0)
    chunk_is_demo = None
    if n_demo_log:
        import zarr
        ep_all = np.asarray(zarr.open(str(cfg.task.dataset_root), "r")["data"]["episode_index"]).ravel()
        chunk_is_demo = ep_all[:len(lab["S"])] < int(n_demo_log)

    # reward 추첨용 제안분포 p(t). 없으면 균등 — 지금까지의 동작 그대로.
    t_is = None
    if a.get("t_is", None):
        p = np.load(a.t_is)
        assert p.ndim == 1 and abs(p.sum() - 1) < 1e-4 and (p > 0).all(), \
            f"t_is 는 합이 1 이고 전부 양수인 1차원 분포여야 한다: {a.t_is}"
        t_is = torch.from_numpy(p).float()
        logger.info(f"reward t 추첨 = importance ({a.t_is}, max/min {p.max()/p.min():.1f}배)")

    # z0_mode="natural" 용 — 학습 데이터에서의 자연 클래스 비율. 라운드마다 자동 갱신된다.
    # 손실이 쓰는 것과 **같은 preference()** 로 센다 (기준이 둘이면 배치 구성이 재현되지 않는다).
    p_data_d = p_data_u = None
    if a.z0_mode == "natural":
        from manibot.utils.intervention_labels import preference
        hz = lab["chunk_has_zero"] if "chunk_has_zero" in lab else None
        sign_all, _ = preference(lab["S"], lab["has_intv"], chunk_has_zero=hz)
        n_d, n_u = int((sign_all > 0).sum()), int((sign_all < 0).sum())
        p_data_d, p_data_u = n_d / (n_d + n_u), n_u / (n_d + n_u)
        logger.info(f"z0=natural  데이터 비율 D {p_data_d:.4f} / U {p_data_u:.4f}  (D {n_d} · U {n_u})")

    return APOLoss(
        ref=ref,
        m_t=torch.from_numpy(np.load(ft.t_stats)).float(),
        chunk_S=lab["S"],
        chunk_has=lab["has_intv"] if a.expert_desirable else None,
        beta=a.beta, beta_d=a.beta_d, beta_u=a.beta_u,
        z0_clamp=tuple(a.z0_clamp), bc_weight=a.bc_weight, ref_mode=a.ref_mode,
        expert_mag=a.expert_mag, z0_mode=a.z0_mode, n_t=a.n_t,
        use_mag=a.get("use_mag", True),
        mask_gripper_u=a.get("mask_gripper_u", True),
        gripper_dim=a.get("gripper_dim", -1),
        undesirable_weight=a.get("undesirable_weight", 1.0),
        z0_min=a.get("z0_min", None),
        beta_u_sigmoid=a.get("beta_u_sigmoid", None),
        t_mode=a.get("t_mode", "uniform"),
        reward_mode=a.get("reward_mode", "mse"),
        n_ode=a.get("n_ode", 20), n_hutch=a.get("n_hutch", 1),
        chunk_is_demo=chunk_is_demo,
        logratio_scale=a.get("logratio_scale", 1.0),
        t_is=t_is, p_data_d=p_data_d, p_data_u=p_data_u,
        u_grad_cap=a.get("u_grad_cap", False),
        u_budget_symmetric=a.get("u_budget_symmetric", False))


def _build_ema(policy, cfg):
    if hasattr(policy, "get_ema"):
        return policy.get_ema()
    if not cfg.get("use_ema", True):
        return None
    from diffusers.training_utils import EMAModel
    return EMAModel(parameters=policy.parameters(), power=cfg.ema_power)


class PolicyTrainer:
    def __init__(
        self,
        config,
        network,
        device,
        train_dataloader=None,
        val_dataloader=None,
        eval_env_factory=None,
        preprocessor=None,
        postprocessor=None,
    ):
        self.config = config
        # LeRobot 은 정규화를 정책 밖(프로세서 파이프라인)에서 한다. 정규화가 정책 안에
        # 있는 정책들에는 항등 함수가 들어와 같은 루프가 둘 다 다룬다.
        self.preprocessor = preprocessor if preprocessor is not None else (lambda b: b)
        self.postprocessor = postprocessor if postprocessor is not None else (lambda a: a)
        self.network = network.to(device)
        self.device = device
        self.step_counter = 0
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        # env 객체가 아니라 팩토리를 받는다. 시뮬 env 를 학습 내내 열어두면 그 GL
        # 컨텍스트가 살아 있는 채로 DataLoader 워커가 fork 되고, fork 된 자식이 같은
        # 컨텍스트를 물려받으면 드라이버가 프로세스를 죽인다(2026-09-04, lift 학습이
        # step 8000 에서 SIGABRT). 평가 순간에만 열었다 닫으면 그 자리가 없다.
        self.eval_env_factory = eval_env_factory

        num_total_steps = self.config.train.steps

        self.optimizer = _build_optimizer(network, config)
        self.lr_scheduler = _build_scheduler(network, self.optimizer, num_total_steps, config)
        self.ema = _build_ema(network, config)

        # AMP (Automatic Mixed Precision)
        self.use_amp = config.train.get("use_amp", True)
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))
        if self.use_amp:
            logger.info(f"AMP enabled: {self.amp_dtype}")

        # 선호 최적화(APO) — 정책 두 개가 필요한 손실은 network 밖에서 조립한다.
        # network 는 끝까지 평범한 정책이라 체크포인트·EMA·eval 경로가 안 바뀐다.
        self.loss_fn = _build_finetune_loss(config, network, train_dataloader.dataset)

        # 행동 창에 preintv 칸이 k 개 이상인 샘플은 배치에 아예 넣지 않는다 (가중 0 과 다르다).
        # 가중(P)은 전체 데이터 기준 그대로 둔다 — 넣지 않는 것 말고는 제외 안 한 run 과 같게.
        ft = config.get("finetune", {})
        k_drop = ft.get("sirius_drop_preintv_min")
        # 쪽별 문턱 (사용자 2026-11-10, 청크 PI 분석): 개입 칸이 없는 청크(R→PI·전부 PI, 실패로 이어지는 흐름)와
        # 있는 청크(PI→I, 교정으로 들어가는 흐름)를 따로 뺀다. null 인 쪽은 빼지 않는다 — 한쪽만 바꿔 비교하려고.
        k_side = (ft.get("sirius_drop_preintv_min_nointv"), ft.get("sirius_drop_preintv_min_intv"))
        by_side = any(k is not None for k in k_side)
        preintv_len = int(ft.get("sirius_preintv_len", 15))
        # 가중 손실의 라벨은 _build_finetune_loss 에서 15 로 만든다 — 길이만 조용히 무시되면 안 된다
        if preintv_len != 15 and self.loss_fn is not None:
            raise ValueError("sirius_preintv_len 은 loss=bc 의 PI 제외 전용")
        if k_drop or by_side:
            from manibot.losses.sample_weight import SampleWeightLoss
            from manibot.losses.sirius import LABELS, SiriusLoss
            if self.loss_fn is None:
                # loss=bc — 가중 없이 PI 청크만 뺀다 (청크 PI 판정 규칙 ablation, 사용자 2026-11-05).
                # 라벨·16칸 세기는 SiriusLoss.lab 과 같은 함수로 만든다 — 규칙만 같고 가중은 없다.
                from manibot.losses.sirius import action_windows, frame_labels
                fl, ep = frame_labels(config.task.dataset_root, int(config.finetune.n_demo_episodes),
                                      preintv_len=preintv_len)
                lab = fl[action_windows(train_dataloader.dataset, ep)]
            elif isinstance(self.loss_fn, (SiriusLoss, SampleWeightLoss)):
                lab = self.loss_fn.lab
            else:
                raise ValueError("sirius_drop_preintv_min 은 loss=bc | sirius | sample_weight 전용")
            sampler = train_dataloader.sampler
            is_pre = lab == LABELS["preintv"]
            # sample_weight 는 판정 칸(t..t+14, 패딩 제외)만 센다 — sirius 는 16칸 그대로 (이전 run 과 같게)
            if isinstance(self.loss_fn, SampleWeightLoss):
                is_pre &= self.loss_fn.judge
            n_pre = is_pre.sum(1)
            has_intv = (lab == LABELS["intv"]).any(1)
            asym = config.finetune.get("sirius_drop_preintv_asym")
            if by_side:
                if self.loss_fn is not None or k_drop or asym:
                    raise ValueError("쪽별 문턱은 loss=bc 전용, sirius_drop_preintv_min·asym 과 함께 쓰지 않는다")
                drop = np.zeros(len(n_pre), dtype=bool)
                for k, side in zip(k_side, (~has_intv, has_intv)):
                    if k is not None:
                        drop |= side & (n_pre >= k)
            else:
                drop = n_pre >= k_drop
            # 비대칭 규칙 (사용자 2026-11-07 "실패로 연결되는 것과 회복하는 것을 구분"): 개입 칸이 없는 청크의
            # PI 는 개입으로 이어지는 부분을 못 담으니 1칸만 있어도 빼고, 개입 칸이 있는 청크는 k 칸 이상일 때만 뺀다
            # (동률은 PI 아님). loss=bc 전용 — 가중 파일의 drop 과 맞출 방법이 아직 없다.
            if asym:
                if self.loss_fn is not None:
                    raise ValueError("sirius_drop_preintv_asym 은 loss=bc 전용")
                drop |= (n_pre > 0) & ~has_intv
            # 가중 파일이 w=0 으로 둔 샘플과 여기서 빼는 샘플이 같아야 남은 샘플의 w 가 파일대로다
            if (isinstance(self.loss_fn, SampleWeightLoss)
                    and not np.array_equal(self.loss_fn.drop, drop)):
                raise ValueError("가중 파일의 drop 과 PI 제외 샘플이 다르다 — drop_preintv_min · n_demo_episodes 확인")
            before = len(sampler.indices)
            sampler.indices = [i for i in sampler.indices if not drop[i]]
            if by_side:
                logger.info(f"preintv(L={preintv_len}) 쪽별 문턱 — 개입 없는 청크 {k_side[0]}칸 이상 "
                            f"{int((drop & ~has_intv).sum())}개 · 개입 있는 청크 {k_side[1]}칸 이상 "
                            f"{int((drop & has_intv).sum())}개 샘플 제외: {before} -> {len(sampler.indices)}")
            else:
                logger.info(f"preintv {k_drop}칸 이상{' + 개입 없는 PI 청크' if asym else ''} 샘플 제외: "
                            f"{before} -> {len(sampler.indices)}")

        # 사람 행동만 배우는 기존 방식을 같은 데이터에서 재현한다 (사용자 2026-11-11, KRoC 실험 2 비교군).
        #   hgdagger — 16칸이 전부 demo 이거나 전부 intv 인 청크만 (HG-DAgger Eq.2: 전문가 제어 라벨만)
        #   rac      — 위 + 개입 없는 배포 에피소드의 청크 전부 (RaC Alg.1: 개입이 없으면 궤적 전체,
        #              있으면 사람 구간만. 원문은 개입 없이 성공한 궤적만 넣는다 — R1 배포는 44/44 성공)
        # 가중(P)은 위 PI 제외처럼 전체 데이터 기준 그대로 — 넣지 않는 것 말고는 SIRIUS run 과 같게.
        sample_filter = ft.get("sample_filter")
        if sample_filter:
            from manibot.losses.sirius import LABELS, SiriusLoss, action_windows, frame_labels
            if sample_filter not in ("hgdagger", "rac"):
                raise ValueError(f"sample_filter 는 hgdagger | rac: {sample_filter}")
            if k_drop or by_side:
                raise ValueError("sample_filter 는 PI 제외 문턱과 함께 쓰지 않는다")
            fl, ep = frame_labels(config.task.dataset_root, int(config.finetune.n_demo_episodes))
            if isinstance(self.loss_fn, SiriusLoss):
                lab = self.loss_fn.lab
            elif self.loss_fn is None:
                lab = fl[action_windows(train_dataloader.dataset, ep)]
            else:
                raise ValueError("sample_filter 는 loss=bc | sirius 전용")
            keep = (lab == LABELS["demo"]).all(1) | (lab == LABELS["intv"]).all(1)
            if sample_filter == "rac":
                intervened = np.isin(ep, ep[fl == LABELS["intv"]])
                keep |= (fl != LABELS["demo"]) & ~intervened
            sampler = train_dataloader.sampler
            before = len(sampler.indices)
            sampler.indices = [i for i in sampler.indices if keep[i]]
            kept = np.zeros(len(keep), dtype=bool)
            kept[sampler.indices] = True
            logger.info(f"sample_filter={sample_filter} — 남은 샘플 {before} -> {len(sampler.indices)} "
                        f"(demo {int((kept & (lab == LABELS['demo']).all(1)).sum())} · "
                        f"intv {int((kept & (lab == LABELS['intv']).all(1)).sum())} · "
                        f"robot {int((kept & (lab == LABELS['robot']).all(1)).sum())})")

        # 고정 probe — 새 데이터를 배우는 동안 기존 적합을 얼마나 잃는지 곡선으로 본다 (freq 0 이면 끔).
        self.probe = None
        if config.get("probe", {}).get("freq", 0) > 0:
            from manibot.utils.probe import FitProbe
            self.probe = FitProbe(config, train_dataloader.dataset, network, self.preprocessor,
                                  device, self.amp_dtype, self.use_amp)

        self.train_logger = TrainLogger(config)

        self.train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grad_norm", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("update_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }

        self.best_metrics = {
            "pc_success": -float("inf"),
            "avg_max_reward": -float("inf"),
        }

        dataset = train_dataloader.dataset

        self.train_tracker = MetricsTracker(
            self.config.train.batch_size,
            dataset.num_frames,
            dataset.num_episodes,
            self.train_metrics,
            initial_step=self.step_counter
        )

    def train_step(self, batch):
        """Single training step."""
        import time
        # Move batch to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(self.device, non_blocking=True)

        # Forward pass
        start_time = time.perf_counter()
        self.network.train()
        self.optimizer.zero_grad()

        # 전처리기는 정책이 아는 키만 통과시킨다 — 선호 최적화가 S 를 조회할 때 쓰는
        # dataset_index 가 여기서 떨어지므로 챙겼다 다시 붙인다.
        _idx = batch.get("dataset_index")
        batch = self.preprocessor(batch)
        if _idx is not None:
            batch["dataset_index"] = _idx
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            loss, output_dict = (self.loss_fn(self.network, batch) if self.loss_fn
                                 else self.network.forward(batch))

        # Backward pass
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.optimizer)
        # grad_clip_norm <= 0 이면 자르지 않는다 (LeRobot 관례). Diffusion Policy 원문 구현에는
        # clip 이 없다 — 원문에서 벗어나려면 "무엇을 관측해서 넣는지" 가 있어야 하므로 끌 수 있어야 한다.
        # 자르지 않아도 norm 은 그대로 기록한다.
        clip = self.config.train.grad_clip_norm
        grad_norm = (torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), clip, error_if_nonfinite=False)
            if clip and clip > 0 else
            torch.nn.utils.get_total_norm(
                [p.grad for p in self.network.parameters() if p.grad is not None]))

        # Optimizer step
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        if self.ema is not None:
            self.ema.step(self.network.parameters())

        # Update metrics
        self.train_tracker.loss = loss.item()
        self.train_tracker.grad_norm = grad_norm.item()
        self.train_tracker.lr = self.optimizer.param_groups[0]["lr"]
        self.train_tracker.update_s = time.perf_counter() - start_time

        return output_dict

    def validate_offline(self):
        # Evaluate the EMA weights (matches validate_online() and what's actually
        # deployed at inference) instead of the raw in-training weights.
        use_ema = self.config.use_ema and self.ema is not None
        if use_ema:
            self.ema.store(self.network.parameters())
            self.ema.copy_to(self.network.parameters())

        self.network.eval()
        val_metrics = defaultdict(float)
        num_samples = 0

        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(self.val_dataloader):
                    for key in batch:
                        if isinstance(batch[key], torch.Tensor):
                            batch[key] = batch[key].to(self.device, non_blocking=True)

                    if not hasattr(self.network, "validate"):
                        raise NotImplementedError(
                            "오프라인 검증은 network.validate() 를 쓰는데 이 정책엔 없다. "
                            "val.num_episodes=0 으로 두고 rollout 성공률로 판단한다."
                        )
                    batch = self.preprocessor(batch)
                    output_dict = self.network.validate(batch)

                    batch_size = next(iter(batch.values())).shape[0]
                    for k, v in output_dict.items():
                        val_metrics[k] += v * batch_size
                    num_samples += batch_size

                    if batch_idx == 0 and hasattr(self.network, 'visualize'):
                        viz_results = self.network.visualize(
                            batch,
                            num_samples=self.config.val.num_viz_samples
                        )

                        if viz_results:
                            self.train_logger.log_figures(
                                viz_results,
                                prefix='plot',
                                step=self.step_counter
                            )
        finally:
            if use_ema:
                self.ema.restore(self.network.parameters())

        val_metrics = {k: v / num_samples for k, v in val_metrics.items()}
        return val_metrics

    def validate_online(self):
        model = self.network

        if self.config.use_ema and self.ema is not None:
            self.ema.store(model.parameters())
            self.ema.copy_to(model.parameters())

        model.eval()
        cfg = self.config
        image_keys = list(cfg.task.image_keys)
        env = self.eval_env_factory()
        try:
            eval_info = self._rollout(env, model, cfg, image_keys)
        finally:
            env.close()

        if self.config.use_ema and self.ema is not None:
            self.ema.restore(model.parameters())

        return eval_info

    def _rollout(self, env, model, cfg, image_keys):
        return eval_policy(
            env,
            make_predict_fn(model, cfg, self.device,
                            preprocessor=self.preprocessor, postprocessor=self.postprocessor),
            cfg.val.eval_n_episodes,
            obs_horizon=cfg.policy.obs_horizon,
            action_horizon=cfg.policy.action_horizon,
            max_steps=cfg.task.sim.max_steps,
            fps=cfg.task.fps,
            videos_dir=Path(cfg.val_dir) / f"videos_step_{self.step_counter:010d}",
            max_episodes_rendered=cfg.val.num_viz_videos,
            video_key=image_keys[0] if image_keys else None,
        )

    def _log_probe(self):
        metrics = self.probe.measure(self.network, self.ema)
        logger.info("  probe  " + "  ".join(f"{k}={v:.4g}" for k, v in metrics.items()))
        self.train_logger.log_metrics(metrics, prefix="probe", step=self.step_counter)

    def train(self, num_steps=None, start_step=0):
        import time

        if num_steps is None:
            num_steps = self.config.train.steps

        self.step_counter = start_step
        dl_iter = cycle(self.train_dataloader)

        logger.info(f"Starting training from step {start_step} to {num_steps}")
        if self.probe is not None:
            self._log_probe()

        for step in range(start_step, num_steps):
            # Load data
            start_time = time.perf_counter()
            batch = next(dl_iter)
            self.train_tracker.dataloading_s = time.perf_counter() - start_time

            # Train step
            output_dict = self.train_step(batch)

            # Update step counter
            self.step_counter += 1
            self.train_tracker.step()

            # Check intervals
            is_log_step = (
                self.config.train.log_freq > 0 and
                self.step_counter % self.config.train.log_freq == 0
            )
            # **마지막 스텝은 무조건 저장한다.** save_freq 의 배수가 아니면 최종 가중치가
            # 통째로 사라진다 (2026-09-27: steps=76,500 · save_freq=10,000 으로 3.7시간
            # 학습분의 마지막 체크포인트를 잃었다). 스텝 수를 배수에 맞추는 규약보다
            # 여기서 막는 쪽이 안전하다 — 규약은 잊히고 코드는 안 잊힌다.
            is_save_step = (
                self.config.train.save_freq > 0 and
                (self.step_counter % self.config.train.save_freq == 0
                 or self.step_counter == self.config.train.steps)
            )
            is_val_offline_step = (
                self.val_dataloader is not None and
                self.config.val.val_offline_freq > 0 and
                self.step_counter % self.config.val.val_offline_freq == 0
            )
            is_val_online_step = (
                self.eval_env_factory is not None and
                self.config.val.val_online_freq > 0 and
                self.step_counter % self.config.val.val_online_freq == 0
            )

            # Log metrics
            if is_log_step:
                logger.info(self.train_tracker)
                # 선호 최적화는 loss 하나로 상태를 못 본다 — 진단값을 콘솔에도 찍는다
                # (sat_rate·apo_frac 이 beta 조정의 근거가 된다).
                if self.loss_fn and output_dict:
                    logger.info("  APO  " + "  ".join(
                        f"{k}={v:.4g}" for k, v in output_dict.items()))
                wandb_log_dict = self.train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                self.train_logger.log_metrics(wandb_log_dict, prefix='train', step=self.step_counter)
                self.train_tracker.reset_averages()

            if self.probe is not None and self.step_counter % self.config.probe.freq == 0:
                self._log_probe()

            if is_val_offline_step:
                logger.info(f"Offline validation at step {self.step_counter}")
                val_metrics = self.validate_offline()

                if val_metrics:
                    logger.info(f"Validation metrics: {val_metrics}")
                    self.train_logger.log_metrics(
                        val_metrics,
                        prefix='val_offline',
                        step=self.step_counter
                    )

            # Online validation
            if is_val_online_step:
                logger.info(f"Online validation at step {self.step_counter}")
                eval_info = self.validate_online()

                # Log aggregated metrics
                logger.info(f"Eval metrics: {eval_info['aggregated']}")
                self.train_logger.log_metrics(
                    eval_info['aggregated'],
                    prefix='val_online',
                    step=self.step_counter
                )

                # Log video
                if eval_info['video_paths']:
                    self.train_logger.log_video_files(
                        {"eval_video": eval_info['video_paths'][0]},
                        prefix='val_online',
                        fps=self.config.task.fps,
                        step=self.step_counter
                    )

                # Save best checkpoints
                if self.config.train.save_best:
                    if eval_info['aggregated']['pc_success'] > self.best_metrics['pc_success']:
                        self.best_metrics['pc_success'] = eval_info['aggregated']['pc_success']
                        self.save_checkpoint(Path(self.config.checkpoint_dir) / "best_pc_success")

                    if eval_info['aggregated']['avg_max_reward'] > self.best_metrics['avg_max_reward']:
                        self.best_metrics['avg_max_reward'] = eval_info['aggregated']['avg_max_reward']
                        self.save_checkpoint(Path(self.config.checkpoint_dir) / "best_avg_max_reward")

            if is_save_step:
                self.save_checkpoint(Path(self.config.checkpoint_dir) / f"step_{self.step_counter:010d}")

    def save_checkpoint(self, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.network.save_pretrained(checkpoint_dir)

        # Save training state
        training_state = {
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            "ema": self.ema.state_dict() if self.ema else None,
            "step": self.step_counter,
        }
        torch.save(training_state, checkpoint_dir / "training_state.pt")

        logger.info(f"Saved checkpoint to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)

        training_state_file = checkpoint_dir / "training_state.pt"

        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
        if not training_state_file.exists():
            raise FileNotFoundError(f"Training state file not found: {training_state_file}")

        # Load network weights into existing instance
        load_model_weights(self.network, checkpoint_dir, self.device)
        self.network.to(self.device)

        # Load training state
        # training_state may include OmegaConf objects; allow full unpickling from trusted checkpoints
        training_state = torch.load(
            training_state_file,
            map_location=self.device,
            weights_only=False
        )
        self.optimizer.load_state_dict(training_state["optimizer"])

        if self.lr_scheduler and training_state.get("lr_scheduler"):
            self.lr_scheduler.load_state_dict(training_state["lr_scheduler"])

        if self.ema and training_state.get("ema"):
            self.ema.load_state_dict(training_state["ema"])

        step = training_state.get("step", 0)
        self.step_counter = step

        logger.info(f"Loaded checkpoint from {checkpoint_dir} at step {step}")
        return step


@hydra.main(config_path="../configs", config_name="default_policy", version_base="1.3")
def train(cfg: DictConfig):

    # Require explicit wandb project name
    if cfg.wandb.enable and not cfg.wandb.project:
        print("ERROR: wandb.project를 지정해주세요.")
        print("  예시: wandb.project=\"Advanced AI Term-Project\"")
        raise SystemExit(1)

    # Setup
    setup_logging(save_dir=cfg.log_dir, debug=cfg.debug)
    logger.info("Starting training...")
    logger.info(f"Using policy: {cfg.policy.name}")

    # Set seeds
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    # Create directories and save config
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    time_str = datetime.now().strftime("%Y%m%d%H%M")
    OmegaConf.save(config=cfg, f=cfg.log_dir / Path(f"train_config_{time_str}.yaml"))

    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Create dataset stats. The dataset is the single source of truth for the
    # observation/action dimensions — a hand-written value in task.yaml that
    # drifts from the data has caused a silent mismatch before.
    dataset_meta, stats = create_dataset_stats(cfg)
    derive_task_meta(cfg.task, dataset_meta)
    log_dataset_image_resolution(cfg, dataset_meta)

    # Create policy. make_policy also returns the normalization processors:
    # LeRobot keeps normalization outside the module, ours keep it inside, and
    # the trainer speaks one contract either way.
    policy, preprocessor, postprocessor = make_policy(cfg, dataset_meta, stats)
    num_params = sum(p.numel() for p in policy.parameters())
    num_trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    logger.info(f"Number of parameters: {num_params/1e6:.2f}M | Trainable params: {num_trainable_params/1e6:.2f}M")

    # Create dataset and dataloader
    total_episodes = dataset_meta.num_episodes
    if cfg.val.num_episodes != None and cfg.val.num_episodes > 0:
        train_dataset = create_dataset(policy, cfg, list(range(total_episodes - cfg.val.num_episodes)))
        train_dataloader = create_dataloader(train_dataset, cfg, is_training=True)
        val_dataset = create_dataset(policy, cfg, list(range(total_episodes - cfg.val.num_episodes, total_episodes)))
        val_dataloader = create_dataloader(val_dataset, cfg, is_training=False)

        logger.info(f"Train: {train_dataset.num_frames} frames | {train_dataset.num_episodes} episodes | {len(train_dataloader)} batches")
        logger.info(f"Val: {val_dataset.num_frames} frames | {val_dataset.num_episodes} episodes | {len(val_dataloader)} batches")
    else:
        train_dataset = create_dataset(policy, cfg)
        train_dataloader = create_dataloader(train_dataset, cfg, is_training=True)
        val_dataloader = None
        logger.info(f"Train: {train_dataset.num_frames} frames | {train_dataset.num_episodes} episodes | {len(train_dataloader)} batches")

    # Online evaluation: rollout success rate. This is what training is judged
    # by — offline loss is not it.
    eval_env_factory = None
    if cfg.val.val_online_freq > 0:
        if not is_sim_task(cfg.task):
            raise ValueError(
                f"task '{cfg.task.name}' 은 실물이라 학습 중 rollout 평가를 할 수 없다. "
                "val.val_online_freq=0 으로 두고 별도로 평가한다."
            )
        # 지금 만들지 않는다 — PolicyTrainer.__init__ 주석 참고.
        eval_env_factory = lambda: make_eval_env(cfg.task)  # noqa: E731

    # APO 는 정의상 pi_theta 가 pi_ref 에서 출발한다 (원문 Algorithm 1: pi_ref <- pi_theta^i).
    # resume 과 다르다 — 가중치만 싣고 step·optimizer 는 새로 시작한다.
    _ft = cfg.get("finetune", None)
    if _ft is not None and _ft.get("enabled", False):
        from manibot.utils.checkpoints import load_ema_weights
        # theta_init 를 주면 pi_theta 만 거기서 출발한다 — pi_ref 는 ref_checkpoint 그대로.
        # beta 를 바꿔 '이어서' 돌릴 때 쓴다 (기준점을 안 옮겨야 비교가 남는다).
        _init = _ft.get("theta_init", None) or _ft.get("ref_checkpoint", None)
        if _init:
            load_model_weights(policy, _init, cfg.device)
            _used = load_ema_weights(policy, _init, cfg.device)
            logger.info(f"pi_theta 초기화 <- {_init} (EMA {'적용' if _used else '없음'})")
        else:
            # theta_init·ref_checkpoint 를 둘 다 안 주면 **무작위 초기화**로 간다.
            # 라운드 학습에서 theta_init 누적(이전 라운드 정책에서 출발)이라는 교란을
            # 빼고 "데이터만 늘린 효과" 를 보려는 from-scratch 대조군용이다.
            logger.info("pi_theta 초기화 <- 무작위 (from scratch)")

    runner = PolicyTrainer(
        cfg,
        policy,
        device=cfg.device,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        eval_env_factory=eval_env_factory,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )

    # optimizer 의 m·v 만 이어받는다 — 스케줄러·step 은 새로 시작한다(resume 이 아니다).
    # 저장된 param_groups 의 lr 은 cosine 끝값(0)이라 이번 학습의 lr 로 되돌린다.
    if _ft is not None and _ft.get("enabled", False) and _ft.get("load_optimizer", None):
        st = torch.load(Path(_ft.load_optimizer) / "training_state.pt",
                        map_location=cfg.device, weights_only=False)
        runner.optimizer.load_state_dict(st["optimizer"])
        for g in runner.optimizer.param_groups:
            g["lr"] = cfg.optimizer_lr
        logger.info(f"optimizer 상태 <- {_ft.load_optimizer} (스케줄러·step 은 새로 시작)")

    # Resume from checkpoint if specified
    start_step = 0
    if cfg.resume:
        if cfg.checkpoint_path:
            checkpoint_path = Path(cfg.checkpoint_path)
        else:
            checkpoint_path = get_latest_checkpoint(cfg.checkpoint_dir)

        if checkpoint_path:
            start_step = runner.load_checkpoint(checkpoint_path)
            logger.info(f"Resumed from checkpoint at step {start_step}")
        else:
            logger.warning(f"No checkpoint found, starting from scratch")

    # Training loop
    runner.train(
        num_steps=cfg.train.steps,
        start_step=start_step,
    )

    logger.info("Training completed!")


def main():
    train()


if __name__ == "__main__":
    main()
