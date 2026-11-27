from typing import Iterator, Union

import torch
from pprint import pformat

from omegaconf import DictConfig

import logging

logger = logging.getLogger(__name__)



class EpisodeAwareSampler:
    def __init__(
        self,
        episode_data_index: dict,
        episode_indices_to_use: Union[list, None] = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        shuffle: bool = False,
    ):
        """Sampler that optionally incorporates episode boundary information.

        Args:
            episode_data_index: Dictionary with keys 'from' and 'to' containing the start and end indices of each episode.
            episode_indices_to_use: List of episode indices to use. If None, all episodes are used.
                                    Assumes that episodes are indexed from 0 to N-1.
            drop_n_first_frames: Number of frames to drop from the start of each episode.
            drop_n_last_frames: Number of frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.
        """
        indices = []
        for episode_idx, (start_index, end_index) in enumerate(
            zip(episode_data_index["from"], episode_data_index["to"], strict=True)
        ):
            if episode_indices_to_use is None or episode_idx in episode_indices_to_use:
                indices.extend(
                    range(start_index.item() + drop_n_first_frames, end_index.item() - drop_n_last_frames)
                )

        self.indices = indices
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            for i in torch.randperm(len(self.indices)):
                yield self.indices[i]
        else:
            for i in self.indices:
                yield i

    def __len__(self) -> int:
        return len(self.indices)


def cycle(iterable):
    """The equivalent of itertools.cycle, but safe for Pytorch dataloaders.

    See https://github.com/pytorch/pytorch/issues/23900 for information on why itertools.cycle is not safe.
    """
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)


def create_dataset_stats(cfg: DictConfig):
    """Create dataset metadata and statistics."""
    from manibot.datasets.zarr_dataset import ZarrDatasetMeta

    dataset_meta = ZarrDatasetMeta(
        repo_id=cfg.task.dataset_repo_id,
        root=cfg.task.dataset_root
    )
    stats = dataset_meta.stats
    stats.update(cfg.task.override_stats)
    return dataset_meta, stats


def log_dataset_image_resolution(cfg: DictConfig, dataset_meta) -> None:
    """Print the resolution actually stored in the converted dataset (convert.py's
    --resize) next to what this run's resize_shape/crop_shape expect, so a mismatch
    between the two (independently-maintained) values shows up at the start of
    training instead of as a silent blur or a crop-size error mid-run."""
    if cfg.get("resize_shape") is None:
        return  # 데이터 해상도를 그대로 쓴다 — 맞춰볼 대상이 없다
    resize_shape = tuple(cfg.resize_shape)
    crop_shape = tuple(cfg.crop_shape) if cfg.get("crop_shape") else None

    for key in cfg.task.image_keys:
        stored_shape = dataset_meta.features.get(key, {}).get("shape")
        if stored_shape is None:
            continue
        stored_hw = tuple(stored_shape[:2])
        logger.info(f"Dataset image '{key}': stored={stored_hw}, resize_shape={resize_shape}, crop_shape={crop_shape}")

        if stored_hw != resize_shape:
            logger.warning(
                f"'{key}': stored resolution {stored_hw} != resize_shape {resize_shape} "
                "— the encoder will resize again (upscaling if stored is smaller), "
                "so image quality/crop augmentation range may not match what resize_shape implies. "
                "Re-run convert.py with --resize matching resize_shape, or update resize_shape to match."
            )
        if crop_shape is not None and (crop_shape[0] > stored_hw[0] or crop_shape[1] > stored_hw[1]):
            logger.warning(
                f"'{key}': crop_shape {crop_shape} is larger than stored resolution {stored_hw} "
                "— RandomCrop/CenterCrop will error once training reaches this batch."
            )


def create_dataset(policy, cfg: DictConfig, episodes=None):
    from manibot.datasets.zarr_dataset import ZarrDataset

    logger.info(f"Creating dataset with repo_id={cfg.task.dataset_repo_id} and root={cfg.task.dataset_root}")

    # 두 계열 모두 **행동 창이 관측 창의 시작에 붙는다** — 추론 때 첫 (h-1) 칸은 과거이고
    # 잘라낸 뒤 첫 칸이 "지금"이다. 우리 정책은 관측 [0..h-1] · 행동 [0..Tp-1] 을 선언하고
    # make_predict_fn 이 h-1 칸을 자른다. LeRobot 정책은 선언이 없으므로 LeRobot 기본값
    # (configuration_diffusion.py:251-256) 을 그대로 쓰고, generate_actions 가
    # actions[:, n_obs_steps-1:] 로 자른다 (modeling_diffusion.py:329-331).
    # ⚠ 2026-09-29 까지 여기는 행동을 range(Tp) 로 잡아 관측의 **끝**에 붙였다. 그러면
    #   시점 t 에 실행하는 첫 칸이 학습 때 a_{t+1} 로 배운 칸이었다 (한 칸 어긋남).
    if hasattr(policy, "get_observation_indices"):
        obs_indices = policy.get_observation_indices()
        action_indices = policy.get_action_indices()
    else:
        n_obs = cfg.policy.obs_horizon
        obs_indices = list(range(1 - n_obs, 1))
        action_indices = list(range(1 - n_obs, 1 - n_obs + cfg.policy.pred_horizon))

    delta_timestamps = {
        **{k: [i / cfg.task.fps for i in obs_indices] for k in cfg.task.image_keys},
        cfg.task.state_key: [i / cfg.task.fps for i in obs_indices],
        cfg.task.action_key: [i / cfg.task.fps for i in action_indices],
    }

    logger.info(f"Delta timestamps:\n{pformat(delta_timestamps, indent=4)}")

    dataset = ZarrDataset(
        repo_id=cfg.task.dataset_repo_id,
        root=cfg.task.dataset_root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
    )
    return dataset


def create_dataloader(dataset, cfg: DictConfig, is_training=True):
    if hasattr(cfg, "policy"):
        drop_n_last_frames = cfg.policy.get(
            "drop_n_last_frames",
            cfg.policy.pred_horizon - cfg.policy.action_horizon - cfg.policy.obs_horizon + 1
        )
    else:
        drop_n_last_frames = cfg.network.get(
            "drop_n_last_frames",
            cfg.network.pred_horizon - cfg.network.action_horizon - cfg.network.obs_horizon + 1
        )
    ft = cfg.get("finetune", None)
    # 샘플을 골라 빼려면(sirius_drop_preintv_min · sample_filter, train.py) indices 를 가진 샘플러가 있어야 한다 —
    # drop_n_last_frames=0 이면 DataLoader 가 만드는 RandomSampler 라 고를 수 없다
    pick = is_training and ft is not None and bool(ft.get("sirius_drop_preintv_min") or ft.get("sample_filter"))
    if drop_n_last_frames > 0 or pick:
        shuffle = False
        sampler = EpisodeAwareSampler(
            dataset.episode_data_index,
            episode_indices_to_use=dataset.episodes,
            drop_n_last_frames=drop_n_last_frames,
            shuffle=is_training,
        )
    else:
        shuffle = is_training
        sampler = None

    batch_size = cfg.train.batch_size if is_training else cfg.val.batch_size

    # APO balanced sampling — 매 배치를 정확히 correct/intervention/pre-intv 로 채운다.
    # 기댓값(WeightedRandomSampler)이 아니라 개수로 맞추는 이유: w_i 와 z_0 를 배치 안에서
    # 계산하므로 구성이 흔들리면 그 통계가 같이 흔들린다.
    # balanced 를 null 로 두면 **데이터 분포 그대로** 뽑는다 — SIRIUS 의 방식이다
    # ("Sample mini-batch (s,a,c) ~ D" 후 w=P*(c)/P(c) 로만 재조정) [원문 직접 2026-09-28].
    # 손실의 가중은 그대로 살아 있으므로 "재가중을 한 번만 한다" 가 된다.
    if (is_training and ft is not None and ft.get("enabled", False)
            and ft.get("labels") and ft.get("balanced")):
        import numpy as np

        from manibot.datasets.apo_sampler import BalancedBatchSampler, split_pools
        from manibot.utils.intervention_labels import preference

        lab = np.load(ft.labels)
        # ⚠ 손실과 **같은 규칙**을 써야 한다 — 풀 구성과 부호 판정이 갈리면 배치가
        #   의도대로 안 만들어진다 (intervention_labels 모듈 주석의 선례: 목표 25% -> 실제 18.3%).
        _hz = lab["chunk_has_zero"] if "chunk_has_zero" in lab else None
        sign, _ = preference(lab["S"], chunk_has_zero=_hz)
        # 제외 대상 = 0 을 품은 U. preference 가 sign=0 으로 만들어 버려 구분이 안 되므로
        # 원래 부호로 다시 만든다.
        _drop = (None if _hz is None
                 else np.asarray(_hz, dtype=bool) & (np.sign(lab["S"]) < 0))
        allowed = list(sampler) if sampler is not None else None   # drop_n_last_frames 존중
        # n_demo_episodes 를 주면 correct 를 (시연, 정책 롤아웃) 으로 쪼갠다 — 풀이 넷이 되고
        # balanced 도 길이 4 여야 한다.  라운드가 쌓여도 시연 노출을 고정하기 위한 것이다.
        n_demo = ft.get("n_demo_episodes", None)
        is_demo = None
        if n_demo:
            import zarr
            ep = np.asarray(zarr.open(str(cfg.task.dataset_root), "r")["data"]["episode_index"]).ravel()
            is_demo = ep[:len(sign)] < int(n_demo)
        pools = split_pools(sign, lab["has_intv"], allowed, is_demo, drop=_drop)
        names = ("시연", "롤아웃", "개입", "개입직전") if is_demo is not None else ("correct", "개입", "개입직전")
        # 시드 연구를 하려면 배치 구성도 시드를 따라야 한다 — 기본값 0 으로 두면
        # seed 를 바꿔도 배치 순서가 같아, 바뀌는 건 크롭·eps·t 추첨뿐이다.
        # cfg.seed=0 이면 종전과 동일하므로 기존 결과는 변하지 않는다.
        bs = BalancedBatchSampler(pools, batch_size, tuple(ft.balanced),
                                  seed=int(cfg.get('seed', 0)))
        logger.info("APO balanced sampler: "
                    + " · ".join(f"{n} {len(p)}->{q}" for n, p, q in zip(names, pools, bs.per))
                    + f" · 1 에폭 {len(bs)} 배치")
        return torch.utils.data.DataLoader(
            dataset, num_workers=cfg.train.num_workers, batch_sampler=bs,
            pin_memory=True, persistent_workers=cfg.train.num_workers > 0)

    num_workers = cfg.train.num_workers
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=True,
        drop_last=False,
        # 학습 루프가 epoch 마다 이터레이터를 새로 만들기 때문에, 이 옵션이 없으면
        # 워커를 매 epoch fork 한다(lift 는 127 스텝마다). fork 는 부모 프로세스를
        # 통째로 복제하므로 횟수를 줄이는 것 자체가 이득이다.
        persistent_workers=num_workers > 0,
    )
    return dataloader

