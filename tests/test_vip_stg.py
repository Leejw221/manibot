"""공유 백본(VIP) DP + STG 헤드 — 라벨·풀·배치 구성·손실·그래디언트 경로 검증.

기대값은 희민 self-improving-gym 원본(diffusion_policy_stg.py · joint_stg_dataset.py)과 설정에서 정한 의도다.
실데이터(data/square_ph50_zarr)·VIP 가중치(data/vip/model.pt)가 없으면 그 테스트만 건너뛴다.
실행 (manibot 루트에서):
    CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/manibot/bin/python -m pytest tests/test_vip_stg.py
"""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from manibot.datasets.joint_stg import (
    sirius_stg_weights,
    JointBatchSampler,
    JointStgDataset,
    chunk_rates,
    intv_robot_pool,
    linear_weights,
    robot_episode_labels,
    round_pools,
    sirius_weights,
    stg_pool,
    stg_val_episodes,
    steps_to_go,
    uniform_weights,
)
from manibot.policies.vip_stg import batch_shares

REPO = Path(__file__).resolve().parents[1]
CFG_DIR = str(REPO / "src" / "manibot" / "configs")
PH50 = REPO / "data" / "square_ph50_zarr"
VIP = REPO / "data" / "vip" / "model.pt"
EDI = {"from": np.array([0, 3]), "to": np.array([3, 7])}


def test_steps_to_go_counts_down_to_zero_per_episode():
    assert steps_to_go(EDI).tolist() == [2, 1, 0, 3, 2, 1, 0]


def test_stg_pool_drops_only_val_episodes():
    val = stg_val_episodes(50, 0.2, 0)
    assert len(val) == 10 and val == stg_val_episodes(50, 0.2, 0)
    assert stg_pool(EDI, {1}).tolist() == [0, 1, 2]
    assert stg_val_episodes(50, 0.0, 0) == set()


def test_batch_sampler_composition():
    bc, stg, n = np.arange(0, 20), np.arange(5, 15), 30
    s = JointBatchSampler(bc, stg, n, bc_batch=4, stg_batch=3, seed=0)
    batches = list(s)
    assert len(batches) == len(s) == 5
    bc_part = [i for b in batches for i in b[:4]]
    assert sorted(bc_part) == bc.tolist()                     # 한 epoch 안에서 BC 는 겹침 없이 전부
    assert all(n + 5 <= i < n + 15 for b in batches for i in b[4:])   # STG 는 풀 + N
    assert list(s) != batches                                 # epoch 마다 다시 섞는다


class _Fake(torch.utils.data.Dataset):
    num_frames, num_episodes = 7, 2

    def __len__(self):
        return 7

    def __getitem__(self, i):
        return {"x": torch.tensor(i)}


def test_joint_dataset_roles_and_labels():
    ds = JointStgDataset(_Fake(), stg_idx=[0, 1, 2], labels=steps_to_go(EDI), num_bins=3)
    a, b, c = ds[1], ds[7 + 1], ds[7 + 4]
    assert a["bc_mask"] and not a["stg_mask"]
    assert not b["bc_mask"] and b["stg_mask"] and int(b["stg_label"]) == 1
    assert not c["stg_mask"]                                  # 풀 밖 프레임은 STG 역할이어도 손실에 안 들어간다
    assert int(ds[7 + 3]["stg_label"]) == 2                   # 라벨 3 -> num_bins-1 로 자른다
    assert len(ds) == 14


DELTA = np.arange(-1, 15)          # 행동 창 t-1..t+14 (create_dataset 의 LeRobot 규약)


def test_chunk_rates_with_perfect_stg():
    # STG 가 정확하면(d = 남은 스텝) 창이 에피소드 안에선 1, 끝 구간은 (R+1)/16 (결정 4), 첫 샘플은 t-1 패딩으로 15/16
    edi = {"from": np.array([0]), "to": np.array([40])}
    d = steps_to_go(edi).astype(float)
    two = chunk_rates(d, edi, DELTA, "two", 0.9)
    R = 39 - np.arange(40)
    assert two[0] == pytest.approx(15 / 16)
    assert np.allclose(two[1:25], 1.0)                        # R >= 15
    assert np.allclose(two[R <= 14], (R[R <= 14] + 1) / 16)
    assert np.allclose(chunk_rates(d, edi, DELTA, "disc", 1.0), two)   # gamma = 1 이면 두 방식이 같다


def test_chunk_rates_real_pad_divides_by_real_steps():
    # pad=real (12-02 사용자): STG 가 정확하면 끝 구간·첫 샘플도 1 — 패딩 칸을 분모에서 뺀다
    edi = {"from": np.array([0, 40]), "to": np.array([40, 70])}
    d = steps_to_go(edi).astype(float)
    assert np.allclose(chunk_rates(d, edi, DELTA, "two", 0.9, "real"), 1.0)
    assert np.allclose(chunk_rates(d, edi, DELTA, "disc", 0.9, "real"), 1.0)
    # 실제 칸 8 개(끝에서 8 번째 샘플)에서 d 가 4 만 줄면 4/8 — fixed 는 4/16
    d2 = d.copy()
    t = 32                                                    # 창 = 관측 31..39 가 실제(8 칸), 40.. 은 다음 에피소드라 패딩
    d2[32:40] = d[31] - np.minimum(np.arange(1, 9), 4)        # 31->35 까지 4 감소 후 정지
    assert chunk_rates(d2, edi, DELTA, "two", 0.9, "real")[t] == pytest.approx(4 / 8)
    assert chunk_rates(d2, edi, DELTA, "two", 0.9, "fixed")[t] == pytest.approx(4 / 16)
    with pytest.raises(ValueError):
        chunk_rates(d, edi, DELTA, "two", 0.9, "both")


def test_chunk_rates_discount_weights_each_step():
    # 창 안 k 번째 행동에서만 d 가 3 떨어지면 two = 3/16, disc = 0.9^k * 3 / sum 0.9^j
    edi = {"from": np.array([0]), "to": np.array([60])}
    d = np.where(np.arange(60) <= 25, 50.0, 47.0)             # 프레임 25 -> 26 행동에서 3 감소
    t = 20                                                    # 창 첫 행동 = 프레임 19 -> k = 25 - 19 = 6
    g = 0.9 ** np.arange(16)
    assert chunk_rates(d, edi, DELTA, "two", 0.9)[t] == pytest.approx(3 / 16)
    assert chunk_rates(d, edi, DELTA, "disc", 0.9)[t] == pytest.approx(g[6] * 3 / g.sum())
    # 에피소드 경계를 넘어 다음 에피소드의 d 를 읽지 않는다
    edi2 = {"from": np.array([0, 30]), "to": np.array([30, 60])}
    assert chunk_rates(d, edi2, DELTA, "two", 0.9)[29] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        chunk_rates(d, edi, DELTA, "both", 0.9)


def test_round_pools_rules():
    # 시연 1 · 개입 에피소드(robot 3 -> 개입 3) · 무개입 robot 1
    edi = {"from": np.array([0, 4, 10]), "to": np.array([4, 10, 14])}
    mode = np.array([0] * 4 + [0, 0, 0, 1, 1, 1] + [0] * 4)
    keep, floor = round_pools(edi, mode, n_demo=1)
    assert keep.tolist() == [1] * 4 + [0, 0, 0, 1, 1, 1] + [1] * 4
    assert floor.tolist() == [1] * 4 + [0, 0, 0, 1, 1, 1] + [0] * 4
    with pytest.raises(ValueError):                           # 개입 뒤 robot 복귀 (결정 6: 멈춘다)
        round_pools(edi, np.array([0] * 4 + [0, 1, 1, 0, 1, 1] + [0] * 4), n_demo=1)
    with pytest.raises(ValueError):                           # 시연 수를 잘못 주면 개입 에피소드가 시연이 된다
        round_pools(edi, mode, n_demo=2)
    with pytest.raises(ValueError):                           # 개입 직전 라벨(2) 등 규칙 없는 라벨
        round_pools(edi, np.where(np.arange(14) == 6, 2, mode), n_demo=1)


def test_robot_episode_labels_only_touch_episodes_without_intervention():
    # 시연 1(4) · 개입 판(6) · 무개입 판(5, 가운데 정체 — 예측은 화면대로 평평)
    edi = {"from": np.array([0, 4, 10]), "to": np.array([4, 10, 15])}
    mode = np.array([0] * 4 + [0, 0, 0, 1, 1, 1] + [0] * 5)
    actual = steps_to_go(edi)                                  # 무개입 판 = 4 3 2 1 0
    d = np.array([9.0] * 10 + [2.2, 1.6, 1.6, 1.4, 0.2])
    pred = robot_episode_labels(actual, d, edi, mode, 1, "pred")
    low = robot_episode_labels(actual, d, edi, mode, 1, "min")
    assert pred[:10].tolist() == actual[:10].tolist() and low[:10].tolist() == actual[:10].tolist()
    assert pred[10:].tolist() == [2, 2, 2, 1, 0]
    assert low[10:].tolist() == [2, 2, 2, 1, 0]                # 실제 4 3 2 1 0 과 예측 중 작은 값
    fast = robot_episode_labels(actual, np.r_[d[:10], [6.0, 5.0, 4.0, 3.0, 1.0]], edi, mode, 1, "min")
    assert fast[10:].tolist() == [4, 3, 2, 1, 0]               # 헤드 예상보다 빨리 끝난 판은 실제가 남는다
    assert robot_episode_labels(actual, d, edi, mode, 1, "actual") is actual
    with pytest.raises(ValueError):
        robot_episode_labels(actual, d, edi, mode, 1, "smooth")


def test_intv_robot_pool_majority():
    # 시연 4 · 개입 에피소드(robot 40 -> 개입 20, 개입 시점 o = 40) · 무개입 robot 4. 창 t-1..t+14, 개입 직전 15 = preintv.
    # 손 계산: preintv 칸 수 = t<=o-15 이면 t-o+30, 아니면 o-t+1 · 과반(동률은 preintv 아님)
    #   t 0..18 (o-22 까지) robot 과반 -> 더함 · t 19..32 (o-21..o-8) preintv 과반 -> 버림 · t 33..39 (o-7..o-1) 개입 과반
    edi = {"from": np.array([0, 4, 64]), "to": np.array([4, 64, 68])}
    mode = np.array([0] * 4 + [0] * 40 + [1] * 20 + [0] * 4)
    add, add_intv = intv_robot_pool(edi, mode, n_demo=1, delta=np.arange(-1, 15))
    local = np.arange(60)
    assert add[4:64].tolist() == ((local <= 18) | ((local >= 33) & (local < 40))).tolist()
    assert add_intv[4:64].tolist() == ((local >= 33) & (local < 40)).tolist()
    assert not add[:4].any() and not add[64:].any()           # 시연·무개입 에피소드는 round_pools 몫
    keep, _ = round_pools(edi, mode, n_demo=1)
    assert not (add & keep).any()                             # 개입 시점 이후는 이미 풀에 있다 — 겹치지 않는다


def test_batch_shares_floor_without_renormalizing():
    share, info = batch_shares(torch.tensor([2.0, 1.0, 0.5, -1.0]), torch.tensor([True, False, True, False]))
    # v = [2, 1, 0.5, 0] / 3.5 -> 시연·개입 몫 하한 1/4, robot 음수 -> 0, 다시 나누지 않는다
    assert share.tolist() == pytest.approx([2 / 3.5, 1 / 3.5, 0.25, 0.0])
    assert info["share_sum"] == pytest.approx(2 / 3.5 + 1 / 3.5 + 0.25)
    assert info["floor_hit"] == pytest.approx(0.5)
    s, _ = batch_shares(torch.full((8,), 0.7), torch.ones(8, dtype=torch.bool))
    assert torch.allclose(s, torch.full((8,), 1 / 8))          # 모두 같으면 가중 없는 평균과 같다


def test_batch_shares_equal_user_rule_when_mean_rate_is_one():
    # 배치 평균 진척률이 1 이면(합 = B) 몫 x B 가 사용자 규칙 그대로: 시연·개입 max(1, Δ) · robot Δ (10-22)
    rate = torch.tensor([2.5, 0.5, 0.6, 0.4])                 # 합 4 = B
    floor = torch.tensor([True, True, False, False])
    share, _ = batch_shares(rate, floor)
    assert (share * 4).tolist() == pytest.approx([2.5, 1.0, 0.6, 0.4])


def test_linear_weights_rule():
    # 시연 1 고정(Δ 무관) · 개입 max(1,Δ) · robot max(0,Δ) · 제외 0 (사용자 10-22)
    rate = np.array([0.4, 2.5, 0.4, 2.5, -0.7, 0.6, -0.3, 3.0])
    kind = np.array([0, 0, 1, 1, 1, 2, 2, -1])
    assert linear_weights(rate, kind).tolist() == pytest.approx([1, 1, 1, 2.5, 1, 0.6, 0, 0])


def test_sirius_weights_rule():
    # w = P*/P: 시연 1 · 개입 0.5/P(intv) · robot (0.5 - P(demo))/P(robot) · preintv 0 (논문 §IV-D) · 제외 0 (사용자 10-24)
    kind = np.array([-1, 0, 0, 0, 1, 2, 2, 2, 2, 2])          # 풀 9 = 시연 3 · 개입 1 · robot 5
    assert sirius_weights(kind).tolist() == pytest.approx([0, 1, 1, 1, 4.5, 0.3, 0.3, 0.3, 0.3, 0.3])
    # 시연이 풀의 절반을 넘으면 robot 몫이 음수 -> 0 (R1 풀의 실제 상황)
    assert sirius_weights(np.array([0, 0, 0, 1, 2])).tolist() == pytest.approx([1, 1, 1, 2.5, 0])


def test_sirius_stg_weights_rule():
    """결정 26 손 계산: 시연 3 · 개입 1 · robot 4 -> P = 0.375 · 0.125 · 0.5 -> 시연 1 · 개입 4 · w_robot (0.5-0.375)/0.5 = 0.25.
    robot Δ [2, 0, -1, 1] -> s [2, 0, 0, 1] · mean 0.75 -> [2/3, 0, 0, 1/3] (합 1 = 0.25 x 4, SIRIUS 와 같은 robot 몫). 제외는 0."""
    kind = np.array([0, 0, 0, 1, 2, 2, 2, 2, -1])
    rate = np.array([0.5, 1.0, 3.0, -2.0, 2.0, 0.0, -1.0, 1.0, 5.0])
    w = sirius_stg_weights(rate, kind)
    np.testing.assert_allclose(w, [1, 1, 1, 4, 2 / 3, 0, 0, 1 / 3, 0])
    assert np.isclose(w[kind == 2].sum(), sirius_weights(kind)[kind == 2].sum())
    np.testing.assert_allclose(sirius_stg_weights(np.zeros(9), kind)[kind == 2], 0.0)       # s 가 모두 0 -> robot 0
    k1 = np.array([0, 0, 0, 0, 1, 2, 2, 2])                                                    # P(demo) 0.5 -> robot 몫 0 (R1 처럼)
    np.testing.assert_allclose(sirius_stg_weights(np.ones(8), k1), sirius_weights(k1))


def test_uniform_weights_rule():
    # 비가중 비교군(12-08): 풀(sirius 와 같은 kind)은 모두 1, 제외만 0 — 클래스 비율은 데이터 그대로
    kind = np.array([-1, 0, 0, 0, 1, 2, 2, 2, 2, 2])
    assert uniform_weights(kind).tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def test_joint_dataset_carries_round_rate():
    rate, floor = np.linspace(0, 1, 7), np.arange(7) % 2 == 0
    ds = JointStgDataset(_Fake(), stg_idx=[0, 1], labels=steps_to_go(EDI), num_bins=8, bc_rate=rate, bc_floor=floor)
    item = ds[3]
    assert float(item["bc_rate"]) == pytest.approx(0.5) and not bool(item["bc_floor"])
    assert "bc_rate" not in JointStgDataset(_Fake(), [0], steps_to_go(EDI), 8)[3]   # base 는 그대로
    with pytest.raises(ValueError):
        JointStgDataset(_Fake(), [0], steps_to_go(EDI), 8, bc_rate=np.full(7, np.nan), bc_floor=floor)


def test_normalize_then_resize_equals_resize_then_normalize():
    x = torch.rand(2, 3, 76, 76)
    m, s = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    up = lambda t: F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)  # noqa: E731
    assert torch.allclose(up((x - m) / s), (up(x) - m) / s, atol=1e-5)


@pytest.fixture(scope="module")
def built():
    if not (PH50 / "config.json").exists():
        pytest.skip("data/square_ph50_zarr 없음")
    from manibot.policies.vip_stg import make_vip_stg_policy
    from manibot.utils.dataset_utils import create_dataset_stats
    from manibot.utils.task_utils import derive_task_meta
    with initialize_config_dir(version_base="1.3", config_dir=CFG_DIR):
        cfg = compose("default_policy", overrides=[
            "task=square_ph50", "policy=diffusion_vip_stg", f"base_dir={REPO}", "device=cpu",
            "policy.vip_stg.weight=0.5", f"task.dataset_root={PH50}"])
    meta, stats = create_dataset_stats(cfg)
    derive_task_meta(cfg.task, meta)
    policy, pre, post = make_vip_stg_policy(cfg, meta, stats)
    return cfg, policy


def _batch(policy, n_bc, n_stg):
    torch.manual_seed(0)
    b = n_bc + n_stg
    batch = {k: torch.randn(b, 2, 3, 84, 84) for k in policy.config.image_features}
    batch["observation.state"] = torch.randn(b, 2, 9)
    batch["action"] = torch.randn(b, 16, 7).clamp(-1, 1)
    batch["action_is_pad"] = torch.zeros(b, 16, dtype=torch.bool)
    batch["bc_mask"] = torch.tensor([True] * n_bc + [False] * n_stg)
    batch["stg_mask"] = ~batch["bc_mask"]
    batch["stg_label"] = torch.tensor([0] * n_bc + list(range(5, 5 + n_stg)))
    return batch


def test_encoder_freeze_bn_and_optimizer_groups(built):
    cfg, policy = built
    conv = policy.diffusion.rgb_encoder.convnet
    frozen = {n.split(".")[0] for n, p in conv.named_parameters() if not p.requires_grad}
    trainable = {n.split(".")[0] for n, p in conv.named_parameters() if p.requires_grad}
    assert frozen == {"conv1", "bn1", "layer1", "layer2"} and trainable == {"layer3", "layer4", "fc"}
    policy.train()
    assert all(not m.training for m in conv.modules() if isinstance(m, torch.nn.BatchNorm2d))
    opt = policy.get_optimizer()
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs[1] == pytest.approx(lrs[0] * 0.1)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(p) not in in_opt for p in conv.parameters() if not p.requires_grad)
    assert {id(p) for p in policy.parameters() if p.requires_grad} == in_opt
    # 헤드(11-25, 희민 e180fad) = MLP 256-256, 입력은 프레임마다 카메라 특징만 = 카메라 2 x 1024 x 관측 2
    head = policy.diffusion.stg_head
    assert head[0].in_features == 2 * 1024 * 2 and [m.out_features for m in head if hasattr(m, "out_features")] == [256, 256, 512]
    assert head[-1].bias is None


def test_joint_loss_routes_rows_and_gradients(built):
    cfg, policy = built
    policy.train()
    policy.stg_weight = 0.5
    batch = _batch(policy, 2, 2)
    torch.manual_seed(1)
    loss, out = policy(batch)
    assert float(loss) == pytest.approx(out["bc_loss"] + 0.5 * out["stg_loss"], rel=1e-5)
    # STG 손실은 STG 행만으로 계산된다 — 헤드 출력과 라벨로 다시 계산해 맞춘다
    policy.eval()
    with torch.no_grad():
        sb = policy._stack_images(batch)
        gc = policy.diffusion._prepare_global_conditioning(sb)
        ce = F.cross_entropy(policy._stg_logits(gc[2:]), batch["stg_label"][2:])
        p = policy.stg_distribution(batch)
    assert p.shape == (4, 512) and torch.allclose(p.sum(-1), torch.ones(4))
    assert float(ce) > 0
    policy.train()
    policy.zero_grad()
    loss, _ = policy(batch)
    loss.backward()
    conv = policy.diffusion.rgb_encoder.convnet
    assert conv.layer1[0].conv1.weight.grad is None and conv.layer3[0].conv1.weight.grad is not None
    assert policy.diffusion.stg_head[-1].weight.grad.abs().sum() > 0
    # stg_weight = 0 이면 STG 헤드에 그래디언트가 안 간다 (warmup 시작)
    policy.zero_grad()
    policy.stg_weight = 0.0
    loss, _ = policy(batch)
    loss.backward()
    g = policy.diffusion.stg_head[-1].weight.grad
    assert g is None or float(g.abs().sum()) == 0.0


def test_round_loss_reduces_to_unweighted_when_shares_are_uniform(built):
    # 진척률이 모두 같고 전부 하한 대상이면 몫 = 1/B — 가중 경로의 손실이 기존 경로와 같아야 한다(같은 노이즈)
    cfg, policy = built
    policy.train()
    policy.stg_weight = 0.5
    batch = _batch(policy, 3, 2)
    torch.manual_seed(1)
    base_loss, base_out = policy(batch)
    batch["bc_rate"] = torch.full((5,), 0.3)
    batch["bc_floor"] = torch.ones(5, dtype=torch.bool)
    torch.manual_seed(1)
    loss, out = policy(batch)
    assert float(loss) == pytest.approx(float(base_loss), rel=1e-5)
    assert out["share_sum"] == pytest.approx(1.0) and "share_sum" not in base_out
    # robot 하나(floor=False)의 진척률이 0 이면 그 샘플은 손실에 안 들어간다
    batch["bc_rate"] = torch.tensor([1.0, 1.0, 0.0, 0.3, 0.3])
    batch["bc_floor"] = torch.tensor([True, True, False, True, True])
    torch.manual_seed(1)
    _, out = policy(batch)
    assert out["share_sum"] == pytest.approx(1.0) and out["floor_hit"] == 0.0


def test_linear_weighting_loss_is_batch_mean_of_weighted_samples(built):
    # weighting=linear: BC 손실 = (1/B) Σ w_i l_i — 가중이 모두 1 이면 기존 경로와 같고, 배치 합으로 나누지 않는다
    cfg, policy = built
    policy.train()
    policy.stg_weight = 0.5
    batch = _batch(policy, 3, 2)
    torch.manual_seed(1)
    base_loss, _ = policy(batch)
    batch["bc_weight"] = torch.ones(5)
    torch.manual_seed(1)
    loss, out = policy(batch)
    assert float(loss) == pytest.approx(float(base_loss), rel=1e-5)
    assert out["w_mean"] == pytest.approx(1.0)
    # 샘플별 손실을 따로 구해 손으로 (1/3)(2·l0 + 0·l1 + 1·l2) 와 맞춘다 (같은 시드 = 같은 노이즈·timestep)
    batch["bc_weight"] = torch.tensor([2.0, 0.0, 1.0, 9.0, 9.0])     # STG 행(뒤 2개)의 값은 쓰이지 않아야 한다
    torch.manual_seed(1)
    _, out = policy(batch)
    torch.manual_seed(1)
    sb = policy._stack_images(batch)
    gc = policy.diffusion._prepare_global_conditioning(sb)
    bc = batch["bc_mask"]
    per = policy.diffusion.bc_loss(gc[bc], sb["action"][bc], sb["action_is_pad"][bc], per_sample=True)
    assert out["bc_loss"] == pytest.approx(float((2 * per[0] + 0 * per[1] + 1 * per[2]) / 3), rel=1e-5)
    assert out["w_mean"] == pytest.approx(1.0) and out["w_max_share"] == pytest.approx(2 / 3)


def test_vip_weights_load_exactly(built):
    if not VIP.exists():
        pytest.skip("data/vip/model.pt 없음")
    cfg, policy = built
    enc = policy.diffusion.rgb_encoder
    enc.load_vip(VIP)
    ref = torch.load(VIP, map_location="cpu", weights_only=False)["vip"]
    assert torch.equal(enc.convnet.layer4[2].conv3.weight, ref["module.convnet.layer4.2.conv3.weight"])
    assert torch.equal(enc.convnet.fc.weight, ref["module.convnet.fc.weight"])


def test_grad_checkpoint_gives_same_features_and_grads(built):
    cfg, policy = built
    enc = policy.diffusion.rgb_encoder
    enc.train()
    x = torch.randn(2, 3, 84, 84)
    outs = []
    for flag in (False, True):
        enc.grad_checkpoint = flag
        enc.zero_grad()
        torch.manual_seed(3)                                   # 같은 랜덤 크롭
        f = enc(x, 0)
        f.square().mean().backward()
        outs.append((f.detach(), enc.convnet.layer3[0].conv1.weight.grad.clone()))
    enc.grad_checkpoint = False
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-5)
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-5)


def test_stg_head_image_only_slice_and_legacy_keys():
    """image_only 헤드는 프레임마다 state 9 를 뺀 카메라 구간만 읽고, 키가 없는 예전 설정은 예전 선형 헤드다 (11-25)."""
    if not (PH50 / "config.json").exists():
        pytest.skip("data/square_ph50_zarr 없음")
    from manibot.policies.vip_stg import make_vip_stg_policy
    from manibot.utils.dataset_utils import create_dataset_stats
    from manibot.utils.task_utils import derive_task_meta

    def build(extra):
        with initialize_config_dir(version_base="1.3", config_dir=CFG_DIR):
            cfg = compose("default_policy", overrides=[
                "task=square_ph50", "policy=diffusion_vip_stg", f"base_dir={REPO}", "device=cpu",
                "policy.vip_stg.weight=0.5", f"task.dataset_root={PH50}"] + extra)
        meta, stats = create_dataset_stats(cfg)
        derive_task_meta(cfg.task, meta)
        return make_vip_stg_policy(cfg, meta, stats)[0]

    new = build([])
    gc = torch.arange(2 * 2 * (9 + 2048), dtype=torch.float32).reshape(2, -1)
    assert torch.equal(new.diffusion.stg_input(gc), gc.reshape(2, 2, 9 + 2048)[..., 9:].flatten(1))
    grip = build(["policy.vip_stg.head_state_dims=[7,8]"])          # 12-02: 이미지 + 그리퍼(state 7·8)
    assert torch.equal(grip.diffusion.stg_input(gc),
                       torch.cat([gc.reshape(2, 2, 9 + 2048)[..., 7:9], gc.reshape(2, 2, 9 + 2048)[..., 9:]], -1).flatten(1))
    assert grip.diffusion.stg_head[0].in_features == (2 + 2048) * 2
    gv = build(["policy.vip_stg.head_state_dims=[7,8]", "policy.vip_stg.head_state_delta_dims=[0,1,2]"])   # 12-02: + 손끝 위치 변화
    x = gc.reshape(2, 2, 9 + 2048)
    want = torch.cat([torch.cat([x[..., 7:9], x[..., 9:]], -1).flatten(1), (x[:, 1, 0:3] - x[:, 0, 0:3])], -1)
    assert torch.equal(gv.diffusion.stg_input(gc), want)
    assert gv.diffusion.stg_head[0].in_features == (2 + 2048) * 2 + 3
    old = build(["~policy.vip_stg.head_hidden", "~policy.vip_stg.image_only"])
    head = old.diffusion.stg_head
    assert isinstance(head, torch.nn.Linear) and head.in_features == (9 + 2048) * 2 and head.bias is None


def test_resnet18_encoder_is_base_dp_plus_stg_head():
    """encoder=resnet18 (11-26 결정 25): 인코더·UNet 이 policy=diffusion 과 이름·모양까지 같고, 다른 것은 STG 헤드뿐이다.
    헤드 입력 = 카메라 2 x spatial softmax 64 x 관측 2. 두 손실 모두 인코더로 그래디언트가 가고, 행동 생성도 돈다."""
    if not (PH50 / "config.json").exists():
        pytest.skip("data/square_ph50_zarr 없음")
    from manibot.policies.factory import make_policy
    from manibot.utils.dataset_utils import create_dataset_stats
    from manibot.utils.task_utils import derive_task_meta

    def build(policy_name, extra=()):
        with initialize_config_dir(version_base="1.3", config_dir=CFG_DIR):
            cfg = compose("default_policy", overrides=[
                "task=square_ph50", f"policy={policy_name}", f"base_dir={REPO}", "device=cpu",
                f"task.dataset_root={PH50}", *extra])
        meta, stats = create_dataset_stats(cfg)
        derive_task_meta(cfg.task, meta)
        return cfg, make_policy(cfg, meta, stats)[0]

    cfg, stg = build("diffusion_r18_stg", ["policy.vip_stg.weight=0.5"])
    _, dp = build("diffusion")
    vs = cfg.policy.vip_stg
    assert cfg.policy.name == "diffusion_vip_stg" and vs.encoder == "resnet18" and vs.encoder_lr_scale == 1.0
    assert list(vs.head_hidden) == [256, 256] and vs.image_only
    shapes = lambda m: {n: tuple(p.shape) for n, p in m.named_parameters()}  # noqa: E731
    assert shapes(stg.diffusion.rgb_encoder) == shapes(dp.diffusion.rgb_encoder)
    assert shapes(stg.diffusion.unet) == shapes(dp.diffusion.unet)
    extra = set(shapes(stg.diffusion)) - set(shapes(dp.diffusion))
    assert extra and all(n.startswith("stg_head.") for n in extra) and set(shapes(dp.diffusion)) <= set(shapes(stg.diffusion))
    assert stg.diffusion.stg_head[0].in_features == 2 * 64 * 2
    lrs = [g["lr"] for g in stg.get_optimizer().param_groups]
    assert lrs[0] == lrs[1] == cfg.optimizer_lr

    stg.train()
    stg.stg_weight = 0.5
    batch = _batch(stg, 3, 3)
    sb = stg._stack_images(batch)
    gc = stg.diffusion._prepare_global_conditioning(sb)
    assert gc.shape == (6, 2 * (9 + 2 * 64))
    bc, mask = sb["bc_mask"], sb["stg_mask"]
    l_bc = stg.diffusion.bc_loss(gc[bc], sb["action"][bc], sb["action_is_pad"][bc])
    l_stg = F.cross_entropy(stg._stg_logits(gc[mask]), sb["stg_label"][mask].long())
    params = list(stg.diffusion.rgb_encoder.parameters())
    for loss in (l_bc, l_stg):
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        assert sum(float(x.abs().sum()) for x in g if x is not None) > 0
    loss, info = stg(batch)
    assert torch.isfinite(loss) and info["stg_weight"] == 0.5
    stg.eval()
    with torch.no_grad():
        acts = stg.diffusion.generate_actions(sb)
    assert acts.shape == (6, 8, 7)


def test_head_only_keeps_dp_policy_and_trains_head(tmp_path):
    """결정 29 (11-27): 일반 DP 체크포인트를 싣고(학습 가중치 다음 EMA) 정책을 고정한 채 헤드만 학습한다.
    정책(인코더 · UNet · 버퍼)은 DP EMA 와 비트 단위로 같고, 헤드 스텝 뒤에도 그대로이며, 헤드만 바뀐다.
    정책 쪽에는 기울기가 아예 생기지 않는다(None)."""
    if not (PH50 / "config.json").exists():
        pytest.skip("data/square_ph50_zarr 없음")
    from manibot.policies.factory import make_policy
    from manibot.scripts.train_vip_stg import head_only_step, load_dp_into
    from manibot.utils.dataset_utils import create_dataset_stats
    from manibot.utils.task_utils import derive_task_meta

    def build(policy_name):
        with initialize_config_dir(version_base="1.3", config_dir=CFG_DIR):
            cfg = compose("default_policy", overrides=[
                "task=square_ph50", f"policy={policy_name}", f"base_dir={REPO}", "device=cpu",
                f"task.dataset_root={PH50}"])
        meta, stats = create_dataset_stats(cfg)
        derive_task_meta(cfg.task, meta)
        return make_policy(cfg, meta, stats)[0]

    torch.manual_seed(1)
    dp, stg = build("diffusion"), build("diffusion_r18_stg")
    dp.save_pretrained(tmp_path)
    shadow = [p.detach() + 0.01 * torch.randn_like(p) for p in dp.parameters()]   # EMA 가 학습 가중치와 다르게
    torch.save({"ema": {"shadow_params": shadow}}, tmp_path / "training_state.pt")

    load_dp_into(stg, tmp_path, "cpu")
    head = {id(p) for p in stg.diffusion.stg_head.parameters()}
    body = [p for p in stg.parameters() if id(p) not in head]
    assert len(body) == len(shadow) and all(torch.equal(p, s) for p, s in zip(body, shadow))
    dp_buffers = dict(dp.named_buffers())
    assert all(torch.equal(v, dp_buffers[k]) for k, v in stg.named_buffers() if k in dp_buffers)

    for p in stg.parameters():
        p.requires_grad_(False)
    for p in stg.diffusion.stg_head.parameters():
        p.requires_grad_(True)
    stg.eval()
    frozen = {k: v.clone() for k, v in stg.state_dict().items() if ".stg_head." not in k}
    head0 = [p.clone() for p in stg.diffusion.stg_head.parameters()]
    opt = torch.optim.AdamW(list(stg.diffusion.stg_head.parameters()), lr=1e-3)
    batch = _batch(stg, 0, 4)
    for _ in range(2):
        loss, gn = head_only_step(stg, batch, opt)
        assert np.isfinite(loss) and np.isfinite(gn)
    assert all(torch.equal(v, frozen[k]) for k, v in stg.state_dict().items() if ".stg_head." not in k)
    assert all(p.grad is None for p in body)
    assert any(not torch.equal(a, b) for a, b in zip(head0, stg.diffusion.stg_head.parameters()))

    # 라운드 정책 체크포인트(헤드 키 포함, EMA 도 헤드까지)에서도 같은 방식으로 정책 몫만 싣는다
    rnd = tmp_path / "round"
    stg.save_pretrained(rnd)
    rshadow = [p.detach() + 0.01 * torch.randn_like(p) for p in stg.parameters()]
    torch.save({"ema": {"shadow_params": rshadow}}, rnd / "training_state.pt")
    other = build("diffusion_r18_stg")
    load_dp_into(other, rnd, "cpu")
    obody = [p for p in other.parameters() if id(p) not in {id(q) for q in other.diffusion.stg_head.parameters()}]
    assert all(torch.equal(p, s) for p, s in zip(obody, rshadow[:len(obody)]))
