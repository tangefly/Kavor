"""MoE expert offload (P0/P1) CPU-runnable tests.

GPU Triton kernels share the same slot_map contract and are covered by the
existing GPU MoE tests when CUDA + Triton are available; here we verify the
host store layout, cache/LRU wave logic and the pure-torch fallback end to end.
"""

import argparse
import json
from types import SimpleNamespace

import pytest
import torch

from kavor.engine.expert_store import (
    ExpertCache,
    ExpertStore,
    adaptive_update_experts,
    load_expert_profile,
    plan_expert_offload,
    save_expert_profile,
    setup_expert_offload,
)
from kavor.kernels.moe import fused_moe_offload, torch_fused_moe
from kavor.kernels.mxfp4_moe import mxfp4_fused_moe_offload, torch_mxfp4_moe


def _fp8_case(E=6, topk=3, H=128, L=128, T=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, topk), generator=g, dtype=torch.int32)
    weights = torch.softmax(torch.randn(T, topk, generator=g), dim=-1)
    gate_up = (torch.randn(E, 2 * L, H, generator=g) * 0.02).to(
        torch.float8_e4m3fn)
    down = (torch.randn(E, H, L, generator=g) * 0.02).to(torch.float8_e4m3fn)
    gate_up_scale = (
        torch.rand(E, 2 * L // 128, H // 128, generator=g) * 0.05 + 0.01)
    down_scale = (
        torch.rand(E, H // 128, L // 128, generator=g) * 0.05 + 0.01)
    comps = [
        ("gate_up_proj", (2 * L, H), torch.float8_e4m3fn),
        ("gate_up_scale_inv", (2 * L // 128, H // 128), torch.float32),
        ("down_proj", (H, L), torch.float8_e4m3fn),
        ("down_scale_inv", (H // 128, L // 128), torch.float32),
    ]
    store = ExpertStore(E, comps, pin_memory=False, label="fp8_test")
    for e in range(E):
        store.load_component(e, "gate_up_proj", gate_up[e])
        store.load_component(e, "gate_up_scale_inv", gate_up_scale[e])
        store.load_component(e, "down_proj", down[e])
        store.load_component(e, "down_scale_inv", down_scale[e])
    full = (gate_up, gate_up_scale, down, down_scale)
    return x, ids, weights, store, full


def test_expert_store_layout_and_component_views():
    E, H, L = 4, 128, 128
    comps = [
        ("gate_up_proj", (2 * L, H), torch.float8_e4m3fn),
        ("gate_up_scale_inv", (2 * L // 128, H // 128), torch.float32),
        ("down_proj", (H, L), torch.float8_e4m3fn),
        ("down_scale_inv", (H // 128, L // 128), torch.float32),
    ]
    store = ExpertStore(E, comps, pin_memory=False, label="layout")
    assert store.expert_blob_bytes % 4096 == 0
    assert all(offset % 256 == 0 for offset in store._offsets.values())
    for e in range(E):
        for name, shape, dtype in comps:
            value = torch.randn(shape).to(dtype) if dtype != torch.float8_e4m3fn \
                else torch.randn(shape).to(torch.float8_e4m3fn)
            store.load_component(e, name, value)
            got = store.component_view(e, name)
            assert got.shape == shape and got.dtype == dtype
            if dtype == torch.float8_e4m3fn:
                assert torch.equal(got.view(torch.uint8), value.view(torch.uint8))
            else:
                assert torch.equal(got, value)


def test_expert_cache_lru_waves_and_mapping():
    E = 4
    store = ExpertStore(
        E, [("w", (4,), torch.float32)], pin_memory=False, label="cache")
    for e in range(E):
        store.load_component(e, "w", torch.full((4,), float(e)))

    cache = ExpertCache(store, 2, device="cpu", label="cache")
    assert cache.preload([0]) == 1
    ids = torch.tensor([[0, 1, 2], [1, 3, 3], [2, 2, 0]], dtype=torch.int32)
    host_ids = cache.sync_routing(ids)
    waves = cache.plan_waves(host_ids)
    # Counts: 0->2, 1->2, 2->3, 3->2; sorted by (count, id) -> [0,1,3,2].
    assert [w.experts for w in waves] == [[0, 1], [3, 2]]

    slot_map = cache.acquire_wave(waves[0])
    assert slot_map.tolist() == [0, 1, -1, -1]
    assert cache.slot_of_expert == [0, 1, -1, -1]
    slot_map = cache.acquire_wave(waves[1])
    assert slot_map.tolist() == [-1, -1, 1, 0]
    assert cache.slot_of_expert == [-1, -1, 1, 0]
    assert cache.stats.routes == 9
    assert cache.stats.hits == 2
    assert cache.stats.misses == 7
    assert cache.stats.expert_loads == 3
    assert cache.stats.evictions == 2
    # Slot tensor values follow the expert moved into each slot.
    for slot, expert in enumerate(cache.slot_expert):
        assert expert >= 0
        assert torch.equal(
            cache.slot_tensors["w"][slot],
            torch.full((4,), float(expert)),
        )


def test_expert_profile_loader(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"layers": [[2, 0], [1]]}), encoding="utf-8")
    assert load_expert_profile(str(path)) == [[2, 0], [1]]
    path.write_text(json.dumps({"layers": [["bad"]]}), encoding="utf-8")
    # A malformed layer entry must be rejected clearly.
    with pytest.raises(ValueError):
        load_expert_profile(str(path))


def test_fp8_offload_slot_map_and_waves_match_full_reference():
    x, ids, weights, store, full = _fp8_case(E=6, topk=3, T=5, seed=0)
    gate_up, gate_up_scale, down, down_scale = full
    ref = torch_fused_moe(
        x, ids, weights, gate_up, gate_up_scale, down, down_scale)
    cache = ExpertCache(store, 2, device="cpu", label="fp8")
    cache.preload([0])
    out = fused_moe_offload(cache, x, ids, weights)
    assert cache.stats.expert_loads > 0 and cache.stats.evictions > 0
    torch.testing.assert_close(out.float(), ref, rtol=1e-4, atol=1e-4)

    # Direct slot indirection with permuted slot contents.
    E = 3
    perm = [2, 0, 1]  # slot 0 holds expert 2, slot 1 expert 0, slot 2 expert 1
    slot_store = ExpertStore(
        E,
        [(name, spec.shape, spec.dtype) for name, spec in store.specs.items()],
        pin_memory=False,
    )
    for slot, expert in enumerate(perm):
        for name in ("gate_up_proj", "gate_up_scale_inv", "down_proj", "down_scale_inv"):
            slot_store.load_component(slot, name, store.component_view(expert, name))

    def stack(name):
        return torch.stack(
            [slot_store.component_view(e, name) for e in range(E)], dim=0)

    slot_map = torch.tensor([1, 2, 0], dtype=torch.int32)
    ids3 = ids.clamp_max(2)
    ref3 = torch_fused_moe(
        x, ids3, weights,
        gate_up[:3], gate_up_scale[:3], down[:3], down_scale[:3])
    out3 = torch_fused_moe(
        x, ids3, weights,
        stack("gate_up_proj"), stack("gate_up_scale_inv"),
        stack("down_proj"), stack("down_scale_inv"),
        slot_map, 3)
    torch.testing.assert_close(out3.float(), ref3, rtol=1e-5, atol=1e-5)


def test_partial_offload_resident_and_cache_waves():
    E, resident, cache_slots, total = 8, 3, 2, 5
    store = ExpertStore(
        E, [("w", (2,), torch.float32)], pin_memory=False,
        expert_ids=range(resident, E), label="partial")
    for e in range(resident, E):
        store.load_component(e, "w", torch.full((2,), float(e)))
    slot_tensors = {"w": torch.zeros(total, 2)}
    for e in range(resident):
        slot_tensors["w"][e].fill_(float(e))
    cache = ExpertCache(
        store, total, device="cpu", resident_experts=resident,
        slot_tensors=slot_tensors, label="partial")
    assert cache.slot_of_expert[:resident] == list(range(resident))
    assert cache.slot_of_expert[resident:] == [-1] * (E - resident)

    ids = torch.tensor([[0, 3, 4], [1, 5, 6], [2, 7, 3]], dtype=torch.int32)
    waves = cache.plan_waves(cache.sync_routing(ids))
    # Resident experts ride with the first offloaded chunk.
    assert [w.experts for w in waves] == [
        [0, 1, 2, 4, 5], [6, 7], [3]]

    slot_map = cache.acquire_wave(waves[0])
    assert slot_map.tolist() == [0, 1, 2, -1, 3, 4, -1, -1]
    assert cache.slot_tensors["w"][3].tolist() == [4.0, 4.0]
    slot_map = cache.acquire_wave(waves[1])
    assert slot_map.tolist() == [-1, -1, -1, -1, -1, -1, 3, 4]
    slot_map = cache.acquire_wave(waves[2])
    assert slot_map.tolist() == [-1, -1, -1, 3, -1, -1, -1, -1]
    assert cache.stats.routes == 9
    assert cache.stats.hits == 3
    assert cache.stats.misses == 6
    assert cache.stats.expert_loads == 5
    assert cache.stats.evictions == 3


def test_partial_fp8_offload_matches_full_reference():
    E, resident = 5, 3
    x, _, weights, full_store, full = _fp8_case(E=E, topk=3, T=3, seed=7)
    ids = torch.tensor([[0, 3, 4], [2, 4, 1], [3, 1, 0]], dtype=torch.int32)
    ref = torch_fused_moe(x, ids, weights, *full)
    comps = [(name, spec.shape, spec.dtype)
             for name, spec in full_store.specs.items()]
    store = ExpertStore(
        E, comps, pin_memory=False,
        expert_ids=range(resident, E), label="partial_fp8")
    slots = {
        name: torch.empty((E, *spec.shape), dtype=spec.dtype)
        for name, spec in store.specs.items()
    }
    for e in range(E):
        for name in store.specs:
            src = full_store.component_view(e, name)
            if e < resident:
                slots[name][e].copy_(src)
            else:
                store.load_component(e, name, src)
    cache = ExpertCache(
        store, E, device="cpu", resident_experts=resident,
        slot_tensors=slots, label="partial_fp8")
    out = fused_moe_offload(cache, x, ids, weights)
    assert cache.stats.expert_loads > 0
    torch.testing.assert_close(out.float(), ref, rtol=1e-4, atol=1e-4)


def test_mxfp4_offload_matches_full_reference():
    E, T, latent, inter = 5, 4, 64, 64
    g = torch.Generator().manual_seed(3)
    x = torch.randn(T, latent, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, 2), generator=g, dtype=torch.int32)
    weights = torch.softmax(torch.randn(T, 2, generator=g), dim=-1)
    w1 = torch.randint(0, 256, (E, inter, latent // 2), generator=g, dtype=torch.uint8)
    s1 = torch.randint(120, 135, (E, inter, latent // 32), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, latent, inter // 2), generator=g, dtype=torch.uint8)
    s2 = torch.randint(120, 135, (E, latent, inter // 32), generator=g, dtype=torch.uint8)
    clamp = 7.0
    ref = torch_mxfp4_moe(x, ids, weights, w1, s1, w2, s2, clamp)
    store = ExpertStore(
        E,
        [
            ("w1_weight", (inter, latent // 2), torch.uint8),
            ("w1_scale", (inter, latent // 32), torch.uint8),
            ("w2_weight", (latent, inter // 2), torch.uint8),
            ("w2_scale", (latent, inter // 32), torch.uint8),
        ],
        pin_memory=False,
        label="mxfp4",
    )
    for e in range(E):
        store.load_component(e, "w1_weight", w1[e])
        store.load_component(e, "w1_scale", s1[e])
        store.load_component(e, "w2_weight", w2[e])
        store.load_component(e, "w2_scale", s2[e])
    cache = ExpertCache(store, 2, device="cpu", label="mxfp4")
    out = mxfp4_fused_moe_offload(cache, x, ids, weights, clamp)
    assert cache.stats.expert_loads > 0 and cache.stats.evictions > 0
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def _partial_fp8_cache(mode="cpu", threads=2):
    E, resident = 5, 3
    x, _, weights, full_store, full = _fp8_case(E=E, topk=3, T=3, seed=7)
    ids = torch.tensor([[0, 3, 4], [2, 4, 1], [3, 1, 0]], dtype=torch.int32)
    comps = [(name, spec.shape, spec.dtype)
             for name, spec in full_store.specs.items()]
    store = ExpertStore(
        E, comps, pin_memory=False,
        expert_ids=range(resident, E), label="p2_fp8")
    slots = {
        name: torch.empty((E, *spec.shape), dtype=spec.dtype)
        for name, spec in store.specs.items()
    }
    for e in range(E):
        for name in store.specs:
            src = full_store.component_view(e, name)
            if e < resident:
                slots[name][e].copy_(src)
            else:
                store.load_component(e, name, src)
    cache = ExpertCache(
        store, E, device="cpu", resident_experts=resident,
        slot_tensors=slots, offload_mode=mode, cpu_threads=threads)
    return x, ids, weights, cache, full


def test_cpu_mode_fp8_matches_reference_and_skips_pcie():
    x, ids, weights, cache, full = _partial_fp8_cache(mode="cpu")
    ref = torch_fused_moe(x, ids, weights, *full)
    out = fused_moe_offload(cache, x, ids, weights)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert cache.stats.cpu_routes > 0
    assert cache.stats.expert_loads == 0


def test_hybrid_dispatch_splits_by_row_count():
    E, resident, total = 6, 4, 5
    store = ExpertStore(
        E, [("w", (2,), torch.float32)], pin_memory=False,
        expert_ids=range(resident, E), label="hybrid")
    for e in range(resident, E):
        store.load_component(e, "w", torch.zeros(2))
    slots = {"w": torch.zeros(total, 2)}
    cache = ExpertCache(
        store, total, device="cpu", resident_experts=resident,
        slot_tensors=slots, offload_mode="hybrid", cpu_threads=2)
    # Expert 4 appears 5 times -> PCIe (>4); expert 5 appears once -> CPU.
    ids = torch.tensor(
        [[4, 4, 4], [4, 4, 5], [0, 1, 2]], dtype=torch.int32)
    dispatch = cache.plan_dispatch(cache.sync_routing(ids))
    assert dispatch.cpu is not None
    assert dispatch.cpu.experts == [5]
    assert dispatch.cpu.route_tokens == [1]
    gpu_experts = [e for wave in dispatch.waves for e in wave.experts]
    assert 4 in gpu_experts
    assert 5 not in gpu_experts


def test_mxfp4_cpu_mode_matches_reference():
    E, resident = 5, 3
    T, latent, inter = 4, 64, 64
    g = torch.Generator().manual_seed(3)
    x = torch.randn(T, latent, generator=g).to(torch.bfloat16)
    ids = torch.tensor([[0, 3], [2, 4], [4, 1], [3, 2]], dtype=torch.int32)
    weights = torch.softmax(torch.randn(T, 2, generator=g), dim=-1)
    w1 = torch.randint(0, 256, (E, inter, latent // 2), generator=g, dtype=torch.uint8)
    s1 = torch.full((E, inter, latent // 32), 127, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, latent, inter // 2), generator=g, dtype=torch.uint8)
    s2 = torch.full((E, latent, inter // 32), 127, dtype=torch.uint8)
    clamp = 7.0
    ref = torch_mxfp4_moe(x, ids, weights, w1, s1, w2, s2, clamp)
    comps = [
        ("w1_weight", (inter, latent // 2), torch.uint8),
        ("w1_scale", (inter, latent // 32), torch.uint8),
        ("w2_weight", (latent, inter // 2), torch.uint8),
        ("w2_scale", (latent, inter // 32), torch.uint8),
    ]
    full = ExpertStore(E, comps, pin_memory=False)
    for e in range(E):
        full.load_component(e, "w1_weight", w1[e])
        full.load_component(e, "w1_scale", s1[e])
        full.load_component(e, "w2_weight", w2[e])
        full.load_component(e, "w2_scale", s2[e])
    store = ExpertStore(
        E, comps, pin_memory=False,
        expert_ids=range(resident, E), label="p2_mxfp4")
    slots = {
        name: torch.empty((E, *spec.shape), dtype=spec.dtype)
        for name, spec in store.specs.items()
    }
    for e in range(E):
        for name in store.specs:
            src = full.component_view(e, name)
            if e < resident:
                slots[name][e].copy_(src)
            else:
                store.load_component(e, name, src)
    cache = ExpertCache(
        store, E, device="cpu", resident_experts=resident,
        slot_tensors=slots, offload_mode="cpu", cpu_threads=2)
    out = mxfp4_fused_moe_offload(cache, x, ids, weights, clamp)
    # CPU kernel follows the GPU kernel's bf16 rounding points, so allow the
    # small difference from the pure-torch reference on cancellation-heavy rows.
    scale = float(ref.abs().max().item()) + 1.0
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2 * scale)
    assert cache.stats.cpu_routes > 0 and cache.stats.expert_loads == 0


def test_cli_expert_offload_flags():
    from kavor.interface.cli import add_server_args

    parser = argparse.ArgumentParser()
    add_server_args(parser)
    args = parser.parse_args([
        "/tmp/model", "--expert-offload", "--cpu-offload-gb", "14",
        "--expert-cache-gb", "2", "--max-gpu-experts", "4",
        "--expert-offload-mode", "direct", "--cpu-moe-threads", "6",
        "--pcie-frac", "0.5", "--expert-cache-policy", "adaptive",
        "--expert-profile-save", "/tmp/profile.json",
        "--expert-adapt-every", "4", "--expert-adapt-decay", "0.9",
        "--expert-adapt-swaps", "3", "--expert-adapt-margin", "2.0",
        "--expert-adapt-min-heat", "0.5",
        "--offload-deterministic", "--no-pin-host-experts",
    ])
    assert args.expert_offload is True
    assert args.cpu_offload_gb == 14.0
    assert args.expert_cache_gb == 2.0
    assert args.max_gpu_experts == 4
    assert args.expert_offload_mode == "direct"
    assert args.expert_cache_policy == "adaptive"
    assert args.expert_profile_save == "/tmp/profile.json"
    assert args.expert_adapt_every == 4
    assert args.expert_adapt_swaps == 3
    assert args.expert_profile_save_every == 256
    assert parser.parse_args(
        ["/tmp/model", "--expert-profile-save-every", "16"]
    ).expert_profile_save_every == 16
    defaults = parser.parse_args(["/tmp/model"])
    assert defaults.expert_cache_policy == "auto"
    assert defaults.expert_profile_save_every == 256
    assert defaults.expert_adapt_burst_swaps == 16
    assert args.cpu_moe_threads == 6
    assert args.pcie_frac == 0.5
    assert args.offload_deterministic is True
    assert args.pin_host_experts is False
    auto = parser.parse_args(["/tmp/model", "--pcie-frac", "auto"])
    assert auto.pcie_frac is None
    default_save = parser.parse_args(["/tmp/model", "--expert-profile-save"])
    assert default_save.expert_profile_save == ""
    default_load = parser.parse_args(["/tmp/model", "--expert-profile"])
    assert default_load.expert_profile == ""
    explicit = parser.parse_args(
        ["/tmp/model", "--expert-profile", "/a.json",
         "--expert-profile-save", "/b.json"])
    assert explicit.expert_profile == "/a.json"
    assert explicit.expert_profile_save == "/b.json"


def test_default_expert_profile_path(monkeypatch, tmp_path):
    from kavor.config import default_expert_profile_path

    monkeypatch.setenv("KAVOR_CACHE_DIR", str(tmp_path))
    model_a = str(tmp_path / "My Model" / "org" / "Nemo Chonk@95B")
    path_a = default_expert_profile_path(model_a, 2)
    assert path_a.startswith(str(tmp_path / "expert_profiles"))
    assert path_a.endswith(".json")
    assert "Nemo_Chonk_95B" in path_a
    assert "-tp2.json" in path_a
    assert path_a == default_expert_profile_path(model_a, 2)
    assert path_a != default_expert_profile_path(model_a, 1)
    assert path_a != default_expert_profile_path(
        str(tmp_path / "other" / "Nemo Chonk@95B"), 2)


def test_profile_plan_orders_resident_and_preload(tmp_path):
    E = 8
    comps = [("w", (2,), torch.float32)]
    blob = 4096
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "layers": [[7, 2, 5, 1, 0, 3, 6, 4]]
    }))
    cfg = SimpleNamespace(
        expert_offload=True,
        cpu_offload_gb=(blob * 2 + blob // 2) / 2**30,
        num_moe_layers=1,
        num_experts_per_tok=2,
        expert_cache_gb=None,
        max_gpu_experts=None,
        expert_profile=str(profile),
    )
    plan = plan_expert_offload(E, comps, cfg, layer_idx=0)
    assert plan is not None
    assert plan.num_offloaded == 2
    assert plan.num_resident == 6
    assert plan.cache_slots == 2
    assert plan.resident_ids == (7, 2, 5, 1, 0, 3)
    assert plan.offloaded_ids == (6, 4)
    assert plan.preload_ids == (6, 4)
    # Default (no profile) keeps the sequential suffix placement.
    cfg.expert_profile = None
    default = plan_expert_offload(E, comps, cfg, layer_idx=0)
    assert default.resident_ids == tuple(range(6))
    assert default.offloaded_ids == (6, 7)
    assert default.preload_ids == (6, 7)


def test_adaptive_swap_selection_prefers_cache_slots_and_margin():
    E, resident, cache_slots = 8, 4, 2
    store = ExpertStore(
        E, [("w", (2,), torch.float32)], pin_memory=False,
        expert_ids=range(resident, E), label="adaptive_cpu")
    for e in range(resident, E):
        store.load_component(e, "w", torch.full((2,), float(e)))
    slots = {"w": torch.zeros(resident + cache_slots, 2)}
    for e in range(resident):
        slots["w"][e].fill_(float(e))
    cache = ExpertCache(
        store, resident + cache_slots, device="cpu",
        resident_experts=resident, slot_tensors=slots,
        policy="adaptive", adapt_swaps=2, adapt_margin=1.5,
        adapt_min_heat=1.0, adapt_decay=0.5, label="adaptive_cpu")
    # Fill both cache slots with experts 4 and 5.
    cache.preload([4, 5])
    assert cache.slot_of_expert[4] >= resident
    assert cache.slot_of_expert[5] >= resident
    cache._heat_ema[6] = 10.0
    cache._heat_ema[7] = 9.0
    cache._heat_ema[4] = 1.0
    cache._heat_ema[5] = 20.0
    swaps = cache._select_swaps(2)
    # Hot host experts replace the cold cache slot first, then fall back to a
    # cold resident slot when the other cache slot is hot (margin-protected).
    assert len(swaps) == 2
    hot, victim, slot, is_cache = swaps[0]
    assert hot == 6 and victim == 4 and slot == resident and is_cache
    assert swaps[1][0] == 7 and swaps[1][3] is False
    # With every GPU expert protected by the margin, no swap is admitted.
    cache._heat_ema[4] = 100.0
    cache._heat_ema[5] = 100.0
    cache._heat_ema[0] = 100.0
    cache._heat_ema[1] = 100.0
    cache._heat_ema[2] = 100.0
    cache._heat_ema[3] = 100.0
    cache._heat_ema[7] = 9.0
    assert cache._select_swaps(2) == []
    # Below-min heat never promotes; zero budget never swaps.
    cache._heat_ema[6] = 0.5
    assert cache._select_swaps(0) == []


def test_save_expert_profile_roundtrip(tmp_path):
    E = 4
    store = ExpertStore(
        E, [("w", (2,), torch.float32)], pin_memory=False, label="save")
    cache = ExpertCache(store, 2, device="cpu", label="save")
    cache._heat_ema = [1.0, 5.0, 0.0, 2.0]
    module = torch.nn.Module()
    module.expert_cache = cache
    path = tmp_path / "nested" / "out.json"
    assert save_expert_profile(module, str(path))
    loaded = load_expert_profile(str(path))
    assert loaded[0][0] == 1
    assert loaded[0][1] == 3
    assert loaded[0][2] == 0
    assert loaded[0][3] == 2


def test_profile_prior_preserves_zero_heat_order():
    E = 4
    store = ExpertStore(
        E, [("w", (2,), torch.float32)], pin_memory=False, label="prior")
    cache = ExpertCache(store, 2, device="cpu", label="prior")
    cache.set_profile_prior([2, 0, 3, 1])
    cache._heat_pending[1] = 5.0
    assert cache.profile_ranking() == [1, 2, 0, 3]
    # No new heat at all: the prior order is preserved exactly.
    cache._heat_pending[1] = 0.0
    assert cache.profile_ranking() == [2, 0, 3, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_tokens", [4, 24], ids=["route", "grouped"])
@pytest.mark.parametrize("shape", [(64, 64), (768, 2048)], ids=["small", "nemochonk"])
def test_direct_mode_gpu_parity_with_promotions_and_exchange(num_tokens, shape):
    from kavor.kernels.mxfp4_moe import mxfp4_fused_moe, mxfp4_fused_moe_offload

    torch.manual_seed(0)
    torch.cuda.set_device(0)
    E = 8
    latent, inter = shape
    comps = [
        ("w1_weight", (inter, latent // 2), torch.uint8),
        ("w1_scale", (inter, latent // 32), torch.uint8),
        ("w2_weight", (latent, inter // 2), torch.uint8),
        ("w2_scale", (latent, inter // 32), torch.uint8),
    ]
    w1 = torch.randint(0, 256, (E, inter, latent // 2), dtype=torch.uint8)
    s1 = torch.randint(117, 124, (E, inter, latent // 32), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, latent, inter // 2), dtype=torch.uint8)
    s2 = torch.randint(117, 124, (E, latent, inter // 32), dtype=torch.uint8)
    resident = [0, 1, 2, 3]
    store = ExpertStore(
        E, comps, pin_memory=True, expert_ids=range(4, E), label="gpud")
    for e in range(4, E):
        store.load_component(e, "w1_weight", w1[e])
        store.load_component(e, "w1_scale", s1[e])
        store.load_component(e, "w2_weight", w2[e])
        store.load_component(e, "w2_scale", s2[e])
    slots = {
        name: torch.empty((6, *spec.shape), dtype=spec.dtype, device="cuda")
        for name, spec in store.specs.items()
    }
    for slot, e in enumerate(resident):
        slots["w1_weight"][slot].copy_(w1[e])
        slots["w1_scale"][slot].copy_(s1[e])
        slots["w2_weight"][slot].copy_(w2[e])
        slots["w2_scale"][slot].copy_(s2[e])
    cache = ExpertCache(
        store, 6, device="cuda", resident_experts=4, resident_ids=resident,
        slot_tensors=slots, offload_mode="direct", policy="adaptive",
        adapt_swaps=1, adapt_margin=1.0, adapt_min_heat=0.5,
        adapt_decay=1.0, label="gpud")
    cache.preload([4, 5])
    x = torch.randn(num_tokens, latent, dtype=torch.bfloat16, device="cuda")
    ids = torch.tensor(
        [[0, 1, 4], [2, 3, 5], [4, 5, 6], [7, 1, 2]],
        dtype=torch.int32, device="cuda").repeat(num_tokens // 4, 1)
    wts = torch.rand(num_tokens, 3, device="cuda")
    clamp = 0.7
    w1g, s1g, w2g, s2g = w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda()

    def check():
        ref = mxfp4_fused_moe(x, ids, wts, w1g, s1g, w2g, s2g, clamp)
        out = mxfp4_fused_moe_offload(cache, x, ids, wts, clamp)
        torch.testing.assert_close(out, ref, rtol=1e-6, atol=2e-4)
        return out

    initial = check()
    expected_heat = torch.bincount(ids.flatten().long(), minlength=E).float()
    if num_tokens == 24:
        expected_heat = (expected_heat / 16).ceil()
    torch.testing.assert_close(cache.heat, expected_heat)
    cache.heat.zero_()
    cache._heat_ema = [0.0] * E
    cache._heat_pending = [0.0] * E
    # Exercise the batched staged-heat path used by ModelRunner.
    cache.heat[6] = 10.0
    module = torch.nn.Module()
    module.expert_cache = cache
    assert adaptive_update_experts(module) == 1
    cache.wait_pending_copy()
    torch.cuda.synchronize()
    torch.testing.assert_close(check(), initial, rtol=0, atol=0)
    # Mark the cache-slot occupants hot so the next swap must exchange a cold
    # resident expert; coverage is high, so only adapt_swaps (=1) applies.
    cache.heat.zero_()
    cache._heat_pending = [0.0] * E
    cache._heat_ema[6] = 100.0
    cache._heat_ema[5] = 100.0
    cache._heat_pending[7] = 10.0
    assert cache.adaptive_round() == 1
    cache.wait_pending_copy()
    torch.cuda.synchronize()
    assert store.has_expert(0) and not store.has_expert(7)
    torch.testing.assert_close(check(), initial, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batched_direct_heat_delivers_each_layers_counts():
    heat = torch.tensor([1., 3., 5., 7., 9.], device="cuda")
    host = torch.empty(5, dtype=torch.float32, pin_memory=True, device="cpu")
    received = []

    def record(*, direct_delta):
        received.append(direct_delta)
        return 1

    caches = [SimpleNamespace(num_experts=size, adaptive_round=record) for size in (2, 3)]
    model = SimpleNamespace(_direct_expert_heat=(heat, host, caches))
    assert adaptive_update_experts(model) == 2
    assert received == [[1., 3.], [5., 7., 9.]]
    assert heat.tolist() == [0.] * 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_route_buffers_persist_across_cudagraph_replays():
    from kavor.kernels.mxfp4_moe import mxfp4_fused_moe, mxfp4_fused_moe_offload

    torch.manual_seed(0)
    torch.cuda.set_device(0)
    E, latent, inter = 16, 64, 64
    comps = [
        ("w1_weight", (inter, latent // 2), torch.uint8),
        ("w1_scale", (inter, latent // 32), torch.uint8),
        ("w2_weight", (latent, inter // 2), torch.uint8),
        ("w2_scale", (latent, inter // 32), torch.uint8),
    ]
    w1 = torch.randint(0, 256, (E, inter, latent // 2), dtype=torch.uint8)
    s1 = torch.full((E, inter, latent // 32), 127, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, latent, inter // 2), dtype=torch.uint8)
    s2 = torch.full((E, latent, inter // 32), 127, dtype=torch.uint8)
    resident = list(range(8))
    store = ExpertStore(
        E, comps, pin_memory=True, expert_ids=range(8, E), label="gpud")
    for e in range(8, E):
        for name, src in (
                ("w1_weight", w1[e]), ("w1_scale", s1[e]),
                ("w2_weight", w2[e]), ("w2_scale", s2[e])):
            store.load_component(e, name, src)
    slots = {
        name: torch.empty((12, *spec.shape), dtype=spec.dtype, device="cuda")
        for name, spec in store.specs.items()
    }
    for slot, e in enumerate(resident):
        slots["w1_weight"][slot].copy_(w1[e])
        slots["w1_scale"][slot].copy_(s1[e])
        slots["w2_weight"][slot].copy_(w2[e])
        slots["w2_scale"][slot].copy_(s2[e])
    cache = ExpertCache(
        store, 12, device="cuda", resident_experts=8, resident_ids=resident,
        slot_tensors=slots, offload_mode="direct", policy="adaptive",
        adapt_swaps=2, adapt_margin=1.0, adapt_min_heat=0.5,
        adapt_decay=1.0, label="gpud")
    cache.preload([8, 9, 10, 11])
    w1g, s1g, w2g, s2g = w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda()
    clamp = 0.7
    x = torch.randn(4, latent, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(0, E, (4, 3), dtype=torch.int32, device="cuda")
    wts = torch.rand(4, 3, device="cuda")

    for _ in range(2):  # warm up Triton kernels on the default stream
        mxfp4_fused_moe_offload(cache, x, ids, wts, clamp)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = mxfp4_fused_moe_offload(cache, x, ids, wts, clamp)
    torch.cuda.synchronize()
    base_ptr = cache._mxfp4_route_buffers[0].data_ptr()

    # A route-path call with a smaller slot count must slice the same backing
    # storage instead of replacing it (captured graphs keep raw pointers).
    x2 = torch.randn(2, latent, dtype=torch.bfloat16, device="cuda")
    ids2 = torch.randint(0, E, (2, 3), dtype=torch.int32, device="cuda")
    wts2 = torch.rand(2, 3, device="cuda")
    mxfp4_fused_moe_offload(cache, x2, ids2, wts2, clamp)
    torch.cuda.synchronize()
    assert cache._mxfp4_route_buffers[0].data_ptr() == base_ptr

    # Replaying the graph must not scribble over tensors that would have
    # reused the old buffers' memory.
    sentinels = [
        torch.full((12, latent), 3.0, dtype=torch.bfloat16, device="cuda")
        for _ in range(16)
    ]
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.all(t == 3.0) for t in sentinels)
    ref = mxfp4_fused_moe(x, ids, wts, w1g, s1g, w2g, s2g, clamp)
    assert torch.equal(ref, out_graph)

    # Reuse both addresses during a resident exchange so stale metadata
    # would make a replay read the wrong weights.
    ids[0, 0] = 12
    ids[0, 1] = 0
    cache.heat.zero_()
    for expert in range(8, 12):
        cache._heat_ema[expert] = 100.0
    cache.heat[12] = 10.0
    assert cache.adaptive_round(max_swaps=1) == 1
    cache.wait_pending_copy()
    assert store.has_expert(0) and not store.has_expert(12)
    graph.replay()
    ref = mxfp4_fused_moe(x, ids, wts, w1g, s1g, w2g, s2g, clamp)
    assert torch.equal(ref, out_graph)


def test_profile_plan_redistributes_slots_across_layers(tmp_path):
    E, L = 16, 2
    comps = [("w", (2,), torch.float32)]
    blob = 4096
    profile = tmp_path / "heat_profile.json"
    h0 = [1.0] * E
    h1 = [100.0] + [1.0] * (E - 1)
    layers = [sorted(range(E), key=lambda e: -h[e]) for h in (h0, h1)]
    profile.write_text(json.dumps({"version": 1, "layers": layers,
                                  "heat": [h0, h1]}))
    cfg = SimpleNamespace(
        expert_offload=True,
        cpu_offload_gb=(blob * 8 * L + blob // 2) / 2**30,
        num_moe_layers=L,
        num_experts_per_tok=2,
        expert_cache_gb=None,
        max_gpu_experts=None,
        expert_profile=str(profile),
    )
    plan0 = plan_expert_offload(E, comps, cfg, layer_idx=0)
    plan1 = plan_expert_offload(E, comps, cfg, layer_idx=1)
    assert plan0 is not None and plan1 is not None
    # Total host blobs and total GPU slots are preserved from the uniform plan:
    # uniform: offloaded=8, cache=2, slots=10 per layer -> total 16 host, 20 slots.
    assert plan0.num_offloaded + plan1.num_offloaded == 16
    assert plan0.total_slots + plan1.total_slots == 20
    # The uniform layer0 gives slots to the concentrated layer1? No: layer0
    # has lower coverage, so it receives extra slots.
    assert plan0.total_slots > 10 > plan1.total_slots
    assert plan0.total_slots == 12 and plan1.total_slots == 8
    assert plan0.num_resident == 10 and plan0.cache_slots == 2
    assert plan1.num_resident == 6 and plan1.cache_slots == 2
    # Each layer keeps its top-S experts on GPU according to the profile.
    assert set(plan0.resident_ids) | set(plan0.preload_ids) == set(layers[0][:12])
    assert set(plan1.resident_ids) | set(plan1.preload_ids) == set(layers[1][:8])
    # A profile without heat data keeps the uniform per-layer plan.
    profile.write_text(json.dumps({"layers": layers}))
    from kavor.engine import expert_store
    expert_store._PROFILE_HEAT_CACHE.clear()
    expert_store._PROFILE_SLOT_ALLOC_CACHE.clear()
    uniform0 = plan_expert_offload(E, comps, cfg, layer_idx=0)
    uniform1 = plan_expert_offload(E, comps, cfg, layer_idx=1)
    assert uniform0.total_slots == uniform1.total_slots == 10
