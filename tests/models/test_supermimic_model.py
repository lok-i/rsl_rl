# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic base + LoRA: checkpoint contract, bit-exactness, frozen base, latent cache, ONNX parity.

Every fixture RANDOMIZES weights and normalizer statistics: a fresh normalizer is the identity and
adapters are zero-init, so a test on a fresh model would pass while skipping either — vacuously green.
"""

from __future__ import annotations

import numpy as np
import tempfile
import torch
from pathlib import Path
from tensordict import TensorDict
from typing import Any

import onnx
import onnxruntime as ort
import pytest

from rsl_rl.models import SuperMimicBaseModel, SuperMimicWithAdapterModel
from rsl_rl.models.supermimic_model import LATENT_CACHE_KEY, BlockMLPWithAdapter, block_mlp
from rsl_rl.modules import EmpiricalNormalization

NUM_ENVS, GOAL_DIM, PROPRIO_DIM, AUG_DIM, NUM_ACTIONS = 4, 10, 12, 7, 5
ARCH = dict(latent_dim=4, hidden_dims=[16, 8])
DIST_CFG = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "learn_std": False}
JOINTS = ["l_hip", "r_hip", "l_knee", "r_knee", "waist"]
ACTION_STD = [0.1, 0.2, 0.3, 0.4, 0.5]


def _obs(batch: int = NUM_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "tokenizer": torch.randn(batch, GOAL_DIM, generator=g),
            "policy": torch.randn(batch, PROPRIO_DIM, generator=g),
            "augmentation": torch.randn(batch, AUG_DIM, generator=g),
        },
        batch_size=[batch],
    )


def _randomize_normalizers(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, EmpiricalNormalization):
                module._mean.normal_(0.0, 1.0)
                module._var.uniform_(0.5, 2.0)
                module._std.copy_(module._var.sqrt())
                module.count.fill_(1000)


@pytest.fixture
def ckpt(tmp_path: Path) -> str:
    """Write a ported checkpoint: random base weights + normalizer stats + meta, as the port script writes it."""
    torch.manual_seed(0)
    src = SuperMimicBaseModel(_obs(), {"actor": ["policy"]}, "actor", NUM_ACTIONS, **ARCH)
    with torch.no_grad():
        for p in src.parameters():
            p.normal_(0.0, 0.5)
    _randomize_normalizers(src)
    path = tmp_path / "supermimic_ported.pt"
    torch.save({"model_state_dict": src.state_dict(), "meta": {"action_std": ACTION_STD, "joint_order": JOINTS}}, path)
    return str(path)


def _make(kind: str, ckpt: str, **kwargs: Any) -> torch.nn.Module:
    common = dict(
        obs=_obs(),
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=NUM_ACTIONS,
        distribution_cfg=dict(DIST_CFG),
        base_checkpoint=ckpt,
        **ARCH,
    )
    if kind == "base":
        return SuperMimicBaseModel(**common, **kwargs)
    return SuperMimicWithAdapterModel(**common, adapter_obs_group="augmentation", rank=2, **kwargs)


def _randomize_adapters(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "adapters" in name:
                p.normal_(0.0, 0.3)
    _randomize_normalizers(model.adapter_normalizer)


# --- checkpoint contract ---


def test_checkpoint_roundtrip_and_std_seed(ckpt: str) -> None:
    """Strict load reproduces the source forward; std = meta['action_std'] (x std_scale)."""
    payload = torch.load(ckpt, weights_only=True)
    ref = SuperMimicBaseModel(_obs(), {"actor": ["policy"]}, "actor", NUM_ACTIONS, **ARCH)
    ref.load_state_dict(payload["model_state_dict"])
    model = _make("base", ckpt).eval()
    with torch.no_grad():
        assert torch.equal(model(_obs(seed=1)), ref.eval()(_obs(seed=1)))
    assert torch.allclose(model.distribution.std_param, torch.tensor(ACTION_STD))
    scaled = _make("base", ckpt, std_scale={".*_knee": 2.0})
    assert torch.allclose(scaled.distribution.std_param, torch.tensor([0.1, 0.2, 0.6, 0.8, 0.5]))


def test_checkpoint_mismatch_raises(tmp_path: Path, ckpt: str) -> None:
    """A missing base key is an error, not a silent partial load."""
    payload = torch.load(ckpt, weights_only=True)
    payload["model_state_dict"].pop("decoder.0.weight")
    bad = tmp_path / "bad.pt"
    torch.save(payload, bad)
    with pytest.raises(RuntimeError, match="base_checkpoint mismatch"):
        _make("base", str(bad))


# --- adapter: bit-exact at construction, frozen base ---


@pytest.mark.parametrize("where", [dict(), dict(adapt_encoder=True), dict(adapt_encoder=True, adapt_decoder=False)])
def test_zero_init_adapter_is_bit_exact(ckpt: str, where: dict) -> None:
    """Zero-init LoRA on either half reproduces the base exactly; randomized LoRA does not."""
    base, adapted = _make("base", ckpt).eval(), _make("adapter", ckpt, **where).eval()
    _randomize_normalizers(adapted.adapter_normalizer)  # a live adapter stream must still contribute 0
    with torch.no_grad():
        assert torch.equal(base(_obs(seed=2)), adapted(_obs(seed=2)))
        _randomize_adapters(adapted)
        assert not torch.allclose(base(_obs(seed=2)), adapted(_obs(seed=2)))  # non-vacuous


def test_block_adapter_has_no_shared_activation() -> None:
    """The parent registers a shared ``activation``; a LayerNorm there would duplicate state."""
    adapted = BlockMLPWithAdapter.from_base_mlp(block_mlp(6, [8, 8], 3), adapter_input_dim=4, rank=2)
    keys = adapted.state_dict().keys()
    assert all(k.startswith(("base.", "adapters.")) for k in keys), sorted(keys)
    assert len(adapted.base_linears) == len(adapted.adapters) == 3


def test_only_adapters_train(ckpt: str) -> None:
    """Encoder, decoder, normalizers and std are frozen; only LoRA weights train."""
    model = _make("adapter", ckpt, adapt_encoder=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("adapters" in n for n in trainable), trainable


def test_base_normalizers_never_update(ckpt: str) -> None:
    """``update_normalization`` moves the adapter normalizer only."""
    model = _make("adapter", ckpt).train()
    frozen = {k: v.clone() for k, v in model.state_dict().items() if "normalizer" in k and "adapter" not in k}
    count = model.adapter_normalizer.count.item()
    model.update_normalization(_obs(seed=3))
    for k, v in frozen.items():
        assert torch.equal(model.state_dict()[k], v), k
    assert model.adapter_normalizer.count.item() > count


# --- latent cache ---


@pytest.mark.parametrize("kind", ["base", "adapter"])
def test_latent_cache_matches_recompute(ckpt: str, kind: str) -> None:
    """The stored latent replaces the goal window and reproduces the forward exactly."""
    model = _make(kind, ckpt).eval()
    if kind == "adapter":
        _randomize_adapters(model)
    obs = _obs(seed=4)
    with torch.no_grad():
        fresh = model(obs)
        stored = model.cache_obs(obs)
        assert set(stored.keys()) == {"policy", "augmentation", LATENT_CACHE_KEY}
        assert stored[LATENT_CACHE_KEY].shape == (NUM_ENVS, ARCH["latent_dim"])
        assert set(model.storage_obs(obs).keys()) == set(stored.keys())
        assert torch.equal(model(stored), fresh)


def test_adapted_encoder_disables_cache(ckpt: str) -> None:
    """A trainable encoder must keep the raw goal window in storage."""
    model = _make("adapter", ckpt, adapt_encoder=True)
    assert not model.cache_latent
    assert "tokenizer" in set(model.storage_obs(_obs()).keys())


def test_amp_head_stays_fp32(ckpt: str) -> None:
    """bf16 body, fp32 head: the AmpMixin contract PPO's log-prob ratio relies on."""
    model = _make("adapter", ckpt).eval()
    with torch.no_grad():
        ref = model(_obs(seed=5))
        model.set_amp_dtype(torch.bfloat16)
        out = model(_obs(seed=5))
    assert out.dtype == torch.float32 and torch.allclose(out, ref, atol=5e-2)


# --- ONNX ---


def _export(onnx_model: torch.nn.Module, path: str) -> None:
    torch.onnx.export(
        onnx_model,
        onnx_model.get_dummy_inputs(),
        path,
        export_params=True,
        opset_version=18,
        input_names=onnx_model.input_names,
        output_names=onnx_model.output_names,
        dynamic_axes={},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))


@pytest.mark.parametrize("kind", ["base", "adapter"])
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_onnx_parity(ckpt: str, kind: str) -> None:
    """Model == merged torch wrapper == onnxruntime, with randomized adapters and normalizers."""
    model = _make(kind, ckpt).eval()
    if kind == "adapter":
        _randomize_adapters(model)
    onnx_model = model.as_onnx().eval()
    expected = ["tokenizer", "policy"] + (["augmentation"] if kind == "adapter" else [])
    assert onnx_model.input_names == expected
    obs = _obs(seed=6)
    with torch.no_grad():
        reference = model(obs)
        merged = onnx_model(*(obs[n] for n in onnx_model.input_names))
    assert (reference - merged).abs().max() < 1e-5
    with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
        _export(onnx_model, f.name)
        assert [i.name for i in onnx.load(f.name).graph.input] == onnx_model.input_names
        session = ort.InferenceSession(f.name, providers=["CPUExecutionProvider"])
        for i in range(NUM_ENVS):
            feed = {n: obs[n][i : i + 1].numpy().astype(np.float32) for n in onnx_model.input_names}
            err = np.abs(session.run(None, feed)[0] - reference[i : i + 1].numpy()).max()
            assert err < 1e-5, f"{kind}: ONNX/torch mismatch {err:.2e}"
