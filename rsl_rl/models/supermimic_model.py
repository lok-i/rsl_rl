# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen SuperMimic base + zero-init LoRA. Standalone: shares no code with the SONIC models.

SuperMimic motion-tracking actor (Liao et al. 2026, arXiv:2610.28480), motion encoder only::

    tokenizer -> goal_norm -> encoder -> tanh -> z ──┐
    policy    -> proprio_norm ───────────────────────┴─ cat -> decoder -> action mean

Blocks are ``Linear -> LayerNorm -> GELU``. Normalizers are frozen at the checkpoint's statistics,
and observation layouts are baked into the ported checkpoint, never permuted at runtime.

Adapted from SuperMimic's ``MultiEncoderAE`` (Copyright 2026 The SuperMimic Authors, Apache-2.0,
https://github.com/HybridRobotics/supermimic; see ``licenses/dependencies/supermimic-license.txt``).
Changes: motion encoder + shared decoder only; slot routing, the velocity encoder and the latent-BC
loss are dropped; LoRA, a PPO distribution head and ONNX export are added.
"""

from __future__ import annotations

import copy
import re
import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.modules import AmpMixin, EmpiricalNormalization, HiddenState, MLPWithAdapter
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, unpad_trajectories

from ._onnx_export import Port, _OnnxExportBase, capture_obs_shapes
from .mlp_adapter_model import AdapterStreamMixin

LATENT_CACHE_KEY = "_supermimic_latent"
"""Observation key carrying the frozen encoder's latent through the rollout storage."""


def block_mlp(input_dim: int, hidden_dims: tuple[int, ...] | list[int], output_dim: int) -> nn.Sequential:
    """``(Linear -> LayerNorm -> GELU)* -> Linear``, key-compatible with SuperMimic's ``build_mlp``."""
    layers: list[nn.Module] = []
    for width in hidden_dims:
        layers += [nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU()]
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


def _std_multiplier(std_scale: float | dict[str, float], joint_order: list[str] | None, dim: int) -> torch.Tensor:
    """Per-dim factor on the checkpoint's ``action_std``: a scalar, or ``{joint regex: factor}``."""
    if not isinstance(std_scale, dict):
        return torch.full((dim,), float(std_scale))
    if joint_order is None:
        raise ValueError("dict std_scale needs meta['joint_order'] in the checkpoint")
    mult = torch.ones(dim)
    for pattern, factor in std_scale.items():
        hits = [i for i, name in enumerate(joint_order) if re.fullmatch(pattern, name)]
        if not hits:
            raise ValueError(f"std_scale pattern {pattern!r} matched no joint")
        mult[hits] = float(factor)
    return mult


class BlockMLPWithAdapter(MLPWithAdapter):
    """LoRA at every Linear of a block MLP; LayerNorm / GELU applied in place, untouched.

    The parent assumes ``[Linear, Act]*`` with one shared stateless activation. A block MLP has a
    parameterized LayerNorm per layer, so the forward walks the base sequence verbatim instead.
    """

    def _set_base(self, base: nn.Sequential, freeze_base: bool = True) -> None:
        """Register the base and cache its linears (no shared ``activation``)."""
        if not isinstance(base[-1], nn.Linear):
            raise ValueError(f"BlockMLPWithAdapter needs a Linear tail; got {type(base[-1]).__name__}.")
        if freeze_base:
            base.requires_grad_(False)
        self.base = base
        self.base_linears = [module for module in base if isinstance(module, nn.Linear)]

    def forward(self, obs: torch.Tensor, adapter_obs: torch.Tensor | None = None) -> torch.Tensor:
        """``(W_i + dW_i) h`` at each Linear; adapter 0 reads ``adapter_obs`` (default: ``obs``)."""
        cond = obs if adapter_obs is None else adapter_obs
        h, i = obs, 0
        for module in self.base:
            if not isinstance(module, nn.Linear):
                h = module(h)
                continue
            out = module(h)
            if self.adapters[i] is not None:
                out = out + self.adapters[i](cond if i == 0 else h)
            h, i = out, i + 1
        return h


def merge_block_adapters(adapted: BlockMLPWithAdapter) -> tuple[nn.Sequential, int]:
    """Fold LoRA into a plain block MLP; adapter 0 merges as a column block ``[W_0 | dW_0]``.

    Runs on a CPU copy: under TF32 the low-rank ``up @ down`` would fold at a 10-bit mantissa.
    Returns ``(merged, adapter_dim)``; ``adapter_dim`` is the width appended to the input (0 if none).
    """
    adapted = copy.deepcopy(adapted).to("cpu")
    layers: list[nn.Module] = []
    adapter_dim, i = 0, 0
    for module in adapted.base:
        if not isinstance(module, nn.Linear):
            layers.append(module)
            continue
        weight = module.weight.detach().clone()
        if adapted.adapters[i] is not None:
            delta = adapted.adapters[i].delta_weight().detach()
            if i == 0:
                adapter_dim = delta.shape[1]
                weight = torch.cat([weight, delta], dim=1)
            else:
                weight = weight + delta
        merged = nn.Linear(weight.shape[1], weight.shape[0], bias=module.bias is not None)
        with torch.no_grad():
            merged.weight.copy_(weight)
            if module.bias is not None:
                merged.bias.copy_(module.bias.detach())
        layers.append(merged)
        i += 1
    return nn.Sequential(*layers), adapter_dim


class SuperMimicBaseModel(AmpMixin, nn.Module):
    """Frozen SuperMimic actor: goal stream ``tokenizer_obs_group``, proprio stream ``obs_groups[obs_set]``.

    A frozen encoder + frozen goal normalizer is a pure function, so its latent rides the rollout
    storage (:meth:`storage_obs`) instead of being recomputed every update pass.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        tokenizer_obs_group: str = "tokenizer",
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] | list[int] = (2048, 1024, 512, 256),
        distribution_cfg: dict | None = None,
        base_checkpoint: str | None = None,
        freeze_base: bool = True,
        cache_latent: bool = True,
        std_scale: float | dict[str, float] = 1.0,
    ) -> None:
        """Build encoder / decoder / frozen normalizers; dims inferred from ``obs``."""
        super().__init__()
        self.obs_groups = obs_groups[obs_set]
        self.tokenizer_obs_group = tokenizer_obs_group
        self.export_shapes = capture_obs_shapes(obs)
        proprio_dim = sum(obs[g].shape[-1] for g in self.obs_groups)
        goal_dim = obs[tokenizer_obs_group].shape[-1]

        if distribution_cfg is not None:
            distribution_cfg = dict(distribution_cfg)
            dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
            head_dim = self.distribution.input_dim
        else:
            self.distribution = None
            head_dim = output_dim

        self.goal_normalizer = EmpiricalNormalization(goal_dim)
        self.proprio_normalizer = EmpiricalNormalization(proprio_dim)
        self.encoder = block_mlp(goal_dim, hidden_dims, latent_dim)
        self.decoder = block_mlp(latent_dim + proprio_dim, hidden_dims, head_dim)  # type: ignore[arg-type]

        if base_checkpoint is not None:
            self._load_base(base_checkpoint, std_scale)
        self.freeze_base = freeze_base
        if freeze_base:
            self.encoder.requires_grad_(False)
            self.decoder.requires_grad_(False)
        # Only valid while the encoder is a pure function for the whole update.
        self.cache_latent = cache_latent and freeze_base
        self._last_latent: torch.Tensor | None = None

    def _load_base(self, path: str, std_scale: float | dict[str, float]) -> None:
        """Strict-load the ported weights; seed the action std from ``meta['action_std']``."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(payload["model_state_dict"], strict=False)
        missing = [k for k in missing if not k.startswith("distribution")]
        if missing or unexpected:
            raise RuntimeError(f"base_checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        meta = payload.get("meta", {})
        if self.distribution is None or meta.get("action_std") is None:
            return
        std = torch.as_tensor(meta["action_std"], dtype=torch.float32)
        std = std * _std_multiplier(std_scale, meta.get("joint_order"), std.shape[0])
        with torch.no_grad():
            if hasattr(self.distribution, "std_param"):
                self.distribution.std_param.copy_(std)
            elif hasattr(self.distribution, "log_std_param"):
                self.distribution.log_std_param.copy_(std.log())

    # --- latent pipeline ---

    def encode(self, obs: TensorDict, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Map the goal window to its tanh latent, served from the rollout storage when cached."""
        cached = obs.get(LATENT_CACHE_KEY, None) if self.cache_latent else None
        if cached is not None:
            return cached
        goal = self.goal_normalizer(obs[self.tokenizer_obs_group])
        self._last_latent = torch.tanh(self._encode_mlp(goal, cond))
        return self._last_latent

    def _encode_mlp(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        """Run the encoder. The adapter variant overrides to consume ``cond``."""
        return self.encoder(x)

    def _decode(self, z: torch.Tensor, obs: TensorDict, cond: torch.Tensor | None) -> torch.Tensor:
        """Run the decoder over ``[z | norm(proprio)]``. The adapter variant overrides."""
        return self.decoder(torch.cat([z, self._get_proprio(obs)], dim=-1))

    def _adapter_cond(self, obs: TensorDict) -> torch.Tensor | None:
        """Adapter stream for this forward (``None`` for the plain base)."""
        return None

    def _get_proprio(self, obs: TensorDict) -> torch.Tensor:
        return self.proprio_normalizer(torch.cat([obs[g] for g in self.obs_groups], dim=-1))

    # --- rollout-storage layout (duck-typed by PPO) ---

    def storage_obs(self, obs: TensorDict) -> TensorDict:
        """Storage layout: the goal window swapped for its ``latent_dim`` latent (identity if uncached)."""
        if not self.cache_latent:
            return obs
        zeros = torch.zeros(*obs.batch_size, self.encoder[-1].out_features, device=obs.device)
        return self._with_latent(obs, zeros)

    def cache_obs(self, obs: TensorDict) -> TensorDict:
        """``obs`` in storage layout, carrying the latent the last forward computed."""
        if not self.cache_latent:
            return obs
        if self._last_latent is None:
            raise RuntimeError("cache_obs() called before a forward pass produced a latent.")
        return self._with_latent(obs, self._last_latent.detach())

    def _with_latent(self, obs: TensorDict, latent: torch.Tensor) -> TensorDict:
        cached = obs.exclude(self.tokenizer_obs_group)  # shallow: no tensor copies
        cached[LATENT_CACHE_KEY] = latent
        return cached

    # --- Model API ---

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
        latent_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the action mean (or a sample); ``latent_residual`` is an additive latent-space hook."""
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        cond = self._adapter_cond(obs)
        z = self.encode(obs, cond)  # fp32 and cached: autocasting it buys nothing
        if latent_residual is not None:
            z = z + latent_residual
        with self._amp_body():
            decoded = self._decode(z, obs, cond)
        return self._head(self._head_input(decoded), stochastic_output)

    def _head(self, mlp_output: torch.Tensor, stochastic_output: bool) -> torch.Tensor:
        if self.distribution is None:
            return mlp_output
        if stochastic_output:
            self.distribution.update(mlp_output)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mlp_output)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Stateless: no-op."""

    def get_hidden_state(self) -> HiddenState:
        """Return ``None``: stateless."""
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Stateless: no-op."""

    def update_normalization(self, obs: TensorDict) -> None:
        """Keep the base normalizers frozen at the checkpoint's statistics (no-op)."""

    @property
    def output_mean(self) -> torch.Tensor:
        """Mean of the current output distribution."""
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        """Standard deviation of the current output distribution."""
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        """Entropy of the current output distribution."""
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        """Raw parameters of the current output distribution."""
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Log-probabilities of ``outputs`` under the current distribution."""
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """KL divergence between two distribution parameterizations."""
        return self.distribution.kl_divergence(old_params, new_params)

    def as_jit(self) -> nn.Module:
        """JIT export (not implemented)."""
        raise NotImplementedError("JIT export for SuperMimicBaseModel is not implemented.")

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Multi-input ONNX wrapper: one input per observation group."""
        return _OnnxSuperMimicModel(self, verbose)


class SuperMimicWithAdapterModel(AdapterStreamMixin, SuperMimicBaseModel):
    """:class:`SuperMimicBaseModel` + zero-init LoRA: bit-exact to the base at construction.

    ``adapt_decoder`` (default) keeps the latent cacheable; ``adapt_encoder`` makes the latent
    trainable, so it disables the cache. The adapter stream carries its own trainable normalizer.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        adapter_obs_group: str | list[str] = "augmentation",
        rank: int | list[int | None] = -1,
        alpha: float = 1.0,
        adapt_encoder: bool = False,
        adapt_decoder: bool = True,
        **kwargs: Any,
    ) -> None:
        """Load the frozen base (see :class:`SuperMimicBaseModel`), then strap the adapters."""
        super().__init__(obs=obs, obs_groups=obs_groups, obs_set=obs_set, output_dim=output_dim, **kwargs)
        if not (adapt_encoder or adapt_decoder):
            raise ValueError("SuperMimicWithAdapterModel needs adapt_encoder or adapt_decoder.")
        self.adapt_encoder, self.adapt_decoder = adapt_encoder, adapt_decoder

        adapter_dim = self._init_adapter_stream(obs, adapter_obs_group, obs_normalization=True)
        strap = dict(adapter_input_dim=adapter_dim, rank=rank, alpha=alpha, freeze_base=self.freeze_base)
        if adapt_decoder:
            self.decoder = BlockMLPWithAdapter.from_base_mlp(self.decoder, **strap)
        if adapt_encoder:
            self.encoder = BlockMLPWithAdapter.from_base_mlp(self.encoder, **strap)
            self.cache_latent = False  # a trainable encoder would leave the cached latent stale
        self._print_param_summary(self.freeze_base)

    @property
    def _adapted_mlp(self) -> BlockMLPWithAdapter:
        return self.decoder if self.adapt_decoder else self.encoder

    def _adapter_cond(self, obs: TensorDict) -> torch.Tensor:
        return self._get_adapter_latent(obs)

    def _encode_mlp(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        return self.encoder(x, cond) if self.adapt_encoder else self.encoder(x)

    def _decode(self, z: torch.Tensor, obs: TensorDict, cond: torch.Tensor | None) -> torch.Tensor:
        base_input = torch.cat([z, self._get_proprio(obs)], dim=-1)
        return self.decoder(base_input, cond) if self.adapt_decoder else self.decoder(base_input)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Multi-input ONNX wrapper with the decoder adapters folded in."""
        if self.adapt_encoder:
            raise NotImplementedError("ONNX export folds adapters into the decoder only.")
        return _OnnxSuperMimicModel(self, verbose)


class _OnnxSuperMimicModel(_OnnxExportBase):
    """Exportable SuperMimic: ``(tokenizer, *policy, *adapter) -> actions``, LoRA folded into the decoder."""

    def __init__(self, model: SuperMimicBaseModel, verbose: bool = False) -> None:
        super().__init__(verbose)
        self.goal_normalizer = copy.deepcopy(model.goal_normalizer)
        self.proprio_normalizer = copy.deepcopy(model.proprio_normalizer)
        self.encoder = copy.deepcopy(model.encoder)
        if isinstance(model.decoder, BlockMLPWithAdapter):
            self.decoder, adapter_dim = merge_block_adapters(model.decoder)
        else:
            self.decoder, adapter_dim = copy.deepcopy(model.decoder), 0
        self.adapter_normalizer = copy.deepcopy(model.adapter_normalizer) if adapter_dim else None
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

        shapes = model.export_shapes
        slots = [Port(g, shapes[g], (g,)) for g in (model.tokenizer_obs_group, *model.obs_groups)]
        self.num_base_inputs = len(slots)
        if adapter_dim:
            slots += [Port(g, shapes[g], (g,)) for g in model.adapter_obs_groups]  # type: ignore[attr-defined]
        self._set_slots(slots)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for one observation, inputs in ``input_names`` order."""
        slots = self._gather(inputs)
        z = torch.tanh(self.encoder(self.goal_normalizer(slots[0])))
        parts = [z, self.proprio_normalizer(torch.cat(slots[1 : self.num_base_inputs], dim=-1))]
        if self.adapter_normalizer is not None:
            parts.append(self.adapter_normalizer(torch.cat(slots[self.num_base_inputs :], dim=-1)))
        return self.deterministic_output(self.decoder(torch.cat(parts, dim=-1)))
