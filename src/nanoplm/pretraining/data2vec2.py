"""data2vec 2.0-style latent loss for the pure-torch MLM pipeline (Stage 0).

loss = MLM + lambda * latent. An EMA teacher (a frozen copy of the whole MLM
model) encodes the unmasked sequence; the output of every encoder layer
(residual stream before ``final_norm``) is instance-normed per channel over its
own sequence, and the average of those is the target. The student's final
hidden state goes through ``RegressionHead`` and regresses the target at masked
positions with data2vec 2.0's loss: squared error summed over dims, times
``d2v2_loss_scale``, averaged over masked tokens.

Neither the teacher nor the head is a submodule of the student, so the
student's ``state_dict`` (and strict eval loading of ``pytorch_model.bin``) is
unchanged. Both are saved to ``data2vec2_state.pt`` next to the checkpoint.

Everything here is pure (no pipeline state) and runs on CPU.
"""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path
from typing import Iterator, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

DATA2VEC2_STATE_FILE = "data2vec2_state.pt"
# 2 adds ``started`` (warm start); a version 1 file is from a run that
# started at setup.
_STATE_VERSION = 2
_SUPPORTED_STATE_VERSIONS = (1, 2)
HEAD_PREFIX = "d2v2_head."
# Head init is drawn from its own seeded stream so turning data2vec2 on does
# not shift the global RNG (dropout, masking) of the student.
HEAD_SEED_OFFSET = 2029


def _local(t: torch.Tensor) -> torch.Tensor:
    return t._local_tensor if isinstance(t, DTensor) else t


# ---------------------------------------------------------------------------
# Config checks, lambda, EMA schedule
# ---------------------------------------------------------------------------


def validate_data2vec2_compat(model_config, pretrain_config) -> None:
    """Reject model/pipeline combinations Stage 0 does not support.

    The config dataclass cannot see model keys, so these live here and run
    once both configs are known.
    """
    if not getattr(pretrain_config, "data2vec2", False):
        return
    if getattr(model_config, "use_loopie", False):
        raise ValueError("data2vec2=true is not supported with model.use_loopie=true.")
    if getattr(model_config, "use_mhc_lite", False):
        raise ValueError("data2vec2=true is not supported with model.use_mhc_lite=true.")
    if getattr(model_config, "use_huginn_looping", False) or int(
        getattr(model_config, "recycling_loop_count", 1) or 1
    ) > 1:
        raise ValueError(
            "data2vec2=true is not supported with Huginn looping / "
            "model.recycling_loop_count > 1 yet (Stage 2)."
        )
    if getattr(model_config, "use_moe", False):
        raise ValueError("data2vec2=true is not supported with model.use_moe=true yet.")
    if getattr(pretrain_config, "fp8", False):
        raise ValueError("data2vec2=true is not supported with fp8=true.")
    # FFN targets average every layer's MLP output, so every layer needs one.
    if getattr(pretrain_config, "d2v2_target", "residual") == "ffn" and getattr(
        model_config, "no_mlp_on_first_layer", False
    ):
        raise ValueError(
            "d2v2_target='ffn' needs an MLP in every layer; set "
            "model.no_mlp_on_first_layer=false."
        )
    # Allow-list: "reduce-overhead" and "max-autotune" both turn on CUDA graphs.
    # use_compile_max_autotune leaves compile_mode None (the pipeline maps it to
    # "max-autotune-no-cudagraphs"), so it passes.
    mode = getattr(pretrain_config, "compile_mode", None)
    if mode is not None and str(mode).strip().lower() not in {
        "default", "max-autotune-no-cudagraphs",
    }:
        raise ValueError(
            f"data2vec2=true is not supported with compile_mode={mode!r} "
            "until it is verified on GPU (CUDA graphs: the teacher forward and "
            "the EMA write into CUDA-graph-captured parameters). Use "
            "compile_mode 'default' or 'max-autotune-no-cudagraphs'."
        )


def resolve_lambda(pretrain_config, hidden_size: int) -> float:
    """``d2v2_lambda``, or 0.45 / (2 * hidden_size) when it is null.

    With instance-normed targets the summed squared error is ~2D(1 - cos), so
    the auto value makes lambda * latent ~ 0.45 (1 - cos).
    """
    lam = getattr(pretrain_config, "d2v2_lambda", None)
    if lam is None:
        return 0.45 / (2.0 * int(hidden_size))
    return float(lam)


def ema_decay(updates: int, start: float, end: float, anneal_steps: int) -> float:
    """EMA decay after ``updates`` EMA steps: linear start -> end over
    ``anneal_steps``, then ``end`` (fairseq ``get_annealed_rate``).

    ``anneal_steps == 0`` means ``end`` from the first update.
    """
    if anneal_steps <= 0 or updates >= anneal_steps:
        return float(end)
    frac = max(0, int(updates)) / float(anneal_steps)
    return float(start) + (float(end) - float(start)) * frac


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------


def build_teacher(student: nn.Module) -> nn.Module:
    """Frozen eval-mode deep copy of the bare student (the full MLM model).

    Call before fp8/FSDP/compile. The MLM head and decoder are copied and
    EMA'd with the rest but never run. The caller keeps the reference; it
    must not be attached to the student (it would enter its state_dict and
    the optimizer).
    """
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def _param_pairs(teacher: nn.Module, student: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor]]:
    s_params = dict(student.named_parameters())
    t_params = list(teacher.named_parameters())
    if len(t_params) != len(s_params):
        raise RuntimeError(
            f"data2vec2 teacher has {len(t_params)} parameters, student {len(s_params)}."
        )
    pairs = []
    for name, tp in t_params:
        sp = s_params.get(name)
        if sp is None:
            raise RuntimeError(f"data2vec2 teacher parameter {name!r} has no student match.")
        pairs.append((tp, sp))
    return pairs


def _local_pairs(teacher: nn.Module, student: nn.Module):
    t_list, s_list = [], []
    for tp, sp in _param_pairs(teacher, student):
        tl, sl = _local(tp.detach()), _local(sp.detach())
        if tl.shape != sl.shape:
            raise RuntimeError(
                "data2vec2 teacher/student local shards differ "
                f"({tuple(tl.shape)} vs {tuple(sl.shape)}); the teacher must be "
                "sharded exactly like the student."
            )
        t_list.append(tl)
        s_list.append(sl)
    return t_list, s_list


def check_matching_shards(teacher: nn.Module, student: nn.Module) -> None:
    """Raise unless every teacher param holds the same local shard shape and
    placements as its student counterpart (what ``ema_update`` relies on)."""
    for tp, sp in _param_pairs(teacher, student):
        if isinstance(tp, DTensor) != isinstance(sp, DTensor):
            raise RuntimeError("data2vec2 teacher and student are not sharded alike.")
        if isinstance(tp, DTensor) and tuple(tp.placements) != tuple(sp.placements):
            raise RuntimeError(
                f"data2vec2 teacher placements {tp.placements} != student {sp.placements}."
            )
    _local_pairs(teacher, student)


@torch.no_grad()
def sync_teacher_state(teacher: nn.Module, student: nn.Module) -> None:
    """Copy the student's per-step state the EMA does not cover.

    All buffers (ProRes alphas and anything else the pipeline sets on the
    student at the step boundary) are copied, not averaged, and the RePO
    switch is a plain Python attribute.
    """
    s_bufs = dict(student.named_buffers())
    for name, tb in teacher.named_buffers():
        sb = s_bufs.get(name)
        if sb is None:
            raise RuntimeError(f"data2vec2 teacher buffer {name!r} has no student match.")
        _local(tb).copy_(_local(sb))
    t_enc, s_enc = getattr(teacher, "model", None), getattr(student, "model", None)
    if t_enc is not None and s_enc is not None and hasattr(s_enc, "repo_active"):
        t_enc.repo_active = s_enc.repo_active


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    """teacher <- decay * teacher + (1 - decay) * student, on local shards.

    No communication: under FSDP/HSDP both models hold matching shards. The
    teacher must be fp32: a (1 - 0.9999) step vanishes in bf16 rounding.
    ``decay >= 1`` is a frozen teacher and skips the update, as in fairseq.
    Buffers are not touched here; call ``sync_teacher_state`` after.
    """
    if decay >= 1.0:
        return
    t_list, s_list = _local_pairs(teacher, student)
    bad = [t.dtype for t in t_list if t.dtype != torch.float32]
    if bad:
        raise RuntimeError(
            f"data2vec2 EMA needs fp32 teacher parameters; found {bad[0]}."
        )
    if t_list:
        torch._foreach_lerp_(t_list, [s.to(torch.float32) for s in s_list], 1.0 - float(decay))


def start_teacher(teacher: nn.Module, student: nn.Module) -> None:
    """Warm start: make the teacher an exact copy of the student.

    ``ema_update`` at decay 0 (same shard pairing and fp32 check), then the
    buffers and RePO flag. Same call site rules as the EMA: right after an
    optimizer step, never after an eval forward.
    """
    ema_update(teacher, student, 0.0)
    sync_teacher_state(teacher, student)


# ---------------------------------------------------------------------------
# Targets and loss
# ---------------------------------------------------------------------------


def batch_segments(batch: dict) -> tuple[torch.Tensor, int, Optional[torch.Tensor]]:
    """Per-token sequence ids in the flattened (``labels.reshape(-1)``) layout.

    Returns ``(segment_ids, num_segments, valid)``. ``num_segments`` is known
    on the host (no device sync). Packed batches: a flat ``input_ids`` with
    ``cu_seqlens``, which may be right-padded with repeated end values and
    ends with a dummy filler sequence; tokens past the last boundary go to
    the last segment. Padded batches: one segment per row, ``valid`` = the
    attention mask.
    """
    ids = batch["input_ids"]
    cu = batch.get("cu_seqlens")
    if cu is not None and ids.dim() == 1:
        n = max(1, int(cu.numel()) - 1)
        pos = torch.arange(ids.numel(), device=ids.device, dtype=cu.dtype)
        seg = torch.searchsorted(cu[1:].contiguous(), pos, right=True).clamp_(max=n - 1)
        return seg.long(), n, None
    attn = batch.get("attention_mask")
    valid = attn.reshape(-1).bool() if attn is not None else None
    if ids.dim() == 2:
        b, s = ids.shape
        seg = torch.arange(b, device=ids.device).repeat_interleave(s)
        return seg, b, valid
    return torch.zeros(ids.numel(), dtype=torch.long, device=ids.device), 1, valid


def _instance_norm(
    h: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
    valid: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    """Normalize each channel over the (valid) tokens of its own sequence,
    no affine (``F.instance_norm`` per sequence)."""
    w = (valid.to(h.dtype) if valid is not None else torch.ones_like(h[:, 0])).unsqueeze(-1)
    cnt = torch.zeros(num_segments, 1, device=h.device, dtype=h.dtype)
    cnt.index_add_(0, segment_ids, w)
    cnt = cnt.clamp_min(1.0)
    mean = torch.zeros(num_segments, h.shape[-1], device=h.device, dtype=h.dtype)
    mean.index_add_(0, segment_ids, h * w)
    mean = mean / cnt
    c = h - mean[segment_ids]
    var = torch.zeros_like(mean).index_add_(0, segment_ids, c * c * w) / cnt
    return c * torch.rsqrt(var[segment_ids] + eps)


@torch.no_grad()
def make_targets(
    layer_states: Sequence[torch.Tensor],
    segment_ids: torch.Tensor,
    num_segments: int,
    valid: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Average of the (N, H) layer states, each instance-normed first, in fp32.
    No final norm (data2vec 2.0 text)."""
    if not layer_states:
        raise ValueError("make_targets needs at least one layer state.")
    out = None
    for h in layer_states:
        h = _instance_norm(h.float(), segment_ids, num_segments, valid, eps)
        out = h if out is None else out.add_(h)
    return out.div_(len(layer_states))


def latent_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """data2vec 2.0 loss: per token sum over dims of (pred - target)^2, times
    ``scale``, averaged over masked tokens (divisor clamped to 1)."""
    per = (pred.float() - target.detach().float()).pow(2).sum(-1) * float(scale)
    w = mask.to(per.dtype)
    return (per * w).sum() / w.sum().clamp_min(1.0)


@torch.no_grad()
def target_std(target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-dim std of the targets over masked tokens, averaged over dims.
    ~1 for instance-normed targets; falls toward 0 if the teacher collapses."""
    w = mask.to(target.dtype).unsqueeze(-1)
    n = w.sum().clamp_min(1.0)
    mean = (target * w).sum(0) / n
    var = (((target - mean) ** 2) * w).sum(0) / n
    return var.sqrt().mean()


# ---------------------------------------------------------------------------
# Regression head
# ---------------------------------------------------------------------------


class RegressionHead(nn.Module):
    """data2vec 2.0 projection: (layers - 1) x [Linear(in, 2D), GELU], then
    Linear(-> D). Submodules are ``fc0, fc1, ...``: never ``decoder`` or
    ``*embedding*``, which the Muon builder routes to AdamW by name."""

    def __init__(self, hidden: int, layers: int = 2):
        super().__init__()
        layers = int(layers)
        if layers < 1:
            raise ValueError(f"RegressionHead needs >= 1 layer, got {layers}")
        self.num_layers = layers
        dims = [hidden] + [2 * hidden] * (layers - 1) + [hidden]
        for i in range(layers):
            self.add_module(f"fc{i}", nn.Linear(dims[i], dims[i + 1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_layers):
            x = getattr(self, f"fc{i}")(x)
            if i < self.num_layers - 1:
                x = F.gelu(x)
        return x


def build_head(hidden: int, layers: int, seed: int) -> RegressionHead:
    """The head, initialized from its own RNG stream (global RNG untouched)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + HEAD_SEED_OFFSET)
        return RegressionHead(hidden, layers)


def head_flops_per_token(hidden: int, layers: int) -> float:
    """Training FLOPs/token of the head (forward + backward = 3 x forward)."""
    dims = [hidden] + [2 * hidden] * (int(layers) - 1) + [hidden]
    macs = sum(dims[i] * dims[i + 1] for i in range(int(layers)))
    return 3.0 * 2.0 * macs


# ---------------------------------------------------------------------------
# Optimizer views
# ---------------------------------------------------------------------------


class OptimizerParamView:
    """The student as seen by the optimizer builders, plus the head's params
    (named ``d2v2_head.*``). Everything else is the student's."""

    def __init__(self, model: nn.Module, head: nn.Module):
        self._model = model
        self._head = head

    def named_parameters(self, *args, **kwargs) -> Iterator[tuple[str, nn.Parameter]]:
        yield from self._model.named_parameters(*args, **kwargs)
        for name, p in self._head.named_parameters(*args, **kwargs):
            yield f"{HEAD_PREFIX}{name}", p

    def parameters(self, *args, **kwargs) -> Iterator[nn.Parameter]:
        for _, p in self.named_parameters(*args, **kwargs):
            yield p

    def __getattr__(self, name):
        return getattr(self._model, name)


class JointStateModule(nn.Module):
    """Student children plus ``d2v2_head``, for the FSDP optimizer state-dict
    APIs, which need one module owning every optimizer param.

    Student FQNs are unchanged (same child names), so the optimizer state keys
    of student params match a run without data2vec2.
    """

    def __init__(self, model: nn.Module, head: nn.Module):
        super().__init__()
        if next(model.named_parameters(recurse=False), None) is not None:
            raise RuntimeError("JointStateModule expects no params directly on the student root.")
        for name, child in model.named_children():
            self.add_module(name, child)
        self.add_module(HEAD_PREFIX[:-1], head)


def missing_head_optim_state(optim_sd: dict, joint: nn.Module) -> set[str]:
    """FQNs of head params a full (FQN-keyed) optimizer state dict lacks.

    Once data2vec has started the head has a gradient every step, so a
    checkpoint written after the start always holds its state; a gap means
    the checkpoint is not from such a run, and the caller raises. Before the
    start (warm start) the gap is expected: see ``skip_head_optim_state``.
    """
    from torch.distributed.checkpoint.state_dict import _get_fqns

    state = optim_sd.get("state")
    if not isinstance(state, dict) or not any(isinstance(k, str) for k in state):
        return set()
    missing = set()
    for name, _ in joint.named_parameters():
        for fqn in _get_fqns(joint, name):
            if fqn.startswith(HEAD_PREFIX) and fqn not in state:
                missing.add(fqn)
    return missing


@contextlib.contextmanager
def skip_head_optim_state(joint: nn.Module, skip: bool):
    """Leave the head out of an FQN-keyed optimizer state restore.

    A checkpoint saved before the warm start has no head state.
    ``set_optimizer_state_dict`` raises (KeyError) for a trainable param
    without state, and would otherwise give the head the zero state of its
    ``_init_optim_state`` step. It skips params with ``requires_grad=False``,
    so the head is frozen for the restore and starts fresh, as in a run
    that was never interrupted.
    """
    head = getattr(joint, HEAD_PREFIX[:-1]) if skip else None
    if head is None:
        yield
        return
    flags = [p.requires_grad for p in head.parameters()]
    head.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(head.parameters(), flags):
            p.requires_grad_(flag)


# ---------------------------------------------------------------------------
# Checkpoint state
# ---------------------------------------------------------------------------


def _module_state(module: nn.Module, fsdp: bool) -> dict:
    if fsdp:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        return get_model_state_dict(
            module, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def data2vec2_state_dict(
    teacher: nn.Module, head: nn.Module, *, ema_updates: int, fsdp: bool,
    started: bool = True,
) -> dict:
    """Teacher + head + EMA step count + whether data2vec has started (warm
    start). ``ema_updates`` counts only updates after the start. Under FSDP
    this is collective: call it on every rank, save on rank 0."""
    return {
        "version": _STATE_VERSION,
        "teacher": _module_state(teacher, fsdp),
        "head": _module_state(head, fsdp),
        "ema_updates": int(ema_updates),
        "started": bool(started),
    }


def save_data2vec2_state(state: dict, checkpoint_dir) -> Path:
    path = Path(checkpoint_dir) / DATA2VEC2_STATE_FILE
    torch.save(state, path)
    return path


def _load_module_state(module: nn.Module, sd: dict, fsdp: bool) -> None:
    if fsdp:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
        )

        set_model_state_dict(
            module, sd, options=StateDictOptions(full_state_dict=True, strict=True)
        )
    else:
        module.load_state_dict(sd, strict=True)


def load_data2vec2_state(
    checkpoint_dir, teacher: nn.Module, head: nn.Module, *, fsdp: bool, device
) -> int:
    """Restore teacher + head from ``data2vec2_state.pt``; return ``ema_updates``.

    A missing file raises: resuming a data2vec2 run without its teacher would
    silently restart the teacher from the student.
    """
    path = Path(checkpoint_dir) / DATA2VEC2_STATE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"data2vec2=true but {path} is missing: the checkpoint was not written "
            "by a data2vec2 run, so its teacher and head cannot be restored."
        )
    state = torch.load(path, map_location=device, weights_only=True)
    _check_version(state, path)
    _load_module_state(teacher, state["teacher"], fsdp)
    _load_module_state(head, state["head"], fsdp)
    return int(state["ema_updates"])


def _check_version(state: dict, path) -> None:
    version = state.get("version")
    if version not in _SUPPORTED_STATE_VERSIONS:
        raise RuntimeError(f"{path}: unsupported data2vec2 state version {version!r}.")


def data2vec2_started(checkpoint_dir) -> bool:
    """``started`` of the checkpoint's ``data2vec2_state.pt``.

    True for a version 1 file (Stage 0 runs start at setup) and when the file
    is missing (``load_data2vec2_state`` raises for that). Memory-mapped, so
    the teacher weights are not read.
    """
    path = Path(checkpoint_dir) / DATA2VEC2_STATE_FILE
    if not path.exists():
        return True
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _check_version(state, path)
    return bool(state.get("started", True))
