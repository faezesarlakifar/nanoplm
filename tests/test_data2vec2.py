"""data2vec 2.0-style latent loss (Stage 0).

Unit tests run on CPU with tiny models (SDPA path). The packed / varlen
alignment tests and the 2-rank FSDP test need CUDA and are skipped otherwise.
"""

import pytest
import torch

from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM


def _cfg(tokenizer, **over):
    kw = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        vocab_size=tokenizer.vocab_size,
        mlp_dropout=0.0,
        attention_dropout=0.0,
        wo_init="kaiming",
    )
    kw.update(over)
    return ProtModernBertMLMConfig(**kw)


def _model(tokenizer, seed=0, **over):
    torch.manual_seed(seed)
    return PureProtModernBertMLM(_cfg(tokenizer, **over))


def _batch(tokenizer, b=2, s=12, seed=0):
    """A padded MLM batch and the unmasked ids it was made from."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, tokenizer.vocab_size, (b, s), generator=g)
    attn = torch.ones(b, s, dtype=torch.long)
    attn[1, -3:] = 0
    labels = torch.full((b, s), -100)
    mask = torch.rand(b, s, generator=g) < 0.4
    mask &= attn.bool()
    mask[0, 1] = True
    labels[mask] = ids[mask]
    masked_ids = ids.clone()
    masked_ids[mask] = tokenizer.mask_token_id
    return dict(input_ids=masked_ids, attention_mask=attn, labels=labels), ids


# ---------------------------------------------------------------------------
# Commit 2: model outputs
# ---------------------------------------------------------------------------


def test_forward_defaults_bit_identical(tokenizer):
    model = _model(tokenizer).eval()
    batch, _ = _batch(tokenizer)
    with torch.no_grad():
        base = model(**batch)
        with_hidden = model(**batch, return_hidden=True)
        enc = model.model(batch["input_ids"], attention_mask=batch["attention_mask"])
        enc_k0 = model.model(
            batch["input_ids"], attention_mask=batch["attention_mask"], return_layer_states_k=0
        )
    assert base.hidden is None and base.layer_states is None
    assert torch.equal(base.loss, with_hidden.loss)
    assert torch.equal(base.logits, with_hidden.logits)
    assert isinstance(enc_k0, torch.Tensor) and torch.equal(enc, enc_k0)
    # hidden = final hidden (after final_norm), row-aligned with labels.reshape(-1)
    assert with_hidden.hidden.shape == (batch["labels"].numel(), 32)
    assert torch.equal(with_hidden.hidden, enc.reshape(-1, enc.shape[-1]))


def test_return_hidden_keeps_the_gradient(tokenizer):
    model = _model(tokenizer)
    batch, _ = _batch(tokenizer)
    out = model(**batch, return_hidden=True)
    (out.loss + out.hidden.square().mean()).backward()
    assert all(p.grad is not None for p in model.model.layers.parameters())


def test_sparse_prediction_hidden_stays_label_aligned(tokenizer):
    model = _model(tokenizer).eval()
    model.sparse_prediction = True  # read at forward time; not a ProtModernBertMLMConfig kwarg
    batch, _ = _batch(tokenizer)
    with torch.no_grad():
        out = model(**batch, return_hidden=True)
        enc = model.model(batch["input_ids"], attention_mask=batch["attention_mask"])
    assert torch.equal(out.hidden, enc.reshape(-1, enc.shape[-1]))


def _has_flash_varlen():
    from nanoplm.pretraining.models.modern_bert import modeling

    return torch.cuda.is_available() and bool(getattr(modeling, "_HAS_FLASH_VARLEN", False))


@pytest.mark.skipif(not _has_flash_varlen(), reason="needs CUDA + flash-attn varlen")
def test_varlen_hidden_and_states_align_with_the_sdpa_path(tokenizer):
    """On CUDA with an attention mask the model takes the unpadded varlen path;
    its hidden / layer states must come back row-aligned with
    labels.reshape(-1), as on the SDPA path."""
    model = _model(tokenizer).eval()
    batch, ids = _batch(tokenizer)
    valid = batch["attention_mask"].reshape(-1).bool()
    with torch.no_grad():
        ref = model(**batch, return_hidden=True)
        ref_t = model(input_ids=ids, attention_mask=batch["attention_mask"], return_layer_states_k=3)
        gpu = model.cuda()
        cb = {k: v.cuda() for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            got = gpu(**cb, return_hidden=True)
            got_t = gpu(input_ids=ids.cuda(), attention_mask=cb["attention_mask"],
                        return_layer_states_k=3)
    assert got.hidden.shape == ref.hidden.shape
    assert torch.allclose(got.hidden.float().cpu()[valid], ref.hidden[valid], atol=5e-2, rtol=5e-2)
    for g, r in zip(got_t.layer_states, ref_t.layer_states):
        assert torch.allclose(g.float().cpu()[valid], r[valid], atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("k", [1, 3])
def test_layer_states_are_the_last_k_layer_outputs(tokenizer, k):
    model = _model(tokenizer).eval()
    batch, ids = _batch(tokenizer)
    outs = []
    hooks = [
        layer.register_forward_hook(lambda m, i, o: outs.append(o))
        for layer in model.model.layers
    ]
    with torch.no_grad():
        t = model(input_ids=ids, attention_mask=batch["attention_mask"], return_layer_states_k=k)
    for h in hooks:
        h.remove()
    # Teacher path: no head, no logits, no loss.
    assert t.loss is None and t.logits is None
    assert len(t.layer_states) == k
    for got, ref in zip(t.layer_states, outs[-k:]):
        assert torch.equal(got, ref.reshape(-1, ref.shape[-1]))
    # States are the residual stream before final_norm; hidden is after it.
    assert torch.allclose(
        t.hidden, model.model.final_norm(outs[-1]).reshape(t.hidden.shape)
    )


def test_layer_states_k_larger_than_depth_raises(tokenizer):
    model = _model(tokenizer)
    batch, _ = _batch(tokenizer)
    with pytest.raises(ValueError, match="exceeds"):
        model(**batch, return_layer_states_k=4)


@pytest.mark.parametrize(
    "over, exc",
    [
        (dict(use_loopie=True, loopie_loop_count=2), ValueError),
        (
            dict(
                use_huginn_looping=True,
                recycling_loop_count=2,
                recycling_num_prelude_layers=1,
                recycling_num_coda_layers=1,
            ),
            NotImplementedError,
        ),
    ],
)
def test_layer_states_reject_looping(tokenizer, over, exc):
    model = _model(tokenizer, **over)
    batch, _ = _batch(tokenizer)
    with pytest.raises(exc):
        model(**batch, return_layer_states_k=1)


# d2v2_target="ffn": per-layer MLP outputs before the residual add.


def _ffn_states(model, ids, attn, k, **kw):
    """Teacher-path states for ``kind="ffn"`` and the MLP outputs captured
    independently by forward hooks on each layer's ``mlp``."""
    outs = []
    hooks = [
        layer.mlp.register_forward_hook(lambda m, i, o: outs.append(o))
        for layer in model.model.layers
        if layer.mlp is not None
    ]
    try:
        t = model(input_ids=ids, attention_mask=attn, return_layer_states_k=k,
                  return_layer_states_kind="ffn", **kw)
    finally:
        for h in hooks:
            h.remove()
    return t, outs


@pytest.mark.parametrize("k", [1, 3])
def test_ffn_layer_states_are_the_last_k_mlp_outputs(tokenizer, k):
    # ProRes on: alpha != 1 would show if the state were the scaled branch.
    model = _model(tokenizer, no_mlp_on_first_layer=False, use_prores=True, prores_T=4).eval()
    model.model._prores_alphas.fill_(0.5)
    batch, ids = _batch(tokenizer)
    with torch.no_grad():
        t, outs = _ffn_states(model, ids, batch["attention_mask"], k)
        ref = model(input_ids=ids, attention_mask=batch["attention_mask"],
                    return_layer_states_k=k)
    assert t.loss is None and t.logits is None
    assert len(outs) == 3 and len(t.layer_states) == k
    for got, mlp_out in zip(t.layer_states, outs[-k:]):
        assert got.shape == (batch["labels"].numel(), 32)
        assert torch.equal(got, mlp_out.reshape(-1, mlp_out.shape[-1]))
    # Same forward: only the captured tensors differ, not the final hidden.
    assert torch.equal(t.hidden, ref.hidden)
    assert not torch.equal(t.layer_states[-1], ref.layer_states[-1])


def test_residual_kind_is_the_default(tokenizer):
    model = _model(tokenizer).eval()
    batch, ids = _batch(tokenizer)
    kw = dict(input_ids=ids, attention_mask=batch["attention_mask"], return_layer_states_k=3)
    with torch.no_grad():
        a = model(**kw)
        b = model(**kw, return_layer_states_kind="residual")
    assert torch.equal(a.hidden, b.hidden)
    for x, y in zip(a.layer_states, b.layer_states):
        assert torch.equal(x, y)


def test_ffn_states_under_mlp_activation_checkpointing(tokenizer):
    """The checkpointed MLP branch (attn+mlp, training) still returns mlp_out."""
    model = _model(tokenizer, no_mlp_on_first_layer=False, activation_checkpointing=True,
                   activation_checkpointing_mode="attn+mlp").train()
    batch, ids = _batch(tokenizer)
    t, outs = _ffn_states(model, ids, batch["attention_mask"], 3)
    for got, mlp_out in zip(t.layer_states, outs):
        assert torch.equal(got, mlp_out.reshape(-1, mlp_out.shape[-1]))


def test_ffn_states_reject_layer_activation_checkpointing_in_training(tokenizer):
    model = _model(tokenizer, no_mlp_on_first_layer=False, activation_checkpointing=True,
                   activation_checkpointing_mode="layer").train()
    batch, ids = _batch(tokenizer)
    with pytest.raises(NotImplementedError, match="activation checkpointing"):
        _ffn_states(model, ids, batch["attention_mask"], 3)
    # Eval (the teacher) does not checkpoint, so it works.
    model.eval()
    with torch.no_grad():
        t, outs = _ffn_states(model, ids, batch["attention_mask"], 3)
    assert torch.equal(t.layer_states[0], outs[0].reshape(-1, outs[0].shape[-1]))


def test_ffn_states_need_an_mlp_in_each_returned_layer(tokenizer):
    model = _model(tokenizer, no_mlp_on_first_layer=True).eval()
    batch, ids = _batch(tokenizer)
    with torch.no_grad():
        t, outs = _ffn_states(model, ids, batch["attention_mask"], 2)  # layers 1, 2
        assert len(outs) == 2
        for got, mlp_out in zip(t.layer_states, outs):
            assert torch.equal(got, mlp_out.reshape(-1, mlp_out.shape[-1]))
        with pytest.raises(ValueError, match="layer 0 has none"):
            _ffn_states(model, ids, batch["attention_mask"], 3)


def test_unknown_layer_states_kind_raises(tokenizer):
    model = _model(tokenizer)
    batch, _ = _batch(tokenizer)
    with pytest.raises(ValueError, match="return_layer_states_kind"):
        model(**batch, return_layer_states_k=1, return_layer_states_kind="attn")


@pytest.mark.parametrize(
    "over, exc",
    [
        (dict(use_loopie=True, loopie_loop_count=2), ValueError),
        (
            dict(
                use_huginn_looping=True,
                recycling_loop_count=2,
                recycling_num_prelude_layers=1,
                recycling_num_coda_layers=1,
            ),
            NotImplementedError,
        ),
    ],
)
def test_ffn_states_reject_looping(tokenizer, over, exc):
    model = _model(tokenizer, no_mlp_on_first_layer=False, **over)
    batch, _ = _batch(tokenizer)
    with pytest.raises(exc):
        model(**batch, return_layer_states_k=1, return_layer_states_kind="ffn")


@pytest.mark.skipif(not torch._dynamo.is_dynamo_supported(), reason="needs Dynamo")
def test_ffn_states_survive_torch_compile(tokenizer):
    """The capture is the traced return value, so a compiled teacher returns
    the same MLP outputs as eager (no side-channel lost under Dynamo)."""
    torch._dynamo.reset()
    model = _model(tokenizer, no_mlp_on_first_layer=False).eval()
    batch, ids = _batch(tokenizer)
    kw = dict(input_ids=ids, attention_mask=batch["attention_mask"], return_layer_states_k=3)
    compiled = torch.compile(model, backend="eager")
    with torch.no_grad():
        ref = model(**kw, return_layer_states_kind="ffn")
        got = compiled(**kw, return_layer_states_kind="ffn")
        got_res = compiled(**kw)
        ref_res = model(**kw)
    for g, r in zip(got.layer_states, ref.layer_states):
        assert torch.allclose(g, r, atol=1e-6, rtol=1e-5)
    for g, r in zip(got_res.layer_states, ref_res.layer_states):
        assert torch.allclose(g, r, atol=1e-6, rtol=1e-5)
    torch._dynamo.reset()


# ---------------------------------------------------------------------------
# Commit 3: data2vec2.py
# ---------------------------------------------------------------------------

import math  # noqa: E402

import torch.nn.functional as F  # noqa: E402

from nanoplm.pretraining import data2vec2 as d2v2  # noqa: E402
from nanoplm.pretraining.config import PretrainingConfig  # noqa: E402


def _pcfg(**over):
    return PretrainingConfig(dataset_dir="unused", **over)


def test_resolve_lambda_auto_and_explicit():
    assert d2v2.resolve_lambda(_pcfg(), 768) == pytest.approx(0.45 / 1536)
    assert d2v2.resolve_lambda(_pcfg(d2v2_lambda=0.0), 768) == 0.0
    assert d2v2.resolve_lambda(_pcfg(d2v2_lambda=1e-3), 768) == 1e-3


def test_ema_decay_schedule():
    assert d2v2.ema_decay(0, 0.9, 0.99, 10) == pytest.approx(0.9)
    assert d2v2.ema_decay(5, 0.9, 0.99, 10) == pytest.approx(0.945)
    assert d2v2.ema_decay(10, 0.9, 0.99, 10) == pytest.approx(0.99)
    assert d2v2.ema_decay(10_000, 0.9, 0.99, 10) == pytest.approx(0.99)
    # anneal 0 = constant end (Stage 0 E2/E3: start = end)
    assert d2v2.ema_decay(0, 0.999, 0.999, 0) == 0.999
    assert d2v2.ema_decay(0, 0.5, 0.99, 0) == 0.99


@pytest.mark.parametrize(
    "model_over, pcfg_over, match",
    [
        (dict(use_loopie=True), {}, "use_loopie"),
        (dict(use_mhc_lite=True), {}, "use_mhc_lite"),
        (dict(use_huginn_looping=True), {}, "Huginn"),
        (dict(recycling_loop_count=2), {}, "Huginn"),
        (dict(use_moe=True), {}, "use_moe"),
        ({}, dict(compile_mode="reduce-overhead"), "compile_mode='reduce-overhead'"),
        # max-autotune turns on CUDA graphs too (triton.cudagraphs=True).
        ({}, dict(compile_mode="max-autotune"), "compile_mode='max-autotune'"),
    ],
)
def test_compat_rejects(model_over, pcfg_over, match):
    from types import SimpleNamespace

    model_cfg = SimpleNamespace(**model_over)
    with pytest.raises(ValueError, match=match):
        d2v2.validate_data2vec2_compat(model_cfg, _pcfg(data2vec2=True, **pcfg_over))
    # Inert when data2vec2 is off.
    d2v2.validate_data2vec2_compat(model_cfg, _pcfg(**pcfg_over))


@pytest.mark.parametrize(
    "pcfg_over",
    [
        {},
        dict(compile_mode="default"),
        dict(compile_mode="max-autotune-no-cudagraphs"),
        # The shorthand leaves compile_mode None; the pipeline maps it to
        # max-autotune-no-cudagraphs.
        dict(use_compile_max_autotune=True),
    ],
)
def test_compat_allows_modes_without_cudagraphs(pcfg_over):
    from types import SimpleNamespace

    cfg = _pcfg(data2vec2=True, **pcfg_over)
    if pcfg_over.get("use_compile_max_autotune"):
        assert cfg.compile_mode is None
    d2v2.validate_data2vec2_compat(SimpleNamespace(), cfg)


def test_teacher_is_frozen_eval_copy_outside_the_student(tokenizer):
    model = _model(tokenizer)
    keys = set(model.state_dict())
    teacher = d2v2.build_teacher(model)
    head = d2v2.build_head(32, 2, seed=0)
    assert set(model.state_dict()) == keys
    assert all(m is not teacher and m is not head for m in model.modules())
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    for (n, tp), (_, sp) in zip(teacher.named_parameters(), model.named_parameters()):
        assert torch.equal(tp, sp) and tp.data_ptr() != sp.data_ptr(), n


def test_ema_update_math_frozen_and_fp32_check(tokenizer):
    student = _model(tokenizer, seed=0)
    teacher = d2v2.build_teacher(_model(tokenizer, seed=1))
    t0 = {n: p.clone() for n, p in teacher.named_parameters()}
    s = dict(student.named_parameters())
    d2v2.ema_update(teacher, student, 0.9)
    for n, p in teacher.named_parameters():
        assert torch.allclose(p, 0.9 * t0[n] + 0.1 * s[n], atol=1e-6), n
    t1 = {n: p.clone() for n, p in teacher.named_parameters()}
    d2v2.ema_update(teacher, student, 1.0)  # frozen teacher: no change
    assert all(torch.equal(p, t1[n]) for n, p in teacher.named_parameters())
    teacher.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="fp32"):
        d2v2.ema_update(teacher, student, 0.9)


def test_sync_teacher_state_copies_buffers_and_repo_flag(tokenizer):
    student = _model(tokenizer, use_prores=True, prores_T=10)
    teacher = d2v2.build_teacher(student)
    bufs = [n for n, _ in student.named_buffers()]
    assert any("prores" in n for n in bufs)
    for _, b in student.named_buffers():
        if b.is_floating_point():
            b.add_(0.25)
    student.model.repo_active = not getattr(student.model, "repo_active", False)
    d2v2.sync_teacher_state(teacher, student)
    sb = dict(student.named_buffers())
    for n, b in teacher.named_buffers():
        assert torch.equal(b, sb[n]), n
    assert teacher.model.repo_active == student.model.repo_active


def test_ema_rejects_mismatched_shapes(tokenizer):
    student = _model(tokenizer)
    other = d2v2.build_teacher(_model(tokenizer, intermediate_size=96))
    with pytest.raises(RuntimeError):
        d2v2.check_matching_shards(other, student)
    with pytest.raises(RuntimeError):
        d2v2.ema_update(other, student, 0.9)


def test_start_teacher_copies_params_buffers_and_repo_flag(tokenizer):
    """Warm start: the teacher becomes an exact copy of the student."""
    student = _model(tokenizer, seed=0, use_prores=True, prores_T=10,
                     use_repo=True, repo_after_n_layers=1)
    teacher = d2v2.build_teacher(_model(tokenizer, seed=1, use_prores=True, prores_T=10,
                                        use_repo=True, repo_after_n_layers=1))
    for _, b in student.named_buffers():
        if b.is_floating_point():
            b.add_(0.25)
    student.model.repo_active = not teacher.model.repo_active
    d2v2.start_teacher(teacher, student)
    s = dict(student.named_parameters())
    for n, p in teacher.named_parameters():
        assert torch.equal(p, s[n]) and p.data_ptr() != s[n].data_ptr(), n
    assert not any(p.requires_grad for p in teacher.parameters())
    sb = dict(student.named_buffers())
    for n, b in teacher.named_buffers():
        assert torch.equal(b, sb[n]), n
    assert teacher.model.repo_active == student.model.repo_active


def test_anneal_counts_from_the_start():
    # ema_updates is 0 at the start step, so the first EMA after it uses the
    # start decay; anneal 0 is the end decay from the first update.
    assert d2v2.ema_decay(0, 0.9, 0.99, 10) == 0.9
    assert d2v2.ema_decay(0, 0.5, 0.99, 0) == 0.99


def test_segments_packed_with_padded_cu_seqlens_and_dummy_tail():
    # three sequences (3, 2, 4 tokens), a dummy filler of 3, and cu_seqlens
    # right-padded with the repeated end value, as the packed collator does.
    cu = torch.tensor([0, 3, 5, 9, 12, 12, 12], dtype=torch.int32)
    batch = dict(input_ids=torch.zeros(12, dtype=torch.long), cu_seqlens=cu)
    seg, n, valid = d2v2.batch_segments(batch)
    assert n == 6 and valid is None
    assert seg.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3]


def test_segments_padded_rows():
    batch = dict(input_ids=torch.zeros(2, 3), attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]))
    seg, n, valid = d2v2.batch_segments(batch)
    assert n == 2 and seg.tolist() == [0, 0, 0, 1, 1, 1]
    assert valid.tolist() == [True, True, False, True, True, True]


def test_make_targets_is_the_average_of_per_sequence_instance_norms():
    g = torch.Generator().manual_seed(0)
    lens = [5, 3, 4]
    states = [torch.randn(sum(lens), 8, generator=g) * 3 + 1 for _ in range(3)]
    seg = torch.repeat_interleave(torch.arange(3), torch.tensor(lens))
    got = d2v2.make_targets(states, seg, 3)
    ref = torch.zeros_like(got)
    for h in states:
        parts = torch.split(h, lens)
        normed = [F.instance_norm(p.T.unsqueeze(0), eps=1e-5)[0].T for p in parts]
        ref += torch.cat(normed)
    assert torch.allclose(got, ref / 3, atol=1e-5)


def test_make_targets_ignores_pad_tokens():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2 * 4, 6, generator=g)
    valid = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool)
    seg = torch.arange(2).repeat_interleave(4)
    got = d2v2.make_targets([h], seg, 2, valid)
    h2 = h.clone()
    h2[3] = 1e4  # changing the pad token must not move the real tokens
    got2 = d2v2.make_targets([h2], seg, 2, valid)
    assert torch.allclose(got[valid], got2[valid])
    ref0 = F.instance_norm(h[:3].T.unsqueeze(0), eps=1e-5)[0].T
    assert torch.allclose(got[:3], ref0, atol=1e-5)


def test_latent_loss_is_the_data2vec2_formula():
    g = torch.Generator().manual_seed(0)
    pred, target = torch.randn(6, 4, generator=g), torch.randn(6, 4, generator=g)
    mask = torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.bool)
    got = d2v2.latent_loss(pred, target, mask, scale=0.5)
    ref = ((pred - target) ** 2).sum(-1)[mask].mean() * 0.5
    assert torch.allclose(got, ref)
    assert d2v2.latent_loss(pred, target, torch.zeros(6, dtype=torch.bool), 1.0) == 0
    # the target never gets a gradient
    p = pred.clone().requires_grad_()
    t = target.clone().requires_grad_()
    d2v2.latent_loss(p, t, mask, 1.0).backward()
    assert p.grad is not None and t.grad is None


def test_target_std_of_normed_targets_is_about_one():
    g = torch.Generator().manual_seed(0)
    t = torch.randn(4000, 8, generator=g)
    assert abs(d2v2.target_std(t, torch.ones(4000, dtype=torch.bool)).item() - 1) < 0.05


@pytest.mark.parametrize("layers, n_params", [(1, 32 * 32 + 32), (2, 32 * 64 + 64 + 64 * 32 + 32)])
def test_head_shapes_names_and_flops(layers, n_params):
    head = d2v2.RegressionHead(32, layers)
    assert sum(p.numel() for p in head.parameters()) == n_params
    names = [n for n, _ in head.named_parameters()]
    assert all(n.startswith("fc") for n in names)
    assert head(torch.randn(5, 32)).shape == (5, 32)
    macs = n_params - (32 if layers == 1 else 96)  # minus biases
    assert d2v2.head_flops_per_token(32, layers) == 6 * macs
    assert d2v2.head_flops_per_token(768, 2) == 24 * 768 ** 2


def test_build_head_does_not_move_the_global_rng():
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    h1 = d2v2.build_head(16, 2, seed=1)
    b = torch.rand(3)
    h2 = d2v2.build_head(16, 2, seed=1)
    assert torch.equal(a, b)
    for p1, p2 in zip(h1.parameters(), h2.parameters()):
        assert torch.equal(p1, p2)


def test_optimizer_view_and_joint_module_keep_student_fqns(tokenizer):
    model = _model(tokenizer)
    head = d2v2.build_head(32, 2, seed=0)
    view = d2v2.OptimizerParamView(model, head)
    names = [n for n, _ in view.named_parameters()]
    student_names = [n for n, _ in model.named_parameters()]
    assert names[: len(student_names)] == student_names
    assert names[len(student_names):] == [f"d2v2_head.{n}" for n, _ in head.named_parameters()]
    assert view.config is model.config  # everything else falls through
    joint = d2v2.JointStateModule(model, head)
    assert [n for n, _ in joint.named_parameters()] == names


def test_state_round_trip_and_missing_file(tokenizer, tmp_path):
    model = _model(tokenizer)
    teacher = d2v2.build_teacher(model)
    head = d2v2.build_head(32, 2, seed=0)
    state = d2v2.data2vec2_state_dict(teacher, head, ema_updates=7, fsdp=False)
    d2v2.save_data2vec2_state(state, tmp_path)
    teacher2 = d2v2.build_teacher(_model(tokenizer, seed=3))
    head2 = d2v2.build_head(32, 2, seed=9)
    n = d2v2.load_data2vec2_state(tmp_path, teacher2, head2, fsdp=False, device="cpu")
    assert n == 7
    for a, b in zip(teacher.state_dict().values(), teacher2.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(head.state_dict().values(), head2.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(FileNotFoundError, match="data2vec2"):
        d2v2.load_data2vec2_state(tmp_path / "nope", teacher2, head2, fsdp=False, device="cpu")


def test_state_started_flag_and_version_1_files(tokenizer, tmp_path):
    model = _model(tokenizer)
    teacher = d2v2.build_teacher(model)
    head = d2v2.build_head(32, 2, seed=0)
    for started in (False, True):
        d2v2.save_data2vec2_state(
            d2v2.data2vec2_state_dict(teacher, head, ema_updates=0, fsdp=False,
                                      started=started), tmp_path)
        assert d2v2.data2vec2_started(tmp_path) is started
    # A Stage 0 (version 1) file has no flag: those runs started at setup.
    state = d2v2.data2vec2_state_dict(teacher, head, ema_updates=3, fsdp=False)
    state["version"] = 1
    del state["started"]
    d2v2.save_data2vec2_state(state, tmp_path)
    assert d2v2.data2vec2_started(tmp_path) is True
    assert d2v2.load_data2vec2_state(tmp_path, teacher, head, fsdp=False, device="cpu") == 3
    # Missing file: True here, load_data2vec2_state raises.
    assert d2v2.data2vec2_started(tmp_path / "nope") is True
    state["version"] = 99
    d2v2.save_data2vec2_state(state, tmp_path)
    with pytest.raises(RuntimeError, match="version"):
        d2v2.data2vec2_started(tmp_path)


# ---------------------------------------------------------------------------
# Commit 4: training pipeline (CPU end-to-end; torch.compile made the identity)
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

MAX_LEN = 32
_ON = dict(data2vec2=True, d2v2_ema_decay_start=0.5, d2v2_ema_decay_end=0.9,
           d2v2_ema_anneal_steps=2)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from tests.data.datasets.mixture_sources import plain_source

    return plain_source(tmp_path_factory.mktemp("d2v2") / "ds", n_train=24, tag=4,
                        max_len=MAX_LEN)


def _run(monkeypatch, tokenizer, dataset, ckp_dir, steps, resume=None, model_over=None,
         resume_mode="continue", resume_kw=None, **over):
    import nanoplm.pretraining.pure_pipeline as pp
    from nanoplm.cli.pretrain import _populate_batch_setup
    from nanoplm.data.infra.manifest import read_manifest
    from nanoplm.pretraining.config import ResumeConfig

    monkeypatch.setattr(pp.wandb, "init", lambda *a, **k: None)
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    monkeypatch.setattr(torch, "compile", lambda m=None, *a, **k: m)
    monkeypatch.setattr(pp, "get_device", lambda: "cpu")
    gbt = 4 * MAX_LEN
    kw = dict(
        dataset_dir=str(dataset), ckp_dir=str(ckp_dir), micro_batch_seqs=4,
        global_batch_tokens=gbt, warmup_steps=1, lr_schedule="warmup_stable",
        train_tokens=gbt * steps, bf16=False, tf32=False, use_packing=False,
        use_static_inp_size=False, multi_gpu=False, world_size=1, num_workers=0,
        eval_steps=10**7, save_steps=10**7, logging_steps=1, seed=7, optimizer="adamw",
        adam_learning_rate=1e-3,
    )
    kw.update(over)
    cfg = PretrainingConfig(**kw)
    _populate_batch_setup(cfg)
    rc = (ResumeConfig(is_resume=True, checkpoint_dir=str(resume), mode=resume_mode,
                       **(resume_kw or {}))
          if resume else None)
    import torch._dynamo.config as dynamo_config
    saved = {n: getattr(dynamo_config, n)
             for n in ("recompile_limit", "accumulated_recompile_limit")}
    try:
        pp.run_pure_pretraining(_model(tokenizer, seed=3, **(model_over or {})), cfg,
                                read_manifest(dataset), resume_config=rc)
    finally:
        for n, v in saved.items():
            setattr(dynamo_config, n, v)
    phase = "final" if resume and resume_mode == "decay" else "stable-end"
    hits = sorted(Path(ckp_dir).glob(f"*/checkpoint-{phase}"))
    assert len(hits) == 1, hits
    return hits[0]


def _student(ckpt):
    return torch.load(ckpt / "pytorch_model.bin", weights_only=True)


def test_e2e_lambda_zero_matches_off(monkeypatch, tokenizer, dataset, tmp_path):
    """lambda = 0: teacher forward, head, return_hidden, the head in clipping
    and the optimizer, and the EMA change nothing about the student."""
    off = _run(monkeypatch, tokenizer, dataset, tmp_path / "off", 4)
    on = _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 4, d2v2_lambda=0.0, **_ON)
    a, b = _student(off), _student(on)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert not (off / d2v2.DATA2VEC2_STATE_FILE).exists()
    assert (on / d2v2.DATA2VEC2_STATE_FILE).exists()


def test_e2e_latent_changes_the_student(monkeypatch, tokenizer, dataset, tmp_path):
    off = _run(monkeypatch, tokenizer, dataset, tmp_path / "off", 3)
    on = _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 3, d2v2_lambda=0.1, **_ON)
    a, b = _student(off), _student(on)
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_e2e_trains_saves_and_resumes(monkeypatch, tokenizer, dataset, tmp_path):
    ckpt = _run(monkeypatch, tokenizer, dataset, tmp_path / "a", 4, **_ON)

    # eval loads the student strictly: no teacher/head keys leaked in
    sd = _student(ckpt)
    _model(tokenizer).load_state_dict(sd, strict=True)

    state = torch.load(ckpt / d2v2.DATA2VEC2_STATE_FILE, weights_only=True)
    assert state["ema_updates"] == 4
    assert set(state["teacher"]) == set(sd)
    assert any(not torch.equal(state["teacher"][k], sd[k]) for k in sd)  # EMA lags
    init_head = d2v2.build_head(32, 2, seed=7).state_dict()
    assert set(state["head"]) == set(init_head)
    assert any(not torch.equal(state["head"][k], init_head[k]) for k in init_head)  # trained

    loaded = {}
    orig = d2v2.load_data2vec2_state

    def _spy(path, teacher, head, **kw):
        n = orig(path, teacher, head, **kw)
        loaded["teacher"] = {k: v.clone() for k, v in teacher.state_dict().items()}
        loaded["n"] = n
        return n

    monkeypatch.setattr(d2v2, "load_data2vec2_state", _spy)
    ckpt_b = _run(monkeypatch, tokenizer, dataset, tmp_path / "b", 6, resume=ckpt, **_ON)
    assert loaded["n"] == 4
    for k, v in state["teacher"].items():
        assert torch.equal(loaded["teacher"][k], v), k
    state_b = torch.load(ckpt_b / d2v2.DATA2VEC2_STATE_FILE, weights_only=True)
    assert state_b["ema_updates"] == 6  # the count continues, it does not restart


def test_e2e_resume_from_a_run_without_data2vec2_raises(monkeypatch, tokenizer, dataset, tmp_path):
    off = _run(monkeypatch, tokenizer, dataset, tmp_path / "off", 2)
    with pytest.raises((FileNotFoundError, RuntimeError), match="data2vec2"):
        _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 4, resume=off, **_ON)


def test_e2e_ema_decay_follows_the_update_count(monkeypatch, tokenizer, dataset, tmp_path):
    decays = []
    orig = d2v2.ema_update

    def _ema(teacher, student, decay):
        decays.append(decay)
        return orig(teacher, student, decay)

    monkeypatch.setattr(d2v2, "ema_update", _ema)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "e", 4, **_ON)
    assert decays == pytest.approx([0.5, 0.7, 0.9, 0.9])


def test_e2e_ema_never_right_after_eval(monkeypatch, tokenizer, dataset, tmp_path):
    """Every EMA must run on a student with no eval forward since its last
    synced backward: under FSDP with reshard_after_forward=False an eval
    leaves unsharded params behind and the local-shard EMA would fail."""
    import nanoplm.pretraining.pure_pipeline as pp

    state = {"eval_since_backward": False, "emas": 0, "evals": 0}
    evaluate, clip, ema = pp._evaluate, torch.nn.utils.clip_grad_norm_, d2v2.ema_update

    def _evaluate(*a, **k):
        state["eval_since_backward"] = True
        state["evals"] += 1
        return evaluate(*a, **k)

    def _clip(*a, **k):  # the step boundary, after the synced backward
        state["eval_since_backward"] = False
        return clip(*a, **k)

    def _ema(*a, **k):
        assert not state["eval_since_backward"], "EMA after an eval forward"
        state["emas"] += 1
        return ema(*a, **k)

    monkeypatch.setattr(pp, "_evaluate", _evaluate)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _clip)
    monkeypatch.setattr(d2v2, "ema_update", _ema)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "e", 4, eval_steps=1, **_ON)
    assert state["emas"] == 4 and state["evals"] >= 3


def _spy_teacher(monkeypatch):
    """At each teacher forward, record whether teacher and student agree on
    buffers and the RePO flag, and whether their params are equal."""
    import nanoplm.pretraining.pure_pipeline as pp

    seen = {"calls": []}
    build = d2v2.build_teacher

    def _build(student):
        seen["student"] = student
        return build(student)

    targets = pp._d2v2_teacher_targets

    def _targets(batch, fwd_kwargs, teacher_fwd, *a, **k):
        s, t = seen["student"], teacher_fwd
        if not s.training:  # an eval forward (the eval latent metric), not a step
            return targets(batch, fwd_kwargs, teacher_fwd, *a, **k)
        seen["calls"].append(dict(
            same_params=all(torch.equal(p, q) for p, q in zip(t.parameters(), s.parameters())),
            same_buffers=all(torch.equal(b, c) for b, c in zip(t.buffers(), s.buffers())),
            repo=(t.model.repo_active, s.model.repo_active),
            teacher_training=t.training,
        ))
        return targets(batch, fwd_kwargs, teacher_fwd, *a, **k)

    monkeypatch.setattr(d2v2, "build_teacher", _build)
    monkeypatch.setattr(pp, "_d2v2_teacher_targets", _targets)
    return seen


def test_e2e_teacher_starts_as_the_student_then_lags(monkeypatch, tokenizer, dataset, tmp_path):
    seen = _spy_teacher(monkeypatch)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "t", 3, **_ON)
    # Step 0 runs at LR 0 (warmup: lr = step / warmup_steps), so the student
    # and hence the EMA teacher are unchanged at step 1; they part at step 2.
    assert [c["same_params"] for c in seen["calls"]] == [True, True, False]
    assert not any(c["teacher_training"] for c in seen["calls"])


def test_e2e_teacher_tracks_prores_and_repo(monkeypatch, tokenizer, dataset, tmp_path):
    """The teacher computes targets with the student's current ProRes alphas
    (non-persistent buffer) and RePO flag (Python attribute), in a fresh run
    and right after resume."""
    over = dict(repo_rope_warmup_steps=2, **_ON)
    model_over = dict(use_prores=True, prores_T=1, use_repo=True, repo_after_n_layers=1)
    seen = _spy_teacher(monkeypatch)
    ckpt = _run(monkeypatch, tokenizer, dataset, tmp_path / "a", 3, model_over=model_over, **over)
    seen_b = _spy_teacher(monkeypatch)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "b", 5, resume=ckpt,
         model_over=model_over, **over)
    for calls in (seen["calls"], seen_b["calls"]):
        assert calls
        for i, c in enumerate(calls):
            assert c["same_buffers"], i
            assert c["repo"][0] == c["repo"][1], (i, c["repo"])
    assert any(not c["repo"][0] for c in seen["calls"])  # RePO flips mid-run
    assert all(c["repo"][0] for c in seen_b["calls"])


# ---------------------------------------------------------------------------
# Stage 1: warm start (d2v2_start_step)
# ---------------------------------------------------------------------------

import contextlib  # noqa: E402
import logging  # noqa: E402


@contextlib.contextmanager
def _logs():
    """INFO+ messages of the nanoplm logger (it does not propagate)."""
    msgs: list[str] = []
    handler = logging.Handler(level=logging.INFO)
    handler.emit = lambda r: msgs.append(r.getMessage())
    lg = logging.getLogger("nanoplm")
    lg.addHandler(handler)
    try:
        yield msgs
    finally:
        lg.removeHandler(handler)


def _step_lines(msgs):
    """{step: line} of the per-step training log lines."""
    import re

    out = {}
    for m in msgs:
        hit = re.match(r"\[step (\d+)/\d+\] loss=", m)
        if hit:
            out[int(hit.group(1))] = m
    return out


def _spy_start(monkeypatch):
    calls = []
    orig = d2v2.start_teacher

    def _start(teacher, student):
        orig(teacher, student)
        calls.append(all(torch.equal(p, q) for p, q in
                         zip(teacher.parameters(), student.parameters())))

    monkeypatch.setattr(d2v2, "start_teacher", _start)
    return calls


def _d2v2_state(ckpt):
    return torch.load(ckpt / d2v2.DATA2VEC2_STATE_FILE, weights_only=True)


_WARM = dict(_ON, d2v2_lambda=0.1)


def test_e2e_delayed_start_matches_off_before_start(monkeypatch, tokenizer, dataset, tmp_path):
    """MLM-only for the first N steps (student bit-identical to data2vec2
    off), teacher = student at N, the latent from step N + 1."""
    off2 = _run(monkeypatch, tokenizer, dataset, tmp_path / "off2", 2)
    off4 = _run(monkeypatch, tokenizer, dataset, tmp_path / "off4", 4)
    with _logs() as msgs:
        on = _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 4, save_steps=2,
                  d2v2_start_step=2, **_WARM)
    at_start = on.parent / "checkpoint-2"
    a, b = _student(off2), _student(at_start)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # Saved right after the start: the teacher is the student, no EMA yet.
    state = _d2v2_state(at_start)
    assert state["started"] is True and state["ema_updates"] == 0
    for k, v in b.items():
        assert torch.equal(state["teacher"][k], v), k
    # The latent changes the student after the start.
    assert any(not torch.equal(_student(off4)[k], _student(on)[k]) for k in a)
    assert _d2v2_state(on)["ema_updates"] == 2
    assert "[step 2] data2vec2 started" in msgs
    lines = _step_lines(msgs)
    assert sorted(lines) == [1, 2, 3, 4]
    for step, line in lines.items():
        assert ("d2v2=" in line) == (step > 2), line


def test_e2e_delayed_start_skips_teacher_hidden_and_ema_before_start(
        monkeypatch, tokenizer, dataset, tmp_path):
    import nanoplm.pretraining.pure_pipeline as pp

    seen = {"targets": [], "emas": 0}
    targets, ema = pp._d2v2_teacher_targets, d2v2.ema_update
    student = {}
    build = d2v2.build_teacher

    def _build(m):
        student["m"] = m
        return build(m)

    def _targets(*a, **k):
        seen["targets"].append(student["m"].training)
        return targets(*a, **k)

    def _ema(*a, **k):
        seen["emas"] += 1
        return ema(*a, **k)

    monkeypatch.setattr(d2v2, "build_teacher", _build)
    monkeypatch.setattr(pp, "_d2v2_teacher_targets", _targets)
    monkeypatch.setattr(d2v2, "ema_update", _ema)
    starts = _spy_start(monkeypatch)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "w", 3, d2v2_start_step=2, **_WARM)
    # One training teacher forward (step 3; the rest are the final eval's);
    # start_teacher's own decay-0 ema_update plus one EMA after step 3.
    assert [t for t in seen["targets"] if t] == [True]
    assert seen["emas"] == 2
    assert starts == [True]


def _optim_state_count(ckpt):
    return len(torch.load(ckpt / "optimizer.pt", weights_only=True)["state"])


def test_e2e_head_has_no_optimizer_state_before_the_start(monkeypatch, tokenizer, dataset, tmp_path):
    off = _run(monkeypatch, tokenizer, dataset, tmp_path / "off", 1)
    on = _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 3, save_steps=1,
              d2v2_start_step=2, **_WARM)
    n_student = _optim_state_count(off)
    n_head = len(list(d2v2.build_head(32, 2, seed=0).parameters()))
    # Step 2 starts data2vec at its end; the head's first gradient is step 3.
    assert _optim_state_count(on.parent / "checkpoint-1") == n_student
    assert _optim_state_count(on.parent / "checkpoint-2") == n_student
    assert _optim_state_count(on) == n_student + n_head
    init_head = d2v2.build_head(32, 2, seed=7).state_dict()
    head2 = _d2v2_state(on.parent / "checkpoint-2")["head"]
    assert all(torch.equal(head2[k], v) for k, v in init_head.items())  # untouched
    assert _d2v2_state(on.parent / "checkpoint-1")["started"] is False


def test_e2e_resume_before_the_start_starts_at_n(monkeypatch, tokenizer, dataset, tmp_path):
    with _logs() as msgs:
        early = _run(monkeypatch, tokenizer, dataset, tmp_path / "a", 2,
                     d2v2_start_step=4, **_WARM)
    assert any("d2v2_start_step=4 >= total_steps=2" in m for m in msgs)
    state = _d2v2_state(early)
    assert state["started"] is False and state["ema_updates"] == 0
    assert not any("data2vec2 started" in m for m in msgs)

    starts = _spy_start(monkeypatch)
    with _logs() as msgs:
        ckpt = _run(monkeypatch, tokenizer, dataset, tmp_path / "b", 6, resume=early,
                    d2v2_start_step=4, **_WARM)
    assert starts == [True]
    assert "[step 4] data2vec2 started" in msgs
    assert not any("d2v2_start_step=4 >=" in m for m in msgs)
    state = _d2v2_state(ckpt)
    assert state["started"] is True and state["ema_updates"] == 2
    lines = _step_lines(msgs)
    assert sorted(lines) == [3, 4, 5, 6]
    for step, line in lines.items():
        assert ("d2v2=" in line) == (step > 4), line


def test_e2e_decay_resume_before_the_start_raises(monkeypatch, tokenizer, dataset, tmp_path):
    """Decay resets global_step, so a not-yet-started checkpoint is refused
    before any model or optimizer state is loaded."""
    import nanoplm.pretraining.pure_pipeline as pp

    early = _run(monkeypatch, tokenizer, dataset, tmp_path / "a", 2,
                 d2v2_start_step=4, **_WARM)
    assert _d2v2_state(early)["started"] is False

    loads = []
    monkeypatch.setattr(pp, "_load_checkpoint", lambda *a, **k: loads.append(1))
    with pytest.raises(ValueError, match=r"saved before data2vec2 started "
                       r"\(d2v2_start_step=4 not reached\).*mode: continue"):
        _run(monkeypatch, tokenizer, dataset, tmp_path / "b", 6, resume=early,
             resume_mode="decay", resume_kw=dict(decay_steps=2, lr_decay_to_fraction=0.1),
             d2v2_start_step=4, **_WARM)
    assert loads == []


@pytest.mark.parametrize("mode", ["continue", "decay"])
def test_e2e_resume_after_the_start_keeps_the_teacher(monkeypatch, tokenizer, dataset, tmp_path, mode):
    """No re-copy and the EMA count goes on, also when a decay resume resets
    global_step below d2v2_start_step."""
    started = _run(monkeypatch, tokenizer, dataset, tmp_path / "a", 4,
                   d2v2_start_step=2, **_WARM)
    state = _d2v2_state(started)
    assert state["started"] is True and state["ema_updates"] == 2

    starts = _spy_start(monkeypatch)
    decays = []
    orig = d2v2.ema_update

    def _ema(teacher, student, decay):
        decays.append(decay)
        return orig(teacher, student, decay)

    monkeypatch.setattr(d2v2, "ema_update", _ema)
    resume_kw = dict(decay_steps=2, lr_decay_to_fraction=0.1) if mode == "decay" else None
    with _logs() as msgs:
        ckpt = _run(monkeypatch, tokenizer, dataset, tmp_path / "b", 6, resume=started,
                    resume_mode=mode, resume_kw=resume_kw, d2v2_start_step=2, **_WARM)
    assert starts == []
    assert not any("data2vec2 started" in m for m in msgs)
    assert _d2v2_state(ckpt)["ema_updates"] == 4
    assert decays == pytest.approx([0.9, 0.9])  # anneal (2 updates) already done
    assert all("d2v2=" in line for line in _step_lines(msgs).values())


def test_e2e_start_step_zero_starts_at_setup(monkeypatch, tokenizer, dataset, tmp_path):
    """d2v2_start_step 0 is Stage 0: teacher = the build-time copy, no
    start_teacher call, latent from step 1."""
    starts = _spy_start(monkeypatch)
    with _logs() as msgs:
        ckpt = _run(monkeypatch, tokenizer, dataset, tmp_path / "z", 2, **_WARM)
    assert starts == []
    assert not any("data2vec2 started" in m for m in msgs)
    state = _d2v2_state(ckpt)
    assert state["started"] is True and state["ema_updates"] == 2
    assert all("d2v2=" in line for line in _step_lines(msgs).values())


# ---------------------------------------------------------------------------
# Commit 5: eval metric
# ---------------------------------------------------------------------------


def _spy_evaluate(monkeypatch):
    import nanoplm.pretraining.pure_pipeline as pp

    seen = []
    evaluate = pp._evaluate

    def _evaluate(*a, **k):
        loss = evaluate(*a, **k)
        aux = k.get("d2v2_aux")
        seen.append((loss, None if aux is None else aux.get("loss")))
        return loss

    monkeypatch.setattr(pp, "_evaluate", _evaluate)
    return seen


def test_e2e_eval_reports_latent_and_keeps_the_mlm_eval_loss(monkeypatch, tokenizer, dataset, tmp_path):
    seen = _spy_evaluate(monkeypatch)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "off", 3, eval_steps=1)
    seen_off = list(seen)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "on", 3, eval_steps=1,
         d2v2_lambda=0.0, **_ON)
    seen_on = seen[len(seen_off):]
    assert len(seen_off) == len(seen_on) >= 2
    for (mlm_off, aux_off), (mlm_on, aux_on) in zip(seen_off, seen_on):
        assert aux_off is None
        assert mlm_on == mlm_off  # same student at lambda 0, same eval masks
        assert aux_on is not None and math.isfinite(aux_on) and aux_on > 0


# ---------------------------------------------------------------------------
# Stage 1: eval metric and the FSDP-path optimizer restore before the start
# ---------------------------------------------------------------------------


def test_e2e_eval_latent_only_once_started(monkeypatch, tokenizer, dataset, tmp_path):
    seen = _spy_evaluate(monkeypatch)
    _run(monkeypatch, tokenizer, dataset, tmp_path / "w", 4, eval_steps=1,
         d2v2_start_step=2, **_WARM)
    # Evals at steps 1..4 (+ the final one): no latent before the start,
    # then at every eval from the start step on.
    aux = [a for _, a in seen]
    assert len(aux) >= 4
    assert aux[0] is None
    assert all(a is not None and math.isfinite(a) for a in aux[1:])


def _joint_optim_checkpoint(tokenizer, tmp_path, head_steps: bool):
    """A checkpoint dir whose optimizer.pt is FQN-keyed, as FSDP saves it;
    the head has optimizer state only if ``head_steps``."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
    )

    model = _model(tokenizer)
    head = d2v2.build_head(32, 2, seed=0)
    opt = torch.optim.AdamW(list(d2v2.OptimizerParamView(model, head).parameters()))
    batch, _ = _batch(tokenizer)
    out = model(**batch, return_hidden=head_steps)
    loss = out.loss + (head(out.hidden).pow(2).mean() if head_steps else 0.0)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    joint = d2v2.JointStateModule(model, head)
    osd = get_optimizer_state_dict(joint, opt, options=StateDictOptions(full_state_dict=True))
    assert any(k.startswith(d2v2.HEAD_PREFIX) for k in osd["state"]) == head_steps
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    torch.save(osd, tmp_path / "optimizer.pt")
    return model, opt


def _load_on_the_fsdp_path(monkeypatch, tokenizer, ckpt, started):
    """_load_checkpoint's FSDP branch (FQN-keyed optimizer restore through
    JointStateModule) on plain CPU modules: only the is_initialized gate is
    faked, no collective runs on this path."""
    import nanoplm.pretraining.pure_pipeline as pp

    monkeypatch.setattr(pp.dist, "is_initialized", lambda: True)
    model = _model(tokenizer, seed=5)
    head = d2v2.build_head(32, 2, seed=5)
    opt = torch.optim.AdamW(list(d2v2.OptimizerParamView(model, head).parameters()))
    joint = d2v2.JointStateModule(model, head)
    pp._load_checkpoint(model, opt, None, ckpt, "cpu", distributed=True,
                        load_scheduler=False, distributed_mode="fsdp",
                        optim_model=joint, d2v2_started=started)
    return model, head, opt


def test_resume_before_the_start_restores_the_student_and_leaves_the_head_fresh(
        monkeypatch, tokenizer, tmp_path):
    saved_model, saved_opt = _joint_optim_checkpoint(tokenizer, tmp_path, head_steps=False)
    model, head, opt = _load_on_the_fsdp_path(monkeypatch, tokenizer, tmp_path, started=False)
    for p, q in zip(model.parameters(), saved_model.parameters()):
        assert torch.equal(opt.state[p]["exp_avg"], saved_opt.state[q]["exp_avg"])
        assert torch.equal(opt.state[p]["step"], saved_opt.state[q]["step"])
    # No zero state from torch's _init_optim_state either: as never stepped.
    assert not any(p in opt.state for p in head.parameters())
    assert all(p.requires_grad for p in head.parameters())


def test_resume_after_the_start_still_requires_head_optimizer_state(
        monkeypatch, tokenizer, tmp_path):
    _joint_optim_checkpoint(tokenizer, tmp_path, head_steps=False)
    with pytest.raises(RuntimeError, match="has no state for"):
        _load_on_the_fsdp_path(monkeypatch, tokenizer, tmp_path, started=True)


def test_resume_after_the_start_restores_head_optimizer_state(monkeypatch, tokenizer, tmp_path):
    _, saved_opt = _joint_optim_checkpoint(tokenizer, tmp_path, head_steps=True)
    _, head, opt = _load_on_the_fsdp_path(monkeypatch, tokenizer, tmp_path, started=True)
    saved_head = list(saved_opt.state.values())[-len(list(head.parameters())):]
    for p, st in zip(head.parameters(), saved_head):
        assert torch.equal(opt.state[p]["exp_avg"], st["exp_avg"])


class _FakeFSDP:
    """Stand-in for an FSDP2 root (patched in as ``pp.FSDPModule``): an
    unshard swaps new Parameter objects onto the modules, as FSDPParam.
    to_unsharded does; reshard() swaps the sharded (optimizer) ones back."""

    def fake_unshard(self):
        if getattr(self, "_fake_sharded", None) is None:
            self._fake_sharded = {}
            for m in self.modules():
                for n, p in list(m._parameters.items()):
                    if p is not None:
                        self._fake_sharded[(m, n)] = p
                        m._parameters[n] = torch.nn.Parameter(p.detach().clone())

    def reshard(self):
        for (m, n), p in (getattr(self, "_fake_sharded", None) or {}).items():
            m._parameters[n] = p
        self._fake_sharded = None


def _fake_fsdp_head(monkeypatch, head, unshard_on_forward=False):
    import nanoplm.pretraining.pure_pipeline as pp

    monkeypatch.setattr(pp, "FSDPModule", _FakeFSDP)
    head.__class__ = type("FakeFSDPHead", (_FakeFSDP, type(head)), {})
    if unshard_on_forward:  # reshard_after_forward=False root: stays unsharded
        head.register_forward_pre_hook(lambda m, a: m.fake_unshard())
    return head


def _stepped_joint(tokenizer):
    model = _model(tokenizer)
    head = d2v2.build_head(32, 2, seed=0)
    opt = torch.optim.AdamW(list(d2v2.OptimizerParamView(model, head).parameters()))
    batch, _ = _batch(tokenizer)
    out = model(**batch, return_hidden=True)
    (out.loss + head(out.hidden).pow(2).mean()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return model, head, opt


def test_save_after_eval_reshards_the_unsharded_head(monkeypatch, tokenizer, tmp_path):
    """Crash at the step-5000 save right after eval: the head (its own FSDP
    root, reshard_after_forward=False) kept its unsharded params from the
    eval forward, so get_optimizer_state_dict found no FQN for its state."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
    )

    import nanoplm.pretraining.pure_pipeline as pp

    model, head, opt = _stepped_joint(tokenizer)
    _fake_fsdp_head(monkeypatch, head)
    joint = d2v2.JointStateModule(model, head)
    head.fake_unshard()
    with pytest.raises(KeyError):  # the bug, without the reshard
        get_optimizer_state_dict(joint, opt, options=StateDictOptions(full_state_dict=True))

    seen = {}
    real = pp.get_optimizer_state_dict

    def spy(m, o, options):
        seen["sharded"] = head._fake_sharded is None
        return real(m, o, options=StateDictOptions(full_state_dict=True))

    monkeypatch.setattr(pp, "get_optimizer_state_dict", spy)
    monkeypatch.setattr(pp, "get_model_state_dict", lambda m, options: {})
    pp._save_checkpoint(model, opt, None, 1, 0, str(tmp_path), 1, 1, 1,
                        distributed=True, is_main=False, distributed_mode="fsdp",
                        optim_model=joint)
    assert seen["sharded"] is True


def test_evaluate_reshards_the_fsdp_head_after_the_latent_metric(monkeypatch, tokenizer):
    import nanoplm.pretraining.pure_pipeline as pp

    model, head, opt = _stepped_joint(tokenizer)
    _fake_fsdp_head(monkeypatch, head, unshard_on_forward=True)
    sharded = [p for p in head.parameters()]
    teacher = d2v2.build_teacher(_model(tokenizer, seed=1))
    aux = dict(teacher=teacher, head=head, teacher_fsdp_units=[], num_layers=3,
               target_kind="residual", loss_scale=1.0)
    batches = [_batch(tokenizer, seed=s)[0] for s in range(2)]
    pp._evaluate(model, batches, torch.device("cpu"), False, None, d2v2_aux=aux)
    assert math.isfinite(aux["loss"])
    assert head._fake_sharded is None
    assert all(p is q for p, q in zip(head.parameters(), sharded))


# ---------------------------------------------------------------------------
# 2-rank FSDP (GPU only; run on the cluster)
# ---------------------------------------------------------------------------


def _fsdp_worker(rank, world, port, out_dir):
    import os

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor

    import nanoplm.pretraining.pure_pipeline as pp
    from nanoplm.pretraining.models.modern_bert.tokenizer import ProtModernBertTokenizer

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    try:
        tok = ProtModernBertTokenizer()
        student = _model(tok, seed=0).cuda()
        teacher = d2v2.build_teacher(_model(tok, seed=1).cuda())
        full_t = {n: p.detach().clone() for n, p in teacher.named_parameters()}
        full_s = {n: p.detach().clone() for n, p in student.named_parameters()}
        mesh = init_device_mesh("cuda", (world,))

        def shard(m):
            pp._shard_for_training(m, mesh=mesh, fsdp_kwargs={},
                                   reshard_after_forward=False, sublayer=False)

        shard(student)
        shard(teacher)
        teacher.requires_grad_(False)
        d2v2.check_matching_shards(teacher, student)
        t_params = dict(teacher.named_parameters())
        for n, sp in student.named_parameters():
            tp = t_params[n]
            assert isinstance(tp, DTensor) and isinstance(sp, DTensor), n
            assert tp.placements == sp.placements and tp.device_mesh == sp.device_mesh, n
            assert tp._local_tensor.shape == sp._local_tensor.shape, n
            assert tp._local_tensor.dtype == torch.float32, n  # the EMA needs fp32

        # A teacher forward (units resharded after it), then the local EMA.
        units = [m for m in teacher.modules() if isinstance(m, pp.FSDPModule)]
        batch, _ = _batch(tok)
        batch = {k: v.cuda() for k, v in batch.items()}
        fwd = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   labels=batch["labels"])
        targets = pp._d2v2_teacher_targets(batch, fwd, teacher, units, 3)
        assert targets.shape == (batch["labels"].numel(), 32)
        # FFN targets through the sharded teacher (layer outputs are tuples).
        ffn_targets = pp._d2v2_teacher_targets(batch, fwd, teacher, units, 3, "ffn")
        assert ffn_targets.shape == targets.shape
        assert torch.isfinite(ffn_targets).all()
        assert not torch.equal(ffn_targets, targets)
        d2v2.ema_update(teacher, student, 0.9)
        for n, tp in teacher.named_parameters():
            ref = full_t[n].lerp(full_s[n], 0.1)
            assert torch.allclose(tp.full_tensor(), ref, atol=1e-6), n

        # Checkpoint round trip of the sharded teacher (collective).
        head = d2v2.build_head(32, 2, seed=0).cuda()
        state = d2v2.data2vec2_state_dict(teacher, head, ema_updates=3, fsdp=True)
        if rank == 0:
            d2v2.save_data2vec2_state(state, out_dir)
        dist.barrier()
        teacher2 = d2v2.build_teacher(_model(tok, seed=2).cuda())
        shard(teacher2)
        head2 = d2v2.build_head(32, 2, seed=5).cuda()
        n = d2v2.load_data2vec2_state(out_dir, teacher2, head2, fsdp=True, device="cuda")
        assert n == 3
        t2 = dict(teacher2.named_parameters())
        for name, tp in teacher.named_parameters():
            assert torch.equal(tp.full_tensor(), t2[name].full_tensor()), name

        # Save right after an eval (the step-5000 crash): the head is its own
        # FSDP root with reshard_after_forward=False, so its no-grad eval
        # forward leaves it unsharded; the optimizer state dict through the
        # JointStateModule must still find every param's FQN.
        fhead = d2v2.build_head(32, 2, seed=0).cuda()
        pp._dp_wrap(fhead, mesh=mesh, reshard_after_forward=False)
        joint = d2v2.JointStateModule(student, fhead)
        opt = torch.optim.AdamW(list(d2v2.OptimizerParamView(student, fhead).parameters()))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

        def train_step():
            out = student(**fwd, return_hidden=True)
            (out.loss + fhead(out.hidden).pow(2).mean()).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        def save(step):
            pp._save_checkpoint(student, opt, sched, step, 0, out_dir, 1, 1, 1,
                                distributed=True, is_main=rank == 0,
                                distributed_mode="fsdp", optim_model=joint)

        train_step()
        aux = dict(teacher=teacher, head=fhead, teacher_fsdp_units=units,
                   num_layers=3, target_kind="residual", loss_scale=1.0)
        pp._evaluate(student, [batch], torch.device("cuda", rank), True, None, d2v2_aux=aux)
        save(1)
        # The _save_checkpoint guard alone: a head forward with no reshard.
        with torch.inference_mode():
            fhead(student(**fwd, return_hidden=True).hidden.float())
        save(2)
        train_step()  # training after eval/save re-unshards normally
        save(3)
        if rank == 0:
            osd = torch.load(Path(out_dir, "checkpoint-3", "optimizer.pt"), weights_only=False)
            assert any(k.startswith(d2v2.HEAD_PREFIX) for k in osd["state"])
            Path(out_dir, "ok").write_text("ok")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2 CUDA devices",
)
def test_fsdp_teacher_shards_match_student_local_ema_and_resume(tmp_path):
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_fsdp_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok").exists()


# ---------------------------------------------------------------------------
# d2v2_target: FFN-output targets (data2vec 2.0)
# ---------------------------------------------------------------------------


def test_compat_rejects_ffn_target_without_first_layer_mlp():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="no_mlp_on_first_layer"):
        d2v2.validate_data2vec2_compat(
            SimpleNamespace(no_mlp_on_first_layer=True),
            _pcfg(data2vec2=True, d2v2_target="ffn"),
        )
    d2v2.validate_data2vec2_compat(
        SimpleNamespace(no_mlp_on_first_layer=False), _pcfg(data2vec2=True, d2v2_target="ffn")
    )
    # Residual targets never need the MLP.
    d2v2.validate_data2vec2_compat(
        SimpleNamespace(no_mlp_on_first_layer=True), _pcfg(data2vec2=True)
    )


def test_teacher_targets_ffn_average_the_mlp_outputs(tokenizer):
    import nanoplm.pretraining.pure_pipeline as pp

    teacher = d2v2.build_teacher(_model(tokenizer, seed=1, no_mlp_on_first_layer=False))
    batch, ids = _batch(tokenizer)
    fwd = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
               labels=batch["labels"])
    seg, num_seg, valid = d2v2.batch_segments(batch)
    t_ids = torch.where(batch["labels"] != -100, batch["labels"], batch["input_ids"])
    with torch.no_grad():
        _, outs = _ffn_states(teacher, t_ids, batch["attention_mask"], 3)
        res = teacher(input_ids=t_ids, attention_mask=batch["attention_mask"],
                      return_layer_states_k=3)
    ref_ffn = d2v2.make_targets([o.reshape(-1, o.shape[-1]) for o in outs], seg, num_seg, valid)
    ref_res = d2v2.make_targets(res.layer_states, seg, num_seg, valid)

    got_ffn = pp._d2v2_teacher_targets(batch, fwd, teacher, [], 3, "ffn")
    got_res = pp._d2v2_teacher_targets(batch, fwd, teacher, [], 3)
    assert torch.equal(got_ffn, ref_ffn)
    assert torch.equal(got_res, ref_res)
    assert torch.equal(pp._d2v2_teacher_targets(batch, fwd, teacher, [], 3, "residual"), got_res)


def test_e2e_ffn_target_reaches_every_teacher_forward(monkeypatch, tokenizer, dataset, tmp_path):
    """Train steps and the eval latent metric both ask the teacher for FFN
    outputs; the default run asks for residual ones."""
    import nanoplm.pretraining.pure_pipeline as pp

    real = pp._d2v2_teacher_targets

    def _run_kinds(**over):
        kinds = []

        def _targets(batch, fwd_kwargs, teacher_fwd, units, num_layers, *a, **k):
            kinds.append((a[0] if a else k.get("target_kind", "residual"),
                          teacher_fwd.training))
            return real(batch, fwd_kwargs, teacher_fwd, units, num_layers, *a, **k)

        monkeypatch.setattr(pp, "_d2v2_teacher_targets", _targets)
        _run(monkeypatch, tokenizer, dataset, tmp_path / str(len(over)), 2, eval_steps=1,
             model_over=dict(no_mlp_on_first_layer=False), **_ON, **over)
        return kinds

    ffn = _run_kinds(d2v2_target="ffn")
    # One micro-batch per step: more than 2 calls means eval ran the teacher too.
    assert len(ffn) > 2 and {k for k, _ in ffn} == {"ffn"}
    assert not any(training for _, training in ffn)
    res = _run_kinds()
    assert res and {k for k, _ in res} == {"residual"}
