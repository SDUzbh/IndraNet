"""PyTorch-side sparse training and activation collection without the native extension."""
import pytest
import torch

from indranet import DecoderLM, ModelConfig
from indranet.sparse import SAE, Transcoder, activation_batches, evaluate_batches, fit_batches


def tiny(**kwargs):
    torch.manual_seed(17)
    return DecoderLM(ModelConfig(vocab_size=41, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2,
                                max_seq_len=32, **kwargs))


def test_positive_topk_ties_and_gradient():
    model = SAE(5, 5, 2, hook="hook_embed")
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(5))
    x = torch.tensor([[1., 3., 3., 3., 2.], [0., -1., 0., 1., -2.]], requires_grad=True)
    z = model.encode(x)
    torch.testing.assert_close(z, torch.tensor([[0., 3., 3., 0., 0.], [0., 0., 0., 1., 0.]]))
    z.sum().backward()
    torch.testing.assert_close(x.grad, (z > 0).float())


@pytest.mark.parametrize("kind", ["sae", "transcoder"])
def test_fit_and_evaluate_batches(kind):
    torch.manual_seed(13)
    x = torch.randn(64, 6) * 2 + 3
    if kind == "sae":
        m, y = SAE(6, 24, 5, hook="hook_embed"), x
    else:
        m, y = Transcoder(6, 24, 5, layer=1), x.roll(1, 1) * 3 - 8
    m.calibrate(x, y)
    initial = evaluate_batches(m, [(x, y)])
    opt = torch.optim.Adam(m.parameters(), lr=.01)
    result = fit_batches(m, ((x, y) for _ in range(60)), optimizer=opt, aux_weight=.03, dead_after=3)
    assert result.rows == 64 * 60 and result.batches == 60
    assert 0 < result.mean_active <= m.k
    torch.testing.assert_close(m.decoder.weight.norm(dim=0), torch.ones(m.width))
    final = evaluate_batches(m, [(x[:7], y[:7]), (x[7:], y[7:])])
    assert final.mse < initial.mse * .5
    error = (m(x) - y).square()
    assert final.mse == pytest.approx(error.mean().item(), rel=2e-5)
    assert final.explained_variance == pytest.approx(1 - (error.sum() / (y-y.mean(0)).square().sum()).item())
    assert final.unused_features == int((m.encode(x) == 0).all(0).sum())
    z = m.encode(x)
    v = z.clone()
    v[:, 0] -= 1.25
    torch.testing.assert_close(m.decode(v), m.decode(z) + m.feature_delta(0, -1.25), rtol=1e-5, atol=4e-6)


@pytest.mark.parametrize("rows", ["all", "last"])
@pytest.mark.parametrize("kind", ["resid_mid", "q", "v", "z", "pos", "mlp"])
def test_stream_alignment_and_frozen_source(rows, kind):
    model = tiny(dropout=.1, positional="learned")
    model.blocks[1].eval()  # preserve a mixed training state
    modes = [m.training for m in model.modules()]
    prompts = [[1, 2], [5], [1, 3, 1, 5], [6, 7]]
    if kind == "mlp":
        s = Transcoder(16, 32, 4, layer=0)
    else:
        hook = {"pos": "hook_pos_embed", "resid_mid": "blocks.1.hook_resid_mid"}.get(kind, "blocks.0.attn.hook_"+kind)
        s = SAE(8 if kind == "v" else 16, 32, 4, hook=hook)
    batches = list(activation_batches(model, iter(prompts), s, rows=rows, batch_size=3, prompt_batch_size=3))
    assert [len(x) for x, _ in batches] == ([3, 3, 3] if rows == "all" else [3, 1])
    assert all(not x.requires_grad and not y.requires_grad for x,y in batches)
    assert all(x is y for x,y in batches) == (kind != "mlp")
    assert modes == [m.training for m in model.modules()]
    model.eval()
    for i,hook in enumerate((s.input_hook,s.output_hook)):
        expected = []
        for seq in prompts:
            _, cache = model.run_with_cache(torch.tensor([seq]), names=[hook])
            a = cache[hook] if kind == "pos" else cache[hook][0]
            if kind in ("q", "v"):
                a = a.transpose(0, 1)
            expected.append(a.flatten(1)[-1:] if rows == "last" else a.flatten(1))
        torch.testing.assert_close(torch.cat([p[i] for p in batches]), torch.cat(expected))


def test_fit_keeps_model_frozen_and_reuses_optimizer():
    model = tiny(dropout=.1)
    weights = {k: p.clone() for k,p in model.state_dict().items()}
    prompts = [[1, 2, 3], [3, 5, 6, 7]]
    learner = Transcoder(16, 24, 4, layer=0)
    optimizer = torch.optim.Adam(learner.parameters())
    learner.fit(model, prompts, optimizer=optimizer, calibrate=True)
    learner.fit(model, prompts, optimizer=optimizer)
    assert learner.evaluate(model, prompts, rows="last").rows == 2
    assert optimizer.state[learner.encoder.weight]["step"] == 2
    assert model.training and all(p.grad is None for p in model.parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(v,weights[k])


def test_input_errors_and_empty_stream(tmp_path):
    with pytest.raises(ValueError, match="width"):
        SAE(3, 4, 5, hook="hook_final")
    with pytest.raises(ValueError, match="layer"):
        Transcoder(4, 8, 1, layer=-1)
    model = tiny(mlp="none")
    with pytest.raises(ValueError, match="no hook"):
        Transcoder(16, 8, 1, layer=0).fit(model, [[1]])
    with pytest.raises(ValueError, match="variable width"):
        SAE(16, 8, 1, hook="blocks.0.attn.hook_pattern").fit(model, [[1]])
    m = SAE(3, 8, 1, hook="hook_final")
    with pytest.raises(ValueError, match="hook widths"):
        m.fit(model, [[1]])
    with pytest.raises(ValueError, match="nonempty"):
        m.evaluate(model, [[]])
    with pytest.raises(ValueError, match="no training"):
        fit_batches(m, [])
    with pytest.raises(ValueError, match="paired"):
        fit_batches(m, [(torch.ones(4, 3),torch.ones(3, 3))])
    with pytest.raises(ValueError, match="nonconstant"):
        m.calibrate(torch.ones(2, 3), torch.ones(2, 3))
    assert evaluate_batches(m, [(torch.ones(4, 3),torch.zeros(4, 3))]).explained_variance is None
    with pytest.raises(IndexError):
        m.feature_delta(-1, 1.)
    with torch.no_grad():
        m.decoder.weight[0,0] = 70000
    with pytest.raises(ValueError, match="nonfinite"):
        m.export(tmp_path / "large.safetensors", dtype="float16")


def test_calibration_is_atomic_and_survives_checkpoint():
    m = Transcoder(4, 8, 2, layer=1)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with pytest.raises(ValueError, match="nonconstant"):
        m.calibrate(x, torch.zeros_like(x))
    assert torch.equal(m.input_center, torch.zeros(4))
    m.calibrate(x, x*2)
    loaded = Transcoder(4, 8, 2, layer=1)
    loaded.load_state_dict(m.state_dict())
    torch.testing.assert_close(m(x), loaded(x))
    with pytest.raises(ValueError, match="finite scalar"):
        m.feature_delta(1, torch.ones(4))


def test_auxiliary_loss_trains_an_unused_positive_feature():
    def train(aux_weight):
        s = SAE(2, 2, 1, hook="hook_embed")
        with torch.no_grad():
            s.encoder.weight.copy_(torch.eye(2))
            s.decoder.weight.copy_(torch.eye(2))
        x = torch.tensor([[2., 1.]])
        # The second feature loses the top-k competition on every unedited row.
        fit_batches(s, [(x, 2*x)]*2, optimizer=torch.optim.SGD(s.parameters(), lr=.01),
                    dead_after=1, aux_weight=aux_weight)
        return s.encoder.weight.detach()[1]
    assert torch.equal(train(0), torch.tensor([0., 1.]))
    assert not torch.equal(train(1), torch.tensor([0., 1.]))
