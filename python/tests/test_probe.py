"""Probe fitting, metrics, and streaming label alignment without a native extension."""
import pytest
import torch
from torch.nn import functional as F

from indranet import DecoderLM, ModelConfig
from indranet.probe import (CentroidProbe, LinearProbe, RegressionProbe, activation_batches,
                            evaluate_batches, fit_batches)


def source():
    torch.manual_seed(17)
    return DecoderLM(ModelConfig(vocab_size=41, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2,
                                max_seq_len=32, dropout=.1))


@pytest.mark.parametrize("classes", [2, 3])
def test_fit_classifier(classes):
    torch.manual_seed(13)
    probe = LinearProbe(3, classes, input_hook="hook_embed")
    y = torch.arange(9) % classes
    x = torch.eye(3)[y].requires_grad_()
    initial = evaluate_batches(probe, [(x, y)])
    optimizer = torch.optim.SGD(probe.parameters(), lr=1.)
    assert fit_batches(probe, [(x, y)], optimizer=optimizer) == initial
    result = fit_batches(probe, ((x, y) for _ in range(12)), optimizer=optimizer)
    assert (result.rows, result.batches) == (108, 12)
    assert x.grad is None
    final = evaluate_batches(probe, [(x[:1], y[:1]), (x[1:], y[1:])])
    assert final.accuracy == 1 and final.loss < initial.loss
    assert final.loss == pytest.approx(F.cross_entropy(probe(x), y).item())


@pytest.mark.parametrize("width", [1, 2])
def test_regression_metrics(width):
    torch.manual_seed(12)
    probe = RegressionProbe(2, width, input_hook="hook_embed")
    x = torch.randn(23, 2)
    y = 0.5 * x[:, :width] - 1.
    data = [(x[:4], y[:4].squeeze(-1)), (x[4:], y[4:])]
    before = evaluate_batches(probe, data)
    fit_batches(probe, data * 25, optimizer=torch.optim.SGD(probe.parameters(), lr=.1))
    after = evaluate_batches(probe, data)
    assert after.accuracy is None and after.loss < .01 * before.loss
    assert after.loss == pytest.approx((probe(x) - y).square().mean().item(), rel=1e-4)


def test_centroid_fit_is_atomic_and_preserves_checkpoint(tmp_path):
    p = CentroidProbe(2, 2, input_hook="hook_embed")
    x = torch.tensor([[1., 1.], [2., 0.], [1., -1.], [3., 1.], [4., -1.]])
    y = torch.tensor([0, 1, 0, 1, 1])
    with pytest.raises(ValueError, match="fit"):
        p.export(tmp_path / "empty.safetensors")
    with pytest.raises(ValueError, match="fit"):
        evaluate_batches(p, [(x, y)])
    metrics = fit_batches(p, iter([(x[:2], y[:2]), (x[2:], y[2:])]))
    assert metrics.rows == 5 and metrics.batches == 2
    assert metrics.loss is None and metrics.accuracy is None
    means = torch.tensor([[1., 0.], [3., 0.]])
    expected = x.square().sum(1, keepdim=True) - (x[:, None] - means).square().sum(2)
    torch.testing.assert_close(p(x), expected)
    assert p(x).argmax(1).tolist() == [0, 0, 0, 1, 1]  # tie at the midpoint
    with pytest.raises(ValueError, match="each class"):
        fit_batches(p, [(x, torch.zeros_like(y))])
    loaded = CentroidProbe(2, 2, input_hook="hook_embed")
    loaded.load_state_dict(p.state_dict())
    torch.testing.assert_close(loaded(x), expected)
    assert evaluate_batches(p, [(x, y)]).accuracy == .8


@pytest.mark.parametrize("rows", ["last", "all"])
@pytest.mark.parametrize("width", [0, 1, 2])
def test_activation_labels_and_frozen_source(rows, width):
    m = source()
    m.blocks[1].eval()
    modes = [layer.training for layer in m.modules()]
    hook = "blocks.0.attn.hook_v"
    p = RegressionProbe(8, width, input_hook=hook) if width else LinearProbe(8, 2, input_hook=hook)
    prompts = [[1], [2, 4, 6, 3], [7, 5, 2], [2, 8]]
    labels, expected = [], []
    for i, seq in enumerate(prompts):
        y = torch.arange(len(seq)) + i
        y = torch.stack((y, y*2), 1) if width == 2 else y if width else y % 2
        labels.append(y if rows == "all" else y[-1])
        expected.append(y if rows == "all" else y[-1:])
    batches = list(activation_batches(m, iter(prompts), iter(labels), p, rows=rows,
                                      batch_size=3, prompt_batch_size=2))
    assert [len(x) for x, _ in batches] == ([3, 3, 3, 1] if rows == "all" else [3, 1])
    y = torch.cat([y for x, y in batches])
    torch.testing.assert_close(y.squeeze(-1), torch.cat(expected))
    assert all(not x.requires_grad for x, _ in batches)
    assert p.fit(m, prompts, labels, rows=rows).rows == len(y)
    assert p.evaluate(m, prompts, labels, rows=rows).rows == len(y)
    assert all(param.grad is None for param in m.parameters())
    assert modes == [layer.training for layer in m.modules()]
    m.eval()
    ref = []
    for seq in prompts:
        _, cache = m.run_with_cache(torch.tensor([seq]), names=[hook])
        value = cache[hook][0].transpose(0, 1).flatten(1)
        ref.append(value if rows == "all" else value[-1:])
    torch.testing.assert_close(torch.cat([x for x, _ in batches]), torch.cat(ref))


def test_streaming_and_invalid_inputs(tmp_path):
    p = LinearProbe(16, 2, input_hook="hook_embed")
    m = source()
    seen = []

    def prompts():
        for i in range(5):
            seen.append(i)
            yield [i]
    stream = activation_batches(m, prompts(), [0]*5, p, batch_size=2, prompt_batch_size=2)
    assert len(next(stream)[0]) == 2 and seen == [0, 1]
    for labels in ([], [0, 1], [[0]]):
        with pytest.raises(ValueError):
            list(activation_batches(m, [[1, 2]], labels, p))
    with pytest.raises(ValueError):
        list(activation_batches(m, [[1], [1, 2]], [[0, 1], [0]], p, rows="all"))
    x = torch.ones(2, 16)
    for y in (torch.tensor([0., 1.]), torch.tensor([0, 2]), torch.tensor([0, -1]), torch.tensor([0])):
        with pytest.raises(ValueError):
            fit_batches(p, [(x, y)])
    with pytest.raises(ValueError):
        evaluate_batches(p, [])
    with pytest.raises(ValueError):
        fit_batches(p, [(x * torch.nan, torch.tensor([0, 1]))])
    with torch.no_grad():
        p.linear.weight[0, 0] = 70000
    with pytest.raises(ValueError, match="nonfinite"):
        p.export(tmp_path / "large.safetensors", dtype="float16")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mps_probe_cpu_transfers():
    x = torch.tensor([[0., 2.], [2., 0.]], dtype=torch.float64)
    y = torch.tensor([0, 1])
    c = CentroidProbe(2, 2, input_hook="hook_embed").to("mps")
    fit_batches(c, [(x, y), (x.float().to("mps"), y.to("mps"))])
    torch.testing.assert_close(c.linear.weight.cpu(), 2 * x.float())
    assert evaluate_batches(c, [(x, y)]).accuracy == 1.
    p = LinearProbe(2, 2, input_hook="hook_embed").to("mps")
    assert fit_batches(p, [(x, y)]).rows == 2
    r = RegressionProbe(2, input_hook="hook_embed").to("mps")
    assert fit_batches(r, [(x, x[:, 0])]).rows == 2
