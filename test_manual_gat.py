"""manual_gat.py 的单元测试：公式、邻域 softmax、多头聚合、边界与 PyG 对照。"""
import math

import pytest
import torch
import torch.nn.functional as F

from manual_gat import (
    ManualGATConv,
    UniformGCNConv,
    add_self_loops_fn,
    dense_gat_reference,
    dense_uniform_reference,
    segment_softmax,
)

try:
    import torch_geometric  # noqa: F401
    from torch_geometric.nn import GATConv as PyGGATConv
    HAS_PYG = True
except Exception:  # pragma: no cover
    HAS_PYG = False


def _make_layer(in_f, out_f, heads=1, concat=True, seed=0, **kw):
    torch.manual_seed(seed)
    return ManualGATConv(in_f, out_f, heads=heads, concat=concat, **kw)


def _dense(layer, x, edge_index):
    return dense_gat_reference(
        x,
        edge_index,
        layer.weight,
        layer.att_src,
        layer.att_dst,
        layer.bias,
        heads=layer.heads,
        concat=layer.concat,
        negative_slope=layer.negative_slope,
        add_self_loops=layer.add_self_loops,
    )


def _base_graph():
    # 5 个节点，带孤立点 4，边 j->i 为 [source, target]
    x = torch.randn(5, 3, generator=torch.Generator().manual_seed(1))
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 0, 2],
         [1, 0, 1, 2, 3, 3]], dtype=torch.long
    )
    return x, edge_index


@pytest.mark.parametrize("heads,concat", [(1, True), (2, True), (3, False), (4, True)])
def test_against_dense_reference(heads, concat):
    x, edge_index = _base_graph()
    layer = _make_layer(3, 4, heads=heads, concat=concat, seed=heads)
    out = layer(x, edge_index)
    ref = _dense(layer, x, edge_index)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_hand_computed_formula():
    """逐项手算 3 节点小图，核对 LeakyReLU、邻域 softmax 与加权求和。"""
    torch.manual_seed(7)
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    edge_index = torch.tensor([[0, 1, 0], [1, 0, 2]], dtype=torch.long)  # 0<->1, 0->2
    layer = ManualGATConv(2, 2, heads=1, concat=True, negative_slope=0.2, add_self_loops=True)
    out, (ei, alpha) = layer(x, edge_index, return_attention_weights=True)

    W = layer.weight.detach()
    a_s = layer.att_src.detach().view(-1)
    a_d = layer.att_dst.detach().view(-1)
    b = layer.bias.detach()
    xw = x @ W
    # 加自环后的邻居集合 N~(i)：0:{0,1}, 1:{0,1}, 2:{2,0}
    nbrs = {0: [0, 1], 1: [0, 1], 2: [2, 0]}
    ei_list = list(zip(ei[0].tolist(), ei[1].tolist()))
    alpha_map = {pair: alpha[k, 0].item() for k, pair in enumerate(ei_list)}
    expected = torch.zeros(3, 2)
    for i, js in nbrs.items():
        logits = []
        for j in js:
            e = F.leaky_relu((xw[i] @ a_d) + (xw[j] @ a_s), 0.2)
            logits.append(e)
        logits = torch.stack(logits)
        probs = torch.softmax(logits, dim=0)
        for j, p in zip(js, probs):
            alpha_map[(j, i)] = alpha_map.get((j, i), 0.0)
            expected[i] += p * xw[j]
        # 注意力权重与手算一致
        for j, p in zip(js, probs):
            assert abs(alpha_map[(j, i)] - p.item()) < 1e-6, (i, j)
    expected = expected + b
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_neighborhood_softmax_sums_to_one():
    x, edge_index = _base_graph()
    layer = _make_layer(3, 4, heads=3, concat=True)
    _, (ei, alpha) = layer(x, edge_index, return_attention_weights=True)
    n = x.size(0)
    # 每个 target、每个 head 的入边权重和 == 1（有自环，无空邻域）
    sums = torch.zeros(n, layer.heads)
    sums.index_add_(0, ei[1], alpha)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=1e-5, atol=1e-6)
    # 每个节点恰好一条自环（原有自环被替换而不是重复叠加）
    loops = ei[0] == ei[1]
    assert int(loops.sum()) == n
    assert torch.equal(torch.sort(ei[1][loops]).values, torch.arange(n))


def test_isolated_node_with_self_loop():
    x, _ = _base_graph()
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    layer = _make_layer(3, 4, heads=2, concat=False)
    out = layer(x, edge_index)
    # 节点 2/3/4 孤立：只有自环 j=i，alpha_ii=1，聚合结果就是 W h_i，再加 bias
    xw = (x @ layer.weight).view(5, 2, 4).mean(dim=1)
    torch.testing.assert_close(out[2:], xw[2:] + layer.bias, rtol=1e-5, atol=1e-6)


def test_no_self_loops_isolated_node_is_zero_message():
    x, _ = _base_graph()
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    layer = _make_layer(3, 4, heads=2, concat=True, add_self_loops=False)
    out = layer(x, edge_index)
    assert torch.isfinite(out).all()
    # 孤立点没有入边：消息和为 0，只剩 bias
    torch.testing.assert_close(out[2:], layer.bias.expand(3, -1), rtol=1e-5, atol=1e-6)
    ref = _dense(layer, x, edge_index)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_existing_self_loop_replaced_semantics():
    x, _ = _base_graph()
    edge_index = torch.tensor([[0, 1, 2], [1, 0, 2]], dtype=torch.long)  # 已有 2->2
    for add in (True, False):
        layer = _make_layer(3, 4, heads=2, add_self_loops=add)
        out, (ei, alpha) = layer(x, edge_index, return_attention_weights=True)
        ref = _dense(layer, x, edge_index)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
        if add:
            # remove_existing=True：自环总数仍为 N，而不是 N+1
            assert int((ei[0] == ei[1]).sum()) == x.size(0)


def test_duplicate_edges():
    x = torch.randn(4, 2, generator=torch.Generator().manual_seed(3))
    edge_index = torch.tensor([[0, 0, 0, 1], [1, 1, 1, 0]], dtype=torch.long)  # 0->1 重复 3 次
    layer = _make_layer(2, 3, heads=2)
    out, (ei, alpha) = layer(x, edge_index, return_attention_weights=True)
    # 重复边保留为独立边实例（加自环后 E = 4 + 4）
    assert ei.size(1) == edge_index.size(1) + x.size(0)
    ref = _dense(layer, x, edge_index)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_empty_graph():
    x = torch.empty(0, 3)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    layer = _make_layer(3, 4, heads=2, concat=False)
    out, (ei, alpha) = layer(x, edge_index, return_attention_weights=True)
    assert out.shape == (0, 4)
    assert ei.shape == (2, 0) and alpha.shape == (0, 2)
    torch.testing.assert_close(out, _dense(layer, x, edge_index))


def test_no_edges_nonempty_graph():
    x = torch.randn(4, 3)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    layer = _make_layer(3, 4, heads=2, concat=True)
    out = layer(x, edge_index)
    # 只有自环，alpha=1，每个头输出 W_k h_i
    xw = (x @ layer.weight).view(4, 2, 4).reshape(4, 8)
    torch.testing.assert_close(out, xw + layer.bias, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("fin,fout,heads,concat", [
    (1, 1, 1, True), (1, 7, 3, True), (5, 1, 2, False), (3, 4, 4, True), (4, 3, 8, False),
])
def test_feature_dims_and_heads(fin, fout, heads, concat):
    torch.manual_seed(0)
    x = torch.randn(6, fin)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 1], [1, 0, 3, 2, 5, 4, 3]], dtype=torch.long)
    layer = _make_layer(fin, fout, heads=heads, concat=concat)
    out = layer(x, edge_index)
    expected_dim = heads * fout if concat else fout
    assert out.shape == (6, expected_dim)
    torch.testing.assert_close(out, _dense(layer, x, edge_index), rtol=1e-5, atol=1e-6)


def test_numerical_stability_large_logits():
    x, edge_index = _base_graph()
    layer = _make_layer(3, 2, heads=2, seed=5).double()
    x = x.double()
    with torch.no_grad():
        layer.att_src.mul_(1e4)
        layer.att_dst.mul_(1e4)
    out, (_, alpha) = layer(x, edge_index, return_attention_weights=True)
    assert torch.isfinite(out).all() and torch.isfinite(alpha).all()
    torch.testing.assert_close(out, _dense(layer, x, edge_index), rtol=1e-8, atol=1e-9)


def test_gradients_finite():
    x, edge_index = _base_graph()
    layer = _make_layer(3, 4, heads=2, concat=False)
    out = layer(x, edge_index)
    out.pow(2).sum().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_attention_dropout_eval_is_identity():
    x, edge_index = _base_graph()
    layer = _make_layer(3, 4, heads=2, dropout=0.5)
    layer.eval()
    torch.testing.assert_close(layer(x, edge_index), _dense(layer, x, edge_index))
    layer.train()
    torch.manual_seed(0)
    out_train = layer(x, edge_index)
    assert torch.isfinite(out_train).all()
    # 训练模式下注意力权重被随机置零，输出不应再等于无 dropout 的参考
    assert not torch.allclose(out_train, _dense(layer, x, edge_index))


def test_invalid_inputs():
    layer = _make_layer(3, 4)
    x, edge_index = _base_graph()
    with pytest.raises(ValueError):
        layer(x[0], edge_index)
    with pytest.raises(ValueError):
        layer(x, edge_index[:1])
    with pytest.raises(ValueError):
        layer(x, torch.tensor([[0, 9], [1, 0]]))
    with pytest.raises(ValueError):
        layer(x, torch.tensor([[-1, 0], [1, 0]]))
    with pytest.raises(ValueError):
        ManualGATConv(3, 4, heads=0)
    with pytest.raises(ValueError):
        ManualGATConv(3, 0)


@pytest.mark.parametrize("normalization", ["mean", "sym"])
def test_uniform_gcn_against_dense(normalization):
    x, edge_index = _base_graph()
    torch.manual_seed(0)
    layer = UniformGCNConv(3, 4, normalization=normalization)
    out = layer(x, edge_index)
    ref = dense_uniform_reference(x, edge_index, layer.weight, layer.bias, normalization)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_uniform_equals_fixed_attention_gat():
    """去注意力 = GAT 把注意力固定为均匀 1/deg，验证两者聚合一致（相同 W/b）。"""
    x, edge_index = _base_graph()
    torch.manual_seed(0)
    gcn = UniformGCNConv(3, 4, normalization="mean")
    gat = ManualGATConv(3, 4, heads=1, concat=True)
    with torch.no_grad():
        gat.weight.copy_(gcn.weight)
        gat.bias.copy_(gcn.bias)
        gat.att_src.zero_()
        gat.att_dst.zero_()  # logits 恒为 0 -> softmax 退化为均匀权重
    torch.testing.assert_close(gcn(x, edge_index), gat(x, edge_index), rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not HAS_PYG, reason="torch_geometric 未安装")
@pytest.mark.parametrize("heads,concat,add_loops,slope", [
    (1, True, True, 0.2),
    (2, True, True, 0.2),
    (4, True, True, 0.01),
    (3, False, True, 0.2),
    (2, True, False, 0.2),
])
def test_against_pyg_gatconv(heads, concat, add_loops, slope):
    x, edge_index = _base_graph()
    manual = _make_layer(
        3, 4, heads=heads, concat=concat, seed=11, negative_slope=slope,
        add_self_loops=add_loops, dropout=0.0,
    )
    pyg = PyGGATConv(
        3, 4, heads=heads, concat=concat, negative_slope=slope,
        add_self_loops=add_loops, dropout=0.0, bias=True,
    )
    with torch.no_grad():
        pyg.lin.weight.copy_(manual.weight.t())      # PyG Linear: [out, in]
        pyg.att_src.copy_(manual.att_src)
        pyg.att_dst.copy_(manual.att_dst)
        pyg.bias.copy_(manual.bias)
    out_manual, (ei_m, alpha_m) = manual(x, edge_index, return_attention_weights=True)
    out_pyg, (ei_p, alpha_p) = pyg(x, edge_index, return_attention_weights=True)
    assert torch.equal(ei_m, ei_p)
    torch.testing.assert_close(out_manual, out_pyg, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(alpha_m, alpha_p, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not HAS_PYG, reason="torch_geometric 未安装")
def test_against_pyg_existing_self_loop_and_duplicates():
    x = torch.randn(4, 2, generator=torch.Generator().manual_seed(3))
    edge_index = torch.tensor([[0, 0, 1, 2, 3], [1, 1, 0, 2, 2]], dtype=torch.long)  # 含自环 2->2、重复边 0->1
    manual = _make_layer(2, 3, heads=2, concat=True, seed=2)
    pyg = PyGGATConv(2, 3, heads=2, concat=True, bias=True, add_self_loops=True)
    with torch.no_grad():
        pyg.lin.weight.copy_(manual.weight.t())
        pyg.att_src.copy_(manual.att_src)
        pyg.att_dst.copy_(manual.att_dst)
        pyg.bias.copy_(manual.bias)
    out_manual = manual(x, edge_index)
    out_pyg = pyg(x, edge_index)
    torch.testing.assert_close(out_manual, out_pyg, rtol=1e-5, atol=1e-6)


def test_segment_softmax_empty_and_isolated_rows():
    scores = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, -1.0]])
    index = torch.tensor([0, 0, 2])  # segment 1 没有任何元素
    alpha = segment_softmax(scores, index, num_segments=4)
    torch.testing.assert_close(alpha[0], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(alpha[2], torch.tensor([1.0, 1.0]))
    assert alpha.shape == (3, 2)


def test_self_loop_helper_idempotent():
    edge_index = torch.tensor([[0, 1, 2], [1, 0, 2]], dtype=torch.long)
    out = add_self_loops_fn(edge_index, 4)
    assert out.size(1) == 6  # 去掉原有 2->2 后补 4 条自环：2 + 4
    assert int((out[0] == out[1]).sum()) == 4
