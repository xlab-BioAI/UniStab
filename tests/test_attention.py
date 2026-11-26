import pytest
import torch
from openfold.utils.kernel.unistab_attention import native_attention, dispatch_attention
from openfold.utils.kernel.attention_core import attention_core


def tensors(dtype=torch.float64, device="cpu", square=False):
    torch.manual_seed(12)
    q_len = 6 if square else 4
    shapes = [(2, 3, q_len, 5), (2, 3, 6, 5), (2, 3, 6, 7), (2, 1, 1, 6), (1, 3, q_len, 6)]
    return [torch.randn(shape, dtype=dtype, device=device, requires_grad=True) for shape in shapes]


def test_native_forward_and_gradients():
    args = tensors()
    q, k, v, b1, b2 = args
    expected = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(torch.einsum("bhqd,bhkd->bhqk", q, k) + b1 + b2, -1), v)
    actual = native_attention(*args)
    torch.testing.assert_close(actual, expected)
    assert torch.autograd.gradcheck(native_attention, tuple(args), fast_mode=True)


def test_mask_and_no_extra_scaling(monkeypatch):
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "torch")
    q, k, v, b1, b2 = tensors()
    b1 = b1.detach(); b1[..., -1] = -1e9
    torch.testing.assert_close(attention_core(q, k, v, b1, b2), native_attention(q, k, v, b1, b2))


@pytest.mark.parametrize("mode", ["auto", "torch"])
def test_no_extension(monkeypatch, mode):
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", mode)
    args = tensors()
    torch.testing.assert_close(dispatch_attention(None, None, *args), native_attention(*args))


def test_explicit_cuda_unavailable(monkeypatch):
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "cuda")
    with pytest.raises(RuntimeError, match="incompatible"):
        dispatch_attention(None, None, *tensors())


def test_bias_order():
    q, k, v, _, b2 = tensors()
    with pytest.raises(ValueError, match="bias_1"):
        native_attention(q, k, v, None, b2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_errors_not_swallowed(monkeypatch):
    args = tensors(torch.float32, "cuda", square=True)
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "auto")
    def fail(*args):
        raise RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        dispatch_attention(object(), fail, *args)
    def incompatible(*args):
        raise RuntimeError("no kernel image is available")
    torch.testing.assert_close(dispatch_attention(object(), incompatible, *args), native_attention(*args))
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "cuda")
    with pytest.raises(RuntimeError, match="no kernel image"):
        dispatch_attention(object(), incompatible, *args)


def test_openfold_module_without_extension(monkeypatch):
    from openfold.model.primitives import Attention
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "torch")
    attention = Attention(8, 8, 8, 4, 2).double()
    # Upstream output projection is zero-initialized; make comparison nontrivial.
    torch.nn.init.normal_(attention.linear_o.weight)
    x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(2, 1, 5, 5, dtype=torch.float64)
    standard = attention(x, x, [bias])
    fallback = attention(x, x, [bias], use_memory_efficient_kernel=True)
    torch.testing.assert_close(standard, fallback)
    torch.testing.assert_close(torch.autograd.grad(standard.sum(), x, retain_graph=True)[0],
                               torch.autograd.grad(fallback.sum(), x)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_real_extension_matches_native(dtype):
    from openfold.utils.kernel.attention_core import attn_core_inplace_cuda, AttentionCoreFunction
    if attn_core_inplace_cuda is None:
        pytest.skip("Optional CUDA extension is not installed")
    args = tensors(dtype, "cuda", square=True)
    native = native_attention(*args)
    compiled = AttentionCoreFunction.apply(*args)
    tolerance = 5e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(compiled, native, atol=tolerance, rtol=tolerance)
    a = torch.autograd.grad(native.sum(), args, retain_graph=True)
    b = torch.autograd.grad(compiled.sum(), args)
    for actual, expected in zip(b, a):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def test_structure_softmax_fallback(monkeypatch):
    from openfold.utils.kernel.unistab_attention import structure_softmax
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "auto")
    logits = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    result = structure_softmax(logits, None)
    torch.testing.assert_close(result, torch.softmax(logits, -1))
    assert torch.autograd.gradcheck(lambda x: structure_softmax(x, None), (logits,), fast_mode=True)
    monkeypatch.setenv("UNISTAB_ATTENTION_BACKEND", "cuda")
    with pytest.raises(RuntimeError, match="incompatible"):
        structure_softmax(logits, None)


def test_esmfold_import_without_training_extras():
    # Import-only smoke: no base weights are downloaded or model instantiated.
    from esm.esmfold.v1.esmfold import ESMFold
    assert ESMFold is not None
