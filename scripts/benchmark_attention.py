"""Compare optional compiled and native attention on one GPU, without model weights."""
import json
import time
import torch
from openfold.utils.kernel.attention_core import AttentionCoreFunction, attn_core_inplace_cuda
from openfold.utils.kernel.unistab_attention import native_attention

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for this benchmark")
results = {}
torch.manual_seed(42)
args = [torch.randn(1, 4, 128, 32, device="cuda", requires_grad=True) for _ in range(3)]
for name, function in [("torch", native_attention), ("cuda", AttentionCoreFunction.apply)]:
    if name == "cuda" and attn_core_inplace_cuda is None:
        results[name] = {"status": "extension unavailable"}
        continue
    for _ in range(3):
        result = function(*args); torch.autograd.grad(result.sum(), args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(20):
        result = function(*args); torch.autograd.grad(result.sum(), args)
    torch.cuda.synchronize()
    results[name] = {"milliseconds_forward_backward": (time.perf_counter()-start)*1000/20,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
print(json.dumps({"torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(), "shape": [1,4,128,32], "results": results}, indent=2))
