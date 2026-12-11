"""ViT plugin (example): torchvision vit_b_16 BF16 + shared real-image inputs.

Follows the interface in plugins/__init__.py. Inputs come from bench/image_inputs.py
(the 4 real images of the ViT 11-18 run, hash-verified). NOT yet validated on the NPU
under the bench pipeline — run one smoke case before trusting numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_inputs  # noqa: E402


def prepare(batch, cfg):
    import torch
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    torch.backends.mha.set_fastpath_enabled(False)
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).eval().to(dtype=torch.bfloat16)
    x, meta = image_inputs.load_images(batch)
    meta = dict(model='torchvision.models.vit_b_16', weights='ViT_B_16_Weights.IMAGENET1K_V1',
                mha_fastpath=torch.backends.mha.get_fastpath_enabled(), **meta)
    return dict(model=model, inputs=x, call=lambda runner, t: runner(t), meta=meta)


def to_cpu(raw_output):
    return raw_output.detach().to('cpu', non_blocking=False).float()


def check(cpu, batch):
    import torch
    m = dict(shape=list(cpu.shape), nan_count=int(torch.isnan(cpu).sum()),
             inf_count=int(torch.isinf(cpu).sum()))
    if m['shape'] != [batch, 1000] or m['nan_count'] or m['inf_count']:
        raise RuntimeError('Invalid ViT output: ' + str(m))
    m["top1"] = cpu.argmax(dim=1).tolist()
    return m
