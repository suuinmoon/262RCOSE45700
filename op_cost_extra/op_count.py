#!/usr/bin/env python3
"""Count the aten ops of ONE forward (CPU, B1, BF16) of the bench ViT-B/16 and ResNet-50 models,
grouped by op kind + input tensor shapes. Same method and view/npu/no_pu1 classes as
BERT/vitstyle/bert_op_count.py (its classifier, cache_key and LRU estimate are imported).

Inside a group, calls whose strides or non-tensor args differ are separate 'variants' (= separate
eager programs); op_cost.py measures every variant. The real arguments of the first call of each
variant (weights, activations) are saved to args/<model>/<id>.pt for op_cost.py.

Models: vit, resnet, bert (B1) and vit_b4 (ViT at batch 4, used for the cat comparison only).
Usage: python op_count.py [--models vit,resnet,bert,vit_b4]   (other models in op_count.json are kept)
-> op_cost_extra/op_count.json and op_cost_extra/args/
"""
import argparse
from collections import Counter, OrderedDict
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO/'BERT'/'vitstyle', REPO, REPO/'bench'):
    sys.path.insert(0, str(p))


def load(name):
    """Same model/input code as bench/plugins/{vit,resnet,bert}.py, PE1 (ResNet has no partition plan there)."""
    import torch
    import image_inputs
    if name == 'bert':
        from plugins import bert
        prep = bert.prepare(1, {})   # default: explicit int32 position_ids, as in the bench run
        return prep['model'], prep['inputs'], prep['meta']
    x, meta = image_inputs.load_images(1)
    if name in ('vit', 'vit_b4'):
        from plugins import vit
        prep = vit.prepare(4 if name == 'vit_b4' else 1, {})
        return prep['model'], prep['inputs'], prep['meta']
    from Resnet.models import load_model
    from plugins import resnet
    assert 'pe1_b1' not in json.loads(resnet.PLANS.read_text())['plans']
    model = load_model(2026, bn_folded=True, output_split_channels=128)
    t = model._benchmark_transform
    assert t['name'] == resnet.VARIANT and t['state_sha256'] == resnet.EXPECTED_STATE_SHA256
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    return model, x, dict(model='torchvision.models.resnet50', variant=t['name'], state_sha256=t['state_sha256'], **meta)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--models', default='vit,resnet,bert,vit_b4')
    names = ap.parse_args().models.split(',')
    import torch
    from torch.utils import _pytree as pytree
    from torch.utils._python_dispatch import TorchDispatchMode
    from bert_op_count import LOAD_CACHE_DEFAULT, cache_key, furiosa_classifier, lru_misses, npu_fds
    classify = furiosa_classifier()
    path = HERE/'op_count.json'
    old = json.loads(path.read_text())['models'] if path.exists() else {}
    result = dict(torch_version=torch.__version__, dtype='bf16', models=old)
    for name in names:
        model, x, meta = load(name)
        seq, variants = [], OrderedDict()

        class Dispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                key = cache_key(func, args, kwargs)
                seq.append((str(func), key))
                if key not in variants:
                    buf = io.BytesIO(); torch.save((args, kwargs), buf)   # before the call: in-place ops
                    flat = pytree.tree_flatten((args, kwargs))[0]
                    ts = [t for t in flat if isinstance(t, torch.Tensor)]
                    variants[key] = dict(op=str(func), count=0, shapes=[list(t.shape) for t in ts], strides=[list(t.stride()) for t in ts],
                                         dtypes=[str(t.dtype) for t in ts], other_args=[repr(v) for v in flat if not isinstance(v, torch.Tensor)], buf=buf)
                variants[key]['count'] += 1
                return func(*args, **kwargs)

        with torch.inference_mode(), Dispatch():
            out = model(**x).logits if name == 'bert' else model(x)
        batch = 4 if name == 'vit_b4' else 1
        assert list(out.shape) == [batch, 2 if name == 'bert' else 1000]
        args_dir = HERE/'args'/name; args_dir.mkdir(parents=True, exist_ok=True)
        groups = OrderedDict()
        for i, v in enumerate(variants.values()):
            buf = v.pop('buf')
            cls, route = classify(v['op'])
            vid = f"{name}_{i:03d}_{v['op'].split('.')[1]}"
            (args_dir/f'{vid}.pt').write_bytes(buf.getvalue())
            g = groups.setdefault((v['op'], str(v['shapes'])), dict(op=v['op'], cls=cls, route=route, shapes=v['shapes'], count=0, variants=[]))
            g['count'] += v['count']
            g['variants'].append(dict(id=vid, count=v['count'], strides=v['strides'], dtypes=v['dtypes'], other_args=v['other_args']))
        by_cls = Counter()
        for g in groups.values(): by_cls[g['cls']] += g['count']
        npu_keys = [k for n, k in seq if classify(n)[0] == 'npu']
        result['models'][name] = dict(batch=batch, meta=meta, top1=out.float().argmax(1).tolist(), total=len(seq), by_class=dict(by_cls), n_groups=len(groups), n_variants=len(variants),
                                      npu_distinct_cache_keys=len(set(npu_keys)), npu_load_cache_misses_per_forward=lru_misses(npu_keys, LOAD_CACHE_DEFAULT),
                                      load_cache_size_assumed=LOAD_CACHE_DEFAULT, groups=list(groups.values()))
        print(f'\n{name}: total {len(seq)} calls, {dict(by_cls)}, {len(groups)} groups, {len(variants)} variants, '
              f"LRU{LOAD_CACHE_DEFAULT} misses/forward {result['models'][name]['npu_load_cache_misses_per_forward']}")
        for g in groups.values():
            print(f"  {g['count']:3d} x {g['op']:45s} {g['cls']:7s} v{len(g['variants'])} {str(g['shapes'])[:110]}")
    result['device_nodes_opened'] = npu_fds()
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print('\ndevice nodes opened:', result['device_nodes_opened'] or 'none')


if __name__ == '__main__':
    main()
