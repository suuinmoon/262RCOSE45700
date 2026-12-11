#!/usr/bin/env python3
"""NPU eager cost of one aten op call, for every variant in op_count.json (op_count.py).

Same protocol as BERT/vitstyle/bert_op_cost.py: one fresh process and one new private cache per
op, fusion 1, cpu_fallback(False), inference_mode, BF16, args already on the NPU before timing;
first 1 + warmup 10 + measured 200 calls with bench/common.timed_call (sync -> op -> sync), then
200 back-to-back calls with one final synchronize. Here the op is called as torch.ops.aten.<op>
with the arguments captured from the model's real forward. The first output is compared with the
CPU BF16 result outside the timer. A failed op is recorded and the next one runs.
NPU occupancy is NOT checked (furiosa-smi ps step of bert_op_cost.py left out on request).

Usage: python op_cost.py [--only id,id] [--out op_cost.jsonl]
"""
import argparse
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'bench'))
DEVICE = 'furiosa:0'
WARMUP, CALLS, TIMEOUT_S = 10, 200, 900


def child(vid, model, op, cache, out_path):
    rec = dict(id=vid, model=model, op=op, batch=batch_of(model), warmup=WARMUP, calls=CALLS, status='running')
    try:
        import torch
        import furiosa.torch as ft
        from torch.utils import _pytree as pytree
        from common import timed_call
        fusion = ft.set_fusion(1)
        if fusion.num_fusion != 1: raise RuntimeError('fusion must be 1')
        if Path(cache).exists(): raise RuntimeError('Never reuse an existing cache dir')
        args, kwargs = torch.load(HERE/'args'/model/f'{vid}.pt', weights_only=False)   # written by op_count.py
        _, name, overload = op.split('.')
        func = getattr(getattr(torch.ops.aten, name), overload)
        is_t = lambda v: isinstance(v, torch.Tensor)
        flat, spec = pytree.tree_flatten((args, kwargs))
        with torch.inference_mode():
            ca, ck = pytree.tree_unflatten([v.clone() if is_t(v) else v for v in flat], spec)
            ref = func(*ca, **ck).float()
        with ft.config.cpu_fallback(False), ft.config.cache_context(str(cache), summary=False), torch.inference_mode():
            rec.update(cpu_fallback=ft.config.get_cpu_fallback(), device_configuration=str(ft.get_device_configuration()))
            if rec['cpu_fallback']: raise RuntimeError('cpu_fallback must be False')
            dflat = [v.to(DEVICE) if is_t(v) else v for v in flat]
            rec['shapes'] = [list(v.shape) for v in flat if is_t(v)]
            rec['dtypes'] = [str(v.dtype) for v in flat if is_t(v)]
            rec['strides_kept'] = all(v.stride() == d.stride() for v, d in zip(flat, dflat) if is_t(v))
            da, dk = pytree.tree_unflatten(dflat, spec)
            stream = ft.current_stream(DEVICE); stream.synchronize()
            call = lambda _: func(*da, **dk)
            phases = {'first': [], 'warmup': [], 'measure': []}
            for phase, n in [('first', 1), ('warmup', WARMUP), ('measure', CALLS)]:
                for _ in range(n):
                    y, ms, ok = timed_call(call, None, stream.synchronize)
                    if not ok: raise RuntimeError('invalid timing')
                    phases[phase].append(ms)
                if phase == 'first':
                    out = y.detach().to('cpu').float(); stream.synchronize()
                    rec.update(out_shape=list(out.shape), max_abs_diff_vs_cpu=float((out-ref).abs().max()), ref_abs_max=float(ref.abs().max()))
            stream.synchronize(); t0 = time.perf_counter_ns()
            for _ in range(CALLS): y = call(None)
            stream.synchronize(); b2b_ms = (time.perf_counter_ns()-t0)/1e6
        us = [v*1000 for v in phases['measure']]
        rec.update(first_call_ms=phases['first'][0], warmup_ms=phases['warmup'], measure_ms=phases['measure'],
                   per_call=dict(n=len(us), mean_us=st.mean(us), stdev_us=st.stdev(us), median_us=st.median(us), min_us=min(us), max_us=max(us)),
                   back_to_back_us_per_call=b2b_ms*1000/CALLS, status='ok')
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        rec.update(status='fail', error_type=type(e).__name__, error_head=(str(e).strip().splitlines() or [''])[0][:300])
    append(out_path, rec)


def batch_of(model):
    return 4 if model == 'vit_b4' else 1


def append(path, rec):
    with open(path, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False)+'\n')


def ids_in(path):
    return {json.loads(l)['id'] for l in Path(path).read_text().splitlines()} if Path(path).exists() else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only'); ap.add_argument('--out', default=str(HERE/'op_cost.jsonl'))
    ap.add_argument('--child', nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child: return child(*a.child, a.out)
    env = dict(os.environ)
    for k in ['TORCH_LOGS', 'FURIOSA_TORCH_LOG', 'FURIOSA_TORCH_PROFILE']: env.pop(k, None)
    count = json.loads((HERE/'op_count.json').read_text())
    todo = [(v['id'], m, g['op']) for m, d in count['models'].items() for g in d['groups'] for v in g['variants']]
    if a.only: todo = [t for t in todo if t[0] in a.only.split(',')]
    stamp = time.strftime('%Y%m%d_%H%M%S'); (HERE/'logs').mkdir(exist_ok=True)
    for i, (vid, m, op) in enumerate(todo, 1):
        if vid in ids_in(a.out): continue   # already measured in this file
        t0 = time.perf_counter(); status = ''
        with open(HERE/'logs'/f'{vid}.log', 'w') as lf:
            try:
                rc = subprocess.run([sys.executable, '-u', __file__, '--out', a.out, '--child', vid, m, op, str(HERE/'cache'/stamp/vid)],
                                    stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=TIMEOUT_S).returncode
                if vid not in ids_in(a.out): append(a.out, dict(id=vid, model=m, op=op, batch=batch_of(m), status='crash', returncode=rc))
            except subprocess.TimeoutExpired:
                append(a.out, dict(id=vid, model=m, op=op, batch=batch_of(m), status='timeout', timeout_s=TIMEOUT_S))
        r = next(json.loads(l) for l in Path(a.out).read_text().splitlines() if json.loads(l)['id'] == vid)
        pc = r.get('per_call', {})
        print(f"[{i}/{len(todo)}] {vid} {r['status']} {pc.get('median_us', 0):.1f} us (median) {r.get('error_head', '')[:100]} {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
