#!/usr/bin/env python3
"""Why is ViT's cat(class token, patch tokens) slow? Same values and shapes, different memory layout.

Cases (batch 1 and 4; patch tokens [B,196,768] captured from the real forward by op_count.py):
  permuted    cat with the patch tokens right after permute (stride 1,196), as in the model
  contiguous  patch.contiguous() alone
  cat_after   cat with the output of patch.contiguous(), made on the NPU before timing
  both        patch.contiguous() and cat together in one timed call
  fresh       cat with tensors that are contiguous from the start (copied from CPU)
The class token is the captured one (an expand view: stride 0 at batch 4) except in 'fresh'.
Protocol as op_cost.py: fresh process + new cache per case, fusion 1, cpu_fallback(False),
inference_mode, BF16, first 1 + warmup 10 + measured 200 (sync -> op -> sync), then 200 back to back.
NPU occupancy is NOT checked (on request).

Usage: python cat_layout.py            -> cat_layout.jsonl and a table
       python cat_layout.py --report   table only (no NPU)
"""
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
from op_cost import CALLS, DEVICE, TIMEOUT_S, WARMUP, append  # noqa: E402
OUT = HERE/'cat_layout.jsonl'
ARGS = {1: HERE/'args'/'vit'/'vit_004_cat.pt', 4: HERE/'args'/'vit_b4'/'vit_b4_004_cat.pt'}
CASES = ['permuted', 'contiguous', 'cat_after', 'both', 'fresh']


def child(case, B, cache):
    rec = dict(case=case, batch=B, warmup=WARMUP, calls=CALLS, status='running')
    try:
        import torch
        import furiosa.torch as ft
        from common import timed_call
        if ft.set_fusion(1).num_fusion != 1: raise RuntimeError('fusion must be 1')
        if Path(cache).exists(): raise RuntimeError('Never reuse an existing cache dir')
        ((cls, patch), dim), _ = torch.load(ARGS[B], weights_only=False)   # written by op_count.py
        assert dim == 1 and not patch.is_contiguous()
        ref = patch.contiguous() if case == 'contiguous' else torch.cat([cls, patch], dim)
        if case == 'fresh': cls, patch = (t.contiguous().clone(memory_format=torch.contiguous_format) for t in (cls, patch))
        with ft.config.cpu_fallback(False), ft.config.cache_context(str(cache), summary=False), torch.inference_mode():
            rec['cpu_fallback'] = ft.config.get_cpu_fallback()
            if rec['cpu_fallback']: raise RuntimeError('cpu_fallback must be False')
            c, p = cls.to(DEVICE), patch.to(DEVICE)
            if case == 'cat_after': p = p.contiguous()
            rec.update(cls_shape=list(c.shape), cls_stride=list(c.stride()), patch_shape=list(p.shape), patch_stride=list(p.stride()),
                       patch_contiguous=p.is_contiguous())
            if rec['patch_contiguous'] != (case in ('cat_after', 'fresh')): raise RuntimeError(f'unexpected layout on the NPU: {rec}')
            call = {'contiguous': lambda _: p.contiguous(), 'both': lambda _: torch.cat([c, p.contiguous()], dim)}.get(case, lambda _: torch.cat([c, p], dim))
            stream = ft.current_stream(DEVICE); stream.synchronize()
            phases = {'first': [], 'warmup': [], 'measure': []}
            for phase, n in [('first', 1), ('warmup', WARMUP), ('measure', CALLS)]:
                for _ in range(n):
                    y, ms, ok = timed_call(call, None, stream.synchronize)
                    if not ok: raise RuntimeError('invalid timing')
                    phases[phase].append(ms)
            stream.synchronize(); t0 = time.perf_counter_ns()
            for _ in range(CALLS): y = call(None)
            stream.synchronize(); b2b_ms = (time.perf_counter_ns()-t0)/1e6
            rec.update(out_stride=list(y.stride()), out_equal_cpu=bool(torch.equal(y.to('cpu'), ref)))
        us = [v*1000 for v in phases['measure']]
        rec.update(first_call_ms=phases['first'][0], warmup_ms=phases['warmup'], measure_ms=phases['measure'],
                   per_call=dict(n=len(us), mean_us=st.mean(us), stdev_us=st.stdev(us), median_us=st.median(us), min_us=min(us), max_us=max(us)),
                   back_to_back_us_per_call=b2b_ms*1000/CALLS, status='ok')
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        rec.update(status='fail', error_type=type(e).__name__, error_head=(str(e).strip().splitlines() or [''])[0][:300])
    append(OUT, rec)


def rows():
    return {(r['batch'], r['case']): r for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else {}


def report():
    print('| batch | 경우 | 패치 stride (NPU) | 중앙값 µs | 평균 ± SD µs | 연속 호출 µs | 첫 호출 ms | 출력 = CPU |')
    print('|---|---|---|---|---|---|---|---|')
    for (B, case), r in rows().items():
        if r['status'] != 'ok': print(f"| {B} | {case} | {r['status']} {r.get('error_head', '')} | | | | | |"); continue
        p = r['per_call']
        print(f"| {B} | {case} | {tuple(r['patch_stride'])} | {p['median_us']:.1f} | {p['mean_us']:.1f} ± {p['stdev_us']:.1f} "
              f"| {r['back_to_back_us_per_call']:.1f} | {r['first_call_ms']:.1f} | {'같음' if r['out_equal_cpu'] else '다름'} |")


def main():
    if '--child' in sys.argv:
        case, B, cache = sys.argv[-3:]
        return child(case, int(B), cache)
    if '--report' not in sys.argv:
        env = {k: v for k, v in os.environ.items() if k not in ('TORCH_LOGS', 'FURIOSA_TORCH_LOG', 'FURIOSA_TORCH_PROFILE')}
        stamp = time.strftime('cat_layout_%Y%m%d_%H%M%S'); (HERE/'logs').mkdir(exist_ok=True)
        for B in ARGS:
            for case in CASES:
                if (B, case) in rows(): continue
                extra = dict(case=case, batch=B)
                with open(HERE/'logs'/f'cat_layout_{case}_b{B}.log', 'w') as lf:
                    try:
                        rc = subprocess.run([sys.executable, '-u', __file__, '--child', case, str(B), str(HERE/'cache'/stamp/f'{case}_b{B}')],
                                            stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=TIMEOUT_S).returncode
                        if (B, case) not in rows(): append(OUT, dict(**extra, status='crash', returncode=rc))
                    except subprocess.TimeoutExpired:
                        append(OUT, dict(**extra, status='timeout', timeout_s=TIMEOUT_S))
                print(f'B{B} {case}:', rows()[B, case]['status'], flush=True)
    report()


if __name__ == '__main__':
    main()
