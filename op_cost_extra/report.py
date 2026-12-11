#!/usr/bin/env python3
"""Predicted eager latency = sum(calls per forward x single-op cost), next to the bench measurement.
Reads op_count.json + op_cost.jsonl; prints the tables (no NPU)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = {'vit': ('ViT-B/16', 45.003), 'resnet': ('ResNet-50 split128', 20.566), 'bert': ('BERT-base', 18.471)}   # PE1 B1 eager representative_ms

VIT_CAT = [(1, 'vit_004_cat', 45.003), (4, 'vit_b4_004_cat', 122.690)]


def main():
    count = json.loads((HERE/'op_count.json').read_text())['models']
    cost = {r['id']: r for r in map(json.loads, (HERE/'op_cost.jsonl').read_text().splitlines())}
    cost = {k: v for k, v in cost.items() if v['status'] == 'ok'}
    get = {'median': lambda r: r['per_call']['median_us'], 'mean': lambda r: r['per_call']['mean_us'], 'b2b': lambda r: r['back_to_back_us_per_call']}
    print('| 모델 | 합산 기준 | npu 합 ms | view+no_pu1 합 ms | 예측 Eager ms | bench 실측 ms | 예측/실측 | 실측−예측 ms |')
    print('|---|---|---|---|---|---|---|---|')
    missing = {}
    for m, (title, meas) in BENCH.items():
        vs = [(g, v) for g in count[m]['groups'] for v in g['variants']]
        missing[m] = [(v['id'], v['count']) for _, v in vs if v['id'] not in cost]
        for key, label in [('median', '매번 sync, 중앙값'), ('mean', '매번 sync, 평균'), ('b2b', '연속 호출(sync 1회)')]:
            s = {True: 0, False: 0}
            for g, v in vs:
                if v['id'] in cost: s[g['cls'] == 'npu'] += v['count']*get[key](cost[v['id']])/1000
            t = s[True]+s[False]
            print(f'| {title} | {label} | {s[True]:.3f} | {s[False]:.3f} | {t:.3f} | {meas:.3f} | {t/meas:.2f} | {meas-t:+.3f} |')
    print('\n### ViT cat (class token + 패치 토큰), PE1 Eager\n')
    print('| batch | cat 중앙값 ms | 평균 ± SD ms | 연속 ms | bench 실측 ms | cat 비중 | 실측−cat ms |')
    print('|---|---|---|---|---|---|---|')
    for b, vid, meas in VIT_CAT:
        r = cost[vid]; pc = r['per_call']; med = pc['median_us']/1000
        print(f"| {b} | {med:.3f} | {pc['mean_us']/1000:.3f} ± {pc['stdev_us']/1000:.3f} | {r['back_to_back_us_per_call']/1000:.3f} | {meas:.3f} | {med/meas:.1%} | {meas-med:.3f} |")
    for m, (title, _) in BENCH.items():
        d = count[m]
        print(f"\n### {title}: {d['total']}회 호출 {d['by_class']}, 고유 {d['n_groups']}종 (변형 {d['n_variants']}개), 측정 실패 {missing[m] or '없음'}\n")
        print('| 연산 | 분류 | 입력 shape | 호출 | 중앙값 µs | 평균 ± SD µs | 연속 µs | 호출×중앙값 ms |')
        print('|---|---|---|---|---|---|---|---|')
        rows = []
        for g in d['groups']:
            ok = [(v['count'], cost[v['id']]) for v in g['variants'] if v['id'] in cost]
            n = sum(c for c, _ in ok)
            if not n: rows.append((0, f"| {g['op']} | {g['cls']} | {g['shapes']} | {g['count']} | 실패 | | | |")); continue
            w = lambda f: sum(c*f(r) for c, r in ok)/n   # count-weighted over variants
            tot = sum(c*get['median'](r) for c, r in ok)/1000
            rows.append((tot, f"| {g['op'].removeprefix('aten.').removesuffix('.default')} | {g['cls']} | {' '.join('×'.join(map(str, s)) for s in g['shapes'])} | {g['count']} "
                              f"| {w(get['median']):.1f} | {w(get['mean']):.1f} ± {w(lambda r: r['per_call']['stdev_us']):.1f} | {w(get['b2b']):.1f} | {tot:.3f} |"))
        for _, line in sorted(rows, key=lambda r: -r[0]): print(line)
    bad = [(r['id'], r['max_abs_diff_vs_cpu'], r['ref_abs_max']) for r in cost.values() if not r['max_abs_diff_vs_cpu'] <= 0.05*max(r['ref_abs_max'], 1e-6)]
    print('\n출력이 CPU와 5% 넘게 다른 연산:', bad or '없음', '/ stride가 달라진 입력:', [r['id'] for r in cost.values() if not r['strides_kept']] or '없음')


if __name__ == '__main__':
    main()
