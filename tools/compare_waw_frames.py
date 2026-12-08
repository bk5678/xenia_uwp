"""Summarize World at War frame windows from matched Xenia One X test runs."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

COUNTS = ('n', 'draw_attempts', 'pending_pipeline_draws', 'submission_fence_waits',
          'query_pool_waits', 'query_resolve_waits')
DURATIONS = ('swap_fps', 'p50_ms', 'p95_ms', 'max_ms', 'submission_fence_wait_ms',
             'query_pool_wait_ms', 'query_resolve_wait_ms')
REQUIRED = frozenset((*COUNTS, *DURATIONS, 'fast'))
ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def decode(line):
    """Return one complete 120-interval window; reject truncated or duplicate fields."""
    fields = {}
    for word in line.split():
        name, separator, val = word.partition('=')
        if not separator or name not in REQUIRED:
            continue
        if name in fields:
            raise ValueError('duplicate ' + name)
        fields[name] = val
    if set(fields) != REQUIRED:
        raise ValueError('missing fields')
    mode = fields.pop('fast').lower()
    if mode not in ('true', 'false', '0', '1'):
        raise ValueError('invalid mode')
    if not all(re.fullmatch(r'[0-9]+', fields[k]) for k in COUNTS):
        raise ValueError('invalid count')
    row = {k: int(fields[k]) for k in COUNTS}
    row.update({k: float(fields[k]) for k in DURATIONS})
    if (row['n'] != 120 or row['swap_fps'] <= 0 or
        any(not math.isfinite(row[k]) or row[k] < 0 for k in DURATIONS) or
        not row['p50_ms'] <= row['p95_ms'] <= row['max_ms'] or
        row['pending_pipeline_draws'] > row['draw_attempts']):
        raise ValueError('invalid values')
    return mode in ('true', '1'), row


def read(path):
    path = Path(path)
    with path.open('rb') as file:
        bom = file.read(2)
    encoding = 'utf-16' if bom in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    buckets = {False: [], True: []}
    rejected = []
    with path.open(encoding=encoding, errors='replace') as file:
        for number, line in enumerate(file, 1):
            clean = ANSI.sub('', line)
            _, seen, body = clean.partition('WAW_FRAME ')
            if seen:
                try:
                    mode, row = decode(body)
                except (ValueError, OverflowError):
                    rejected.append(number)
                else:
                    buckets[mode].append(row)
    return buckets, rejected


def report(rows):
    n = sum(r['n'] for r in rows)
    seconds = sum(r['n'] / r['swap_fps'] for r in rows)
    draws = sum(r['draw_attempts'] for r in rows)
    skipped = sum(r['pending_pipeline_draws'] for r in rows)
    out = dict(windows=len(rows), swap_intervals=n, seconds=round(seconds, 2),
               guest_swap_fps=round(n / seconds, 2),
               median_window_p50_ms=round(statistics.median(r['p50_ms'] for r in rows), 2),
               median_window_p95_ms=round(statistics.median(r['p95_ms'] for r in rows), 2),
               longest_interval_ms=max(r['max_ms'] for r in rows), draw_attempts=draws,
               draws_skipped_waiting_for_pipeline=skipped,
               skipped_draw_pct=round(skipped * 100 / draws, 2) if draws else None)
    for prefix in ('submission_fence', 'query_pool', 'query_resolve'):
        count_key = prefix + '_waits'
        time_key = prefix + '_wait_ms'
        out[count_key] = sum(r[count_key] for r in rows)
        out[time_key] = round(sum(r[time_key] for r in rows), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path, help='log for one measured scene, round and game build')
    reports = []
    try:
        for path in parser.parse_args().logs:
            buckets, rejected = read(path)
            groups = {('optimized' if k else 'baseline'): report(rows)
                      for k, rows in buckets.items() if rows}
            if not groups:
                raise ValueError(f'{path} has no complete WAW_FRAME windows ({len(rejected)} malformed).')
            reports.append(dict(log=str(path), modes=groups,
                                malformed_windows=len(rejected), first_malformed_lines=rejected[:8]))
    except (ValueError, OSError) as err:
        parser.exit(1, str(err) + '\n')
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
