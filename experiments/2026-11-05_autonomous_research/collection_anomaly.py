"""Read-only, narrow raw-source audit of March15-18 Google20 count collapse.

Read selected columns once per table in March8-25 only. No model, downloads,
new dataset/cache construction or full-file feature materialization.
Use research/2026-09-22_plan_support/data/.venv/bin/python.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from collections import Counter
import csv, hashlib, json, time
import numpy as np
import tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'collection_anomaly'
AUDIT = ROOT / 'experiments/2026-10-28_data_audit'
SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
FIELDS = ['ID', 'APP', 'PPI', 'PPI_LEN', 'QUIC_SNI', 'TIME_FIRST', 'TIME_LAST',
          'DURATION', 'PACKETS', 'PACKETS_REV', 'PROTOCOL', 'DST_PORT',
          'QUIC_VERSION', 'QUIC_CLIENT_VERSION']


def read(p): return json.loads(Path(p).read_text())
def dump(p, d):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n'); tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def csvsave(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
def stat(p):
    s = p.stat(); return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)
def fraction(mask): return float(np.mean(mask)) if len(mask) else None

def quality(ppi):
    active = ppi[:, 1] != 0; pad = ~active; length = active.sum(1)
    reasons = dict(nonfinite=~np.isfinite(ppi).all((1, 2)),
                   negative_ipt=(ppi[:, 0] < 0).any(1), first_ipt_nonzero=ppi[:, 0, 0] != 0,
                   invalid_direction=~np.isin(ppi[:, 1], [-1, 0, 1]).all(1),
                   nonpositive_active_size=(active & (ppi[:, 2] <= 0)).any(1),
                   nonzero_padding=(pad & (ppi != 0).any(1)).any(1),
                   nontrailing_padding=(active & (np.cumsum(pad, axis=1) > 0)).any(1),
                   empty_ppi=length == 0)
    valid = ~np.logical_or.reduce(list(reasons.values()))
    return valid, reasons, length


def summarize(d, mask, valid, reasons, length, day):
    n = int(mask.sum()); ppi = d['PPI'][mask]; lens = length[mask]
    tf, tl = d['TIME_FIRST'][mask], d['TIME_LAST'][mask]
    base = datetime.strptime(day, '%Y%m%d').replace(tzinfo=timezone.utc).timestamp()
    sni = np.char.strip(d['QUIC_SNI'][mask]); empty = sni == b''
    null_literal = np.isin(np.char.lower(sni), [b'null', b'none', b'nan', b'-'])
    finite = np.isfinite(tf) & np.isfinite(tl)
    offsets = np.floor((tf[finite] - base) / 86400).astype('i8')
    date_offsets = {str(int(k)): int(v) for k, v in zip(*np.unique(offsets, return_counts=True))}
    hh = np.floor(tf[finite] / 3600).astype('i8')
    r = dict(rows=n, valid_rows=int((mask & valid).sum()), valid_fraction=float(valid[mask].mean()) if n else None,
             sni_empty_rows=int(empty.sum()), sni_empty_fraction=fraction(empty), sni_null_literal_rows=int(null_literal.sum()),
             sni_unique_nonempty=int(len(np.unique(sni[~empty]))),
             ppi_len_mismatch=int((d['PPI_LEN'][mask] != lens).sum()),
             ppi_len_min=int(lens.min()) if n else None, ppi_len_median=float(np.median(lens)) if n else None,
             ppi_len_le1=int((lens <= 1).sum()), ppi_len_le4=int((lens <= 4).sum()), ppi_len_30=int((lens == 30).sum()),
             declared_ppi_len_zero=int((d['PPI_LEN'][mask] == 0).sum()),
             total_packets_below_ppi=int(((d['PACKETS'][mask].astype('u8') + d['PACKETS_REV'][mask]) < lens).sum()),
             non_udp_rows=int((d['PROTOCOL'][mask] != 17).sum()), port_not443_rows=int((d['DST_PORT'][mask] != 443).sum()),
             server_quic_version_zero=int((d['QUIC_VERSION'][mask] == 0).sum()),
             client_quic_version_zero=int((d['QUIC_CLIENT_VERSION'][mask] == 0).sum()),
             timestamp_nonfinite=int((~finite).sum()), negative_duration=int((tl < tf).sum()),
             first_at_exact_hour_rows=int(np.isclose(tf, np.floor(tf / 3600) * 3600, rtol=0, atol=1e-6).sum()),
             utc_hour_bins=int(len(np.unique(hh))), first_time_min=float(tf.min()) if n else None,
             first_time_max=float(tf.max()) if n else None, last_time_max=float(tl.max()) if n else None,
             first_utc_min=datetime.fromtimestamp(float(tf.min()), timezone.utc).isoformat() if n else None,
             first_utc_max=datetime.fromtimestamp(float(tf.max()), timezone.utc).isoformat() if n else None,
             relative_first_hour_min=float((tf.min() - base) / 3600) if n else None,
             relative_first_hour_max=float((tf.max() - base) / 3600) if n else None,
             utc_date_offset_counts=date_offsets,
             max_duration_field_error_seconds=float(np.max(np.abs((tl - tf) - d['DURATION'][mask]))) if n else None)
    r.update({k: int((mask & a).sum()) for k, a in reasons.items()})
    return r


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'summary.json').exists(): raise FileExistsError('Preserve the existing completed diagnostic')
    began = time.perf_counter(); source_before = stat(SOURCE)
    am = read(AUDIT / 'manifest.json'); cfg = read(ROOT / 'experiments/2026-10-30_midterm_restart/config.json')
    codes = np.asarray(cfg['cohorts']['google_only20']['codes'])
    meta = np.load(AUDIT / 'meta.npy', mmap_mode='r')[:am['selected_valid_rows']]
    ix = np.flatnonzero((meta['day'] >= 20250308) & (meta['day'] <= 20250325))
    window_meta = np.asarray(meta[ix]); cached_ppi = np.load(AUDIT / 'ppi.npy', mmap_mode='r')
    manifest = read(HERE / 'inputs/manifest.json')
    stages = {k: manifest['e1'][k]['day_counts'] for k in ['original_q1_population', 'eligible_after_frozen_exclusion', 'eligible_after_old_q1_training_exclusion']}
    dates = [(datetime(2025, 3, 8) + timedelta(days=i)).strftime('%Y%m%d') for i in range(18)]
    daily, classes, hourly, comparisons, timelines, source_hashes = [], [], [], [], [], []
    schema = None; enums = None; rows_read = 0
    with tables.open_file(SOURCE, mode='r') as h:
        node_by_day = {t.name[1:]: t for t in h.root.flows._f_iter_nodes() if t.name[1:] in dates}
        if set(node_by_day) != set(dates): raise ValueError('Requested source daily table missing')
        for day in dates:
            t = node_by_day[day]
            if not set(FIELDS).issubset(t.colnames): raise ValueError('Required diagnostic columns absent')
            if schema is None:
                schema = {k: str(t.dtype.fields[k][0]) for k in FIELDS}
                enums = {k: int(v) for k, v in dict(t.get_enum('APP')).items()}
            # Each selected raw column is read once; no full-row/whole-file reads.
            d = {k: t.col(k) for k in FIELDS}; rows_read += int(t.nrows)
            if any(len(a) != t.nrows for a in d.values()): raise ValueError('Raw column length mismatch')
            valid, reasons, length = quality(d['PPI'])
            google = np.isin(d['APP'], codes)
            labelled = (d['APP'] >= 1) & (d['APP'] <= 50)
            cohorts = dict(all=np.ones(t.nrows, dtype=bool), google20=google,
                           other_named=labelled & ~google, default_background=d['APP'] == 0,
                           google_background=d['APP'] == 51, facebook_background=d['APP'] == 52)
            for cohort, mask in cohorts.items():
                r = dict(day=day, weekday=datetime.strptime(day, '%Y%m%d').strftime('%a'), cohort=cohort,
                         **summarize(d, mask, valid, reasons, length, day))
                daily.append(r)
            names = {v: k for k, v in enums.items()}
            for code in range(max(names) + 1):
                mask = d['APP'] == code
                r = summarize(d, mask, valid, reasons, length, day)
                classes.append(dict(day=day, code=code, service=names.get(code, 'unknown'),
                                    rows=r['rows'], valid_rows=r['valid_rows'], sni_empty_rows=r['sni_empty_rows'],
                                    ppi_len_median=r['ppi_len_median'], first_utc_min=r['first_utc_min'], first_utc_max=r['first_utc_max']))
            base = datetime.strptime(day, '%Y%m%d').replace(tzinfo=timezone.utc).timestamp()
            hh = np.floor(d['TIME_FIRST'] / 3600).astype('i8')
            for hour in range(int(hh.min()), int(hh.max()) + 1):
                m = hh == hour
                hourly.append(dict(source_day=day, utc_hour=datetime.fromtimestamp(hour * 3600, timezone.utc).isoformat(),
                                   source_day_relative_hour=(hour * 3600 - base) / 3600,
                                   rows=int(m.sum()), google20_rows=int((m & google).sum()), named_rows=int((m & labelled).sum()),
                                   sni_empty_rows=int((m & (d['QUIC_SNI'] == b'')).sum())))
            good = valid & google
            local = np.flatnonzero((window_meta['day'] == int(day)) & np.isin(window_meta['app'], codes))
            cache_rows = ix[local]; cache = window_meta[local]
            raw_order = np.argsort(d['ID'][good]); cache_order = np.argsort(cache['id'])
            equal_ids = bool(np.array_equal(d['ID'][good][raw_order], cache['id'][cache_order]))
            equal_ppi = bool(equal_ids and np.array_equal(d['PPI'][good][raw_order].transpose(0, 2, 1), cached_ppi[cache_rows[cache_order]]))
            source_counts = dict(Counter(map(int, d['APP'][good])))
            cache_counts = dict(Counter(map(int, cache['app'])))
            comparisons.append(dict(day=day, raw_all=int(t.nrows), raw_google20=int(google.sum()),
                                    raw_google20_valid=int(good.sum()), audit_cache_google20=int(len(cache)),
                                    class_counts_match=source_counts == cache_counts, ids_exact_match=equal_ids, ppi_exact_match=equal_ppi,
                                    **{k: int(v.get(day, 0)) for k, v in stages.items()}))
            timeline = dict(day=day, source_table=t.name, nrows=int(t.nrows), columns_read=FIELDS,
                            table_filters=str(t.filters), source_relative_path=t._v_pathname)
            timelines.append(timeline)
            source_hashes.append(dict(day=day, selected_fields_sha256={k: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for k, a in d.items()}))
            print(json.dumps(dict(day=day, raw_all=int(t.nrows), google20=int(google.sum()), valid_google20=int(good.sum()),
                                  sni_empty=int((d['QUIC_SNI'] == b'').sum()), cache_equal=equal_ppi)), flush=True)
            del d
    source_after = stat(SOURCE)
    if source_before != source_after: raise ValueError('Source size/mtime changed during read-only inspection')
    result = dict(completed=True, created_utc=datetime.now(timezone.utc).isoformat(),
                  source=str(SOURCE.relative_to(ROOT)), source_stat_before=source_before, source_stat_after=source_after,
                  historical_expected_source_sha256=am['source_sha256'], source_full_sha_recomputed=False,
                  source_integrity_note='Existing verified source SHA is referenced; this narrow audit checks source stat unchanged and hashes only selected fields in requested dates.',
                  source_root_user_attrs=[], selected_field_schema=schema, app_enum=enums,
                  dates=dates, requested_table_count=len(dates), rows_read=rows_read,
                  column_read_policy='Each selected column exactly once per requested daily table; no full-file PPI feature/cache saved.',
                  source_tables=timelines, source_field_hashes=source_hashes,
                  quality_policy='Exactly the eight PPI-validity rejection flags in experiments/2026-10-28_data_audit/analyze.py; SNI/protocol/port/version flags descriptive only.',
                  pipeline_counts=comparisons, daily=daily, class_rows=classes, hourly=hourly,
                  checks=dict(all_raw_valid_google_ids_match_audit_cache=all(r['ids_exact_match'] for r in comparisons),
                              all_raw_google_ppi_equal_cached=all(r['ppi_exact_match'] for r in comparisons),
                              all_raw_class_counts_match_cache=all(r['class_counts_match'] for r in comparisons),
                              all_source_google_valid_counts_equal_original_e1_counts=all(r['raw_google20_valid'] == r['original_q1_population'] for r in comparisons)),
                  code_sha256=sha(Path(__file__)), elapsed_seconds=time.perf_counter() - began)
    csvsave(OUT / 'daily_cohorts.csv', daily); csvsave(OUT / 'daily_classes.csv', classes)
    csvsave(OUT / 'hourly_counts.csv', hourly); csvsave(OUT / 'pipeline_counts.csv', comparisons)
    dump(OUT / 'summary.json', result)
    print(json.dumps(dict(completed=True, rows_read=rows_read, checks=result['checks'], elapsed_seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__': run()
