"""Stage 12 M1 inference. Default: Validation-only check, never release Test.

Only M1/evaluation_outputs is written. Original models/data are read-only.
Full-period mode requires the user's hash-bound M1 prediction-only authorization.
No optimizer, training, refitting, clipping, metrics or model selection.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DL, ROOT = HERE.parent, HERE.parent.parent
COMMON = DL / '00_Common'
OUT = HERE / 'evaluation_outputs'
for key, suffix in [('TMP', 'tmp'), ('TEMP', 'tmp'), ('TMPDIR', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('CUDA_CACHE_PATH', 'cache/cuda'),
                    ('MPLCONFIGDIR', 'cache/matplotlib')]:
    os.environ[key] = str(OUT / suffix)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMMON))

FIRST = datetime(2013, 11, 11, 12)
TRAIN_END = datetime(2021, 12, 31, 23)
VAL_END = datetime(2023, 12, 31, 23)
TEST_END = datetime(2025, 12, 29, 11)
HOUR = timedelta(hours=1)
HORIZONS = (1, 6, 12, 24)
SEEDS = tuple(range(20261012, 20261017))
FIELDS = ['Model', 'Station', 'Origin_Time', 'Target_Time', 'Horizon', 'Seed',
          'Split', 'Sample_ID', 'y_true', 'y_pred', 'Checkpoint_SHA256']
AUTHORIZATION = OUT / 'prediction_authorization.json'
EXECUTION_POLICY = HERE / 'M1_Stage12_Prediction_Only_Execution.md'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def output_path(path):
    path = Path(path).resolve()
    require(path.is_relative_to(OUT.resolve()), 'Write outside M1 evaluation_outputs')
    return path


def atomic(path, content):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    temp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        require(temp.read_bytes() == content, 'Temporary output verification failed')
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def write(path, value):
    atomic(path, canonical(value))


def immutable(path, value):
    payload = canonical(value)
    if path.exists():
        require(path.read_bytes() == payload, f'Resume fingerprint changed: {path}')
    else:
        atomic(path, payload)


@contextmanager
def exclusive():
    path = output_path(OUT / 'worker.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                f.write(b'0'); f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def setup_torch():
    for suffix in ['tmp', 'cache', 'cache/cuda', 'cache/matplotlib']:
        output_path(OUT / suffix).mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    require(torch.cuda.is_available(), 'CUDA required; no silent CPU fallback')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return np, torch


def preflight():
    """Byte-level checks only; do not parse any workbook or Test values."""
    locks = {m: read(DL / m / 'lock_outputs/manifest.json') for m in ['M1','M2']}
    for m, lock in locks.items():
        seeds = list(SEEDS) if m == 'M1' else [SEEDS[0]]
        require(lock['status'] == 'READY_FOR_TEST' and lock['horizons'] == list(HORIZONS)
                and lock['seeds'] == seeds, f'Invalid model lock: {m}')
    lock = locks['M1']
    require(lock['input_dim'] == 6 and lock['lookback'] == 24, 'M1 input changed')
    require(len(lock['runs']) == 20 and
            {(r['horizon'], r['seed']) for r in lock['runs']} ==
            {(h,s) for h in HORIZONS for s in SEEDS}, 'M1 checkpoint grid incomplete')
    scaler_path = COMMON / 'preprocessing_outputs/preprocessing_manifest.json'
    require(all(l['preprocessing_manifest_sha256'] == digest(scaler_path)
                for l in locks.values()), 'Scaler mismatch')
    for h in HORIZONS:
        rows = [r for l in locks.values() for r in l['runs'] if r['horizon'] == h]
        require(len({(r['common_index_sha256'], r['training_samples'],
                      r['validation_samples']) for r in rows}) == 1, 'Common samples differ')
    for name in ('Kalman', 'Raw'):
        path = ROOT / f'01_Kalman/Nakdong/Nakdong_{name}.xlsx'
        require(digest(path) == lock['source_excel_sha256'][name], f'{name} workbook changed')
    require(digest(HERE / 'M1_Confirm_Config.json') == lock['stage9_config_sha256'],
            'Training configuration changed')
    require(digest(HERE/'finaltrain_outputs/summary.json') == lock['stage10_summary_sha256'],
            'Stage 10 summary changed')
    for r in lock['runs']:
        final = HERE/'finaltrain_outputs'/f"h{r['horizon']:02d}_s{r['seed']}"
        require(digest(final/'manifest.json') == r['finaltrain_manifest_sha256'],
                'Final model manifest changed')
        meta = read(final/'manifest.json')
        source = (HERE/meta['source_run']).resolve()
        require(source.is_relative_to(HERE.resolve()), 'Invalid source run path')
        require(digest(source/'run_manifest.json') == r['source_run_manifest_sha256'],
                'Source run manifest changed')
        require(digest(final/'best.checkpoint') == r['checkpoint_sha256']['best'],
                'Final best checkpoint changed')
        spec = read(source/'run_manifest.json')
        # Reproduce the historical model-code fingerprint without importing a trainer.
        names = ['M1_Confirm.py','M1_DeepLSTM.py','M1_Confirm_Config.json','run_m1_confirm_wsl.sh']
        code_sha = hashlib.sha256(canonical({n:digest(HERE/n) for n in names})).hexdigest()
        require(spec['fingerprints']['model_code_sha256'] == code_sha,
                'Locked training/model code changed')
        idx = COMMON/f"common_index_outputs/common_index_h{r['horizon']:02d}_train_validation.csv.gz"
        require(digest(idx) == r['common_index_sha256'], 'Common index changed')
    return lock, read(scaler_path), {
        'model_locks': {m:digest(DL/m/'lock_outputs/manifest.json') for m in locks},
        'scaler_sha256': digest(scaler_path),
        'evaluator_sha256': digest(Path(__file__)),
        'model_code_sha256': digest(HERE/'M1_DeepLSTM.py'),
        'checks_code_sha256': digest(HERE/'M1_Evaluate_Checks.py'),
        'source_excel_sha256': lock['source_excel_sha256'],
    }


def load_model(row, torch):
    from M1_DeepLSTM import DeepLSTM
    from Nakdong_DL_RunState import _unpack, CHECKPOINT_MAGIC
    directory = HERE / 'finaltrain_outputs' / f"h{row['horizon']:02d}_s{row['seed']}"
    meta = read(directory/'manifest.json')
    path = directory/'best.checkpoint'
    require(digest(path) == row['checkpoint_sha256']['best'], 'Best checkpoint hash mismatch')
    envelope = torch.load(io.BytesIO(_unpack(CHECKPOINT_MAGIC, path.read_bytes())),
                          map_location='cpu', weights_only=False)
    require(envelope['kind'] == 'best' and envelope['manifest_sha256'] ==
            row['source_run_manifest_sha256'], 'Checkpoint identity mismatch')
    state = envelope['state']
    require(state['best_epoch'] == row['best_epoch'], 'Best epoch mismatch')
    p = meta['selected_params']
    model = DeepLSTM(input_dim=6, hidden_dim=int(p['hidden_dim']),
                    num_layers=int(p['num_layers']), dropout=float(p['dropout']))
    model.load_state_dict(state['model'], strict=True)
    model.to('cuda:0').eval()
    return model, int(p['batch_size'])


def eligible(kal, raw, horizon, np):
    require(kal.ndim == 2 and kal.shape[1] == 6 and len(kal) == len(raw), 'Invalid arrays')
    origins = np.arange(23, len(raw)-horizon, dtype=np.int64)
    prefix = np.r_[0, np.cumsum(np.isfinite(kal).all(axis=1), dtype=np.int64)]
    return origins[(prefix[origins+1]-prefix[origins-23] == 24) &
                   np.isfinite(raw[origins+horizon])]


def split_at(hour):
    target = FIRST + int(hour)*HOUR
    require(FIRST <= target <= TEST_END, 'Target outside approved period')
    return 'Training' if target <= TRAIN_END else 'Validation' if target <= VAL_END else 'Test'


def predict(model, kal, origins, batch, scaler, np, torch):
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(origins), batch):
            o = origins[start:start+batch]
            x = np.ascontiguousarray(kal[o[:,None] + np.arange(-23,1)[None,:]], dtype=np.float32)
            require(np.isfinite(x).all(), 'Invalid lookback')
            p = model(torch.from_numpy(x).to('cuda:0')).cpu().numpy().reshape(-1)
            predictions.append(p.astype(np.float64)*scaler['scale'] + scaler['mean'])
    result = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float64)
    require(len(result) == len(origins) and np.isfinite(result).all(), 'Invalid prediction')
    return result


def save_chunk(path, rows, contract_sha):
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=FIELDS)
    writer.writeheader(); writer.writerows(rows)
    atomic(path, gzip.compress(text.getvalue().encode('utf-8'), mtime=0))
    receipt = {'sha256':digest(path), 'rows':len(rows), 'contract_sha256':contract_sha,
               'first_id':rows[0]['Sample_ID'], 'last_id':rows[-1]['Sample_ID']}
    write(path.with_suffix('.receipt.json'), receipt)
    return receipt


def verified_chunk(path, ids, contract_sha):
    receipt = path.with_suffix('.receipt.json')
    if not path.exists() or not receipt.exists():
        return None
    r = read(receipt)
    require(r['contract_sha256'] == contract_sha, 'Chunk belongs to different run')
    require(r['sha256'] == digest(path), 'Committed chunk damaged; preserve and inspect')
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == r['rows'] == len(ids) and [x['Sample_ID'] for x in rows] == ids,
            'Chunk missing, duplicated or reordered samples')
    return r


def require_release(path, fingerprint):
    require(path is not None and Path(path).is_file(),
            'Prediction authorization absent; no Test workbook parsed')
    p = Path(path).resolve()
    require(p.is_relative_to(DL.resolve()), 'Release record must be inside 06_DL')
    release = read(p)
    require(release.get('status') == 'M1_PREDICTION_ONLY_AUTHORIZED'
            and release.get('scope') == 'M1_STAGE12_PREDICTIONS_ONLY'
            and release.get('authorized_by') == 'user'
            and release.get('recorded_at') and release.get('run_id'), 'Prediction not authorized')
    require(release.get('model_locks') == fingerprint['model_locks'], 'Released model locks differ')
    require(release.get('evaluators', {}).get('M1') == fingerprint['evaluator_sha256'],
            'Evaluator not bound to release')
    require(release.get('execution_policy_sha256') == digest(EXECUTION_POLICY),
            'Prediction-only execution policy changed')
    require(release.get('metrics_and_statistics_authorized') is False
            and release.get('training_authorized') is False,
            'Authorization may not change training or perform statistical analysis')
    return digest(p)


def authorize(fingerprint):
    """Authorize a local prediction run only for the currently verified model files."""
    require(EXECUTION_POLICY.is_file(), 'Execution scope record missing')
    if AUTHORIZATION.exists():
        require_release(AUTHORIZATION, fingerprint)
        return
    record = {'status':'M1_PREDICTION_ONLY_AUTHORIZED', 'scope':'M1_STAGE12_PREDICTIONS_ONLY',
              'authorized_by':'user',
              'recorded_at':datetime.now(timezone.utc).isoformat(),
              'run_id':'M1_stage12_prediction_only', 'model_locks':fingerprint['model_locks'],
              'evaluators':{'M1':fingerprint['evaluator_sha256']},
              'execution_policy_sha256':digest(EXECUTION_POLICY),
              'metrics_and_statistics_authorized':False, 'training_authorized':False,
              'deferred_not_completed':['D09 implementation and block length',
                                        'Exceedance zero denominator and aggregation policy']}
    immutable(AUTHORIZATION,record)


def validation_check(lock, prep, fingerprint, np, torch):
    """Bounded probes in every station, for all 20 locked models; no Excel parse."""
    cache = COMMON/'prestage7_d_outputs/data'
    base = read(cache/'manifest.json')
    require(base['test'] == 'NOT_PARSED', 'Expected Training/Validation-only cache')
    index_root = HERE/'optimize_v2_outputs/data'
    index_meta = read(index_root/'manifest.json')
    station_arrays = []
    for sid in range(19):
        path = cache/f'station_{sid:02d}.npz'
        require(digest(path) == base['files'][path.name], 'Station cache changed')
        with np.load(path, allow_pickle=False) as z:
            station_arrays.append((z['kalman'].copy(), z['raw'].copy()))
    records = []
    for row in lock['runs']:
        h, seed = row['horizon'], row['seed']
        path = index_root/f'indices_h{h:02d}.npz'
        require(digest(path) == index_meta['files'][path.name], 'Validation index changed')
        with np.load(path, allow_pickle=False) as z:
            index = z['Validation'].copy()
        model, batch = load_model(row, torch)
        count = 0
        for sid, (kal, raw) in enumerate(station_arrays):
            ids = index[index[:,0] == sid,1]
            require(len(ids) > 0, 'Missing Validation station')
            regenerated = eligible(kal, raw, h, np)
            regenerated = regenerated[regenerated+h > int((TRAIN_END-FIRST)/HOUR)]
            require(np.array_equal(regenerated, ids), 'Eligibility differs from approved index')
            selected = ids[np.unique([0,len(ids)//2,len(ids)-1])]
            p1 = predict(model,kal,selected,batch,prep['scalers']['target_by_horizon'][str(h)],np,torch)
            p2 = predict(model,kal,selected,batch,prep['scalers']['target_by_horizon'][str(h)],np,torch)
            require(np.array_equal(p1,p2), 'Repeated inference differs')
            count += len(selected)
        records.append({'horizon':h,'seed':seed,'strict_reload':True,'probe_rows':count,
                        'repeat_exact':True,'best_epoch':row['best_epoch']})
        del model
        print(f'M1_VALIDATION_CHECK h={h} seed={seed} probes={count} PASS',flush=True)
    # Smoke test the exact serialization and resume verification used by run().
    example = dict(zip(FIELDS, ['M1','Synthetic','2014-01-01 00:00:00',
                    '2014-01-01 01:00:00',1,SEEDS[0],'Training','synthetic-0',2.0,2.1,'synthetic']))
    path = OUT/'checks/synthetic_chunk.csv.gz'
    sha = hashlib.sha256(canonical(fingerprint)).hexdigest()
    save_chunk(path,[example],sha)
    require(verified_chunk(path,['synthetic-0'],sha) is not None, 'Chunk re-read failed')
    before = digest(path)
    require(verified_chunk(path,['synthetic-0'],sha) is not None and digest(path)==before,
            'Completed chunk changed on resume')
    result = {'status':'VALIDATION_SMOKE_PASS_TEST_SEALED', 'runs':records,
              'fingerprints':fingerprint,'test_values_read':False,
              'coverage':'57 Validation probes per model; not a full Validation evaluation',
              'chunk_roundtrip_and_skip_pass':True,
              'remaining':['Common Test release evidence','Full evaluator process interruption drill',
                           'Full-period Excel reader verification before Test release']}
    write(OUT/'checks/validation_check.json',result)
    return result


def read_station(books, station, schema, prep, np, end=TEST_END):
    require(FIRST <= end <= TEST_END, 'Invalid reader boundary')
    n = int((end-FIRST)/HOUR)+1
    values = {}
    for name in ['Kalman','Raw']:
        ws = books[name][station]
        require(list(next(ws.iter_rows(min_row=1,max_row=1,values_only=True))) ==
                schema['workbooks'][name]['headers'], f'{name} headers changed')
        require(ws.max_row == int((TEST_END-FIRST)/HOUR)+2,
                f'{station} unexpected source length')
        array = np.full((n,6) if name=='Kalman' else (n,), np.nan, dtype=np.float64)
        count = 0
        for i,r in enumerate(ws.iter_rows(min_row=2,max_row=n+1,values_only=True)):
            require(r[0] == FIRST+i*HOUR, f'{station} time mismatch')
            v = r[1:7] if name=='Kalman' else [r[6]]
            require(not any(isinstance(x,bool) for x in v), 'Boolean measurement')
            converted = [float(x) if x is not None else float('nan') for x in v]
            array[i] = converted if name=='Kalman' else converted[0]
            count += 1
        require(count == n, 'Source prematurely ended')
        values[name] = array
    names = prep['feature_order']['kalman_6']
    mean = np.array([prep['scalers']['kalman'][k]['mean'] for k in names])
    scale = np.array([prep['scalers']['kalman'][k]['scale'] for k in names])
    require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale>0).all(), 'Bad scaler')
    return ((values['Kalman']-mean)/scale).astype(np.float32), values['Raw']


def run(lock, prep, fingerprint, release_path, np, torch):
    started = time.monotonic()
    release_sha = require_release(release_path, fingerprint)
    check = read(OUT/'checks/validation_check.json')
    require(check['fingerprints'] == fingerprint, 'Validation check must match current evaluator')
    # A bounded smoke check is not enough to certify the full reader/recovery path.
    acceptance_path = OUT/'checks/full_path_acceptance.json'
    require(acceptance_path.is_file(), 'Full-path Validation/recovery acceptance is not yet recorded')
    acceptance = read(acceptance_path)
    require(acceptance.get('status') == 'PASS' and acceptance.get('fingerprints') == fingerprint
            and acceptance.get('reader_verified') is True
            and acceptance.get('process_interruption_verified') is True,
            'Full-path acceptance incomplete')
    fingerprint = {**fingerprint, 'release_sha256':release_sha,
                   'acceptance_sha256':digest(acceptance_path),
                   'torch':torch.__version__, 'cuda':torch.version.cuda,
                   'gpu':torch.cuda.get_device_name(0), 'python':platform.python_version(),
                   'chunk_rows':8192, 'splits_by':'Target_Time'}
    immutable(OUT/'run_manifest.json',fingerprint)
    contract = hashlib.sha256(canonical(fingerprint)).hexdigest()
    from openpyxl import load_workbook
    schema = read(COMMON/'audit_outputs/data_audit.json')['schema']
    totals = {}
    # Read metadata indexes once; they contain Training/Validation only.
    historical = {}
    for h in HORIZONS:
        with np.load(HERE/f'optimize_v2_outputs/data/indices_h{h:02d}.npz',allow_pickle=False) as z:
            historical[h] = {s:z[s].copy() for s in ['Training','Validation']}
    with ExitStack() as stack:
        books = {}
        for name in ['Kalman','Raw']:
            book = load_workbook(ROOT/f'01_Kalman/Nakdong/Nakdong_{name}.xlsx',
                                 read_only=True,data_only=True)
            stack.callback(book.close); books[name]=book
        for sid,station in enumerate(schema['expected_station_order']):
            print(f'M1_READ_STATION {sid+1}/19 {station}',flush=True)
            kal,raw = read_station(books,station,schema,prep,np)
            station_origins={h:eligible(kal,raw,h,np) for h in HORIZONS}
            for h,origins in station_origins.items():
                targets=origins+h
                boundaries={'Training':targets <= int((TRAIN_END-FIRST)/HOUR),
                            'Validation':(targets > int((TRAIN_END-FIRST)/HOUR)) &
                                         (targets <= int((VAL_END-FIRST)/HOUR))}
                for split,mask in boundaries.items():
                    want=historical[h][split]; want=want[want[:,0]==sid,1]
                    require(np.array_equal(origins[mask],want), 'Historical sample set changed')
            for row in lock['runs']:
                h,seed = row['horizon'],row['seed']
                origins = station_origins[h]
                model = None
                run_name=f'h{h:02d}_s{seed}'
                counts={s:0 for s in ['Training','Validation','Test']}
                station_dir=OUT/'predictions'/run_name/f'station_{sid:02d}'
                expected_names={f'chunk_{i:06d}.csv.gz' for i in range((len(origins)+8191)//8192)}
                if station_dir.exists():
                    require({p.name for p in station_dir.glob('chunk_*.csv.gz')} <= expected_names,
                            'Unexpected extra prediction chunk')
                for start in range(0,len(origins),8192):
                    o=origins[start:start+8192]
                    ids=[f'{station}|{(FIRST+int(t)*HOUR).isoformat()}|h{h:02d}' for t in o]
                    path=OUT/'predictions'/run_name/f'station_{sid:02d}'/f'chunk_{start//8192:06d}.csv.gz'
                    if verified_chunk(path,ids,contract) is None:
                        if model is None: model,batch=load_model(row,torch)
                        p=predict(model,kal,o,batch,prep['scalers']['target_by_horizon'][str(h)],np,torch)
                        rows=[dict(zip(FIELDS,['M1',station,(FIRST+int(t)*HOUR).isoformat(sep=' '),
                              (FIRST+int(t+h)*HOUR).isoformat(sep=' '),h,seed,split_at(t+h),
                              sample,float(raw[t+h]),float(pred),row['checkpoint_sha256']['best']]))
                              for t,pred,sample in zip(o,p,ids)]
                        save_chunk(path,rows,contract)
                    for t in o: counts[split_at(t+h)]+=1
                    write(OUT/'progress.json',{'status':'RUNNING','station':station,'horizon':h,
                          'seed':seed,'station_completed_rows':start+len(o),'station_total_rows':len(origins)})
                    print(f'M1_EVALUATE {run_name} station={sid+1}/19 rows={start+len(o)}/{len(origins)}',flush=True)
                totals.setdefault(run_name,{})[station]=counts
                if model is not None: del model
    require(len(totals)==20 and all(len(v)==19 for v in totals.values()), 'Incomplete run grid')
    for row in lock['runs']:
        counts=totals[f"h{row['horizon']:02d}_s{row['seed']}"]
        require(sum(x['Training'] for x in counts.values())==row['training_samples'] and
                sum(x['Validation'] for x in counts.values())==row['validation_samples'], 'Historical count drift')
    write(OUT/'completion.json',{'status':'STAGE12_M1_COMPLETE','counts':totals,
                               'contract_sha256':contract,'metrics_computed':False,
                               'completed_at':datetime.now(timezone.utc).isoformat(),
                               'this_invocation_seconds':time.monotonic()-started})
    write(OUT/'progress.json',{'status':'STAGE12_M1_COMPLETE','runs':20,'stations':19})
    print('STAGE12_M1_COMPLETE runs=20 stations=19 metrics_computed=False',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','authorize','run'],nargs='?',default='check')
    parser.add_argument('--release-record',type=Path,default=AUTHORIZATION)
    args=parser.parse_args()
    with exclusive():
        lock,prep,fp=preflight()
        if args.mode=='authorize':
            authorize(fp)
            print('M1_PREDICTION_ONLY_AUTHORIZATION_RECORDED',flush=True)
            return
        if args.mode=='run':
            require_release(args.release_record,fp)  # Before torch or any workbook parsing.
        np,torch=setup_torch()
        if args.mode=='check':
            validation_check(lock,prep,fp,np,torch)
            print('M1_CHECK_PASS; TEST_SEALED; NO_STAGE12_TEST_EXECUTION',flush=True)
        else:
            run(lock,prep,fp,args.release_record,np,torch)


if __name__=='__main__':
    main()
