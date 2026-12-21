"""Read-only prediction audit; writes only its own M2 evaluation audit report.

No performance metrics, model selection, checkpoint loading or retraining.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import M2_Evaluate as e


def main():
    with e.exclusive():
        completion_path = e.OUT/'completion.json'
        e.require(completion_path.is_file(), 'Prediction job has not completed')
        complete = e.read(completion_path)
        manifest = e.read(e.OUT/'run_manifest.json')
        contract = hashlib.sha256(e.canonical(manifest)).hexdigest()
        e.require(complete['status'] == 'STAGE12_M2_COMPLETE' and
                  complete['contract_sha256'] == contract, 'Completion identity mismatch')
        lock,prep,fp = e.preflight()
        for key,value in fp.items():
            e.require(manifest[key] == value, f'Execution fingerprint changed: {key}')
        e.require(e.require_release(e.AUTHORIZATION,fp) == manifest['release_sha256'],
                  'Authorization changed')
        e.require(e.digest(e.OUT/'checks/full_path_acceptance.json') == manifest['acceptance_sha256'],
                  'Acceptance record changed')
        stations=e.read(e.COMMON/'audit_outputs/data_audit.json')['schema']['expected_station_order']
        run_names={f'h{h:02d}_s{s}' for h in e.HORIZONS for s in e.SEEDS}
        prediction_root=e.OUT/'predictions'
        e.require({p.name for p in prediction_root.iterdir() if p.is_dir()} == run_names,
                  'Extra/missing model run directory')
        reference_path=e.DL/'M1/evaluation_outputs/final_audit.json'
        reference=e.read(reference_path)
        e.require(reference['status']=='PASS', 'M1 reference audit incomplete')
        baseline={(r['horizon'],s['station']):s['sample_truth_sha256']
                  for r in reference['runs'] if r['seed']==20261012 for s in r['stations']}
        e.require(len(baseline)==76, 'M1 reference sample grid incomplete')
        reports=[]
        for row in lock['runs']:
            h,seed=row['horizon'],row['seed']
            name=f'h{h:02d}_s{seed}'
            run_path=prediction_root/name
            e.require({p.name for p in run_path.iterdir() if p.is_dir()} ==
                      {f'station_{i:02d}' for i in range(19)}, 'Station directory mismatch')
            counts={s:0 for s in ['Training','Validation','Test']}
            chunks=0; file_bytes=0; per_station=[]
            run_start=None; run_end=None
            for sid,station in enumerate(stations):
                directory=run_path/f'station_{sid:02d}'
                expected=complete['counts'][name][station]
                n=sum(expected.values())
                expected_names=[f'chunk_{i:06d}.csv.gz' for i in range((n+8191)//8192)]
                e.require(sorted(p.name for p in directory.glob('chunk_*.csv.gz')) == expected_names,
                          'Chunk grid incomplete or extra')
                actual={s:0 for s in counts}
                previous=None; source_signature=hashlib.sha256()
                for filename in expected_names:
                    path=directory/filename
                    receipt=e.read(path.with_suffix('.receipt.json'))
                    e.require(receipt['sha256'] == e.digest(path) and
                              receipt['contract_sha256'] == contract,'Chunk integrity failed')
                    count=0; first_id=None; last_id=None
                    with gzip.open(path,'rt',encoding='utf-8',newline='') as stream:
                        reader=csv.DictReader(stream)
                        e.require(reader.fieldnames == e.FIELDS,'CSV schema changed')
                        for r in reader:
                            e.require(r['Model']=='M2' and r['Station']==station
                                      and int(r['Horizon'])==h and int(r['Seed'])==seed
                                      and r['Checkpoint_SHA256']==row['checkpoint_sha256']['best'],
                                      'Row model/station/horizon/seed/checkpoint differs')
                            origin=datetime.fromisoformat(r['Origin_Time'])
                            target=datetime.fromisoformat(r['Target_Time'])
                            e.require(target-origin==timedelta(hours=h) and
                                      e.FIRST+23*e.HOUR <= origin < target <= e.TEST_END,
                                      'Wrong lookback/forecast time relationship')
                            e.require(previous is None or origin > previous,'Duplicate/reversed sample')
                            previous=origin
                            delta=(target-e.FIRST).total_seconds()
                            e.require(delta%3600==0,'Non-hourly row')
                            e.require(r['Split']==e.split_at(int(delta/3600)),'Wrong time split')
                            want_id=f'{station}|{origin.isoformat()}|h{h:02d}'
                            e.require(r['Sample_ID']==want_id,'Wrong Sample_ID')
                            e.require(math.isfinite(float(r['y_true'])) and
                                      math.isfinite(float(r['y_pred'])),'Non-finite value')
                            source_signature.update(e.canonical([want_id,r['Split'],r['y_true']]))
                            actual[r['Split']]+=1; count+=1
                            first_id=first_id or want_id; last_id=want_id
                            run_start=target if run_start is None else min(run_start,target)
                            run_end=target if run_end is None else max(run_end,target)
                    e.require(count==receipt['rows'] and first_id==receipt['first_id']
                              and last_id==receipt['last_id'],'Receipt row count/endpoints differ')
                    chunks+=1; file_bytes+=path.stat().st_size
                e.require(actual==expected,'Split count differs from completion')
                signature=source_signature.hexdigest()
                key=(h,station)
                e.require(baseline[key]==signature,'M1/M2 evaluated different samples/truths')
                for split in counts: counts[split]+=actual[split]
                per_station.append({'station':station,'counts':actual,'sample_truth_sha256':signature})
            e.require(counts['Training']==row['training_samples'] and
                      counts['Validation']==row['validation_samples'],'Frozen historical count mismatch')
            reports.append({'horizon':h,'seed':seed,'counts':counts,'chunks':chunks,
                            'compressed_bytes':file_bytes,'stations':per_station,
                            'first_target':run_start.isoformat(),'last_target':run_end.isoformat()})
            print(f'M2_AUDIT_PASS h={h} seed={seed} rows={sum(counts.values())} chunks={chunks}',flush=True)
        result={'status':'PASS','model':'M2','stage':12,'runs':reports,
                'total_prediction_rows':sum(sum(r['counts'].values()) for r in reports),
                'total_chunks':sum(r['chunks'] for r in reports),
                'compressed_bytes':sum(r['compressed_bytes'] for r in reports),
                'missing_duplicate_or_reversed_rows':0,'non_finite_predictions':0,
                'm1_sample_and_truth_match':True,
                'm1_audit_sha256':e.digest(reference_path),'checkpoint_and_source_hashes_match':True,
                'performance_metrics_computed':False,
                'audit_code_sha256':e.digest(Path(__file__)),
                'completion_sha256':e.digest(completion_path),'contract_sha256':contract,
                'audited_at':datetime.now(timezone.utc).isoformat(),
                'limitation':'All-period sample/truth signatures match M1 seed 20261012.'}
        e.write(e.OUT/'final_audit.json',result)
        print('M2_STAGE12_FINAL_AUDIT_PASS',flush=True)


if __name__=='__main__':
    main()
