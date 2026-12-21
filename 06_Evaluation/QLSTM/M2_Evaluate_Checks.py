"""M2 Stage 12 checks: no Test cells; no trainer imports or optimizer steps."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import uuid

sys.dont_write_bytecode = True
import M2_Evaluate as e


def worker(directory, stop):
    directory = e.output_path(directory)
    for i in range(3):
        path = directory/f'chunk_{i:02d}.csv.gz'
        sid = f'synthetic-{i}'
        if e.verified_chunk(path,[sid],'synthetic-contract') is not None:
            continue
        row = dict(zip(e.FIELDS,['M2','Synthetic','2014-01-01 00:00:00',
                   '2014-01-01 01:00:00',1,20261012,'Training',sid,2.0,2.1,'synthetic']))
        e.save_chunk(path,[row],'synthetic-contract')
        if stop == i+1:
            os._exit(73)  # Kill this dedicated synthetic worker, never a training process.


def checks():
    with e.exclusive():
        lock,prep,fp=e.preflight()
        np,torch=e.setup_torch()
        e.validation_check(lock,prep,fp,np,torch)
        # Identical reader/scaler path, explicitly bounded well before Test.
        from openpyxl import load_workbook
        schema=e.read(e.COMMON/'audit_outputs/data_audit.json')['schema']
        end=e.FIRST+4095*e.HOUR
        cache=e.COMMON/'prestage7_d_outputs/data'
        reader_results=[]
        with ExitStack() as stack:
            books={}
            for name in ['Kalman','Raw']:
                book=load_workbook(e.ROOT/f'01_Kalman/Nakdong/Nakdong_{name}.xlsx',
                                   read_only=True,data_only=True)
                stack.callback(book.close); books[name]=book
            for sid,station in enumerate(schema['expected_station_order']):
                kal,raw=e.read_station(books,station,schema,prep,np,end=end)
                with np.load(cache/f'station_{sid:02d}.npz',allow_pickle=False) as z:
                    e.require(np.array_equal(kal,z['kalman'][:4096],equal_nan=True) and
                              np.array_equal(raw,z['raw'][:4096],equal_nan=True),
                              f'Excel/cache mismatch: {station}')
                reader_results.append({'station':station,'rows':4096,'exact':True})
                print(f'M2_READER_CHECK {sid+1}/19 PASS',flush=True)
        kal=np.ones((80,6),np.float32); raw=np.ones(80,np.float64)
        kal[20,0]=np.nan; raw[70]=np.nan
        for h in e.HORIZONS:
            want=np.array([i for i in range(23,80-h)
                           if np.isfinite(kal[i-23:i+1]).all() and np.isfinite(raw[i+h])])
            e.require(np.array_equal(e.eligible(kal,raw,h,np),want),'Synthetic eligibility failed')
        e.require(e.split_at(int((e.TRAIN_END-e.FIRST)/e.HOUR))=='Training','Training boundary')
        e.require(e.split_at(int((e.TRAIN_END-e.FIRST)/e.HOUR)+1)=='Validation','Validation start')
        e.require(e.split_at(int((e.VAL_END-e.FIRST)/e.HOUR))=='Validation','Validation end')
        e.require(e.split_at(int((e.VAL_END-e.FIRST)/e.HOUR)+1)=='Test','Test time boundary')
        # Metadata-only synthetic boundary test above does not read Test values.
        class Constant(torch.nn.Module):
            def forward(self,x): return torch.full((len(x),1),2.0,device=x.device)
        got=e.predict(Constant(),np.ones((80,6),np.float32),np.array([23,24,25]),2,
                      {'mean':3.0,'scale':4.0},np,torch)
        e.require(np.array_equal(got,np.full(3,11.0)), 'Inverse transform or last batch failed')
        root=e.OUT/'checks'/('recovery_'+uuid.uuid4().hex[:12])
        reference,interrupted=root/'reference',root/'interrupted'
        def launch(path,stop=0):
            return subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),
                                   '--worker',str(path),'--stop',str(stop)],check=False).returncode
        e.require(launch(reference)==0 and launch(interrupted,2)==73, 'Recovery injection failed')
        saved={p.name:(e.digest(p),p.stat().st_mtime_ns) for p in interrupted.glob('*.csv.gz')}
        e.require(len(saved)==2 and launch(interrupted)==0, 'Worker resume failed')
        for i in range(3):
            p=interrupted/f'chunk_{i:02d}.csv.gz'
            e.require(e.digest(p)==e.digest(reference/p.name), 'Recovered chunk differs')
            if p.name in saved:
                e.require((e.digest(p),p.stat().st_mtime_ns)==saved[p.name], 'Completed chunk rewritten')
        try:
            e.verified_chunk(interrupted/'chunk_00.csv.gz',['wrong-id'],'synthetic-contract')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Wrong sample ID accepted')
        e.atomic(interrupted/'chunk_00.csv.gz',b'corrupt synthetic output')
        try:
            e.verified_chunk(interrupted/'chunk_00.csv.gz',['synthetic-0'],'synthetic-contract')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Damaged chunk accepted')
        try:
            e.require_release(None,fp)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Missing release accepted')
        record={'status':'PASS','fingerprints':fp,'test_values_read':False,
                'reader_verified':True,'reader_scope':'4096 pre-Test rows per station',
                'reader_results':reader_results,'process_interruption_verified':True,
                'recovery_scope':'3 synthetic prediction chunks; exit 73 after chunk 2',
                'recovery_directory':root.relative_to(e.OUT).as_posix(),
                'committed_chunks_preserved':True,'damaged_chunk_rejected':True,
                'wrong_sample_id_rejected':True,'split_boundary_pass':True,
                'inverse_transform_pass':True,'missing_release_rejected':True,
                'full_Test_reader_execution':'NOT_RUN_TEST_SEALED'}
        e.write(e.OUT/'checks/full_path_acceptance.json',record)
        print('M2_EVALUATOR_CHECKS_PASS; TEST_REMAINS_SEALED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--stop',type=int,default=0)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker,args.stop)
    else:
        checks()
