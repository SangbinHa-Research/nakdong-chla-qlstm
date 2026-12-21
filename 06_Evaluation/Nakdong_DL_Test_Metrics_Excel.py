"""Independent test metrics for the Nakdong two-model study. Requires Python 3.11+, NumPy and XlsxWriter."""

import argparse
import csv
import datetime
import gzip
import hashlib
import io
import math
import os
from pathlib import Path

import numpy as np
import xlsxwriter

FIELDS = ('Model','Seed','Station_ID','Station','Station_KO','Horizon_h','Split','N_Test',
          'RMSE','MAE','R2','Bias','First_Target','Last_Target','Test_pairs_SHA256',
          'Checkpoint_SHA256','Source_directory')
HORIZONS = (1,6,12,24)
SEED = 20261012

def workbook_bytes(records):
    records = sorted(records, key=lambda r:(r['Model'],r['Seed'],r['Horizon_h'],r['Station_ID']))
    expected = {(m,s,h,j) for m in ('M1','M2') for s in (range(SEED,SEED+5) if m=='M1' else [SEED])
                for h in HORIZONS for j in range(19)}
    keys = {(r['Model'],r['Seed'],r['Horizon_h'],r['Station_ID']) for r in records}
    if len(records)!=456 or expected!=keys:
        raise ValueError('Unexpected station, seed or horizon grid')
    paired = {}
    for r in records:
        key = r['Station_ID'], r['Horizon_h']
        sample = tuple(r[x] for x in ('Station','Station_KO','N_Test','First_Target','Last_Target','Test_pairs_SHA256'))
        if r['Split']!='Test' or r['N_Test']<=0 or paired.setdefault(key,sample)!=sample:
            raise ValueError('Independent test pairing failed')
        if not all(math.isfinite(r[t]) for t in ('RMSE','MAE','R2','Bias')):
            raise ValueError('Missing test measure')
    out = io.BytesIO()
    book = xlsxwriter.Workbook(out,{'in_memory':True,'strings_to_formulas':False,'strings_to_urls':False})
    hdr = book.add_format({'bg_color':'#113451','font_color':'#FFFFFF','bold':True,'valign':'vcenter','indent':1})
    note = book.add_format({'bg_color':'#E9F2F6','text_wrap':True,'valign':'vcenter','indent':1})
    desc = book.add_worksheet('00_Guide')
    desc.hide_gridlines(2)
    desc.set_column(0,0,24)
    desc.set_column(1,1,100)
    for i,(k,v) in enumerate([
            ('Nakdong River','Independent test results for hourly chlorophyll-a forecasts'),
            ('Unit of analysis','One model, seed, station and forecast horizon per row. N_Test counts paired times.'),
            ('Models','M1 (DeepLSTM) used five seeds. M2 (QLSTM) used 20261012. Compare the models at their common seed.'),
            ('Time','Target times from 2024-01-01 00:00 through 2025-12-29 11:00 in local time. Missing observations are excluded.'),
            ('Measures','RMSE, MAE and mean prediction minus observation (Bias) in mg/m³. R2 = 1 − SSE/SST is dimensionless.'),
            ('Pair verification','SHA-256 of newline-terminated Sample_ID values followed by all observations as little-endian float64.'),
            ('Provenance','Source_directory is relative to the Zenodo data root. Checkpoint_SHA256 identifies the selected weights.')]):
        desc.set_row(i,36)
        desc.write(i,0,k,hdr)
        desc.write(i,1,v,hdr if i==0 else note)
    sheet = book.add_worksheet('02_전체_상세결과')
    sheet.hide_gridlines(2)
    sheet.freeze_panes(1,4)
    sheet.set_row(0,25)
    sheet.write_row(0,0,FIELDS,hdr)
    sheet.autofilter(0,0,len(records),len(FIELDS)-1)
    for j,w in enumerate([13,16,17,30,19,18,12,14,16,16,16,16,25,25,73,73,75]):
        sheet.set_column(j,j,w)
    fmts = [tuple(book.add_format({'bg_color':c,'num_format':m}) for m in ('General','0.000000')) for c in ['#FFFFFF','#F0F5F8']]
    for i,r in enumerate(records,1):
        for j,k in enumerate(FIELDS):
            sheet.write(i,j,r[k],fmts[i%2][int(k in ('RMSE','MAE','R2','Bias'))])
    book.close()
    return out.getvalue()

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NAKDONG_DATA", ROOT.parent / "Zenodo2"))
INPUTS = {"M1":("04_DeepLSTM_Predictions","DeepLSTM"),"M2":("05_QLSTM_Predictions","QLSTM")}
STATIONS = [('Seongseo', '성서'), ('Goryeong', '고령'), ('Waegwan', '왜관'), ('Gangchang', '강창'), ('Jeokpo', '적포'), ('Cheongam', '청암'), ('Chilseo', '칠서'), ('Changam', '창암'), ('Dasan', '다산'), ('Andong', '안동'), ('Jinju', '진주'), ('Pungyang', '풍양'), ('Chilgok', '칠곡'), ('Sangdong', '상동'), ('Sinam', '신암'), ('Dogae', '도개'), ('Hoesang', '회상'), ('Andong Dam Downstream', '안동댐하류'), ('Namgang', '남강')]
COLUMNS = "Model,Station,Origin_Time,Target_Time,Horizon,Seed,Split,Sample_ID,y_true,y_pred,Checkpoint_SHA256".split(",")


def test_records(root):
    """Reproduce paired values from the archived predictions without executing a trained model."""
    for model,(folder,model_dir) in INPUTS.items():
        for seed in range(SEED, SEED+(5 if model=="M1" else 1)):
            for h in HORIZONS:
                run = f"h{h:02}_s{seed}"
                checkpoint = root/"03_Model_Weights"/model_dir/"finaltrain_outputs"/run/"best.checkpoint"
                with checkpoint.open("rb") as stream:
                    ckpt = hashlib.file_digest(stream,"sha256").hexdigest()
                for index,(station,ko) in enumerate(STATIONS):
                    directory = root/folder/"predictions"/run/f"station_{index:02}"
                    chunks = sorted(directory.glob("chunk_*.csv.gz"))
                    ids,ys,ps,times = [],[],[],[]
                    previous = ""
                    for nth,chunk in enumerate(chunks):
                        if chunk.name != f"chunk_{nth:06}.csv.gz":
                            raise ValueError(f"Chunk sequence gap at {directory.name}")
                        with gzip.open(chunk, "rt", encoding="utf-8-sig", newline="") as fp:
                            rows = csv.reader(fp)
                            if next(rows)!=COLUMNS:
                                raise ValueError("Unexpected prediction columns")
                            for m,site,start,t,lead,s,part,sid,y,p,ref in rows:
                                expected = "Training" if t<"2022-01-01" else "Validation" if t<"2024-01-01" else "Test"
                                if (m!=model or site!=station or int(lead)!=h or int(s)!=seed or ref!=ckpt
                                        or t<=previous or t>"2025-12-29 11:00:00" or part!=expected):
                                    raise ValueError(f"Inconsistent prediction in {directory.name}/{chunk.name}")
                                previous = t
                                if part!="Test":
                                    continue
                                if (sid!=station+"|"+start.replace(" ","T")+f"|h{h:02}" or
                                        datetime.datetime.fromisoformat(t)-datetime.datetime.fromisoformat(start)!=datetime.timedelta(hours=h)):
                                    raise ValueError("Sample ID or forecast horizon mismatch")
                                ids.append(sid)
                                ys.append(float(y))
                                ps.append(float(p))
                                times.append(t)
                    obs,pred = np.asarray(ys,dtype="<f8"),np.asarray(ps,dtype="<f8")
                    if not len(obs) or not np.isfinite(obs).all() or not np.isfinite(pred).all():
                        raise ValueError("Missing or nonfinite test series")
                    err = pred-obs
                    sst = float(np.sum((obs-obs.mean())**2))
                    if not sst>0:
                        raise ValueError("Station R2 is undefined")
                    pair = hashlib.sha256(("\n".join(ids)+"\n").encode("utf-8")+obs.tobytes()).hexdigest()
                    yield dict(zip(FIELDS,(model,seed,index,station,ko,h,"Test",len(obs),
                          float(np.sqrt(np.mean(err**2))),float(np.mean(np.abs(err))),
                          1.0-float(np.sum(err**2))/sst,float(np.mean(err)),times[0],times[-1],pair,ckpt,
                          directory.relative_to(root).as_posix()), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Root of the extracted Zenodo2 archive")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the recomputed workbook")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(p) for p in (data, ROOT)):
        parser.error("Choose a new output directory outside both code and data.")
    payload = workbook_bytes(list(test_records(data)))
    out.mkdir(parents=True, exist_ok=False)
    output = out / "Nakdong_DL_Test_Metrics.xlsx"
    with output.open("xb") as handle:
        handle.write(payload)
    print(f"Saved 456 paired Test records to {output}")


if __name__ == "__main__":
    main()
