"""Phase 2: Complete raw CSV schema inventory across CIC-IDS2017, UNSW-NB15, and ToN-IoT."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/foundation/schema_inventory"
OUT.mkdir(parents=True, exist_ok=True)


def classify_feature(col: str) -> tuple[str, str, str, str]:
    c = col.lower().strip()
    if c in {"label", "attack_cat", "type"}:
        return "Ground truth", "label", "high (target)", "exclude_from_X"
    if c in {"id", "source ip", "destination ip", "flow id", "src ip", "dst ip", "srcip", "dstip", "src_ip", "dst_ip", "timestamp", "stime", "ltime", "ts", "uid"}:
        return "Network identity / timestamp", "id_or_time", "high (memorisation)", "exclude"
    if "port" in c:
        return "Endpoint information", "port", "medium (shortcut)", "investigate_separately"
    if c in {"proto", "protocol"}:
        return "Protocol", "category", "low", "include_if_verified"
    if "dur" in c or "iat" in c or "active" in c or "idle" in c:
        return "Temporal", "s_or_us", "low", "include_if_verified"
    if "pkt" in c or "packet" in c or "spkts" in c or "dpkts" in c:
        return "Packet volume / stats", "packets_or_bytes", "low", "include_if_verified"
    if "byte" in c or "len" in c or "sload" in c or "dload" in c or "rate" in c:
        return "Byte volume / intensity", "bytes_or_rate", "low", "investigate_layer"
    if "flag" in c or "syn" in c or "ack" in c or "rst" in c or "psh" in c or "urg" in c or "fin" in c:
        return "TCP information", "count", "low", "investigate"
    if c in {"state", "conn_state", "service"}:
        return "Connection behaviour", "category", "medium", "investigate"
    return "Other flow metric", "numeric_or_cat", "low", "exclude_tool_specific"


def profile_dataframe(df: pd.DataFrame, dataset: str, csv_name: str, exporter: str) -> list[dict]:
    rows = []
    for raw_col in df.columns:
        norm = raw_col.strip().lower().replace(" ", "_")
        s = df[raw_col]
        n = len(s)
        miss = int(s.isna().sum())
        num = pd.to_numeric(s, errors="coerce")
        is_num = num.notna().sum() > max(0, (n - miss) * 0.8)
        cat, unit, leak, inc = classify_feature(raw_col)

        row = {
            "dataset": dataset,
            "csv_file": csv_name,
            "original_column": raw_col,
            "normalised_column": norm,
            "data_type": str(s.dtype),
            "unit": unit,
            "missing_count": miss,
            "missing_pct": round(100.0 * miss / max(n, 1), 4),
            "unique_values": int(s.nunique(dropna=True)),
            "measurement_source": exporter,
            "leakage_risk": leak,
            "semantic_group": cat,
            "inclusion_decision": inc,
        }
        if is_num:
            vals = num.to_numpy(dtype=np.float64)
            inf_cnt = int(np.isinf(vals).sum())
            fin = vals[np.isfinite(vals)]
            if len(fin) > 0:
                qs = np.percentile(fin, [1, 5, 25, 50, 75, 95, 99])
                row.update({
                    "min": float(fin.min()),
                    "max": float(fin.max()),
                    "mean": float(fin.mean()),
                    "median": float(qs[3]),
                    "std": float(fin.std()),
                    "p01": float(qs[0]),
                    "p05": float(qs[1]),
                    "p25": float(qs[2]),
                    "p75": float(qs[4]),
                    "p95": float(qs[5]),
                    "p99": float(qs[6]),
                    "zero_pct": round(100.0 * float((fin == 0).mean()), 4),
                    "negative_pct": round(100.0 * float((fin < 0).mean()), 4),
                    "infinite_values": inf_cnt,
                })
        else:
            row.update({
                "min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan,
                "p01": np.nan, "p05": np.nan, "p25": np.nan, "p75": np.nan, "p95": np.nan, "p99": np.nan,
                "zero_pct": np.nan, "negative_pct": np.nan, "infinite_values": 0,
            })
        rows.append(row)
    return rows


def main():
    import hashlib,io
    members=pd.read_csv(OUT.parent/'archive_audit/selected_network_files.csv')
    results=[];audit=[];cats=[]
    for dataset,group in members.groupby('dataset'):
        current=[]
        for item in group.itertuples():
            path=ROOT/'Data_sets'/item.archive
            p=None
            if dataset=='UNSW-NB15':
                p=subprocess.Popen(['tar','-xOf',str(path),item.member],stdout=subprocess.PIPE)
                f=p.stdout
            else:
                z=zipfile.ZipFile(path);f=z.open(item.member)
            sha=hashlib.sha256();size=0;lines=0;sample=bytearray();last=b''
            with f:
                for block in iter(lambda:f.read(2**20),b''):
                    if lines<=50000:sample.extend(block)
                    sha.update(block);lines+=block.count(b'\n');size+=len(block);last=block[-1:]
            if p:
                if p.wait()!=0:raise RuntimeError(item.member)
            else:z.close()
            df=pd.read_csv(io.BytesIO(sample),nrows=50000,encoding='latin1',low_memory=False)
            name=Path(item.member).name
            rows=profile_dataframe(df,dataset,name,{'UNSW-NB15':'Argus/Bro','CIC-IDS2017':'CICFlowMeter','ToN-IoT-Network':'Zeek'}[dataset])
            for row in rows:
                row['sample_rows']=len(df)
                row['decision_reason']=row['semantic_group']+' / '+row['inclusion_decision']+' (provisional, see semantic contract)'
            current.extend(rows)
            for col in df:
                if col.strip().lower() in ['proto','label','attack_cat','type','state','conn_state','service']:
                    cats.extend(dict(dataset=dataset,member=name,column=col.strip(),value=k,count=v) for k,v in df[col].value_counts(dropna=False).items())
            audit.append(dict(dataset=dataset,member=name,bytes_read=size,physical_data_lines=lines+int(last!=b'\n')-1,sha256=sha.hexdigest(),sample_rows=len(df),columns=len(df.columns),check='stream_read' if p else 'crc_passed'))
            print(name,size,flush=True)
            pd.DataFrame(audit).to_csv(OUT.parent/'archive_audit/member_integrity.csv',index=False)
        pd.DataFrame(current).to_csv(OUT/(dataset.split('-')[0].lower()+'_all_columns.csv'),index=False)
        results.extend(current)
    full=pd.DataFrame(results)
    pd.DataFrame(cats).to_csv(OUT/'categorical_values.csv',index=False)
    full.to_csv(OUT/'complete_column_dictionary.csv',index=False)
    for file,cols in [('missing_value_analysis','missing_count missing_pct'),('numerical_quality','data_type min max zero_pct negative_pct infinite_values'),('leakage_risk_analysis','leakage_risk inclusion_decision')]:
        full[['dataset','csv_file','original_column','sample_rows']+cols.split()].to_csv(OUT/(file+'.csv'),index=False)
    full.groupby(['dataset','semantic_group']).size().reset_index(name='column_count').to_csv(OUT/'feature_categories.csv',index=False)
    (OUT/'RAW_DATASET_DICTIONARY.md').write_text(f'# Raw CSV inventory\n\n{len(full)} column profiles across {len(audit)} complete member reads. Statistics describe up to the first 50,000 rows per member. The semantic contract overrides provisional header heuristics. Physical line counts may include blank records.',encoding='utf8')
if __name__=='__main__':main()
