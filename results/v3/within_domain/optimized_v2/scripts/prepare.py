from pathlib import Path
import sys,yaml
O=Path(__file__).resolve().parents[1]
R=O.parents[3]
sys.path.insert(0,str(R))
from src.data.ingestion import load_dataset
cfg=yaml.safe_load((R/'results/v3/gap1/network_only.yaml').read_text())['datasets']
for k in ['unsw_src','unsw_tgt','cic','ton']:
    out=O/f'{k}.parquet'
    if out.exists(): continue
    ds=cfg[k.split('_')[0]]
    print(k,flush=True)
    cols=None if k!='ton' else 'proto service duration src_bytes dst_bytes conn_state missed_bytes src_pkts src_ip_bytes dst_pkts dst_ip_bytes dns_qtype dns_rcode dns_rejected ssl_established http_method http_status_code label'.split()
    data=load_dataset(R/ds['dir'],members=ds[{'unsw_src':'source_archive_members','unsw_tgt':'target_archive_members'}.get(k,'archive_members')],usecols=cols,max_rows=None if 'unsw' in k else 200000,seed=42)
    for c in data.select_dtypes('object'): data[c]=data[c].astype(str)
    data.to_parquet(out,index=False)
    print(data.shape,flush=True)
