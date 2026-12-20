from pathlib import Path
import pandas as pd,numpy as np
O=Path(__file__).resolve().parents[1];S=O/'schema_inventory';A=O/'alignment';V=O/'semantic_verification'
V.mkdir(exist_ok=True)
def save(folder,name,df):df.to_csv(folder/(name+'.csv'),index=False)
def main():
 t=pd.read_csv(S/'complete_column_dictionary.csv')
 t.original_column=t.original_column.str.lstrip('\ufeff')
 t.normalised_column=t.original_column.str.strip().str.lower().str.replace(' ','_')
 t.loc[t.normalised_column.isin(['id','ts','uid']),['unit','semantic_group','leakage_risk','inclusion_decision']]=['id_or_time','Network identity / timestamp','high (memorisation)','exclude']
 t['decision_reason']=t.semantic_group+' / '+t.inclusion_decision+' (provisional, see semantic contract)'
 save(S,'complete_column_dictionary',t)
 for k,v in t.groupby('dataset'):save(S,k.split('-')[0].lower()+'_all_columns',v)
 for f,cols in [('missing_value_analysis','missing_count missing_pct'),('numerical_quality','data_type min max zero_pct negative_pct infinite_values'),('leakage_risk_analysis','leakage_risk inclusion_decision')]:
  save(S,f,t[['dataset','csv_file','original_column','sample_rows']+cols.split()])
 save(S,'feature_categories',t.groupby(['dataset','semantic_group']).size().reset_index(name='column_count'))
 rows=[
 ('duration','Flow Duration','dur','duration','B','CIC microseconds to seconds. Retain source units for UNSW and ToN.'),
 ('forward packets','Total Fwd Packets','spkts','src_pkts','A','Retain historical directional count contract.'),
 ('backward packets','Total Backward Packets','dpkts','dst_pkts','A','Retain historical directional count contract.'),
 ('protocol','Protocol via alternate export','proto','proto','B','Candidate restricted vocabulary. Code 0 and all unverified tokens stay unknown. Test new cohort separately.'),
 ('forward bytes','Total Length of Fwd Packets','sbytes','src_bytes / src_ip_bytes','D','Two ToN counters exist. Payload and header inclusion across exporters unresolved.'),
 ('backward bytes','Total Length of Bwd Packets','dbytes','dst_bytes / dst_ip_bytes','D','Layer and retransmission treatment unverified.'),
 ('mean size','Average Packet Size','smean / dmean','derived only','D','Direction and byte layer differ or remain unknown.'),
 ('timing','Flow IAT Mean','sinpkt / dinpkt','absent','D','Aggregate and directional timing differ.'),
 ('flags','SYN Flag Count','no equivalent count','absent','D','Timing fields cannot substitute for a flag count.'),
 ('connection state','absent','state','conn_state','D','State taxonomy equivalence unresolved.'),
 ('service','absent','service','service','D','Need equivalent service identification and shortcut analysis.'),
 ('active and idle','Active Mean / Idle Mean','absent','absent','D','No common calculation.'),
 ('identity and labels','Label / Destination Port','id / label / attack_cat','uid / IP / label / type','E','Ground truth, identifiers and endpoint shortcuts excluded.')]
 contract=pd.DataFrame(rows,columns=['feature','CIC','UNSW','ToN','status','reason'])
 save(V,'feature_compatibility_matrix',contract)
 save(V,'byte_feature_mapping',contract.iloc[4:7])
 save(V,'byte_quality_analysis',t[t.normalised_column.isin(['total_length_of_fwd_packets','total_length_of_bwd_packets','sbytes','dbytes','src_bytes','dst_bytes','src_ip_bytes','dst_ip_bytes'])])
 save(V,'measurement_layer_audit',pd.DataFrame([dict(exporter=ex,question=q,status='Unverified across exporters',decision='Exclude byte-derived measurements') for ex in ['CICFlowMeter','Argus/Bro','Zeek'] for q in ['IP header','transport header','application payload','retransmission','zero-payload counting','export settings']]))
 save(V,'pair_specific_contracts',pd.DataFrame([dict(pair=pair,directions=ex,retained='duration, forward and backward packets',candidate='protocol',pending=pending) for pair,ex,pending in [('CIC / UNSW','E1 E3','byte layer, directional timing'),('CIC / ToN','E2 E5','byte layer'),('UNSW / ToN','E4 E6','byte layer, service and state taxonomies')]]))
 c=pd.read_csv(A/'protocol_coverage.csv')
 save(A,'protocol_conflicts',c[c.status=='conflict'])
 save(A,'duplicate_group_analysis',c[c.status=='consistent_duplicate'])
 d=pd.read_csv(A/'row_fingerprint_audit.csv')
 for day in ['Monday','Thursday']:save(A,day.lower()+'_mismatch_analysis',d[d.member.str.startswith(day)])
 cats=pd.read_csv(S/'categorical_values.csv');cats=cats[cats.column=='proto'].groupby(['dataset','value'])['count'].sum().reset_index()
 cats['scope']='sample';cats['canonical']=cats.value.where(cats.value.isin(['tcp','udp','icmp']),'unknown')
 cic=c.groupby('protocol').rows.sum().reset_index();cic.columns=['value','count'];cic['scope']='full';cic['dataset']='CIC-IDS2017';cic['canonical']=cic.value.map({6:'tcp',17:'udp',1:'icmp'}).fillna('unknown')
 save(A,'protocol_mapping',pd.concat([cic,cats]))
 for f in A.glob('*_protocol.parquet'):
  side=pd.read_parquet(f);side['canonical']=side.protocol.map({6:'tcp',17:'udp',1:'icmp'}).fillna('unknown')
  side.to_parquet(f,index=False)
 print(d.original.sum(),d.accepted.sum(),c.rows.sum())
if __name__=='__main__':main()
