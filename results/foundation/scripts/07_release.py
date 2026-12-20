from pathlib import Path
import pandas as pd,nbformat as nb
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
O=Path(__file__).resolve().parents[1];R=O.parents[1]
def check():
 def read(k):return pd.read_csv(O/(k+'.csv'))
 h=read('manifests/verified_hashes')
 assert h.verified.all() and len(h)==192 and h.sha256.str.len().eq(64).all()
 t=read('archive_audit/member_integrity')
 assert len(t)==33 and t.member.is_unique and t.bytes_read.gt(0).all()
 assert t.check.value_counts().to_dict()=={'crc_passed':31,'stream_read':2}
 d=read('schema_inventory/complete_column_dictionary')
 assert len(d)==t['columns'].sum()==1781
 assert d[d.normalised_column.isin(['ts','id','uid'])].inclusion_decision.eq('exclude').all()
 a=read('alignment/row_fingerprint_audit')
 assert len(a)==8 and a.original.sum()==2830743 and (a.accepted==a.original).all()
 assert a.empty_padding.sum()==288602 and (a.original-a.exact_accepted).sum()==519172
 assert a.conflicting.sum()==0 and read('alignment/protocol_coverage').rows.sum()==a.accepted.sum()
 c=read('alignment/cohort_verification')
 assert len(c)==2 and c.primitive_mismatches.sum()==0
 for row in c.itertuples():
  sub=pd.read_parquet(O/f'alignment/{row.cohort}_protocol.parquet')
  assert len(sub)==200000 and sub.raw_position.is_unique and sub.cache_position.is_unique
  assert (sub.canonical.eq('unknown')==sub.protocol.eq(0)).all()
 print('Passed all foundation checks')
def publish():
 check()
 shell=InteractiveShell.instance()
 book=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
 cells=book.cells
 def code(src):
  with capture_output() as capture:res=shell.run_cell(src)
  res.raise_error()
  out=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in capture.outputs]
  cells.append(nb.v4.new_code_cell(src,execution_count=1+sum(c.cell_type=='code' for c in cells),outputs=out))
 cells.append(nb.v4.new_markdown_cell('# Cross-domain dataset audit\n\n**Foundation · Phases 0–5**\n\nProtocol was recovered for both historical CIC cohorts. Byte counters remain excluded. No classifier was trained. This notebook reads the saved evidence and can be rerun from the project or notebooks directory.'))
 code("""from pathlib import Path
import pandas as pd
from IPython.display import display
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'results/foundation').exists())
folder=root/'results/foundation'
def read(k):
    return pd.read_csv(folder/(k+'.csv'))
display(read('manifests/verified_hashes').groupby('manifest').verified.agg(['size','sum']))""")
 docs=[
 ('01_DATASET_PROVENANCE','Preservation and archive integrity',"""All 165 recorded protected files, 18 models, four earlier notebooks and five archives were hashed again. Two large archive hashes deferred by Phase 0 were compared with the previous dataset audit. An unchanged hash does not imply a healthy archive. The alternate raw ToN file is truncated. All 23 processed ToN CSVs and eight primary CIC files passed full member reads with CRC checking. Both selected UNSW CSVs streamed to completion without independent full-archive CRC confirmation.""","display(read('archive_audit/archive_integrity')[['archive','bytes','status','integrity_check']])\ndisplay(read('archive_audit/member_integrity').groupby(['dataset','check']).agg(files=('member','size'),lines=('physical_data_lines','sum')))"),
 ('02_RAW_SCHEMA','Schema and leakage audit',"""Each profile covers up to the first 50,000 rows of one selected member. These contiguous samples are descriptive and may underrepresent rare categories. Whole member hashes and physical line counts are separate. ToN Network_dataset_6.csv has one extra identifier, uid. Identity, timestamp and endpoint fields stay outside the primary model. Header-based classifications are provisional. The compatibility matrix is authoritative.""","t=read('schema_inventory/complete_column_dictionary')\ndisplay(t.groupby('dataset').agg(files=('csv_file','nunique'),profiles=('original_column','size'),headers=('normalised_column','nunique')))\ndisplay(t.groupby(['dataset','semantic_group']).size().unstack(fill_value=0))"),
 ('03_CIC_ALIGNMENT','Monday and Thursday reconstruction',"""The two CIC exports have 78 shared non-label columns. SHA-256 fingerprints group records using selected shared measurements and destination port for identity only. No labels, IP addresses or protocol values enter the key. Match acceptance requires equal multiplicities, one protocol per candidate group and numeric agreement across all 78 fields with relative tolerance 1e-8 and zero absolute tolerance. Matching missing values are treated as equal. Repeated keys are paired in occurrence order. Consistent duplicates establish protocol assignment without proving unique physical flow identity.

Monday has 10,746 exact comparisons and 519,172 precision-sensitive comparisons. Average Packet Size is one example of a rounded field. Thursday morning has 288,602 entirely empty alternate rows. After skipping padding, all 170,366 data rows agree. Each accepted mapping is stored in a per-member Parquet file. Row numbers are zero-based and alternate positions count nonempty records.""","a=read('alignment/row_fingerprint_audit')\ndisplay(a[['member','original','empty_padding','exact_accepted','accepted','conflicting']])\ndisplay(read('alignment/protocol_coverage').groupby('status').rows.sum().to_frame())"),
 ('04_PROTOCOL','Protocol recovery and cohort checks',"""The original CIC sample order was reconstructed with sampling seeds 11 and 42. Both position hashes and all cached F3 measurements match. The two cohorts may overlap. Each protocol sidecar follows its cache order. Store CIC code 0 as unknown. Use tcp, udp and icmp only for recognised values and retain raw tokens for audit. Unknown tokens must not be reassigned to a known category. Other datasets have sampled vocabulary checks only. Full cohort-level joins for UNSW and ToN remain necessary before a model comparison.""","display(read('alignment/cohort_verification'))\ndisplay(read('alignment/protocol_mapping').groupby(['dataset','scope','canonical'])['count'].sum().to_frame())"),
 ('05_BYTE_COMPATIBILITY','Measurement-layer decision',"""The ToN schema exposes separate source and destination byte counters and IP byte counters. Names and units cannot establish whether the CIC and UNSW counters include equivalent headers, payload or retransmissions. Keep bytes, packet-size derivatives and byte rates excluded pending exporter evidence. The measurement audit lists outstanding questions.""","display(read('semantic_verification/byte_feature_mapping'))"),
 ('06_FEATURE_CONTRACT','Universal and pair-specific decisions',"""A retains historical comparable measurements. B requires a documented conversion or vocabulary mapping. D remains unresolved. E excludes unsuitable fields. The protocol candidate is ready for a controlled follow-up once all cache joins pass. No additional pair-specific field has yet established equivalent semantics. Compare F3 against F3 plus protocol using identical target rows, source splits and classifier settings, including an unknown-category sensitivity analysis. These findings alone do not close a research gap.""","display(read('semantic_verification/feature_compatibility_matrix'))\ndisplay(read('semantic_verification/pair_specific_contracts'))")]
 (O/'reports').mkdir(exist_ok=True)
 for name,title,body,src in docs:
  md='# '+title+'\n\n'+body
  (O/f'reports/{name}.md').write_text(md+'\n\n'+chr(96)*3+'python\n'+src+'\n'+chr(96)*3,encoding='utf8')
  cells.append(nb.v4.new_markdown_cell('#'+md));code(src)
 nb.validate(book)
 p=R/'notebooks/01_Cross_Domain_Dataset_Audit.ipynb'
 nb.write(book,p);h=HTMLExporter(exclude_input=True).from_notebook_node(book)[0]
 assert h.count('<table')>=10
 p.with_suffix('.html').write_text(h,encoding='utf8')
 print(p)
if __name__=='__main__':publish()
