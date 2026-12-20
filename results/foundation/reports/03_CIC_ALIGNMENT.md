# Monday and Thursday reconstruction

The two CIC exports have 78 shared non-label columns. SHA-256 fingerprints group records using selected shared measurements and destination port for identity only. No labels, IP addresses or protocol values enter the key. Match acceptance requires equal multiplicities, one protocol per candidate group and numeric agreement across all 78 fields with relative tolerance 1e-8 and zero absolute tolerance. Matching missing values are treated as equal. Repeated keys are paired in occurrence order. Consistent duplicates establish protocol assignment without proving unique physical flow identity.

Monday has 10,746 exact comparisons and 519,172 precision-sensitive comparisons. Average Packet Size is one example of a rounded field. Thursday morning has 288,602 entirely empty alternate rows. After skipping padding, all 170,366 data rows agree. Each accepted mapping is stored in a per-member Parquet file. Row numbers are zero-based and alternate positions count nonempty records.

```python
a=read('alignment/row_fingerprint_audit')
display(a[['member','original','empty_padding','exact_accepted','accepted','conflicting']])
display(read('alignment/protocol_coverage').groupby('status').rows.sum().to_frame())
```