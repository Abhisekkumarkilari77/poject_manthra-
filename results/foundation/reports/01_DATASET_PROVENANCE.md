# Preservation and archive integrity

All 165 recorded protected files, 18 models, four earlier notebooks and five archives were hashed again. Two large archive hashes deferred by Phase 0 were compared with the previous dataset audit. An unchanged hash does not imply a healthy archive. The alternate raw ToN file is truncated. All 23 processed ToN CSVs and eight primary CIC files passed full member reads with CRC checking. Both selected UNSW CSVs streamed to completion without independent full-archive CRC confirmation.

```python
display(read('archive_audit/archive_integrity')[['archive','bytes','status','integrity_check']])
display(read('archive_audit/member_integrity').groupby(['dataset','check']).agg(files=('member','size'),lines=('physical_data_lines','sum')))
```