# Protocol recovery and cohort checks

The original CIC sample order was reconstructed with sampling seeds 11 and 42. Both position hashes and all cached F3 measurements match. The two cohorts may overlap. Each protocol sidecar follows its cache order. Store CIC code 0 as unknown. Use tcp, udp and icmp only for recognised values and retain raw tokens for audit. Unknown tokens must not be reassigned to a known category. Other datasets have sampled vocabulary checks only. Full cohort-level joins for UNSW and ToN remain necessary before a model comparison.

```python
display(read('alignment/cohort_verification'))
display(read('alignment/protocol_mapping').groupby(['dataset','scope','canonical'])['count'].sum().to_frame())
```