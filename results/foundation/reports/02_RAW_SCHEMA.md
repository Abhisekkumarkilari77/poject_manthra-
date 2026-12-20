# Schema and leakage audit

Each profile covers up to the first 50,000 rows of one selected member. These contiguous samples are descriptive and may underrepresent rare categories. Whole member hashes and physical line counts are separate. ToN Network_dataset_6.csv has one extra identifier, uid. Identity, timestamp and endpoint fields stay outside the primary model. Header-based classifications are provisional. The compatibility matrix is authoritative.

```python
t=read('schema_inventory/complete_column_dictionary')
display(t.groupby('dataset').agg(files=('csv_file','nunique'),profiles=('original_column','size'),headers=('normalised_column','nunique')))
display(t.groupby(['dataset','semantic_group']).size().unstack(fill_value=0))
```