from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
df = pd.read_csv(DATA / 'publications.csv.gz', low_memory=False)
s = pd.read_csv(DATA / 'cluster_summary.csv')
k = pd.read_csv(DATA / 'keyword_weights.csv')
m = pd.read_csv(DATA / 'cluster_coords.csv')
c = pd.read_csv(DATA / 'kategori_summary.csv')
assert len(df) == 55782, len(df)
assert df.cluster.nunique() == len(s) == len(m) == 128
assert df.kategori.nunique() == len(c) == 16
assert int(df.cluster.value_counts().sort_index().sum()) == len(df)
assert (df.groupby('cluster').size().sort_index().to_numpy() == s.sort_values('cluster').ukuran.to_numpy()).all()
assert k.groupby('cluster').size().eq(25).all()
assert not m[['x','y']].isna().any().any()
assert df.duplicated(['Title','Year']).sum() == 0
assert set(df.cluster.unique()) == set(k.cluster.unique())
for cid in [0, 3, 12, 127]:
    source = s.loc[s.cluster == cid, 'top10_keyword'].iloc[0]
    generated = ', '.join(k.loc[k.cluster == cid].sort_values('rank').keyword.head(10))
    assert source == generated, f'c-TF-IDF mismatch cluster {cid}'
print(f'OK: {len(df):,} publications, {len(s)} clusters, {len(c)} categories, {int(df.Year.min())}–{int(df.Year.max())}.')
print(f'Citations: {int(df["Citation count"].sum()):,}')
