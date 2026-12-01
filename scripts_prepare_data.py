"""Reproduce notebook cleaning and prepare lightweight dashboard data.

Usage: python scripts_prepare_data.py /path/to/bahan.zip
The notebook is the authority for filtering + final cluster assignment.
"""
from __future__ import annotations
import io
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.manifold import MDS
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / 'data'
OUT.mkdir(exist_ok=True)


def prepare(zip_path: pathlib.Path):
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        raw_name = next(p for p in names if pathlib.PurePosixPath(p).name.startswith('works-') and p.endswith('.csv'))
        def read(name):
            return pd.read_csv(io.BytesIO(archive.read(name)), low_memory=False)
        raw = read(raw_name)
        clusters = read('clustered_titles.csv')
        summaries = read('cluster_summary.csv')
        categories = read('kategori_summary.csv')

    # Identical filtering steps and order as analysis_publikasi_ipb_lengkap.ipynb (cell 3).
    d = raw[raw.Institution.fillna('').str.split('|').map(lambda v: 'IPB University' in v)]
    d = d.dropna(subset=['Title', 'Keyword'])
    d = d[d.DOI.isna() | ~d.DOI.duplicated()]
    d = d.drop_duplicates(['Title', 'Year'])
    d = d[d.Year <= 2026].reset_index(drop=True)
    d['Keyword'] = d.Keyword.str.lower()

    assert len(d) == len(clusters), 'Mismatch row count; stop rather than attaching wrong cluster IDs.'
    for col in ('Title', 'Year', 'Citation count'):
        assert d[col].equals(clusters[col]), f'Order/content mismatch for {col}.'

    for col in ('cluster', 'cluster_name', 'kategori'):
        d[col] = clusters[col].values
    fields = ['Title', 'Year', 'Citation count', 'Author', 'Author IDs',
              'Source', 'DOI', 'Domain', 'Field', 'Keyword',
              'cluster', 'cluster_name', 'kategori', 'Open access', 'Type']
    d = d[fields].copy()
    d['Year'] = d.Year.astype(int)
    d['cluster'] = d.cluster.astype(int)
    d.to_csv(OUT / 'publications.csv.gz', index=False, compression='gzip')
    summaries.to_csv(OUT / 'cluster_summary.csv', index=False)
    categories.to_csv(OUT / 'kategori_summary.csv', index=False)

    # Keyword profiles reflect notebook cell 8 (c-TF-IDF) and cell 20 (Ward profiles).
    tok = lambda s: [x.strip() for x in s.split('|') if x.strip()]
    cv = CountVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=5, binary=True)
    Kc = cv.fit_transform(d.Keyword.fillna(''))
    labels = d.cluster.to_numpy()
    n_cluster = int(labels.max()) + 1
    n = len(d)
    C = sparse.csr_matrix((np.ones(n), (labels, np.arange(n))), shape=(n_cluster, n)) @ Kc
    freq = np.asarray(C.sum(axis=0)).ravel()
    # The ctf function in the notebook uses global keyword frequency and cluster-mean document length.
    W = normalize(C, norm='l1').multiply(np.log(1 + float(C.sum()) / n_cluster / np.maximum(freq, 1))).tocsr()
    vocab = cv.get_feature_names_out()
    weighted_rows = []
    for cid in range(n_cluster):
        w = W.getrow(cid).toarray().ravel()
        for rank, i in enumerate(np.argsort(-w)[:25], 1):
            if w[i] > 0:
                weighted_rows.append((cid, rank, vocab[i], float(w[i])))
    pd.DataFrame(weighted_rows, columns=['cluster', 'rank', 'keyword', 'weight']).to_csv(OUT / 'keyword_weights.csv', index=False)

    profiles = normalize(TfidfTransformer(sublinear_tf=True).fit_transform(C))
    distances = cosine_distances(profiles)
    np.fill_diagonal(distances, 0)
    # Approximate visualization, NOT the UMAP chart in notebook cell 22 (coords weren't exported).
    try:
        coords = MDS(n_components=2, dissimilarity='precomputed', random_state=42,
                     n_init=2, max_iter=250).fit_transform(distances)
    except TypeError:
        coords = MDS(n_components=2, dissimilarity='precomputed', random_state=42).fit_transform(distances)
    coords = coords / (np.std(coords, axis=0) + 1e-10)
    pd.DataFrame({'cluster': np.arange(n_cluster), 'x': coords[:, 0], 'y': coords[:, 1]}).to_csv(OUT / 'cluster_coords.csv', index=False)
    print(f'Created dashboard data: {len(d):,} publications, {n_cluster} clusters, {d.kategori.nunique()} categories')


if __name__ == '__main__':
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / 'bahan.zip'
    prepare(path)
