"""Validate every dashboard page/chart without needing Streamlit installed.

Use a lightweight Streamlit stand-in to exercise the same Python and Plotly data
paths on both pages, including five-year filtering and the category chart fix.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import importlib.util
import sys
import types

ROOT = Path(__file__).resolve().parents[1]

class Session(dict):
    def __getattr__(self, k):
        return self[k]

class StreamlitStub(types.ModuleType):
    def __init__(self):
        super().__init__('streamlit')
        self.session_state = Session()
        self.sidebar = self
        self.page = '1. Overview'
        self.period = 'All Years'
        self.plot_calls = []
        self.html_snippets = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cache_data(self, **kwargs):
        return lambda fn: fn

    def set_page_config(self, **kwargs):
        return None

    def columns(self, sizes, **kwargs):
        return [self] * (sizes if isinstance(sizes, int) else len(sizes))

    def container(self, **kwargs):
        return self

    def expander(self, *args, **kwargs):
        return self

    def radio(self, *args, **kwargs):
        return self.page

    def selectbox(self, label, options, **kwargs):
        key = kwargs.get('key', label)
        result = self.period if key == 'period_select' else options[0]
        self.session_state[key] = result
        return result

    def plotly_chart(self, fig, **kwargs):
        # Plotly serialization validates trace/layout shapes on both pages.
        encoded = fig.to_json(validate=True)
        assert 'data' in encoded and 'layout' in encoded
        self.plot_calls.append(fig)

    def markdown(self, content, **kwargs):
        self.html_snippets.append(content)

    def stop(self):
        raise RuntimeError('Streamlit called stop()')

    def __getattr__(self, key):
        # All other UI elements (captions, buttons, images, tables) are sinks.
        return lambda *args, **kwargs: None

stub = StreamlitStub()
sys.modules['streamlit'] = stub
spec = importlib.util.spec_from_file_location('ipb_app_for_test', ROOT / 'app.py')
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)

df, summary, weights, coords = app.get_data()
assert len(df) == 55782
assert '2020–2024' in app.five_year_periods(df)
assert '2015–2019' in app.five_year_periods(df)
assert '2025–2026' in app.five_year_periods(df)
assert all('–' in x for x in app.five_year_periods(df)[1:])
assert sum(app.cluster_breakdown(df)[1]) == len(df)
assert app.cluster_breakdown(df)[0][0] == f"Cluster {int(df.cluster.value_counts().index[0]):02d}"
assert app.chart_cluster_citations(df, summary).data[0].type == 'bar'
assert app.chart_top_clusters(df).data[0].type == 'pie'

for page, period in (
    ('1. Overview', 'All Years'),
    ('1. Overview', '2020–2024'),
    ('2. Publication Clusters', 'All Years'),
    ('2. Publication Clusters', '2025–2026'),
):
    stub.page, stub.period = page, period
    stub.plot_calls.clear()
    stub.html_snippets.clear()
    app.app()
    assert len(stub.plot_calls) == (3 if page == '1. Overview' else 3), (
        page, period, len(stub.plot_calls))
    assert any('4 Nov 2026' in t for t in stub.html_snippets)
    assert not any('About / Methodology' in t for t in stub.html_snippets)
    if page == '1. Overview':
        pie = next(x for x in stub.plot_calls if x.data[0].type == 'pie')
        assert pie.layout.showlegend is False
        assert sum(pie.data[0].values) == (len(df) if period == 'All Years'
                                           else int(df.Year.between(2020, 2024).sum()))
        assert any('category-legend-row' in x for x in stub.html_snippets)
        assert any('Top 5 Clusters by Citations' in x for x in stub.html_snippets)
        assert any('Top 5 Clusters</div>' in x for x in stub.html_snippets)
    else:
        assert any('Method: UMAP + HDBSCAN' in x for x in stub.html_snippets)
        assert any('Most Cited Cluster' in x for x in stub.html_snippets)
        assert not any('Research Categories' in x for x in stub.html_snippets)
    print(f'OK: {page}, {period}, {len(stub.plot_calls)} interactive charts rendered')

print('OK: both pages, five-year filtering, Plotly charts, cluster-based ranking and UI.')
