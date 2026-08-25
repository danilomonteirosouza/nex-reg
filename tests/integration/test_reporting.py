import pandas as pd
from nexreg.application.reporting import generate_statistics, generate_tables, generate_figures


def test_reporting_outputs(tmp_path):
    rows = []
    for seed in range(3):
        for method, off in [('GRANITE', 0), ('NEX-REG', -1)]:
            rows.append({'dataset':'bike','model':'gbt','pair':'PDP_vs_ICE','depth':1,'seed':seed,'method':method,
                         'remaining_disagreement':30+seed+off,'realized_regions':2,'fit_runtime_s':1.0,'eval_runtime_s':0.5,
                         'partition_stability':0.8,'peak_rss_mb':100.0})
    p = tmp_path / 'r.csv'
    pd.DataFrame(rows).to_csv(p, index=False)
    stats = generate_statistics(p, tmp_path / 's.csv')
    assert len(stats) == 1
    tables = generate_tables(p, tmp_path / 't.csv')
    assert len(tables) == 2
    assert generate_figures(p, tmp_path / 'f.pdf').exists()
