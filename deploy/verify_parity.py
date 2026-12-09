"""Synthetic-only regression against the archived Stage 6 smoke reference."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = [(0.002230, 0.000347), (0.991788, 0.998054)]
ATOL = 0.0001  # Absolute probability tolerance for platform floating-point drift.
subprocess.run([sys.executable, 'scripts/13_verify_app.py', '--smoke'], cwd=ROOT, check=True)
report = json.loads((ROOT/'outputs/reports/uas_stage6_app_smoke.json').read_text(encoding='utf-8'))
assert report['status'] == 'UAS_STAGE6_SMOKE_PASS'
assert report['synthetic_case_count'] == len(REFERENCE)
for entry, reference in zip(report['synthetic_results'], REFERENCE):
    values = (entry['mlp_probability_spam'], entry['gru_t3_probability_spam'])
    for value, expected in zip(values, reference):
        assert abs(value - expected) <= ATOL, (entry['case'], value, expected)
        assert (value >= 0.5) == (expected >= 0.5), entry['case']
    assert entry['attention_count'] == 5
    print('R04 SYNTHETIC PARITY PASS:', entry['case'], values)
print('R04 SYNTHETIC REGRESSION PASS; NO DATASET ACCESSED')
