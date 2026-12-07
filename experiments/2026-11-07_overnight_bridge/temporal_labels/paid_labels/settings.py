import sys
import os
from pathlib import Path

PD = Path(__file__).resolve().parent
sys.path.insert(0,str(PD.parent))
from core import HERE, COHORT_KEY, ROOT, PUBLIC, SOURCE, SEEDS, cohorts, canonical, identity, digest, write_json, write_npz, write_csv

BUDGETS = [1000,4000,16000]
POLICIES = ['uniform','diverse64']
LOCK = '3b81812af43c15bc05f1872d6949ca2e9d8ca3b8b717644f971be6bf2218e7d5'
assert digest(PD/'PROTOCOL.md') == LOCK
ORIGINAL_PD = PD
fit_variant = os.environ.get('CAPSTONE_PAID_REPLICATION','')
if fit_variant not in ('','five_seed_4k'):
    raise ValueError(f'Unknown registered design {fit_variant!r}')
if fit_variant:
    PD = PD/fit_variant
    BUDGETS = [4000]
    SEEDS = [703,704,705]
    LOCK = 'a00f82d414c9dd5e391adba23ee683cf7c8f44a169a57379d644a63ec5b2a5fc'
    assert digest(PD/'PROTOCOL.md') == LOCK


def names():
    for seed in SEEDS:
        for policy in POLICIES:
            for budget in BUDGETS:
                yield seed,policy,budget,f'{seed}_{policy}_{budget}'
