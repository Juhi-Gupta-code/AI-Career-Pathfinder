"""The curated extra roles must be added without touching the O*NET careers."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from careerai import config
from careerai.onet_loader import load_onet
from careerai.profiles import CareerBuilder, build_vocab

EXTRA = config.DATA_DIR / "extra" / "extra_roles.csv"


@pytest.mark.skipif(not EXTRA.exists() or not (config.DATA_DIR / "onet").exists(), reason="real data not present")
def test_extra_roles_are_appended_and_onet_is_untouched():
    onet = load_onet(config.DATA_DIR / "onet")
    vocab, canon = build_vocab(onet)
    b = CareerBuilder(onet, vocab, canon, log=lambda *_: None)
    b.add_base()
    n0 = len(b.meta)
    before = [dict(h) for h in b.hard]
    df = pd.read_csv(EXTRA).fillna("")
    b.add_extra_roles(df)
    assert len(b.meta) == n0 + len(df)
    assert before == b.hard[:n0]                                # no O*NET career changed
    titles = [m["title"] for m in b.meta[n0:]]
    assert {"Software Engineer", "Machine Learning Engineer", "DevOps Engineer"} <= set(titles)
    assert all(len(h) >= 8 for h in b.hard[n0:])
    assert all(m["source"] == "curated" for m in b.meta[n0:])
