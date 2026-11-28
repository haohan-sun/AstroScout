import numpy as np
import pytest
pytest.importorskip("torch")
from astroscout.calibration import choose_threshold,summarize

def test_budget_and_duplicate_matches():
    rows=[(4.,np.array([.9,.8,.6]),np.array([0.,1.,9.])),(0.,np.array([.8]),np.array([np.inf]))]
    q=choose_threshold(rows,0)
    assert q>.8
    assert summarize(rows,q)["unmatched"]==0
    assert summarize(rows,q)["matched"]==1
    assert summarize(rows,.8)["unmatched"]==2
    q=choose_threshold(rows,100)
    assert summarize(rows,q)["unmatched"]<=2

def test_threshold_ties_do_not_break_budget():
    rows=[(0.,np.array([.5,.5]),np.array([np.inf,np.inf]))]
    q=choose_threshold(rows,100)
    assert summarize(rows,q)["unmatched"]==0
