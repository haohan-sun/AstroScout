import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.train_sungrazer import physics_score, ranking_metrics, split_units


def test_bright_single_epoch_does_not_outscore_persistent_track():
    aligned = torch.zeros((2, 1, 8, 15, 15))
    aligned[0, 0, 2, 6:9, 6:9] = 100
    aligned[1, 0, :, 6:9, 6:9] = 3
    single, persistent = physics_score(aligned).tolist()
    assert single == pytest.approx(0)
    assert persistent > single


def test_ranking_metrics_group_ties_without_order_bias():
    targets = np.array([True, False, False, True])
    scores = np.array([2, 2, 0, 2])
    assert ranking_metrics(targets, scores, 2)["auroc"] == pytest.approx(0.75)
    assert ranking_metrics(targets, scores, 2)["average_precision"] == pytest.approx(2 / 3)


def test_split_rejects_source_exposure_collision_even_between_instruments():
    units = [{"id": "a", "digests": ["1"]}, {"id": "b", "digests": ["2"]},
             {"id": "c", "digests": ["1"]}]
    with pytest.raises(ValueError, match="exposure"):
        split_units(units, "b", "c")
