import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score

from ml_project.features import (FULL_NAMES, SR, blade_pass_hz, full_features,
                                 log_mel, mfcc_features)
from ml_project.metrics import (calibrate_threshold, evaluate, evaluate_grouped,
                                pd_at_fa, rates_at)
from ml_project.synth import harmonic, make_dataset


def drone(f0=200, noise=0.5):
    t = np.arange(SR) / SR
    return harmonic(f0, t) + noise * np.random.default_rng(0).standard_normal(SR)


def primer_scores():
    rng = np.random.default_rng(0)
    return (np.r_[np.ones(500), np.zeros(5000)],
            np.r_[rng.normal(2.0, 1, 500), rng.normal(0, 1, 5000)])


@pytest.mark.parametrize("seconds,frames", [(1, 101), (2, 201)])
def test_log_mel_shape(seconds, frames):
    for x in (np.zeros(SR * seconds), np.random.default_rng(0).normal(size=SR * seconds)):
        m = log_mel(x)
        assert m.shape == (64, frames) and np.isfinite(m).all()


@pytest.mark.parametrize("f0", [100, 200, 240])
def test_blade_pass(f0):
    assert blade_pass_hz(drone(f0)) == pytest.approx(f0, abs=1)


def test_feature_vectors():
    assert mfcc_features(drone()).shape == (40,)
    for x in (drone(), np.zeros(SR)):
        f = full_features(x)
        assert f.shape == (len(FULL_NAMES),) and np.isfinite(f).all()


def test_primer_metrics():
    r = evaluate(*primer_scores())
    assert r["auc"] == pytest.approx(0.919, abs=5e-4)
    assert r["pd1"] == pytest.approx(0.372, abs=5e-4)
    assert r["pd1"] <= r["pd5"]


def test_pd_at_fa_never_exceeds_target():
    # One tied block of negatives sits above every drone: Pd must be 0.
    assert pd_at_fa([0] * 10 + [1] * 5, [9] * 10 + [1] * 5, 0.01) == 0


def test_calibration():
    s = np.arange(1000) / 1000
    assert (s >= calibrate_threshold(s, 0.01)).sum() == 10
    ties = np.r_[np.ones(50), np.zeros(950)]
    assert (ties >= calibrate_threshold(ties, 0.01)).sum() == 0
    assert rates_at([1, 1, 0, 0], [.9, .2, .8, .1], .5) == (.5, .5)


def test_leakage_gap():
    """Primer Lesson 7: random split looks perfect, grouped split does not."""
    clips, y, g = make_dataset()
    X = np.array([mfcc_features(c) for c in clips])
    rf = RandomForestClassifier(200, random_state=0, n_jobs=-1)
    leaky = cross_val_score(rf, X, y, scoring="roc_auc",
                            cv=KFold(5, shuffle=True, random_state=0)).mean()
    folds = evaluate_grouped(rf, X, y, g)
    honest = np.mean([f["auc"] for f in folds])
    assert len(folds) == 5
    assert leaky > 0.99 and honest < 0.8
    print("leaky", leaky, "grouped", honest)
