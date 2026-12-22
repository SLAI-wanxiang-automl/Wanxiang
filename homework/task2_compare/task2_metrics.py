"""Numerically tolerant diagnostics; never modifies prediction values."""
import numpy as np
from task2_config import NEGATIVE_POWER_TOLERANCE


def negative_prediction_stats(values, tolerance=NEGATIVE_POWER_TOLERANCE):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Negative-power tolerance must be finite and nonnegative')
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite prediction vector')
    raw = values < 0
    substantive = values < -tolerance
    roundoff = raw & ~substantive
    return {
        'negative_prediction_count': int(substantive.sum()),
        'negative_prediction_fraction': float(substantive.mean()),
        'raw_negative_prediction_count': int(raw.sum()),
        'raw_negative_prediction_fraction': float(raw.mean()),
        'roundoff_negative_count': int(roundoff.sum()),
        'roundoff_negative_fraction': float(roundoff.mean()),
        'negative_tolerance': float(tolerance),
        'min_prediction': float(values.min()),
    }