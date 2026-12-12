"""Setpoint errors and ramp-violation rate."""
import numpy as np


def per_parameter_errors(y_true, y_pred, ranges):
    """ranges: the normalisation width R_k of each of the four signals."""
    err = np.asarray(y_pred) - np.asarray(y_true)
    mae = np.abs(err).mean(0)
    rmse = np.sqrt((err ** 2).mean(0))
    return {"mae": mae, "rmse": rmse, "nmae_pct": 100 * mae / np.asarray(ranges)}


def ramp_violation_rate(u, sessions, limits=(10, 1.5, 5, 0.5)):
    """% of consecutive within-session pairs with at least one violated limit.
    u must be sorted by session and time."""
    u, sessions = np.asarray(u), np.asarray(sessions)
    same = sessions[1:] == sessions[:-1]
    bad = (np.abs(np.diff(u, axis=0)) > np.asarray(limits)).any(1)
    return 100 * bad[same].mean()
