"""Proposed observables: missing conditional payoff is not a zero observation."""
import numpy as np


def mean_present(values, axis, keepdims=False):
    values = np.asarray(values, dtype=float)
    present = ~np.isnan(values)
    count = np.sum(present, axis=axis, keepdims=keepdims)
    total = np.sum(np.where(present, values, 0.), axis=axis, keepdims=keepdims)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


def variance_present(values, axis, ddof=0):
    values = np.asarray(values, dtype=float)
    present = ~np.isnan(values)
    count = np.sum(present, axis=axis)
    center = mean_present(values, axis=axis, keepdims=True)
    total = np.sum(np.where(present, (values-center)**2, 0.), axis=axis)
    return np.divide(total, count-ddof, out=np.full_like(total, np.nan, dtype=float), where=count > ddof)


def sem_present(values, axis):
    values = np.asarray(values, dtype=float)
    count = np.sum(~np.isnan(values), axis=axis)
    variance = variance_present(values, axis=axis, ddof=1)
    return np.sqrt(np.divide(variance, count, out=np.full_like(variance, np.nan), where=count > 1))


def social_payoff(fractions, conditional_payoffs, strategy_axis=0):
    fractions = np.asarray(fractions, dtype=float)
    conditional_payoffs = np.asarray(conditional_payoffs, dtype=float)
    if fractions.shape != conditional_payoffs.shape:
        raise ValueError("Fractions and conditional payoffs must have the same shape")
    if np.any(~np.isfinite(conditional_payoffs[fractions > 0])):
        raise ValueError("A present strategy must have finite conditional payoff")
    return np.sum(fractions*np.where(fractions > 0, conditional_payoffs, 0.), axis=strategy_axis)
