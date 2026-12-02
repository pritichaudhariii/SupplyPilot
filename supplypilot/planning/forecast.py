"""Demand forecasting with backtest-based method selection.

Three deliberately simple, fully explainable candidates are fitted to each item's weekly
history: a moving average, simple exponential smoothing and Holt's linear trend. The method
with the lowest error on a held-back tail of the history wins, and the choice is reported
alongside the point forecast, so a planner (human or model) can see *why* the forecast looks
the way it does.

The point of the agent is not a better forecaster; it is deciding what to do with a forecast
that is honest about its own uncertainty. So every forecast carries a residual sigma, the
backtest error of the chosen method and of the alternatives it beat."""

from __future__ import annotations

from dataclasses import dataclass, field

METHODS = ("moving_average", "ses", "holt_linear")  # simplest first: ties go to the simpler method
MIN_HISTORY = 8
VOLATILE_MAPE = 0.35


@dataclass
class Forecast:
    weekly: list[float]  # point forecast for weeks 1..H
    sigma: float  # one-step residual standard deviation of the chosen method
    backtest_mape: float | None  # error of the chosen method over the held-back tail
    level: float
    trend: float
    method: str = "holt_linear"
    backtest: dict[str, float] = field(default_factory=dict)  # method -> backtest MAPE, every candidate
    notes: list[str] = field(default_factory=list)

    def total(self, weeks: int | None = None) -> float:
        return float(sum(self.weekly[: weeks or len(self.weekly)]))


# ----------------------------------------------------------------------------- candidate fits
# Each fit returns (level, trend, one_step_residuals). Prediction for week h is level + trend * h.


def holt(history: list[int | float], alpha: float = 0.4, beta: float = 0.1) -> tuple[float, float, list[float]]:
    """Holt's linear exponential smoothing: level + trend, both updated every week."""
    if len(history) < 2:
        level = float(history[0]) if history else 0.0
        return level, 0.0, []
    level, trend = float(history[0]), float(history[1] - history[0])
    residuals: list[float] = []
    for y in history[1:]:
        pred = level + trend
        residuals.append(float(y) - pred)
        new_level = alpha * float(y) + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return level, trend, residuals


def ses(history: list[int | float], alpha: float = 0.3) -> tuple[float, float, list[float]]:
    """Simple exponential smoothing: a level that forgets the past geometrically, no trend."""
    if not history:
        return 0.0, 0.0, []
    level = float(history[0])
    residuals: list[float] = []
    for y in history[1:]:
        residuals.append(float(y) - level)
        level = alpha * float(y) + (1 - alpha) * level
    return level, 0.0, residuals


def moving_average(history: list[int | float], window: int = 8) -> tuple[float, float, list[float]]:
    """Mean of the last `window` weeks, no trend. Hard to beat on flat, noisy demand."""
    if not history:
        return 0.0, 0.0, []
    residuals: list[float] = []
    for i in range(1, len(history)):
        prev = history[max(0, i - window):i]
        residuals.append(float(history[i]) - sum(prev) / len(prev))
    tail = history[-window:]
    return float(sum(tail)) / len(tail), 0.0, residuals


_FITS = {"moving_average": moving_average, "ses": ses, "holt_linear": holt}


def _predict(level: float, trend: float, horizon: int) -> list[float]:
    # Never forecast below zero inside the horizon: cap a negative trend so week H lands at zero, not below.
    if horizon > 0:
        trend = max(trend, -level / horizon)
    return [max(0.0, level + trend * (h + 1)) for h in range(horizon)]


def _error(actual: list[int], predicted: list[float]) -> float:
    """MAPE over weeks with sales; falls back to MAE scaled by mean demand when every week is zero."""
    pct = [abs(a - p) / a for a, p in zip(actual, predicted) if a > 0]
    if pct:
        return sum(pct) / len(pct)
    mean = sum(actual) / len(actual) if actual else 0.0
    return (sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual) / mean) if mean else 0.0


def backtest(history: list[int], weeks: int) -> dict[str, float]:
    """Fit every candidate on all but the last `weeks` weeks, score it on them."""
    train, test = history[:-weeks], history[-weeks:]
    scores = {}
    for name, fit in _FITS.items():
        level, trend, _ = fit(train)
        scores[name] = round(_error(test, _predict(level, trend, weeks)), 3)
    return scores


def select_method(scores: dict[str, float]) -> str:
    """Lowest backtest error wins; ties (within half a point) go to the simpler method."""
    best = min(scores.values())
    for name in METHODS:
        if scores.get(name, float("inf")) <= best + 0.005:
            return name
    return "holt_linear"


# ----------------------------------------------------------------------------- public entry point


def forecast_demand(history: list[int], horizon: int = 8, backtest_weeks: int = 6,
                    method: str | None = None) -> Forecast:
    """Weekly point forecast for the next `horizon` weeks, with the method chosen by backtest
    (or forced with `method`), the residual sigma and the backtest error of every candidate."""
    history = [max(0, int(h)) for h in history]
    notes: list[str] = []
    if len(history) < MIN_HISTORY:
        notes.append("short history; forecast is a flat average")
        avg = sum(history) / len(history) if history else 0.0
        return Forecast(weekly=[avg] * horizon, sigma=avg * 0.3, backtest_mape=None, level=avg, trend=0.0,
                        method="flat_average", notes=notes)

    scores: dict[str, float] = {}
    if len(history) > backtest_weeks + 6:
        scores = backtest(history, backtest_weeks)
    if method is None:
        method = select_method(scores) if scores else "holt_linear"
    if method not in _FITS:
        raise ValueError(f"unknown forecast method {method!r}; choose from {list(_FITS)}")

    level, trend, residuals = _FITS[method](history)
    weekly = _predict(level, trend, horizon)
    tail = residuals[-12:]
    sigma = (sum(r * r for r in tail) / len(tail)) ** 0.5 if tail else 0.0
    mape = scores.get(method)

    if scores:
        others = ", ".join(f"{n} {scores[n]:.0%}" for n in METHODS if n != method)
        notes.append(f"backtest picked {method} ({scores[method]:.0%} error) over {others}")
    if mape is not None and mape > VOLATILE_MAPE:
        notes.append(f"volatile demand: backtest MAPE {mape:.0%}")
    return Forecast(weekly=[round(w, 1) for w in weekly], sigma=round(sigma, 1), backtest_mape=mape,
                    level=round(level, 1), trend=round(trend, 2), method=method, backtest=scores, notes=notes)
