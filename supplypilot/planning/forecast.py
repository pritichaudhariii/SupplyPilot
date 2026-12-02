"""Demand forecasting: Holt's linear exponential smoothing over weekly history.

Deliberately simple and fully explainable. The point of the agent is not a better
forecaster; it is deciding what to do with a forecast that is honest about its own
uncertainty, so the forecast returns a residual sigma and a backtest error alongside
the point estimates."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Forecast:
    weekly: list[float]  # point forecast for weeks 1..H
    sigma: float  # one-step residual standard deviation
    backtest_mape: float | None  # mean absolute percentage error over the held-back tail
    level: float
    trend: float
    method: str = "holt_linear"
    notes: list[str] = field(default_factory=list)

    def total(self, weeks: int | None = None) -> float:
        return float(sum(self.weekly[: weeks or len(self.weekly)]))


def holt(history: list[int | float], alpha: float = 0.4, beta: float = 0.1) -> tuple[float, float, list[float]]:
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


def forecast_demand(history: list[int], horizon: int = 8, backtest_weeks: int = 6) -> Forecast:
    history = [max(0, int(h)) for h in history]
    notes: list[str] = []
    if len(history) < 8:
        notes.append("short history; forecast is a flat average")
        avg = sum(history) / len(history) if history else 0.0
        return Forecast(weekly=[avg] * horizon, sigma=avg * 0.3, backtest_mape=None, level=avg, trend=0.0,
                        method="flat_average", notes=notes)

    level, trend, residuals = holt(history)
    trend = max(trend, -level / max(horizon, 1))  # never forecast below zero inside the horizon
    weekly = [max(0.0, level + trend * (h + 1)) for h in range(horizon)]
    tail = residuals[-12:]
    sigma = (sum(r * r for r in tail) / len(tail)) ** 0.5 if tail else 0.0

    # Backtest: fit on everything but the last `backtest_weeks`, score on them.
    mape = None
    if len(history) > backtest_weeks + 6:
        l2, t2, _ = holt(history[:-backtest_weeks])
        errs = []
        for i, actual in enumerate(history[-backtest_weeks:]):
            pred = max(0.0, l2 + t2 * (i + 1))
            if actual > 0:
                errs.append(abs(actual - pred) / actual)
        mape = round(sum(errs) / len(errs), 3) if errs else None
        if mape is not None and mape > 0.35:
            notes.append(f"volatile demand: backtest MAPE {mape:.0%}")
    return Forecast(weekly=[round(w, 1) for w in weekly], sigma=round(sigma, 1), backtest_mape=mape,
                    level=round(level, 1), trend=round(trend, 2), notes=notes)
