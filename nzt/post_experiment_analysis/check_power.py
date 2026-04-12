from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.power import tt_ind_solve_power, zt_ind_solve_power

from nzt.post_experiment_analysis._helpers import _to_pandas_df, _is_binary


@dataclass(frozen=True)
class PowerResult:
    passed: bool
    baseline_rate: float
    observed_mde: float
    min_sample_per_group: int
    actual_samples: Dict[str, int]
    power: float
    alpha: float
    is_binary: bool

    def __repr__(self) -> str:
        status = "Passed! Experiment is sufficiently powered" if self.passed else "Failed! Experiment is underpowered"
        return (
            f"{status}\n"
            f"  Baseline rate/mean: {self.baseline_rate:.4f}\n"
            f"  Observed MDE: {self.observed_mde:.4f}\n"
            f"  Min sample per group: {self.min_sample_per_group:,}\n"
            f"  Actual samples: {self.actual_samples}\n"
            f"  Power: {self.power}  |  Alpha: {self.alpha}"
        )

    def show(self) -> pd.DataFrame:
        rows = []
        for grp, n in self.actual_samples.items():
            rows.append({
                "Group": grp,
                "Actual Sample": f"{n:,}",
                "Min Required": f"{self.min_sample_per_group:,}",
                "Sufficient": "Yes" if n >= self.min_sample_per_group else "No",
            })
        return pd.DataFrame(rows)


def check_power(
    df,
    treatment: str,
    kpi: str,
    unit: str,
    power: float = 0.80,
    alpha: float = 0.05,
    control_label: str,
    test_type: str = "two_sided",
    spark_max_rows: Optional[int] = None,
) -> PowerResult:

    if test_type not in ("two_sided", "one_sided"):
        raise ValueError("test_type must be 'two_sided' or 'one_sided'.")
    alternative = "two-sided" if test_type == "two_sided" else "larger"

    d = _to_pandas_df(df, [unit, treatment, kpi], spark_max_rows)
    d[treatment] = d[treatment].astype(str)

    groups = sorted(d[treatment].unique())
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 treatment groups, found {len(groups)}")

    if control_label not in groups:
        raise ValueError(f"control_label '{control_label}' not found in treatment groups {groups}.")

    ctrl_vals = d.loc[d[treatment] == control_label, kpi].astype(float)

    treat_groups = [g for g in groups if g != control_label]
    treat_label = treat_groups[0]
    treat_vals = d.loc[d[treatment] == treat_label, kpi].astype(float)

    all_vals = np.concatenate([ctrl_vals.to_numpy(), treat_vals.to_numpy()])
    binary = _is_binary(all_vals)

    if binary:
        baseline = ctrl_vals.mean()
        treat_rate = treat_vals.mean()
        mde = abs(treat_rate - baseline)

        if mde == 0:
            return PowerResult(
                passed=False, baseline_rate=baseline, observed_mde=0,
                min_sample_per_group=float('inf'),
                actual_samples={g: d.loc[d[treatment] == g, unit].nunique() for g in groups},
                power=power, alpha=alpha, is_binary=True,
            )

        h = 2 * (np.arcsin(np.sqrt(treat_rate)) - np.arcsin(np.sqrt(baseline)))
        effect_size = abs(h)

        min_n = zt_ind_solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            alternative=alternative,
        )
    else:
        baseline = ctrl_vals.mean()
        treat_mean = treat_vals.mean()
        mde = abs(treat_mean - baseline)

        pooled_std = np.sqrt(
            (ctrl_vals.var(ddof=1) * (len(ctrl_vals) - 1) + treat_vals.var(ddof=1) * (len(treat_vals) - 1))
            / (len(ctrl_vals) + len(treat_vals) - 2)
        )

        if pooled_std == 0 or mde == 0:
            return PowerResult(
                passed=False, baseline_rate=baseline, observed_mde=mde,
                min_sample_per_group=float('inf'),
                actual_samples={g: d.loc[d[treatment] == g, unit].nunique() for g in groups},
                power=power, alpha=alpha, is_binary=False,
            )

        effect_size = mde / pooled_std

        min_n = tt_ind_solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            alternative=alternative,
        )

    min_n = int(np.ceil(min_n))
    actual = {g: d.loc[d[treatment] == g, unit].nunique() for g in groups}
    passed = all(n >= min_n for n in actual.values())

    return PowerResult(
        passed=passed,
        baseline_rate=baseline,
        observed_mde=mde,
        min_sample_per_group=min_n,
        actual_samples=actual,
        power=power,
        alpha=alpha,
        is_binary=binary,
    )
