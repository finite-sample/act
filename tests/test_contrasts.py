import pandas as pd
import pytest

from contrasts import differences, intervals


def test_contrasts_pair_by_id_in_percentage_points():
    rows = pd.DataFrame(
        {
            "trial": [1, 2, 2, 1],
            "arm": ["A", "A", "B", "B"],
            "acc": [0.52, 0.64, 0.60, 0.50],
            "agree": [0.55, 0.80, 0.78, 0.53],
        }
    )
    delta = differences(rows, "A", "B")
    assert delta.acc.tolist() == pytest.approx([2, 4])
    result = intervals(delta)
    # With two paired differences, the t multiplier is 12.7062 and SE is 1.
    assert result.loc["acc"].tolist() == pytest.approx([3, -9.7062, 15.7062])
    with pytest.raises(ValueError, match="complete pairs"):
        differences(rows.iloc[:-1], "A", "B")
    with pytest.raises(ValueError):
        differences(pd.concat([rows, rows]), "A", "B")
