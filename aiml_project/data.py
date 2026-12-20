"""Reproducible synthetic data for the project demo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "contract_months",
    "uses_autopay",
]
TARGET_NAME = "churned"


def make_customer_data(n_samples: int = 2_000, random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Return a deterministic, entirely synthetic classification dataset."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100 for a useful demonstration split")

    raw_features, target = make_classification(
        n_samples=n_samples,
        n_features=len(FEATURE_NAMES),
        n_informative=4,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        weights=[0.72, 0.28],
        class_sep=0.9,
        flip_y=0.04,
        random_state=random_state,
    )

    # Map generated values into plausible demo ranges. These values are not
    # learned from a real population and should not be interpreted as such.
    features = pd.DataFrame(
        {
            "tenure_months": np.clip(np.rint((raw_features[:, 0] + 2.5) * 14), 0, 72).astype(int),
            "monthly_charges": np.clip(70 + raw_features[:, 1] * 15, 20, 120).round(2),
            "support_tickets": np.clip(np.rint(2.5 + raw_features[:, 2] * 1.5), 0, 10).astype(int),
            "contract_months": np.select(
                [raw_features[:, 3] < -0.45, raw_features[:, 3] > 0.65], [1, 24], default=12
            ).astype(int),
            "uses_autopay": (raw_features[:, 4] > 0).astype(int),
        }
    )
    return features[FEATURE_NAMES], pd.Series(target, name=TARGET_NAME)
