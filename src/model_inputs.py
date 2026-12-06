"""Prepare the model input table from feature rows."""

import pandas as pd

from features import FEATURE_COLUMNS

CITIES = ["Bengaluru", "Chennai", "Delhi", "Kolkata", "Mumbai"]


def prepare_x(table):
    """Select the model's feature columns and encode the city as a fixed category."""
    x = table[FEATURE_COLUMNS].copy()
    x["city"] = pd.Categorical(x["city"], categories=CITIES)
    return x

