import pandas as pd
import pytest

from churn.model import Model, train
from churn.simulate import simulate


@pytest.fixture(scope="session")
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return simulate(4000, 24, seed=3)


@pytest.fixture(scope="session")
def trained(data: tuple[pd.DataFrame, pd.DataFrame]) -> tuple[Model, dict]:  # type: ignore[type-arg]
    return train(data[0])
