import numpy as np

TICKER = "SPY"
DATA_START, TRAIN_END = "2010-01-01", "2018-12-31"
TEST_START, TEST_END = "2019-01-01", "2024-12-31"

def moment_mu(r: np.ndarray, phi: float, sigma_eta: float) -> float:
    return float(np.log(np.mean(r**2)) - 0.5 * sigma_eta**2 / (1 - phi**2))
