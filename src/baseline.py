"""baseline. 둘 다 feature를 보지 않는다."""
import numpy as np


def zero_growth(y_train, n_test):
    return np.zeros(n_test)


def train_mean(y_train, n_test):
    return np.full(n_test, np.mean(y_train))
