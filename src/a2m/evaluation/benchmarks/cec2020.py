import os
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat


class Basic_Problem:
    def reset(self):
        self.T1 = 0

    def eval(self, x):
        start = time.perf_counter()
        if not isinstance(x, np.ndarray):
            x = np.array(x)
        if x.ndim == 1:
            y = self.func(x.reshape(1, -1))[0]
        elif x.ndim == 2:
            y = self.func(x)
        else:
            y = self.func(x.reshape(-1, x.shape[-1]))
        end = time.perf_counter()
        self.T1 += (end - start) * 1000
        return y

    def func(self, x):
        raise NotImplementedError


class CEC2020Problem(Basic_Problem):
    def __init__(self, problem_number: int, dimension: int = 10):
        if dimension not in {5, 10, 15, 20}:
            raise ValueError(
                f"The bundled CEC2020 data define dimensions 5, 10, 15, and 20; got D={dimension}."
            )
        self.func_num = problem_number
        self.problem_name = f"F{problem_number}"

        mat_path = self._data_path("CEC2020.mat")
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"Data file not found: {mat_path}")
        mat_data = loadmat(mat_path)

        Data = mat_data["Data"].flatten()

        self.data_struct = Data[problem_number - 1]

        if dimension == 5:
            self.D = 5
            self.Mat = self.data_struct["M_5"][0, 0]
            if "S_5" in self.data_struct.dtype.names:
                self.S = self.data_struct["S_5"][0, 0].flatten()
            else:
                self.S = None
        elif dimension == 10:
            self.D = 10
            self.Mat = self.data_struct["M_10"][0, 0]
            if "S_10" in self.data_struct.dtype.names:
                self.S = self.data_struct["S_10"][0, 0].flatten()
            else:
                self.S = None
        elif dimension == 15:
            self.D = 15
            self.Mat = self.data_struct["M_15"][0, 0]
            if "S_15" in self.data_struct.dtype.names:
                self.S = self.data_struct["S_15"][0, 0].flatten()
            else:
                self.S = None
        else:
            self.D = 20
            self.Mat = self.data_struct["M_20"][0, 0]
            if "S_20" in self.data_struct.dtype.names:
                self.S = self.data_struct["S_20"][0, 0].flatten()
            else:
                self.S = None

        raw_shift = np.asarray(self.data_struct["o"][0, 0], dtype=np.float64)
        self.offset = raw_shift[:, : self.D].reshape(-1)

        self.lb = -100.0
        self.ub = 100.0

        self.opt = self.offset[: self.D]

        self.nx = self.D

    def _data_path(self, file_name):

        return str(Path(__file__).resolve().parent / "data" / "cec2020" / file_name)

    def _get_subcomponent_indices(self, p_ratios):

        p = np.array(p_ratios)

        p = p / np.sum(p)

        lengths = np.ceil(p * self.D).astype(int)
        lengths[0] = self.D - np.sum(lengths[1:])

        indices = []
        start = 0
        for label in lengths:
            indices.append(self.S[start : start + label].astype(int) - 1)
            start += label
        return indices


def schwefel_func(X):

    X = 10 * X + 420.9687462275036
    values = np.empty_like(X)
    inside = np.abs(X) <= 500
    values[inside] = -X[inside] * np.sin(np.sqrt(np.abs(X[inside])))

    above = X > 500
    wrapped_above = 500 - np.mod(X[above], 500)
    values[above] = (
        -wrapped_above * np.sin(np.sqrt(wrapped_above)) + ((X[above] - 500) / 100) ** 2 / X.shape[1]
    )

    below = X < -500
    wrapped_below = -500 + np.mod(np.abs(X[below]), 500)
    values[below] = (
        -wrapped_below * np.sin(np.sqrt(500 - np.mod(np.abs(X[below]), 500)))
        + ((X[below] + 500) / 100) ** 2 / X.shape[1]
    )
    return 418.9828872724338 * X.shape[1] + np.sum(values, axis=1)


def rastrigin_func(X):
    X = 0.0512 * X
    return np.sum(X**2 - 10 * np.cos(2 * np.pi * X) + 10, axis=1)


def elliptic_func(X):

    dim = X.shape[1]
    if dim == 1:
        return X[:, 0] ** 2
    coeffs = (1e6) ** (np.arange(dim) / (dim - 1))
    return np.sum(coeffs * X**2, axis=1)


def rosenbrock_func(X):
    X = 0.02048 * X + 1
    return np.sum(100 * (X[:, :-1] ** 2 - X[:, 1:]) ** 2 + (X[:, :-1] - 1) ** 2, axis=1)


def schaffer_func(X):
    X = X**2

    X_shift = np.roll(X, shift=-1, axis=1)
    term = 0.5 + (np.sin(np.sqrt(X + X_shift)) ** 2 - 0.5) / (1 + 0.001 * (X + X_shift)) ** 2
    return np.sum(term, axis=1)


def hgbat_func(X):
    X = 0.05 * X - 1
    r2 = np.sum(X**2, axis=1)
    s = np.sum(X, axis=1)
    return np.sqrt(np.abs(r2**2 - s**2)) + (0.5 * r2 + s) / X.shape[1] + 0.5


def griewank_func(X):
    X = 6 * X
    dim = X.shape[1]

    idx = np.sqrt(np.arange(1, dim + 1))
    return np.sum(X**2, axis=1) / 4000 - np.prod(np.cos(X / idx), axis=1) + 1


def ackley_func(X):
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(X**2, axis=1)))
        - np.exp(np.mean(np.cos(2 * np.pi * X), axis=1))
        + 20
        + np.e
    )


def happycat_func(X):
    X = 0.05 * X - 1
    dim = X.shape[1]
    r2 = np.sum(X**2, axis=1)
    s = np.sum(X, axis=1)
    return np.abs(r2 - dim) ** 0.25 + (0.5 * r2 + s) / dim + 0.5


def discus_func(X):
    return 1e6 * X[:, 0] ** 2 + np.sum(X[:, 1:] ** 2, axis=1)


def _composition_weights(distance_squared, delta, dimension):

    distance_squared = np.asarray(distance_squared, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64).reshape(1, -1)
    log_weights = -np.log(np.sqrt(np.maximum(distance_squared, 0.0)) + 1e-10) - distance_squared / (
        2.0 * float(dimension) * delta**2
    )
    row_max = np.max(log_weights, axis=1, keepdims=True)
    weights = np.exp(log_weights - row_max)
    weight_sum = np.sum(weights, axis=1, keepdims=True)

    invalid = ~np.isfinite(weight_sum[:, 0]) | (weight_sum[:, 0] <= 0.0)
    if np.any(invalid):
        weights[invalid] = 0.0
        nearest = np.argmin(distance_squared[invalid], axis=1)
        weights[np.flatnonzero(invalid), nearest] = 1.0
        weight_sum[invalid] = 1.0
    return weights / weight_sum


class F1(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=1, dimension=dimension)

    def __str__(self):
        return "F1: Bent Cigar Function"

    def func(self, x: np.ndarray) -> np.ndarray:

        offset = self.offset[: self.D]
        Z = x - offset
        Y = Z @ self.Mat.T
        return 100 + Y[:, 0] ** 2 + 1e6 * np.sum(Y[:, 1:] ** 2, axis=1)


class F2(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=2, dimension=dimension)

    def __str__(self):
        return "F2: Shifted and Rotated Schwefel's Function"

    def func(self, x: np.ndarray) -> np.ndarray:
        offset = self.offset[: self.D]
        Z = x - offset
        Y = Z @ self.Mat.T
        return 1100 + schwefel_func(Y)


class F3(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=3, dimension=dimension)

    def __str__(self):
        return "F3: Shifted and Rotated Lunacek bi-Rastrigin Function"

    def func(self, x: np.ndarray) -> np.ndarray:
        s = 1 - 1 / (2 * np.sqrt(self.D + 20) - 8.2)
        mu0 = 2.5
        mu1 = -np.sqrt((mu0**2 - 1) / s)
        offset = self.offset[: self.D]
        Y = (x - offset) / 10

        tmp = 2 * np.sign(offset) * Y + mu0
        Z = (tmp - mu0) @ self.Mat.T
        term1 = np.sum((tmp - mu0) ** 2, axis=1)
        term2 = self.D + s * np.sum((tmp - mu1) ** 2, axis=1)
        return (
            700 + np.minimum(term1, term2) + 10 * (self.D - np.sum(np.cos(2 * np.pi * Z), axis=1))
        )


class F4(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=4, dimension=dimension)

    def __str__(self):
        return "F4: Expanded Rosenbrock's plus Griewangk's function"

    def func(self, x: np.ndarray) -> np.ndarray:
        offset = self.offset[: self.D]
        Z = x - offset
        Y = 0.05 * Z @ self.Mat.T
        Z = Y + 1
        following = np.roll(Z, shift=-1, axis=1)
        temp = 100 * (Z**2 - following) ** 2 + (Z - 1) ** 2
        return 1900 + np.sum(temp**2 / 4000 - np.cos(temp) + 1, axis=1)


class F5(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=5, dimension=dimension)

        if self.D == 5:
            p_ratios = [0.3, 0.3, 0.4]
        else:
            p_ratios = [0.3, 0.3, 0.4]
        self.sub_indices = self._get_subcomponent_indices(p_ratios)

    def __str__(self):
        return "F5: Hybrid function 1"

    def func(self, x: np.ndarray) -> np.ndarray:
        offset = self.offset[: self.D]
        Y = x - offset
        Z = Y @ self.Mat.T

        Z1 = Z[:, self.sub_indices[0]]
        Z2 = Z[:, self.sub_indices[1]]
        Z3 = Z[:, self.sub_indices[2]]
        f1 = schwefel_func(Z1)
        f2 = rastrigin_func(Z2)
        f3 = elliptic_func(Z3)
        return 1700 + f1 + f2 + f3


class F6(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=6, dimension=dimension)
        if self.D == 5:
            p_ratios = [1 / 5, 1 / 5, 1 / 5, 2 / 5]
        else:
            p_ratios = [0.2, 0.2, 0.3, 0.3]
        self.sub_indices = self._get_subcomponent_indices(p_ratios)

    def __str__(self):
        return "F6: Hybrid function 2"

    def func(self, x: np.ndarray) -> np.ndarray:
        offset = self.offset[: self.D]
        Y = x - offset
        Z = Y @ self.Mat.T
        Z1 = Z[:, self.sub_indices[0]]
        Z2 = Z[:, self.sub_indices[1]]
        Z3 = Z[:, self.sub_indices[2]]
        Z4 = Z[:, self.sub_indices[3]]
        f1 = schaffer_func(Z1)
        f2 = hgbat_func(Z2)
        f3 = rosenbrock_func(Z3)
        f4 = schwefel_func(Z4)
        return 1600 + f1 + f2 + f3 + f4


class F7(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=7, dimension=dimension)
        if self.D == 5:
            p_ratios = [1 / 5] * 5
        else:
            p_ratios = [0.1, 0.2, 0.2, 0.2, 0.3]
        self.sub_indices = self._get_subcomponent_indices(p_ratios)

    def __str__(self):
        return "F7: Hybrid function 3"

    def func(self, x: np.ndarray) -> np.ndarray:
        offset = self.offset[: self.D]
        Y = x - offset
        Z = Y @ self.Mat.T
        Z1 = Z[:, self.sub_indices[0]]
        Z2 = Z[:, self.sub_indices[1]]
        Z3 = Z[:, self.sub_indices[2]]
        Z4 = Z[:, self.sub_indices[3]]
        Z5 = Z[:, self.sub_indices[4]]
        f1 = schaffer_func(Z1)
        f2 = hgbat_func(Z2)
        f3 = rosenbrock_func(Z3)
        f4 = schwefel_func(Z4)
        f5 = elliptic_func(Z5)
        return 2100 + f1 + f2 + f3 + f4 + f5


class F8(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=8, dimension=dimension)

    def __str__(self):
        return "F8: Composition function 1"

    def func(self, x: np.ndarray) -> np.ndarray:
        pop_size = x.shape[0]
        lambda_ = [1, 10, 1]
        delta = [10, 20, 30]
        bias = [0, 100, 200]
        funcs = [rastrigin_func, griewank_func, schwefel_func]

        distance_squared = np.zeros((pop_size, 3))
        F = np.zeros((pop_size, 3))
        for i in range(3):
            O_i = self.offset[i * self.D : (i + 1) * self.D]
            diff = x - O_i
            tmp = np.sum(diff**2, axis=1)
            distance_squared[:, i] = tmp

            X_rot = diff @ self.Mat[i * self.D : (i + 1) * self.D, :].T
            F[:, i] = funcs[i](X_rot)
        W = _composition_weights(distance_squared, delta, self.D)

        popobj = 2200 + np.sum(W * (np.array(lambda_) * F + np.array(bias)), axis=1)
        return popobj


class F9(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=9, dimension=dimension)

    def __str__(self):
        return "F9: Composition function 2"

    def func(self, x: np.ndarray) -> np.ndarray:
        pop_size = x.shape[0]
        lambda_ = [10, 1e-6, 10, 1]
        delta = [10, 20, 30, 40]
        bias = [0, 100, 200, 300]
        funcs = [ackley_func, elliptic_func, griewank_func, rastrigin_func]

        distance_squared = np.zeros((pop_size, 4))
        F = np.zeros((pop_size, 4))
        for i in range(4):
            O_i = self.offset[i * self.D : (i + 1) * self.D]
            diff = x - O_i
            tmp = np.sum(diff**2, axis=1)
            distance_squared[:, i] = tmp
            X_rot = diff @ self.Mat[i * self.D : (i + 1) * self.D, :].T
            F[:, i] = funcs[i](X_rot)
        W = _composition_weights(distance_squared, delta, self.D)
        popobj = 2400 + np.sum(W * (np.array(lambda_) * F + np.array(bias)), axis=1)
        return popobj


class F10(CEC2020Problem):
    def __init__(self, dimension: int = 10):
        super().__init__(problem_number=10, dimension=dimension)

    def __str__(self):
        return "F10: Composition function 3"

    def func(self, x: np.ndarray) -> np.ndarray:
        pop_size = x.shape[0]
        lambda_ = [10, 1, 10, 1e-6, 1]
        delta = [10, 20, 30, 40, 50]
        bias = [0, 100, 200, 300, 400]
        funcs = [rastrigin_func, happycat_func, ackley_func, discus_func, rosenbrock_func]

        distance_squared = np.zeros((pop_size, 5))
        F = np.zeros((pop_size, 5))
        for i in range(5):
            O_i = self.offset[i * self.D : (i + 1) * self.D]
            diff = x - O_i
            tmp = np.sum(diff**2, axis=1)
            distance_squared[:, i] = tmp
            X_rot = diff @ self.Mat[i * self.D : (i + 1) * self.D, :].T
            F[:, i] = funcs[i](X_rot)
        W = _composition_weights(distance_squared, delta, self.D)
        popobj = 2500 + np.sum(W * (np.array(lambda_) * F + np.array(bias)), axis=1)
        return popobj


def create_cec2020_problem(problem_number: int, dimension: int = 10):

    func_map = {1: F1, 2: F2, 3: F3, 4: F4, 5: F5, 6: F6, 7: F7, 8: F8, 9: F9, 10: F10}
    if problem_number not in func_map:
        raise ValueError(f"Invalid problem number: {problem_number}. Must be 1-10.")
    return func_map[problem_number](dimension)


if __name__ == "__main__":
    problem = F1(dimension=10)
    x = np.random.uniform(problem.lb, problem.ub, (3, 10))
    y = problem.eval(x)
    print("F1 随机样本评估结果形状:", y.shape)
    print("前三个值:", y[:3])

    print("\n测试所有 CEC2020 函数 (D=10):")
    for i in range(1, 11):
        try:
            p = create_cec2020_problem(i, 10)
            x = np.random.uniform(p.lb, p.ub, (2, 10))
            y = p.eval(x)
            print(f"  F{i}: {y[0]:.6f}")
        except Exception as e:
            print(f"  F{i}: Error - {e}")
