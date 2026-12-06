from __future__ import annotations

import time

import numpy as np


class Basic_Problem:
    def reset(self) -> None:
        self.T1 = 0.0

    def eval(self, x):
        start = time.perf_counter()
        values = np.asarray(x)
        if values.ndim == 1:
            result = self.func(values.reshape(1, -1))[0]
        elif values.ndim == 2:
            result = self.func(values)
        else:
            result = self.func(values.reshape(-1, values.shape[-1]))
        self.T1 += (time.perf_counter() - start) * 1000
        return result

    def func(self, x):
        raise NotImplementedError
