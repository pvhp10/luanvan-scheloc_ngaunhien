"""Đánh giá hàm mục tiêu G tại một vị trí và cận dưới của G trên một ô.

Tại vị trí ``x``: thời điểm sẵn sàng được làm tròn lên lưới, quy hoạch động cho cặp cận
``(V_down, V_up)``, và ``G(x)`` nằm trong ``[max{0, V_down - D(x)}, V_up]``, với ``D(x)`` là cận của
độ dịch do làm tròn. Các thuật toán so sánh vị trí bằng ``V_up``.

Trên ô ``S``: dùng cận dưới của thời điểm sẵn sàng trên cả ô (làm tròn xuống lưới); ``V_down`` của
lần gọi này là cận dưới của ``G`` trên ``S``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import dp as _dp
from . import rounding as _rd
from .dp import DPResult
from .rounding import CellBounds, Grid, PointBounds

__all__ = [
    "CellEvaluation",
    "Evaluator",
    "PointEvaluation",
    "q5_lower",
    "q5_order",
]


# ---------------------------------------------------------------------------
# Khoảng chứa G(x) và kết luận về thứ tự
# ---------------------------------------------------------------------------


def q5_lower(v_down: float, shift_bound: float) -> float:
    """Đầu mút dưới của khoảng chứa ``G(x)``: ``max{0, rd_↓(V^↓(x) - D(x))}``.

    Hai đối số là giá trị của cùng một lần gọi tại vị trí ``x``.
    """
    v_down = float(v_down)
    shift_bound = float(shift_bound)
    if not (math.isfinite(v_down) and v_down >= 0.0):
        raise ValueError(f"V_down phải hữu hạn và không âm, nhận {v_down!r}")
    if not (math.isfinite(shift_bound) and shift_bound >= 0.0):
        raise ValueError(f"D(x) phải hữu hạn và không âm, nhận {shift_bound!r}")
    lower = float(_rd.rd_down(v_down - shift_bound))  # một phép trừ, làm tròn xuống
    return lower if lower > 0.0 else 0.0  # so sánh trực tiếp: không dùng max(0, ·) của Python


def q5_order(interval_x: tuple[float, float], interval_y: tuple[float, float]) -> int | None:
    """So sánh ``G(x)`` và ``G(y)`` qua hai khoảng ``(cận dưới, cận trên)``.

    Trả về ``-1`` khi chứng nhận được ``G(x) < G(y)`` (cận trên của ``x`` nhỏ hơn
    chặt cận dưới của ``y``), ``1`` khi chứng nhận được ``G(x) > G(y)``, và ``None``
    (chưa phân định) khi hai khoảng chồng nhau, kể cả chạm nhau tại một đầu mút.
    """
    lo_x, up_x = (float(t) for t in interval_x)
    lo_y, up_y = (float(t) for t in interval_y)
    for lo, up in ((lo_x, up_x), (lo_y, up_y)):
        if not (math.isfinite(lo) and math.isfinite(up) and lo <= up):
            raise ValueError(f"khoảng Q5 không hợp lệ: ({lo!r}, {up!r})")
    if up_x < lo_y:
        return -1
    if up_y < lo_x:
        return 1
    return None


# ---------------------------------------------------------------------------
# Kết quả một lần đánh giá
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PointEvaluation:
    """Kết quả của một lần gọi DP tại vị trí ``x``.

    ``v_down``, ``v_up``: cặp cận an toàn của giá trị lưới; ``shift_bound``: ``D(x)``;
    ``g_lower``, ``g_upper``: khoảng chứa ``G(x)`` (``g_upper = v_up``).
    """

    x: tuple[float, float]
    v_down: float
    v_up: float
    shift_bound: float
    g_lower: float
    g_upper: float
    bounds: PointBounds
    dp: DPResult

    @property
    def value(self) -> float:
        """Giá trị so sánh vị trí trong khi chạy: ``V^↑(x)``."""
        return self.v_up

    @property
    def interval(self) -> tuple[float, float]:
        """Khoảng ``(g_lower, g_upper)`` chứa ``G(x)``."""
        return self.g_lower, self.g_upper


@dataclass(frozen=True, eq=False)
class CellEvaluation:
    """Kết quả của một lần gọi DP cận dưới trên ô ``[lo, hi]``.

    ``lb_dp = LB_DP(S) = V^↓``: cận dưới của ``G`` trên cả ô.
    """

    lo: tuple[float, float]
    hi: tuple[float, float]
    lb_dp: float
    bounds: CellBounds
    dp: DPResult


# ---------------------------------------------------------------------------
# Bộ đánh giá
# ---------------------------------------------------------------------------


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


def _as_pair(values: Any) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)  # hình dạng và tính hữu hạn đã được kiểm tra
    return float(arr[0]), float(arr[1])


class Evaluator:
    """Bộ đánh giá có chứng nhận cho một bộ dữ liệu, một chuẩn và một lưới.

    ``sigma`` và ``p`` phải là mảng số nguyên. Dữ liệu được sao chép và khóa ghi. Bộ đánh giá không
    giữ trạng thái giữa các lần gọi.
    """

    def __init__(self, a: Any, sigma: Any, v: Any, p: Any, q: Any, norm: str, grid: Grid) -> None:
        if norm not in _rd.NORMS:
            raise ValueError(f"norm phải là 'l1' hoặc 'l2', nhận {norm!r}")
        if not isinstance(grid, Grid):
            raise TypeError(f"grid phải là rounding.Grid, nhận {type(grid).__name__}")

        a_arr = np.array(a, dtype=np.float64)
        if a_arr.ndim != 2 or a_arr.shape[1] != 2 or a_arr.shape[0] == 0:
            raise ValueError(f"a phải có hình dạng (n, 2) với n >= 1, nhận {a_arr.shape}")
        if not np.all(np.isfinite(a_arr)):
            raise ValueError("a phải hữu hạn")
        n = a_arr.shape[0]

        sigma_arr = self._integer_vector(sigma, n, "sigma", minimum=0)
        p_arr = self._integer_vector(p, n, "p", minimum=1)
        v_arr = np.array(v, dtype=np.float64)
        if v_arr.shape != (n,) or not np.all(np.isfinite(v_arr)) or not np.all(v_arr > 0.0):
            raise ValueError(f"v phải có hình dạng ({n},), hữu hạn và dương")
        q_arr = np.array(q, dtype=np.float64)
        if q_arr.shape != (n,) or not np.all(np.isfinite(q_arr)) or not np.all((q_arr > 0.0) & (q_arr <= 1.0)):
            raise ValueError(f"q phải có hình dạng ({n},) và thuộc (0, 1]")

        m_int = 1 << grid.e
        if int(p_arr.max()) * m_int > _rd.MAX_EXACT_INTEGER:
            raise ValueError("p_i M vượt 2^53")

        self._a = _readonly(a_arr)
        self._sigma = _readonly(sigma_arr)
        self._v = _readonly(v_arr)
        self._p = _readonly(p_arr)
        self._q = _readonly(q_arr)
        self._pM = _readonly(p_arr * m_int)  # p_i M nguyên, chính xác (<= 2^53)
        self._norm = norm
        self._grid = grid

    @staticmethod
    def _integer_vector(values: Any, n: int, name: str, *, minimum: int) -> np.ndarray:
        arr = np.array(values)
        if arr.shape != (n,):
            raise ValueError(f"{name} phải có hình dạng ({n},), nhận {arr.shape}")
        if arr.dtype.kind not in "iu":
            raise TypeError(f"{name} phải là mảng số nguyên (Q0), nhận kiểu {arr.dtype}")
        if np.any(arr < minimum) or np.any(arr > _rd.MAX_EXACT_INTEGER):
            raise ValueError(f"{name} phải thuộc [{minimum}, 2^53]")
        return arr.astype(np.int64)

    @classmethod
    def from_instance(cls, instance: Any, norm: str, grid: Grid) -> "Evaluator":
        """Bộ đánh giá cho một ``data.Instance`` (hai chuẩn dùng chung một bộ dữ liệu)."""
        return cls(instance.a, instance.sigma, instance.v, instance.p, instance.q, norm, grid)

    @property
    def n(self) -> int:
        return int(self._a.shape[0])

    @property
    def norm(self) -> str:
        return self._norm

    @property
    def grid(self) -> Grid:
        return self._grid

    @property
    def a(self) -> np.ndarray:
        return self._a

    @property
    def sigma(self) -> np.ndarray:
        return self._sigma

    @property
    def v(self) -> np.ndarray:
        return self._v

    @property
    def p(self) -> np.ndarray:
        return self._p

    @property
    def q(self) -> np.ndarray:
        return self._q

    @property
    def pM(self) -> np.ndarray:
        """``p_i M`` (int64, chỉ đọc) đưa vào DP."""
        return self._pM

    def at_point(self, x: Any) -> PointEvaluation:
        """Một lần gọi DP tại vị trí ``x``: cặp cận an toàn, ``D(x)`` và khoảng chứa ``G(x)``."""
        bounds = _rd.point_grid_bounds(self._a, self._sigma, self._v, x, self._norm, self._grid)
        for arr in (bounds.r_minus, bounds.r_plus, bounds.k_plus):
            _readonly(arr)
        res = _dp.expected_makespan(bounds.k_plus, self._pM, self._q, self._grid.M)
        return PointEvaluation(
            x=_as_pair(x),
            v_down=res.v_down,
            v_up=res.v_up,
            shift_bound=bounds.shift_bound,
            g_lower=q5_lower(res.v_down, bounds.shift_bound),
            g_upper=res.v_up,
            bounds=bounds,
            dp=res,
        )

    def on_cell(self, lo: Any, hi: Any) -> CellEvaluation:
        """Một lần gọi DP trên ô ``[lo_1, hi_1] x [lo_2, hi_2]`` với ``k^-``: ``LB_DP(S) = V^↓``."""
        bounds = _rd.cell_grid_bounds(self._a, self._sigma, self._v, lo, hi, self._norm, self._grid)
        for arr in (bounds.r_min_minus, bounds.k_minus):
            _readonly(arr)
        res = _dp.expected_makespan(bounds.k_minus, self._pM, self._q, self._grid.M)
        return CellEvaluation(lo=_as_pair(lo), hi=_as_pair(hi), lb_dp=res.v_down, bounds=bounds, dp=res)
