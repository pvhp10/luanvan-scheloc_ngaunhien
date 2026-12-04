"""Làm tròn có hướng, bước lưới thời gian và cận của thời điểm sẵn sàng.

Với một phép toán số thực cho kết quả ``z``, ``rd_up(z)`` và ``rd_down(z)`` lùi một số máy về phía
trên hoặc phía dưới, nên bao được giá trị đúng. ``rd_down0`` chặn thêm tại 0 cho đại lượng không âm.
Áp dụng liên tiếp theo cùng một hướng cho các phép cộng, nhân số không âm và căn bậc hai, ta được
cận chắc chắn của giá trị thật.

Giá trị toán học của dữ liệu là giá trị lưu trong tệp: ``a_i``, ``v_i``, ``q_i`` là số thực dấu
phẩy động; ``sigma_i``, ``p_i`` là số nguyên.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "MAX_EXACT_INTEGER",
    "MAX_GRID_EXPONENT",
    "NORMS",
    "CellBounds",
    "Grid",
    "PointBounds",
    "RoundingInvariantError",
    "cell_grid_bounds",
    "grid_from_tolerance",
    "lower_indices",
    "lxl_lower",
    "point_grid_bounds",
    "rd_down",
    "rd_down0",
    "rd_up",
    "release_bounds_at_point",
    "release_lower_on_cell",
    "shift_bound",
    "tau_bounds",
    "tolerance",
    "upper_indices",
]

Norm = Literal["l1", "l2"]
NORMS: tuple[str, ...] = ("l1", "l2")

#: Số nguyên lớn nhất mà mọi số nguyên không âm nhỏ hơn hoặc bằng nó đều biểu
#: diễn chính xác trong double.
MAX_EXACT_INTEGER = 2**53

#: Số mũ lưới lớn nhất để M = 2^e còn là số double hữu hạn.
MAX_GRID_EXPONENT = 1023


class RoundingInvariantError(AssertionError):
    """Điều kiện số học cần thiết cho các cận bị vi phạm.

    Kế thừa ``AssertionError`` nhưng được ``raise`` tường minh, nên không bị tắt khi
    chạy ``python -O``.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RoundingInvariantError(message)


# ---------------------------------------------------------------------------
# Làm tròn có hướng cho một phép toán
# ---------------------------------------------------------------------------


def rd_up(z):
    """rd_↑: cận trên của kết quả đúng của một phép toán, với ``z = fl(·)``."""
    return np.nextafter(z, np.inf)


def rd_down(z):
    """rd_↓: cận dưới của kết quả đúng của một phép toán, với ``z = fl(·)``."""
    return np.nextafter(z, -np.inf)


def rd_down0(z):
    """rd^0_↓ = max{0, rd_↓(z)} cho đại lượng đã biết không âm; giữ NaN."""
    return np.maximum(np.nextafter(z, -np.inf), 0.0)


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _check_norm(norm: str) -> str:
    if norm not in NORMS:
        raise ValueError(f"norm phải là 'l1' hoặc 'l2', nhận {norm!r}")
    return norm


def _as_point(x, name: str) -> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"{name} phải có đúng 2 tọa độ, nhận hình dạng {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} phải hữu hạn")
    return float(arr[0]), float(arr[1])


def _as_integers(values, n: int, name: str, *, positive: bool) -> np.ndarray:
    """Mảng số nguyên (không âm hoặc dương) chuyển chính xác sang float64."""
    arr = np.asarray(values)
    if arr.shape != (n,):
        raise ValueError(f"{name} phải có hình dạng ({n},), nhận {arr.shape}")
    if arr.dtype.kind in "iu":
        as_float = arr.astype(np.float64)
    elif arr.dtype.kind == "f":
        as_float = arr.astype(np.float64)
        if not np.all(np.isfinite(as_float)) or not np.all(np.floor(as_float) == as_float):
            raise ValueError(f"{name} phải là số nguyên")
    else:
        raise ValueError(f"{name} phải là số nguyên, nhận kiểu {arr.dtype}")
    lower = 1 if positive else 0
    if np.any(arr < lower) or np.any(arr > MAX_EXACT_INTEGER):
        raise ValueError(f"{name} phải nằm trong [{lower}, 2^53]")
    return as_float


def _as_jobs(a, sigma, v) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_arr = np.asarray(a, dtype=np.float64)
    if a_arr.ndim != 2 or a_arr.shape[1] != 2 or a_arr.shape[0] == 0:
        raise ValueError(f"a phải có hình dạng (n, 2) với n >= 1, nhận {a_arr.shape}")
    if not np.all(np.isfinite(a_arr)):
        raise ValueError("a phải hữu hạn")
    n = a_arr.shape[0]
    sigma_f = _as_integers(sigma, n, "sigma", positive=False)
    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.shape != (n,):
        raise ValueError(f"v phải có hình dạng ({n},), nhận {v_arr.shape}")
    if not np.all(np.isfinite(v_arr)) or not np.all(v_arr > 0.0):
        raise ValueError("v phải hữu hạn và dương")
    return a_arr, sigma_f, v_arr


# ---------------------------------------------------------------------------
# Dung sai và bước lưới
# ---------------------------------------------------------------------------


def lxl_lower(q, p) -> float:
    """L_xl^↓: tổng ``sum_i q_i p_i`` làm tròn xuống từng bước.

    Kết quả không lớn hơn tổng đúng tính từ các giá trị đã lưu.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.ndim != 1 or q_arr.shape[0] == 0:
        raise ValueError(f"q phải là mảng một chiều khác rỗng, nhận {q_arr.shape}")
    if not np.all(np.isfinite(q_arr)) or not np.all((q_arr > 0.0) & (q_arr <= 1.0)):
        raise ValueError("q phải nằm trong (0, 1]")
    p_arr = _as_integers(p, q_arr.shape[0], "p", positive=True)
    acc = 0.0
    for qi, pi in zip(q_arr.tolist(), p_arr.tolist()):
        term = float(rd_down0(qi * pi))
        acc = float(rd_down0(acc + term))
    return acc


def tolerance(lxl_low: float, rel_denominator: int = 1000) -> float:
    """Dung sai ε := rd_↓(L_xl^↓ / rel_denominator), mặc định bằng một phần nghìn của ``L_xl``.

    Dùng một phép chia cho số nguyên (biểu diễn chính xác) thay vì nhân với ``1e-3``.
    """
    if isinstance(rel_denominator, bool):
        raise ValueError("rel_denominator phải là số nguyên dương")
    den = operator.index(rel_denominator)
    if not 1 <= den <= MAX_EXACT_INTEGER:
        raise ValueError("rel_denominator phải nằm trong [1, 2^53]")
    lxl = float(lxl_low)
    if not (math.isfinite(lxl) and lxl > 0.0):
        raise ValueError("lxl_low phải hữu hạn và dương")
    return float(rd_down0(lxl / float(den)))


@dataclass(frozen=True)
class Grid:
    """Lưới h = 2^-e, M = 2^e. Phép nhân, chia với M là chính xác."""

    e: int
    h: float
    M: float

    def __post_init__(self) -> None:
        e = operator.index(self.e)
        if not 0 <= e <= MAX_GRID_EXPONENT:
            raise ValueError(f"e phải nằm trong [0, {MAX_GRID_EXPONENT}], nhận {e}")
        if self.h != math.ldexp(1.0, -e) or self.M != math.ldexp(1.0, e):
            raise ValueError("h và M phải bằng đúng 2^-e và 2^e")

    @classmethod
    def from_exponent(cls, e: int) -> "Grid":
        e = operator.index(e)
        if not 0 <= e <= MAX_GRID_EXPONENT:
            raise ValueError(f"e phải nằm trong [0, {MAX_GRID_EXPONENT}], nhận {e}")
        return cls(e=e, h=math.ldexp(1.0, -e), M=math.ldexp(1.0, e))


def grid_from_tolerance(eps: float) -> Grid:
    """Bước lưới thời gian: ``h = 2^-e`` với ``e >= 0`` nhỏ nhất theo quy tắc ``4h <= ε``.

    ``e := max(0, ceil(log2(4/ε)))``, rồi kiểm tra trực tiếp ``4·2^-e <= ε``; nếu sai thì tăng ``e``
    thêm 1. Điều kiện ``e >= 0`` giữ ``M = 1/h`` nguyên dương để ``p_i M`` nguyên.
    """
    eps = float(eps)
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError("ε phải hữu hạn và dương")
    ratio = 4.0 / eps
    if not math.isfinite(ratio):
        raise ValueError("ε quá nhỏ: 4/ε tràn số")
    e = max(0, math.ceil(math.log2(ratio)))
    if not math.ldexp(4.0, -e) <= eps:
        e += 1
    _require(math.ldexp(4.0, -e) <= eps, f"Q0: 4·2^-e <= ε vẫn sai sau khi tăng e (e={e})")
    _require(e >= 0, f"Q0: e = {e} < 0")
    if e > MAX_GRID_EXPONENT:
        raise ValueError(f"ε = {eps!r} cho e = {e} > {MAX_GRID_EXPONENT}")
    return Grid.from_exponent(e)


# ---------------------------------------------------------------------------
# Cận thời điểm sẵn sàng
# ---------------------------------------------------------------------------


def tau_bounds(v) -> tuple[np.ndarray, np.ndarray]:
    """``(tau^-, tau^+) = (rd^0_↓(1/v), rd_↑(1/v))``."""
    v_arr = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(v_arr)) or not np.all(v_arr > 0.0):
        raise ValueError("v phải hữu hạn và dương")
    inv = 1.0 / v_arr
    return rd_down0(inv), rd_up(inv)


def _norm_down(d1: np.ndarray, d2: np.ndarray, norm: str) -> np.ndarray:
    """Cận dưới của chuẩn từ hai cận dưới không âm của hiệu tọa độ."""
    if norm == "l1":
        return rd_down0(d1 + d2)
    return rd_down0(np.sqrt(rd_down0(rd_down0(d1 * d1) + rd_down0(d2 * d2))))


def _norm_up(d1: np.ndarray, d2: np.ndarray, norm: str) -> np.ndarray:
    """Cận trên của chuẩn từ hai cận trên của hiệu tọa độ."""
    if norm == "l1":
        return rd_up(d1 + d2)
    return rd_up(np.sqrt(rd_up(rd_up(d1 * d1) + rd_up(d2 * d2))))


def _require_finite(name: str, values: np.ndarray) -> None:
    _require(bool(np.all(np.isfinite(values))), f"Q1: {name} không hữu hạn")


def release_bounds_at_point(a, sigma, v, x, norm: Norm) -> tuple[np.ndarray, np.ndarray]:
    """``(r^-, r^+)`` tại vị trí ``x`` với ``0 <= r^- <= r_i(x) <= r^+``.

    ``Delta^± = rd_±(max(a_ij, x_j) - min(a_ij, x_j))`` (số lớn trừ số nhỏ);
    l1: ``d^± = rd_±(Delta_1 + Delta_2)``; l2: ``d^± = rd_± sqrt(rd_±(rd_±(Delta_1^2)
    + rd_±(Delta_2^2)))``; ``r^± = rd_±(sigma + rd_±(tau^± d^±))``, với rd_- là
    rd^0_↓ ở mọi bước.
    """
    a_arr, sigma_f, v_arr = _as_jobs(a, sigma, v)
    x1, x2 = _as_point(x, "x")
    norm = _check_norm(norm)

    diff1 = np.maximum(a_arr[:, 0], x1) - np.minimum(a_arr[:, 0], x1)
    diff2 = np.maximum(a_arr[:, 1], x2) - np.minimum(a_arr[:, 1], x2)
    d_minus = _norm_down(rd_down0(diff1), rd_down0(diff2), norm)
    d_plus = _norm_up(rd_up(diff1), rd_up(diff2), norm)
    _require_finite("d^-", d_minus)
    _require_finite("d^+", d_plus)

    tau_minus, tau_plus = tau_bounds(v_arr)
    r_minus = rd_down0(sigma_f + rd_down0(tau_minus * d_minus))
    r_plus = rd_up(sigma_f + rd_up(tau_plus * d_plus))
    _require_finite("r^-", r_minus)
    _require_finite("r^+", r_plus)
    return r_minus, r_plus


def release_lower_on_cell(a, sigma, v, lo, hi, norm: Norm) -> np.ndarray:
    """``r^{min,-}(S) <= min_{x in S} r_i(x)`` trên ô ``S = [lo_1, hi_1] x [lo_2, hi_2]``.

    Khoảng cách theo từng tọa độ từ kho tới ô:
    ``delta^-_j = max{0, rd_↓(lo_j - a_ij), rd_↓(a_ij - hi_j)}``. Mọi bước sau đó làm tròn xuống.
    """
    a_arr, sigma_f, v_arr = _as_jobs(a, sigma, v)
    lo1, lo2 = _as_point(lo, "lo")
    hi1, hi2 = _as_point(hi, "hi")
    if not (lo1 <= hi1 and lo2 <= hi2):
        raise ValueError("ô phải có lo_j <= hi_j")
    norm = _check_norm(norm)

    delta1 = np.maximum(np.maximum(rd_down(lo1 - a_arr[:, 0]), rd_down(a_arr[:, 0] - hi1)), 0.0)
    delta2 = np.maximum(np.maximum(rd_down(lo2 - a_arr[:, 1]), rd_down(a_arr[:, 1] - hi2)), 0.0)
    d_minus = _norm_down(delta1, delta2, norm)
    _require_finite("d^-(S)", d_minus)

    tau_minus, _ = tau_bounds(v_arr)
    r_min_minus = rd_down0(sigma_f + rd_down0(tau_minus * d_minus))
    _require_finite("r^{min,-}(S)", r_min_minus)
    return r_min_minus


# ---------------------------------------------------------------------------
# Chỉ số lưới và cận độ dịch
# ---------------------------------------------------------------------------


def _scaled(r: np.ndarray, grid: Grid, name: str) -> np.ndarray:
    r_arr = np.asarray(r, dtype=np.float64)
    _require_finite(name, r_arr)
    _require(bool(np.all(r_arr >= 0.0)), f"Q1: {name} âm")
    scaled = r_arr * grid.M  # chính xác: M = 2^e với e >= 0
    _require(
        bool(np.all(scaled <= MAX_EXACT_INTEGER)),
        f"Q1: {name}·M vượt 2^53, chỉ số không còn chính xác trong double",
    )
    return scaled


def upper_indices(r_plus, grid: Grid) -> np.ndarray:
    """``k^+ = ceil(r^+ M)`` (int64), nên ``h k^+ >= r^+ >= r_i(x)``."""
    k_plus = np.ceil(_scaled(r_plus, grid, "r^+")).astype(np.int64)
    _require(bool(np.all(k_plus >= 0)), "Q1: k^+ âm")
    return k_plus


def lower_indices(r_min_minus, grid: Grid) -> np.ndarray:
    """``k^- = floor(r^{min,-} M) >= 0`` (int64), nên ``h k^- <= min_S r_i``."""
    k_minus = np.floor(_scaled(r_min_minus, grid, "r^{min,-}")).astype(np.int64)
    _require(bool(np.all(k_minus >= 0)), "Q1: k^- âm")
    return k_minus


def shift_bound(k_plus, r_minus, grid: Grid) -> float:
    """``D(x) = max_i rd_↑(h k_i^+ - r_i^-)``, cận của độ dịch: ``G_h(x) - G(x) <= D(x)``."""
    k_arr = np.asarray(k_plus, dtype=np.int64)
    r_arr = np.asarray(r_minus, dtype=np.float64)
    if k_arr.shape != r_arr.shape or k_arr.ndim != 1 or k_arr.shape[0] == 0:
        raise ValueError("k_plus và r_minus phải là hai mảng một chiều cùng độ dài, khác rỗng")
    _require(bool(np.all(k_arr >= 0)) and bool(np.all(k_arr <= MAX_EXACT_INTEGER)), "Q1: k^+ ngoài [0, 2^53]")
    _require_finite("r^-", r_arr)
    hk = k_arr.astype(np.float64) * grid.h  # chính xác: k <= 2^53, h = 2^-e
    shift = float(np.max(rd_up(hk - r_arr)))
    _require(math.isfinite(shift), "Q1: D(x) không hữu hạn")
    return shift


@dataclass(frozen=True)
class PointBounds:
    """Cận thời điểm sẵn sàng tại một vị trí: ``r^-``, ``r^+``, ``k^+`` và ``D(x)``."""

    r_minus: np.ndarray
    r_plus: np.ndarray
    k_plus: np.ndarray
    shift_bound: float


@dataclass(frozen=True)
class CellBounds:
    """Cận trên một ô: ``r^{min,-}(S)`` và ``k^-``."""

    r_min_minus: np.ndarray
    k_minus: np.ndarray


def point_grid_bounds(a, sigma, v, x, norm: Norm, grid: Grid) -> PointBounds:
    """Cận thời điểm sẵn sàng, chỉ số lưới ``k^+`` và ``D(x)`` tại ``x``."""
    r_minus, r_plus = release_bounds_at_point(a, sigma, v, x, norm)
    k_plus = upper_indices(r_plus, grid)
    return PointBounds(r_minus, r_plus, k_plus, shift_bound(k_plus, r_minus, grid))


def cell_grid_bounds(a, sigma, v, lo, hi, norm: Norm, grid: Grid) -> CellBounds:
    """Cận dưới thời điểm sẵn sàng và chỉ số lưới ``k^-`` trên ô ``[lo, hi]``."""
    r_min_minus = release_lower_on_cell(a, sigma, v, lo, hi, norm)
    return CellBounds(r_min_minus, lower_indices(r_min_minus, grid))
