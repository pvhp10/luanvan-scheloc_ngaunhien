"""Quy hoạch động trên lưới thời gian tính kỳ vọng makespan, kèm cận trên và cận dưới an toàn.

Các công việc được xét theo thứ tự thời điểm sẵn sàng tăng dần. ``f`` là phân phối xác suất của thời
điểm hoàn thành (tính theo chỉ số lưới). Công việc ``i`` xuất hiện với xác suất ``q_i``: thời điểm
``t`` chuyển thành ``max(t, k_i) + p_i M``; không xuất hiện thì giữ nguyên ``t``. Kỳ vọng makespan là
``sum_t t f(t) / M``, với ``M = 2^e`` là số điểm lưới trên một đơn vị thời gian.

Từ giá trị tính bằng số thực dấu phẩy động, mô-đun suy ra cặp cận ``(V_down, V_up)`` bao cả sai số
làm tròn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .rounding import rd_down, rd_up

__all__ = [
    "EPS_ABS",
    "UNDERFLOW_LIMIT",
    "UNIT_ROUNDOFF",
    "DPInvariantError",
    "DPResult",
    "cell_count",
    "completion_distribution",
    "expected_makespan",
    "op_count",
    "relative_error_bound",
    "safe_bounds",
]

UNIT_ROUNDOFF = 2.0**-53  # u
EPS_ABS = 2.0**-1000  # biên tuyệt đối cho tràn dưới
UNDERFLOW_LIMIT = 2**74  # điều kiện 3(n+1) N_ô^2 <= 2^74
_MAX_GRID_EXPONENT = 1023


class DPInvariantError(AssertionError):
    """Điều kiện số học cần thiết cho cận sai số bị vi phạm.

    Kế thừa ``AssertionError`` nhưng được ``raise`` tường minh, nên không bị tắt khi
    chạy ``python -O``.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DPInvariantError(message)


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _as_int_vector(values: Any, name: str, minimum: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"{name} phải là mảng một chiều khác rỗng, nhận hình dạng {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise TypeError(f"{name} phải là mảng số nguyên, nhận kiểu {arr.dtype}")
    if np.any(arr < minimum):
        raise ValueError(f"{name} phải >= {minimum}")
    if np.any(arr > np.iinfo(np.int64).max):
        raise ValueError(f"{name} vượt phạm vi int64")
    return arr.astype(np.int64)


def _as_probabilities(values: Any, n: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (n,):
        raise ValueError(f"q phải có hình dạng ({n},), nhận {arr.shape}")
    if arr.dtype.kind not in "fiu":
        raise TypeError(f"q phải là mảng số thực, nhận kiểu {arr.dtype}")
    q = arr.astype(np.float64)
    if not np.all(np.isfinite(q)) or not np.all((q > 0.0) & (q <= 1.0)):
        raise ValueError("q phải thuộc (0, 1]")
    return q


def _as_grid_factor(M: Any) -> float:
    if isinstance(M, (bool, np.bool_)):
        raise TypeError("M phải là lũy thừa của 2, không phải bool")
    value = float(M)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"M phải là lũy thừa của 2 và >= 1, nhận {M!r}")
    mantissa, exponent = math.frexp(value)
    if mantissa != 0.5 or not 0 <= exponent - 1 <= _MAX_GRID_EXPONENT:
        raise ValueError(f"M phải là lũy thừa của 2 (2^e, 0 <= e <= {_MAX_GRID_EXPONENT}), nhận {M!r}")
    return value


def _validate(k: Any, pM: Any, q: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_arr = _as_int_vector(k, "k", 0)
    p_arr = _as_int_vector(pM, "pM", 1)
    if p_arr.shape != k_arr.shape:
        raise ValueError(f"pM phải có hình dạng {k_arr.shape}, nhận {p_arr.shape}")
    return k_arr, p_arr, _as_probabilities(q, k_arr.shape[0])


# ---------------------------------------------------------------------------
# Số ô, số phép toán, biên sai số
# ---------------------------------------------------------------------------


def cell_count(k: Any, pM: Any) -> int:
    """``N_ô = max_i k_i + sum_i p_i M + 1`` (số nguyên Python, không tràn)."""
    k_arr = _as_int_vector(k, "k", 0)
    p_arr = _as_int_vector(pM, "pM", 1)
    return int(k_arr.max()) + sum(int(x) for x in p_arr) + 1


def op_count(n: int, n_cells: int) -> int:
    """``m_op = (n + 1) N_ô + 3n + 2``."""
    return (n + 1) * n_cells + 3 * n + 2


def relative_error_bound(m_op: int) -> float:
    """``mu = rd_↑(m_op u / rd_↓(1 - m_op u)) >= gamma_{m_op}``.

    ``m_op u`` chính xác (``m_op < 2^53`` và nhân với lũy thừa của 2).
    """
    _require(1 <= m_op < 2**53, f"Q2: m_op = {m_op} ngoài [1, 2^53)")
    m_u = math.ldexp(float(m_op), -53)
    denom = float(rd_down(1.0 - m_u))
    _require(denom > 0.0, "Q2: 1 - m_op u không dương")
    return float(rd_up(m_u / denom))


def safe_bounds(v_tilde: float, mu: float) -> tuple[float, float]:
    """Cặp cận an toàn ``(V_down, V_up)`` của giá trị lưới ``V``.

    ``V_up = rd_↑(rd_↑(Ṽ + eps_abs) / rd_↓(1 - mu))``,
    ``V_down = max{0, rd_↓(rd_↓(Ṽ - eps_abs) / rd_↑(1 + mu))}``.
    """
    v_tilde = float(v_tilde)
    mu = float(mu)
    _require(math.isfinite(v_tilde) and v_tilde >= 0.0, "Q3: Ṽ phải hữu hạn và không âm")
    _require(math.isfinite(mu) and 0.0 <= mu < 1.0, "Q3: mu phải thuộc [0, 1)")
    v_up = float(rd_up(float(rd_up(v_tilde + EPS_ABS)) / float(rd_down(1.0 - mu))))
    lower = float(rd_down(float(rd_down(v_tilde - EPS_ABS)) / float(rd_up(1.0 + mu))))
    v_down = lower if lower > 0.0 else 0.0
    _require(math.isfinite(v_up), "Q3: V_up không hữu hạn")
    return v_down, v_up


# ---------------------------------------------------------------------------
# Truy hồi DP
# ---------------------------------------------------------------------------


def _check_underflow_condition(n: int, n_cells: int) -> None:
    _require(
        3 * (n + 1) * n_cells * n_cells <= UNDERFLOW_LIMIT,
        f"Q2: 3(n+1)N_ô^2 > 2^74 (n = {n}, N_ô = {n_cells}); biên tuyệt đối eps_abs không còn đúng",
    )


def _distribution(k: np.ndarray, p: np.ndarray, q: np.ndarray, n_cells: int) -> np.ndarray:
    f = np.zeros(n_cells, dtype=np.float64)
    f[0] = 1.0  # chưa có công việc nào: thời điểm hoàn thành 0
    for i in np.argsort(k, kind="stable"):  # thứ tự ERD theo chỉ số lưới
        ki, pi, qi = int(k[i]), int(p[i]), float(q[i])
        # Theo thứ tự ERD, giá đỡ hiện tại nằm trong [0, N_ô - 1 - p_i M]: không ô nào dịch ra ngoài mảng.
        _require(not np.any(f[n_cells - pi:]), "Q2: phần xác suất dịch ra ngoài mảng N_ô")
        qc = 1.0 - qi  # một phép trừ
        new = qc * f  # phần (1 - q_i) f
        collapsed = f[: ki + 1].sum()  # tổng tối đa N_ô số hạng
        new[ki + pi] += qi * collapsed  # khối dồn về ô k_i + p_i M
        new[ki + 1 + pi:] += qi * f[ki + 1: n_cells - pi]  # phần dịch q_i f
        f = new
    return f


def completion_distribution(k: Any, pM: Any, q: Any) -> np.ndarray:
    """Phân phối chỉ số thời điểm hoàn thành (độ dài ``N_ô``) sau khi xét mọi công việc."""
    k_arr, p_arr, q_arr = _validate(k, pM, q)
    n_cells = cell_count(k_arr, p_arr)
    _check_underflow_condition(k_arr.shape[0], n_cells)
    return _distribution(k_arr, p_arr, q_arr, n_cells)


@dataclass(frozen=True)
class DPResult:
    """Kết quả một lần gọi DP: ``Ṽ``, cặp cận an toàn, ``mu``, ``N_ô`` và ``m_op``."""

    v_tilde: float
    v_down: float
    v_up: float
    mu: float
    n_cells: int
    m_op: int


def expected_makespan(k: Any, pM: Any, q: Any, M: Any) -> DPResult:
    """Một lần gọi quy hoạch động và cặp cận an toàn."""
    k_arr, p_arr, q_arr = _validate(k, pM, q)
    m_factor = _as_grid_factor(M)
    n = k_arr.shape[0]
    n_cells = cell_count(k_arr, p_arr)
    _check_underflow_condition(n, n_cells)
    _require(n_cells <= 2**53, "Q2: N_ô vượt 2^53, chỉ số không còn chính xác trong double")
    m_op = op_count(n, n_cells)
    mu = relative_error_bound(m_op)

    f = _distribution(k_arr, p_arr, q_arr, n_cells)
    t = np.arange(n_cells, dtype=np.float64)  # chính xác vì N_ô <= 2^53
    expectation = float(np.sum(t * f))
    v_tilde = expectation / m_factor
    _require(math.isfinite(v_tilde) and v_tilde >= 0.0, "Q2: Ṽ không hữu hạn hoặc âm")
    _require(v_tilde * m_factor == expectation, "Q2: phép chia cho M không chính xác")
    v_down, v_up = safe_bounds(v_tilde, mu)
    return DPResult(v_tilde, v_down, v_up, mu, n_cells, m_op)
