"""Thuật toán BSSS (Big Square Small Square) tìm vị trí đặt máy, có khoảng chứng nhận.

Miền tìm kiếm là hình vuông phủ hộp bao các kho, được chia liên tiếp thành bốn ô con. Mỗi ô
được đánh giá cận trên (tại tâm ô) và cận dưới (trên cả ô) bằng quy hoạch động; ô có cận dưới
không nhỏ hơn cận trên tốt nhất thì bị loại. Thuật toán dừng khi khoảng cách giữa hai cận không
vượt quá dung sai hoặc khi hết thời gian.

Chế độ ``"bao_loi"`` bỏ thêm các ô không giao bao lồi H của các kho: giá trị nhỏ nhất đạt được
trên H, nên việc bỏ này không làm mất nghiệm tối ưu.
"""

from __future__ import annotations

import heapq
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable

from .config import MILESTONE_CALLS
from .evaluator import CellEvaluation, Evaluator, PointEvaluation
from .rounding import rd_up

__all__ = [
    "DEFAULT_TIME_LIMIT",
    "MAX_DEPTH",
    "MILESTONE_CALLS",
    "MIN_ROOT_SIDE",
    "MODES",
    "MODE_BAO_LOI",
    "MODE_GOC",
    "STATUS_NOT_REACHED",
    "STATUS_TIMEOUT",
    "STATUS_TOLERANCE",
    "BSSSInvariantError",
    "BSSSLogRow",
    "BSSSResult",
    "HullCut",
    "HullPruneRow",
    "ReportPair",
    "RootSquare",
    "cell_center",
    "child_cells",
    "clip_to_box",
    "convex_hull_exact",
    "root_square",
    "run_bsss",
    "search_box",
    "sufficient_side",
]

STATUS_TOLERANCE = "dat_dung_sai"
STATUS_TIMEOUT = "het_gio"
#: Chỉ xảy ra khi h_0 = 0 mà khoảng chứa G(b) rộng hơn eps (thực tế không gặp vì h <= eps/4).
STATUS_NOT_REACHED = "khong_dat_dung_sai"

DEFAULT_TIME_LIMIT = 3600.0  # giây
#: Độ sâu lớn nhất để chỉ số i < 2^52 đổi sang double chính xác.
MAX_DEPTH = 52
#: Cạnh dương nhỏ nhất của ``S_0``: ``2^(MAX_DEPTH - 1022) = 2^-970``. Khi ``h0 >= MIN_ROOT_SIDE``,
#: ``w_d = h0 · 2^-d >= 2^-1022`` là số double chuẩn với mọi ``d <= MAX_DEPTH`` nên ``ldexp`` chính xác.
MIN_ROOT_SIDE = math.ldexp(sys.float_info.min, MAX_DEPTH)
#: ``u = 2^-53``: cận sai số tương đối của một phép làm tròn gần nhất trong vùng số chuẩn.
_UNIT_ROUNDOFF = math.ldexp(1.0, -53)

Point = tuple[float, float]
Cell = tuple[int, int, int]


class BSSSInvariantError(AssertionError):
    """Điều kiện bất biến của BSSS bị vi phạm (raise tường minh, không tắt bởi ``python -O``)."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BSSSInvariantError(message)


# ---------------------------------------------------------------------------
# Hình học: hộp B, hình vuông gốc, ô, tâm, chặn về B
# ---------------------------------------------------------------------------


def search_box(a) -> tuple[Point, Point]:
    """``(alpha, beta)`` với ``alpha_j = min_i a_ij``, ``beta_j = max_i a_ij`` (chính xác)."""
    rows = [(float(r[0]), float(r[1])) for r in a]
    if not rows:
        raise ValueError("cần ít nhất một kho")
    alpha = (min(r[0] for r in rows), min(r[1] for r in rows))
    beta = (max(r[0] for r in rows), max(r[1] for r in rows))
    if not all(math.isfinite(t) for t in alpha + beta):
        raise ValueError("tọa độ kho phải hữu hạn")
    return alpha, beta


@dataclass(frozen=True)
class RootSquare:
    """Hình vuông gốc ``S_0``: tâm ``b``, cạnh ``h0``, góc dưới trái ``corner``."""

    b: Point
    h0: float
    corner: Point

    def __post_init__(self) -> None:
        _require(self.h0 == 0.0 or MIN_ROOT_SIDE <= self.h0 < math.inf,
                 f"cạnh h0 = {self.h0!r} phải bằng 0 hoặc thuộc [MIN_ROOT_SIDE, inf)")

    def width(self, d: int) -> float:
        """``w_d = h0 · 2^-d``, kiểm tra chính xác (``w_d · 2^d = h0``)."""
        w = math.ldexp(self.h0, -d)
        _require(math.ldexp(w, d) == self.h0, f"w_{d} = h0 · 2^-{d} không chính xác")
        return w

    def cell(self, d: int, i1: int, i2: int) -> tuple[Point, Point]:
        """Biên ``(lo, hi)`` của ô ``(d, i1, i2)``: ``lo_j = fl(l_j + fl(i_j w_d))``, ``hi_j = fl(l_j + fl((i_j+1) w_d))``."""
        _require(0 <= d <= MAX_DEPTH, f"độ sâu {d} ngoài [0, {MAX_DEPTH}]")
        _require(0 <= i1 < 1 << d and 0 <= i2 < 1 << d, f"chỉ số ô ({i1}, {i2}) ngoài [0, 2^{d})")
        w = self.width(d)
        lo = (self.corner[0] + i1 * w, self.corner[1] + i2 * w)
        hi = (self.corner[0] + (i1 + 1) * w, self.corner[1] + (i2 + 1) * w)
        return lo, hi


def _corner(b: Point, h0: float) -> Point:
    """``l_j = fl(b_j - h0/2)``."""
    return (b[0] - h0 / 2, b[1] - h0 / 2)


def _covers(alpha: Point, beta: Point, corner: Point, h0: float) -> bool:
    """Kiểm tra bằng máy hình vuông phủ hộp bao: ``l_j <= alpha_j`` và ``fl(l_j + h0) >= beta_j``."""
    return all(corner[j] <= alpha[j] and corner[j] + h0 >= beta[j] for j in (0, 1))


def sufficient_side(alpha: Point, beta: Point, b: Point) -> float:
    """Cạnh đủ lớn để hình vuông tâm ``b`` (đã tính) phủ hộp bao ``B``, kể cả khi có sai số làm tròn.

    Với ``u = 2^-53``, điều kiện đủ là ``h >= 2(b_j - alpha_j)`` và
    ``h >= 2(beta_j - b_j + u|b_j|) / (1 - u)`` với mọi ``j``. Hàm trả về cận trên (làm tròn lên
    từng bước) của hai vế phải này.
    """
    side = 0.0
    for j in (0, 1):
        left = float(rd_up(b[j] - alpha[j]))  # >= b_j - alpha_j
        slack = float(rd_up(abs(b[j]) * _UNIT_ROUNDOFF))  # >= u|b_j|
        right = float(rd_up(float(rd_up(float(rd_up(beta[j] - b[j])) + slack)) / (1.0 - _UNIT_ROUNDOFF)))
        side = max(side, 2.0 * left, 2.0 * right)
    return side


def root_square(alpha: Point, beta: Point) -> RootSquare:
    """Hình vuông gốc phủ ``B``: giữ cạnh ban đầu nếu đủ, nếu không dùng ``sufficient_side``."""
    alpha = (float(alpha[0]), float(alpha[1]))
    beta = (float(beta[0]), float(beta[1]))
    if not all(math.isfinite(t) for t in alpha + beta) or not (alpha[0] <= beta[0] and alpha[1] <= beta[1]):
        raise ValueError("cần alpha_j <= beta_j hữu hạn")
    b = ((alpha[0] + beta[0]) / 2, (alpha[1] + beta[1]) / 2)
    h_init = max(beta[0] - alpha[0], beta[1] - alpha[1])
    if not all(math.isfinite(t) for t in b + (h_init,)):
        raise ValueError("hộp B quá lớn: tâm hoặc cạnh tràn số")
    if h_init == 0.0:  # mọi kho trùng nhau: B = {b}
        return RootSquare(b=b, h0=0.0, corner=b)
    h0 = max(h_init, MIN_ROOT_SIDE)  # chia ô chính xác tới MAX_DEPTH
    if not _covers(alpha, beta, _corner(b, h0), h0):
        h0 = max(h0, sufficient_side(alpha, beta, b))
    corner = _corner(b, h0)
    if not (math.isfinite(h0) and all(math.isfinite(c) and math.isfinite(c + h0) for c in corner)):
        raise ValueError("hộp B quá lớn: hình vuông gốc tràn số")
    _require(_covers(alpha, beta, corner, h0), "S_0 không phủ B dù cạnh thỏa bổ đề cạnh đủ lớn")
    return RootSquare(b=b, h0=h0, corner=corner)


def cell_center(lo: Point, hi: Point) -> Point:
    """``c = fl(fl(lo + hi) / 2)``, luôn thuộc ``[lo, hi]``."""
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)


def child_cells(d: int, i1: int, i2: int) -> tuple[Cell, Cell, Cell, Cell]:
    """Bốn ô con theo thứ tự cố định."""
    return (
        (d + 1, 2 * i1, 2 * i2),
        (d + 1, 2 * i1, 2 * i2 + 1),
        (d + 1, 2 * i1 + 1, 2 * i2),
        (d + 1, 2 * i1 + 1, 2 * i2 + 1),
    )


def clip_to_box(x: Point, alpha: Point, beta: Point) -> Point:
    """``clip_B(x)``: ``min{beta_j, max{alpha_j, x_j}}`` (chính xác)."""
    return (min(beta[0], max(alpha[0], float(x[0]))), min(beta[1], max(alpha[1], float(x[1]))))


# ---------------------------------------------------------------------------
# Chế độ bao lồi: bao lồi chính xác H của các kho và phép thử ô rời H
# ---------------------------------------------------------------------------

MODE_GOC = "goc"
MODE_BAO_LOI = "bao_loi"
MODES: tuple[str, ...] = (MODE_GOC, MODE_BAO_LOI)

ExactPoint = tuple[Fraction, Fraction]

#: Ngưỡng tương đối của bộ lọc float, ``2^-40``, lớn hơn nhiều cận ``(3u + 16u^2)`` của phép tính định hướng.
_FILTER_REL = math.ldexp(1.0, -40)
#: Ngưỡng tuyệt đối của bộ lọc float, phủ sai số khi tích tràn dưới (mỗi phép làm tròn lệch < ``2^-1074``).
_FILTER_ABS = math.ldexp(1.0, -1000)


def _cross(o: ExactPoint, a: ExactPoint, b: ExactPoint) -> Fraction:
    """``cross(a - o, b - o)`` tính chính xác."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_exact(points: Iterable) -> tuple[ExactPoint, ...]:
    """Bao lồi chính xác của các điểm (monotone chain của Andrew), bằng ``Fraction`` trên đúng các số
    double đã cho.

    Trả về các đỉnh theo thứ tự ngược chiều kim đồng hồ, bắt đầu từ đỉnh nhỏ nhất theo thứ tự từ điển
    ``(x, y)``; bỏ điểm trùng và điểm nằm trên cạnh (thẳng hàng), nên ba đỉnh liên tiếp luôn quay trái
    chặt. Ít hơn 3 điểm phân biệt, hoặc mọi điểm thẳng hàng, cho 1 hoặc 2 đỉnh (``H`` suy biến).
    """
    pts = sorted({(Fraction(float(p[0])), Fraction(float(p[1]))) for p in points})
    if len(pts) <= 2:
        return tuple(pts)

    def chain(seq: list[ExactPoint]) -> list[ExactPoint]:
        out: list[ExactPoint] = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= 0:  # bỏ cả điểm thẳng hàng
                out.pop()
            out.append(p)
        return out

    lower, upper = chain(pts), chain(pts[::-1])
    return tuple(lower[:-1] + upper[:-1])


class HullCut:
    """Bao lồi ``H`` (ít nhất 3 đỉnh, ngược chiều kim đồng hồ) và phép thử ô ``S`` không giao ``H``.

    Phép thử dùng định lý trục tách: ``S`` nằm ngoài hộp bao của ``H``, hoặc cả bốn góc của ``S``
    nằm hẳn về phía ngoài của một cạnh của ``H``. :meth:`disjoint` trước hết dùng bộ lọc số thực
    :meth:`maybe_disjoint` (ngưỡng rộng hơn sai số làm tròn), rồi mới quyết định bằng phép tính chính
    xác :meth:`disjoint_exact` (``Fraction``). ``n_tested`` và ``n_exact`` đếm số lần thử.
    """

    def __init__(self, vertices: Iterable[tuple]) -> None:
        verts = tuple((Fraction(v[0]), Fraction(v[1])) for v in vertices)
        m = len(verts)
        _require(m >= 3, f"H cần ít nhất 3 đỉnh, nhận {m}")
        _require(all(Fraction(float(t)) == t for v in verts for t in v), "đỉnh của H phải là số double")
        _require(all(_cross(verts[i], verts[(i + 1) % m], verts[(i + 2) % m]) > 0 for i in range(m)),
                 "đỉnh của H phải lồi chặt, theo thứ tự ngược chiều kim đồng hồ")
        self.vertices = verts
        self.edges: tuple[tuple[ExactPoint, ExactPoint], ...] = tuple((verts[i], verts[(i + 1) % m]) for i in range(m))
        self.box_lo_exact = (min(v[0] for v in verts), min(v[1] for v in verts))
        self.box_hi_exact = (max(v[0] for v in verts), max(v[1] for v in verts))
        # Hộp bao của H là các số double nên so sánh float ở bộ lọc là chính xác.
        self.box_lo = (float(self.box_lo_exact[0]), float(self.box_lo_exact[1]))
        self.box_hi = (float(self.box_hi_exact[0]), float(self.box_hi_exact[1]))
        self._edges_float = tuple((float(p[0]), float(p[1]), float(q[0]) - float(p[0]), float(q[1]) - float(p[1]))
                                  for p, q in self.edges)
        self.n_tested = 0
        self.n_exact = 0

    @property
    def vertices_float(self) -> tuple[Point, ...]:
        return tuple((float(x), float(y)) for x, y in self.vertices)

    def maybe_disjoint(self, lo: Point, hi: Point) -> bool:
        """Bộ lọc float: ``False`` chỉ khi chắc chắn ``S`` không rời ``H`` theo cả (a) và (b)."""
        if hi[0] < self.box_lo[0] or lo[0] > self.box_hi[0] or hi[1] < self.box_lo[1] or lo[1] > self.box_hi[1]:
            return True
        corners = ((lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1]))
        for px, py, ex, ey in self._edges_float:
            for cx, cy in corners:
                t1 = ex * (cy - py)
                t2 = ey * (cx - px)
                if t1 - t2 >= _FILTER_REL * (abs(t1) + abs(t2)) + _FILTER_ABS:
                    break  # góc này chắc chắn thỏa cross >= 0: cạnh này không tách (NaN: coi là "có thể")
            else:
                return True
        return False

    def disjoint_exact(self, lo: Point, hi: Point) -> bool:
        """Phép thử trục tách (a), (b) bằng ``Fraction`` trên đúng các biên đã lưu."""
        lo_q = (Fraction(float(lo[0])), Fraction(float(lo[1])))
        hi_q = (Fraction(float(hi[0])), Fraction(float(hi[1])))
        blo, bhi = self.box_lo_exact, self.box_hi_exact
        if hi_q[0] < blo[0] or lo_q[0] > bhi[0] or hi_q[1] < blo[1] or lo_q[1] > bhi[1]:
            return True
        corners = ((lo_q[0], lo_q[1]), (hi_q[0], lo_q[1]), (lo_q[0], hi_q[1]), (hi_q[0], hi_q[1]))
        return any(all(_cross(p, q, c) < 0 for c in corners) for p, q in self.edges)

    def disjoint(self, lo: Point, hi: Point) -> bool:
        """``True`` khi và chỉ khi đã chứng minh được ``S ∩ H = ∅`` bằng phép thử chính xác."""
        self.n_tested += 1
        if not self.maybe_disjoint(lo, hi):
            return False
        self.n_exact += 1
        return self.disjoint_exact(lo, hi)


# ---------------------------------------------------------------------------
# Kết quả và nhật ký
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BSSSLogRow:
    """Trạng thái ghi ngay sau một lần gọi DP.

    ``kind``: ``"center"`` (cận trên tại tâm ô ``cell``), ``"cell"`` (cận dưới trên ô ``cell``)
    hoặc ``"final"`` (lần gọi tại ``x_c``, hoặc tại ``b`` khi ``h_0 = 0``).
    ``v_down``, ``v_up``: cặp cận an toàn của lần gọi; ``shift_bound``: ``D(x)`` với lần gọi tại
    vị trí. ``u``, ``x_star``: giá trị tốt nhất ``V^↑`` và vị trí tương ứng (hàng ``"final"``
    ghi cặp ``(x_c, U_A)``). ``lb_glob``: ``None`` khi chưa có cận dưới nào (lần gọi đầu).
    """

    n_calls: int
    elapsed: float
    kind: str
    cell: Cell | None
    v_down: float
    v_up: float
    shift_bound: float | None
    u: float
    x_star: Point
    lb_glob: float | None
    queue_size: int


@dataclass(frozen=True, slots=True)
class HullPruneRow:
    """Một ô con bị bỏ theo ``H`` (chế độ ``bao_loi``), ghi ngay khi bỏ; ô này không có lần gọi DP nào.

    ``n_calls``: số lần gọi DP đã thực hiện tới lúc bỏ. ``n_hull_pruned``: số ô đã bỏ theo ``H``, tính cả
    ô này. ``last_child``: ô là ô con thứ tư nên cận ô cha được giải phóng ngay sau khi bỏ. ``lb_glob``,
    ``queue_size``: trạng thái sau bước này (sau khi giải phóng nếu ``last_child``).
    """

    n_calls: int
    cell: Cell
    n_hull_pruned: int
    last_child: bool
    lb_glob: float
    queue_size: int


@dataclass(frozen=True)
class ReportPair:
    """Cặp báo cáo ``(x_hat, U_A)`` tại mốc và khoảng ``[g_lower, g_upper]`` chứa ``G(x_hat)``.

    ``source``: ``"x_c"`` (lần gọi tại ``x_c`` hoàn tất trong mốc) hoặc ``"x_star"``.
    ``n_calls``, ``elapsed``: tại mốc, hoặc lúc dừng nếu sớm hơn.
    """

    x: Point
    u: float
    g_lower: float
    g_upper: float
    lb_glob: float
    n_calls: int
    elapsed: float
    source: str


@dataclass(frozen=True, eq=False)
class BSSSResult:
    """Kết quả một lượt BSSS.

    Khoảng chứng nhận là ``[lb_glob, u_final]``, với ``u_final = U_A = min{u, V^↑(x_c)}``.
    ``x_star``, ``u``: điểm và giá trị tốt nhất trước lần gọi tại ``x_c`` (điểm tốt nhất sau khi
    chặn về hộp bao). ``report``: cặp báo cáo tại mốc. ``n_calls`` gồm cả lần gọi tại ``x_c``.
    ``n_branched``: số ô đã lấy khỏi hàng đợi để chia, gồm cả lượt chia dở khi dừng giữa chừng.

    Chế độ ``bao_loi``: ``n_hull_pruned`` số ô con bị bỏ vì không giao ``H``; ``n_hull_tested`` số ô
    con đã thử; ``n_hull_exact`` số lần phải chạy phép thử ``Fraction``; ``hull_vertices`` các đỉnh
    của ``H``; ``hull_warning`` khác ``None`` khi ``H`` suy biến và việc cắt theo ``H`` bị tắt;
    ``hull_log`` các dòng :class:`HullPruneRow`.
    """

    status: str
    eps: float
    alpha: Point
    beta: Point
    root: RootSquare
    x_star: Point
    u: float
    x_c: Point
    u_final: float
    lb_glob: float
    best_eval: PointEvaluation
    final_eval: PointEvaluation
    n_calls: int
    n_branched: int
    max_queue: int
    max_depth: int
    elapsed: float
    log: tuple[BSSSLogRow, ...]
    report: ReportPair
    mode: str = MODE_GOC
    n_hull_pruned: int = 0
    n_hull_tested: int = 0
    n_hull_exact: int = 0
    hull_vertices: tuple[Point, ...] | None = None
    hull_warning: str | None = None
    hull_log: tuple[HullPruneRow, ...] = ()

    @property
    def gap(self) -> float:
        """``rd_↑(U_A - LB_glob)``."""
        return float(rd_up(self.u_final - self.lb_glob))


# ---------------------------------------------------------------------------
# Lượt chạy
# ---------------------------------------------------------------------------


class _Run:
    def __init__(self, evaluator: Evaluator, eps: float, time_limit: float, milestone_calls: int,
                 clock: Callable[[], float], mode: str = MODE_GOC) -> None:
        self.ev = evaluator
        self.eps = eps
        self.time_limit = time_limit
        self.milestone_calls = milestone_calls
        self.clock = clock
        self.t0 = clock()
        self.alpha, self.beta = search_box(evaluator.a)
        self.root = root_square(self.alpha, self.beta)

        self.mode = mode
        self.hull: HullCut | None = None
        self.hull_vertices: tuple[Point, ...] | None = None
        self.hull_warning: str | None = None
        self.n_hull_pruned = 0
        self.hull_log: list[HullPruneRow] = []
        if mode == MODE_BAO_LOI:
            vertices = convex_hull_exact(evaluator.a)
            self.hull_vertices = tuple((float(x), float(y)) for x, y in vertices)
            if len(vertices) < 3:
                self.hull_warning = (f"H suy biến ({len(vertices)} đỉnh: mọi kho thẳng hàng hoặc trùng nhau); "
                                     "tắt cắt theo H, lượt chạy như chế độ goc")
            else:
                self.hull = HullCut(vertices)

        self.n_calls = 0
        self.elapsed = 0.0
        self.u = math.inf
        self.x_star: Point | None = None
        self.best: PointEvaluation | None = None
        self.queue: list[tuple[float, int, Cell]] = []
        self.seq = 0
        self.root_pending = True  # khởi tạo chưa xong: chưa có cận dưới nào
        self.parent_lb: float | None = None
        self.n_branched = 0
        self.max_queue = 0
        self.max_depth = 0
        self.log: list[BSSSLogRow] = []
        self.snapshot: ReportPair | None = None

    # -- cận dưới toàn cục -------------------------------------------------

    def lb_glob(self) -> float | None:
        if self.root_pending:
            return None
        values = [self.u]
        if self.parent_lb is not None:
            values.append(self.parent_lb)  # giữ ô cha cho tới khi xử lý xong bốn ô con
        if self.queue:
            values.append(self.queue[0][0])
        return min(values)

    def tolerance_reached(self) -> bool:
        lb = self.lb_glob()
        _require(lb is not None and lb <= self.u, "LB_glob phải có và không lớn hơn U")
        return float(rd_up(self.u - lb)) <= self.eps

    def timed_out(self) -> bool:
        return self.elapsed >= self.time_limit

    def stop_status(self) -> str | None:
        """Kiểm tra sau mỗi lần gọi DP đã có cận dưới: dung sai trước, rồi hết giờ."""
        if self.tolerance_reached():
            return STATUS_TOLERANCE
        if self.timed_out():
            return STATUS_TIMEOUT
        return None

    # -- ghi nhật ký -------------------------------------------------------

    def record(self, kind: str, cell: Cell | None, v_down: float, v_up: float, shift: float | None,
               u: float, x: Point, lb_glob: float | None) -> None:
        self.n_calls += 1
        self.elapsed = self.clock() - self.t0
        self.log.append(BSSSLogRow(self.n_calls, self.elapsed, kind, cell, v_down, v_up, shift, u, x,
                                   lb_glob, len(self.queue)))
        if self.n_calls == self.milestone_calls and kind != "final":
            best = self.best
            self.snapshot = ReportPair(x=self.x_star, u=self.u, g_lower=best.g_lower, g_upper=self.u,
                                       lb_glob=lb_glob, n_calls=self.n_calls, elapsed=self.elapsed,
                                       source="x_star")

    # -- hai loại lần gọi --------------------------------------------------

    def center_call(self, cell: Cell, lo: Point, hi: Point) -> None:
        c = cell_center(lo, hi)
        pt = self.ev.at_point(c)
        if pt.v_up < self.u:  # chỉ thay khi nhỏ hơn chặt
            self.u, self.x_star, self.best = pt.v_up, pt.x, pt
        self.max_depth = max(self.max_depth, cell[0])
        self.record("center", cell, pt.v_down, pt.v_up, pt.shift_bound, self.u, self.x_star, self.lb_glob())

    def cell_call(self, cell: Cell, lo: Point, hi: Point, *, root: bool = False, last: bool = False) -> None:
        res: CellEvaluation = self.ev.on_cell(lo, hi)
        lb = res.lb_dp
        if root or lb < self.u:  # S_0 luôn vào hàng đợi; ô con bị cắt tỉa khi LB_DP >= U
            heapq.heappush(self.queue, (lb, self.seq, cell))
            self.seq += 1
            self.max_queue = max(self.max_queue, len(self.queue))
        if root:
            self.root_pending = False
        if last:
            self.parent_lb = None  # đã xử lý xong bốn ô con
        self.record("cell", cell, lb, res.dp.v_up, None, self.u, self.x_star, self.lb_glob())

    def prune_by_hull(self, cell: Cell, *, last: bool) -> None:
        """Bỏ ô con rời ``H`` (không gọi DP); ô con thứ tư thì giải phóng cận ô cha."""
        self.n_hull_pruned += 1
        if last:
            self.parent_lb = None  # đã xử lý xong bốn ô con
        self.hull_log.append(HullPruneRow(self.n_calls, cell, self.n_hull_pruned, last, self.lb_glob(),
                                          len(self.queue)))

    # -- chương trình chính -------------------------------------------------

    def run(self) -> BSSSResult:
        if self.root.h0 == 0.0:
            return self.run_single_point()

        root_cell: Cell = (0, 0, 0)
        lo, hi = self.root.cell(*root_cell)
        self.center_call(root_cell, lo, hi)  # chưa có cận dưới: chưa kiểm tra điều kiện dừng
        self.cell_call(root_cell, lo, hi, root=True)
        status = self.stop_status()

        while status is None:
            # Hàng đợi khác rỗng: nếu rỗng thì LB_glob = U và điều kiện dung sai đã thỏa.
            parent_lb, _, (d, i1, i2) = heapq.heappop(self.queue)
            self.parent_lb = parent_lb
            self.n_branched += 1
            children = child_cells(d, i1, i2)
            for idx, child in enumerate(children):
                lo, hi = self.root.cell(*child)
                if self.hull is not None and self.hull.disjoint(lo, hi):  # chế độ bao_loi: S ∩ H = ∅
                    last = idx == len(children) - 1
                    self.prune_by_hull(child, last=last)
                    if last:  # LB_glob vừa đổi (giải phóng cận ô cha): kiểm tra dừng ngay
                        status = self.stop_status()
                        if status is not None:
                            break
                    continue
                self.center_call(child, lo, hi)
                status = self.stop_status()
                if status is not None:  # dừng giữa lượt chia: LB_glob vẫn giữ cận ô cha
                    break
                self.cell_call(child, lo, hi, last=idx == len(children) - 1)
                status = self.stop_status()
                if status is not None:
                    break
        return self.finish(status)

    def finish(self, status: str) -> BSSSResult:
        lb_glob = self.lb_glob()
        u_before, x_star, best = self.u, self.x_star, self.best
        x_c = clip_to_box(x_star, self.alpha, self.beta)
        final = self.ev.at_point(x_c)
        u_final = min(u_before, final.v_up)
        _require(lb_glob <= u_final, "LB_glob > U_A")
        self.record("final", None, final.v_down, final.v_up, final.shift_bound, u_final, x_c, lb_glob)
        return self.result(status, x_star, u_before, best, x_c, u_final, final, lb_glob)

    def run_single_point(self) -> BSSSResult:
        b = self.root.b
        pt = self.ev.at_point(b)
        self.max_depth = 0
        self.u, self.x_star, self.best = pt.v_up, pt.x, pt
        self.root_pending = False
        lb_glob = pt.g_lower  # khoảng chứng nhận là khoảng chứa G(b)
        self.record("final", None, pt.v_down, pt.v_up, pt.shift_bound, pt.v_up, pt.x, lb_glob)
        status = STATUS_TOLERANCE if float(rd_up(pt.v_up - lb_glob)) <= self.eps else STATUS_NOT_REACHED
        return self.result(status, pt.x, pt.v_up, pt, pt.x, pt.v_up, pt, lb_glob)

    def result(self, status: str, x_star: Point, u: float, best: PointEvaluation, x_c: Point,
               u_final: float, final: PointEvaluation, lb_glob: float) -> BSSSResult:
        if self.n_calls <= self.milestone_calls:
            report = ReportPair(x=x_c, u=u_final, g_lower=final.g_lower, g_upper=u_final, lb_glob=lb_glob,
                                n_calls=self.n_calls, elapsed=self.elapsed, source="x_c")
        else:
            _require(self.snapshot is not None, "thiếu bản ghi tại mốc")
            report = self.snapshot
        return BSSSResult(
            status=status, eps=self.eps, alpha=self.alpha, beta=self.beta, root=self.root,
            x_star=x_star, u=u, x_c=x_c, u_final=u_final, lb_glob=lb_glob, best_eval=best,
            final_eval=final, n_calls=self.n_calls, n_branched=self.n_branched, max_queue=self.max_queue,
            max_depth=self.max_depth, elapsed=self.elapsed, log=tuple(self.log), report=report,
            mode=self.mode, n_hull_pruned=self.n_hull_pruned,
            n_hull_tested=0 if self.hull is None else self.hull.n_tested,
            n_hull_exact=0 if self.hull is None else self.hull.n_exact,
            hull_vertices=self.hull_vertices, hull_warning=self.hull_warning, hull_log=tuple(self.hull_log),
        )


def run_bsss(
    evaluator: Evaluator,
    eps: float,
    *,
    time_limit: float = DEFAULT_TIME_LIMIT,
    milestone_calls: int = MILESTONE_CALLS,
    clock: Callable[[], float] = time.perf_counter,
    mode: str = MODE_GOC,
) -> BSSSResult:
    """Một lượt BSSS có chứng nhận với dung sai ``eps`` trên bộ đánh giá ``evaluator``.

    Đòi ``4h <= eps`` (``h`` là bước lưới thời gian).
    ``clock`` đo thời gian thực (mặc định ``time.perf_counter``) và được gọi đúng một lần
    lúc bắt đầu và một lần sau mỗi lần gọi DP.
    ``mode``: ``"goc"`` (mặc định) hoặc ``"bao_loi"`` (bỏ mọi ô con không giao bao lồi ``H`` của
    các kho mà không gọi DP).
    """
    if mode not in MODES:
        raise ValueError(f"mode phải thuộc {MODES}, nhận {mode!r}")
    if not isinstance(evaluator, Evaluator):
        raise TypeError(f"evaluator phải là evaluator.Evaluator, nhận {type(evaluator).__name__}")
    eps = float(eps)
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps phải hữu hạn và dương, nhận {eps!r}")
    if not 4.0 * evaluator.grid.h <= eps:
        raise ValueError(f"cần 4h <= eps (Q0), nhận h = {evaluator.grid.h!r}, eps = {eps!r}")
    time_limit = float(time_limit)
    if math.isnan(time_limit) or time_limit <= 0.0:
        raise ValueError(f"time_limit phải dương, nhận {time_limit!r}")
    if isinstance(milestone_calls, bool) or not isinstance(milestone_calls, int) or milestone_calls < 1:
        raise ValueError(f"milestone_calls phải là số nguyên >= 1, nhận {milestone_calls!r}")
    return _Run(evaluator, eps, time_limit, milestone_calls, clock, mode).run()
