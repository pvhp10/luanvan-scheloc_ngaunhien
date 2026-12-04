"""Thuật toán tối ưu bầy đàn (PSO) trên hộp bao các kho, ngân sách cố định.

Bầy 20 hạt, ``w = 0,7298``, ``c1 = c2 = 1,4962``, vận tốc tối đa bằng 0,2 lần cạnh hộp theo từng
tọa độ, 120 vòng cập nhật sau khởi tạo (2.420 lần gọi DP). Cả bầy được cập nhật đồng bộ; hạt ra khỏi
hộp thì đặt về biên và vận tốc theo tọa độ đó đặt bằng 0. Mọi số ngẫu nhiên rút từ ``Generator`` do
bên gọi truyền vào.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .bsss import search_box
from .config import DEFAULT_ROUNDS, MILESTONE_CALLS
from .config import POPULATION_SIZE as N_PARTICLES
from .evaluator import Evaluator, PointEvaluation

__all__ = [
    "C1",
    "C2",
    "DEFAULT_ROUNDS",
    "INERTIA",
    "KAPPA",
    "MILESTONE_CALLS",
    "N_PARTICLES",
    "STATUS_BUDGET",
    "PSOCallRow",
    "PSOInvariantError",
    "PSOReport",
    "PSOResult",
    "PSORoundRow",
    "dispersion",
    "run_pso",
    "update_swarm",
]

INERTIA = 0.7298  # w
C1 = 1.4962
C2 = 1.4962
KAPPA = 0.2
STATUS_BUDGET = "het_ngan_sach"

Point = tuple[float, float]


class PSOInvariantError(AssertionError):
    """Điều kiện bất biến của PSO bị vi phạm (raise tường minh, không tắt bởi ``python -O``)."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PSOInvariantError(message)


# ---------------------------------------------------------------------------
# Một vòng cập nhật và độ phân tán
# ---------------------------------------------------------------------------


def update_swarm(x: np.ndarray, v: np.ndarray, pbest_x: np.ndarray, gbest_x: np.ndarray,
                 r1: np.ndarray, r2: np.ndarray, alpha: np.ndarray, beta: np.ndarray,
                 vmax: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Một vòng cập nhật đồng bộ của cả bầy, chưa đánh giá.

    ``x``, ``v``, ``pbest_x``, ``r1``, ``r2``: mảng ``(N, 2)``; ``gbest_x``, ``alpha``, ``beta``,
    ``vmax``: mảng ``(2,)``. Trả về ``(x_mới, v_mới, clipped)`` với ``clipped[i, l]`` đúng khi
    thành phần ``(i, l)`` nằm ngoài hẳn ``[alpha_l, beta_l]`` và bị chặn về biên. Không sửa đầu vào.
    """
    v_new = INERTIA * v + C1 * r1 * (pbest_x - x) + C2 * r2 * (gbest_x - x)
    v_new = np.minimum(np.maximum(v_new, -vmax), vmax)
    x_raw = x + v_new
    below = x_raw < alpha
    above = x_raw > beta
    clipped = below | above
    x_new = np.where(below, alpha, np.where(above, beta, x_raw))
    v_new = np.where(clipped, 0.0, v_new)
    return x_new, v_new, clipped


def dispersion(x: np.ndarray) -> float:
    """Độ phân tán ``max_i ||x_i - x̄||_2`` của các vị trí ``x`` (mảng ``(N, 2)``).

    Đại lượng bất biến khi tịnh tiến, nên tính trên ``d_i = x_i - x_0`` (dịch theo hạt đầu
    tiên) trước khi lấy trung bình. Khi cả bầy trùng một điểm, ``d = 0`` chính xác nên kết quả
    bằng đúng 0.
    """
    d = x - x[0]
    centre = d.mean(axis=0)
    return float(np.max(np.hypot(d[:, 0] - centre[0], d[:, 1] - centre[1])))


# ---------------------------------------------------------------------------
# Kết quả và nhật ký
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PSOCallRow:
    """Trạng thái ghi ngay sau một lần gọi DP.

    ``k``: vòng (0 là khởi tạo); ``particle``, ``x``: hạt và vị trí vừa đánh giá. ``value = V^↑``,
    ``v_down = V^↓`` và ``shift_bound = D(x)`` lấy từ chính lần gọi này. ``best_value``, ``best_x``,
    ``best_particle``: nghiệm tốt nhất đã thấy (``pbest`` nhỏ nhất, hòa lấy chỉ số nhỏ nhất).
    """

    n_calls: int
    elapsed: float
    k: int
    particle: int
    x: Point
    value: float
    v_down: float
    shift_bound: float
    best_value: float
    best_x: Point
    best_particle: int


@dataclass(frozen=True, slots=True)
class PSORoundRow:
    """Trạng thái sau khởi tạo (``k = 0``) hoặc sau vòng hoàn chỉnh ``k``.

    ``best_*``: ``gbest`` dùng cho vòng kế tiếp; ``dispersion``: ``max_i ||x_i - x̄||_2`` trên vị
    trí hiện tại; ``clipped``: số thành phần bị chặn vị trí trong vòng, theo tọa độ 1 và 2.
    """

    k: int
    n_calls: int
    elapsed: float
    best_value: float
    best_x: Point
    best_particle: int
    dispersion: float
    clipped: tuple[int, int]


@dataclass(frozen=True, eq=False)
class PSOReport:
    """Cặp báo cáo ``(x̂_A, U_A)`` tại mốc và khoảng ``[g_lower, g_upper]`` chứa ``G(x̂_A)``.

    Mọi giá trị lấy từ cùng một lần đánh giá ``evaluation``; ``g_upper = u = V^↑(x̂_A)``.
    ``n_calls``, ``elapsed``: tại mốc, hoặc lúc kết thúc nếu sớm hơn.
    """

    x: Point
    u: float
    g_lower: float
    g_upper: float
    particle: int
    n_calls: int
    elapsed: float
    evaluation: PointEvaluation


@dataclass(frozen=True, eq=False)
class PSOResult:
    """Kết quả một lượt PSO.

    ``best``: lần đánh giá của ``gbest`` cuối cùng; ``positions``, ``velocities``, ``pbest_x``,
    ``pbest_values``: trạng thái bầy lúc kết thúc (mảng chỉ đọc). ``config``: tham số đã dùng.
    """

    status: str
    rounds: int
    alpha: Point
    beta: Point
    vmax: Point
    best: PointEvaluation
    best_particle: int
    n_calls: int
    elapsed: float
    n_clipped: tuple[int, int]
    call_log: tuple[PSOCallRow, ...]
    round_log: tuple[PSORoundRow, ...]
    report: PSOReport
    positions: np.ndarray
    velocities: np.ndarray
    pbest_x: np.ndarray
    pbest_values: np.ndarray
    config: dict[str, Any]

    @property
    def x_best(self) -> Point:
        return self.best.x

    @property
    def u(self) -> float:
        """``V^↑`` của ``gbest`` cuối cùng."""
        return self.best.value

    @property
    def diam_b(self) -> float:
        """``diam_2(B)``, đường kính của hộp bao."""
        return math.hypot(self.beta[0] - self.alpha[0], self.beta[1] - self.alpha[1])


# ---------------------------------------------------------------------------
# Lượt chạy
# ---------------------------------------------------------------------------


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr = np.array(arr, dtype=np.float64)
    arr.setflags(write=False)
    return arr


class _Run:
    def __init__(self, evaluator: Evaluator, milestone_calls: int, clock: Callable[[], float]) -> None:
        self.ev = evaluator
        self.milestone_calls = milestone_calls
        self.clock = clock
        self.t0 = clock()
        self.n_calls = 0
        self.elapsed = 0.0
        self.pbest_x = np.zeros((N_PARTICLES, 2))
        self.pbest_values = np.full(N_PARTICLES, np.inf)
        self.pbest_eval: list[PointEvaluation | None] = [None] * N_PARTICLES
        self.call_log: list[PSOCallRow] = []
        self.round_log: list[PSORoundRow] = []
        self.snapshot: PSOReport | None = None

    def best_index(self) -> int:
        """``pbest`` nhỏ nhất, hòa lấy chỉ số nhỏ nhất (``argmin`` trả về vị trí đầu tiên)."""
        return int(np.argmin(self.pbest_values))

    def report(self, b: int) -> PSOReport:
        pt = self.pbest_eval[b]
        return PSOReport(x=pt.x, u=pt.value, g_lower=pt.g_lower, g_upper=pt.g_upper, particle=b,
                         n_calls=self.n_calls, elapsed=self.elapsed, evaluation=pt)

    def evaluate(self, k: int, i: int, xi: np.ndarray) -> None:
        pt = self.ev.at_point((float(xi[0]), float(xi[1])))
        self.n_calls += 1
        self.elapsed = self.clock() - self.t0
        _require(math.isfinite(pt.value), f"V^↑ không hữu hạn tại {pt.x}")
        if pt.value < self.pbest_values[i]:  # chỉ thay khi nhỏ hơn chặt
            self.pbest_values[i] = pt.value
            self.pbest_x[i] = pt.x
            self.pbest_eval[i] = pt
        b = self.best_index()
        best = self.pbest_eval[b]
        self.call_log.append(PSOCallRow(self.n_calls, self.elapsed, k, i, pt.x, pt.value, pt.v_down,
                                        pt.shift_bound, best.value, best.x, b))
        if self.n_calls == self.milestone_calls:
            self.snapshot = self.report(b)

    def record_round(self, k: int, x: np.ndarray, clipped: tuple[int, int]) -> int:
        g = self.best_index()  # gbest: chọn sau khi đánh giá hết bầy
        best = self.pbest_eval[g]
        self.round_log.append(PSORoundRow(k, self.n_calls, self.elapsed, best.value, best.x, g,
                                          dispersion(x), clipped))
        return g


def run_pso(
    evaluator: Evaluator,
    rng: np.random.Generator,
    rounds: int = DEFAULT_ROUNDS,
    *,
    milestone_calls: int = MILESTONE_CALLS,
    clock: Callable[[], float] = time.perf_counter,
) -> PSOResult:
    """Một lượt PSO trên hộp bao với ``rounds`` vòng cập nhật sau khởi tạo.

    ``rng``: ``numpy.random.Generator`` do bên gọi tạo.
    Tổng số lần gọi DP là ``20 + 20 · rounds``; không dừng sớm.
    """
    if not isinstance(evaluator, Evaluator):
        raise TypeError(f"evaluator phải là evaluator.Evaluator, nhận {type(evaluator).__name__}")
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng phải là numpy.random.Generator, nhận {type(rng).__name__}")
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 0:
        raise ValueError(f"rounds phải là số nguyên >= 0, nhận {rounds!r}")
    rounds = int(rounds)
    if isinstance(milestone_calls, bool) or not isinstance(milestone_calls, int) or milestone_calls < 1:
        raise ValueError(f"milestone_calls phải là số nguyên >= 1, nhận {milestone_calls!r}")

    run = _Run(evaluator, milestone_calls, clock)
    alpha_t, beta_t = search_box(evaluator.a)
    alpha = np.array(alpha_t)
    beta = np.array(beta_t)
    vmax = KAPPA * (beta - alpha)

    # Khởi tạo: vị trí rồi vận tốc, đều theo từng tọa độ.
    x = rng.uniform(alpha, beta, size=(N_PARTICLES, 2))
    v = rng.uniform(-vmax, vmax, size=(N_PARTICLES, 2))
    for i in range(N_PARTICLES):
        run.evaluate(0, i, x[i])
    g = run.record_round(0, x, (0, 0))

    total_clipped = np.zeros(2, dtype=np.int64)
    for k in range(1, rounds + 1):
        r1 = rng.random((N_PARTICLES, 2))
        r2 = rng.random((N_PARTICLES, 2))
        gbest_x = run.pbest_x[g].copy()  # cố định cả vòng
        x, v, clipped = update_swarm(x, v, run.pbest_x, gbest_x, r1, r2, alpha, beta, vmax)
        counts = clipped.sum(axis=0)
        total_clipped += counts
        for i in range(N_PARTICLES):
            run.evaluate(k, i, x[i])
        g = run.record_round(k, x, (int(counts[0]), int(counts[1])))

    _require(run.n_calls == N_PARTICLES * (rounds + 1), "số lần gọi DP khác 20 + 20 · rounds")
    report = run.snapshot if run.snapshot is not None else run.report(g)
    return PSOResult(
        status=STATUS_BUDGET,
        rounds=rounds,
        alpha=alpha_t,
        beta=beta_t,
        vmax=(float(vmax[0]), float(vmax[1])),
        best=run.pbest_eval[g],
        best_particle=g,
        n_calls=run.n_calls,
        elapsed=run.elapsed,
        n_clipped=(int(total_clipped[0]), int(total_clipped[1])),
        call_log=tuple(run.call_log),
        round_log=tuple(run.round_log),
        report=report,
        positions=_readonly(x),
        velocities=_readonly(v),
        pbest_x=_readonly(run.pbest_x),
        pbest_values=_readonly(run.pbest_values),
        config={
            "n_particles": N_PARTICLES,
            "w": INERTIA,
            "c1": C1,
            "c2": C2,
            "kappa": KAPPA,
            "rounds": rounds,
            "milestone_calls": milestone_calls,
        },
    )
