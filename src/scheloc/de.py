"""Thuật toán tiến hóa vi phân DE/rand/1/bin trên hộp bao các kho, ngân sách cố định.

Quần thể 20 cá thể, ``F = 0,5``, ``CR = 0,9``, 120 thế hệ sau khởi tạo (2.420 lần gọi DP). Mỗi thế
hệ tạo các cá thể thử bằng đột biến và lai ghép, chặn tọa độ về hộp bao, rồi nhận cá thể thử nếu
giá trị đánh giá không lớn hơn giá trị của cá thể cũ. Mọi số ngẫu nhiên rút từ ``Generator`` do bên
gọi truyền vào.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .bsss import search_box
from .config import DEFAULT_ROUNDS, MILESTONE_CALLS
from .config import POPULATION_SIZE as N_POPULATION
from .evaluator import Evaluator, PointEvaluation
from .pso import STATUS_BUDGET, dispersion

__all__ = [
    "CR",
    "DEFAULT_ROUNDS",
    "F",
    "MILESTONE_CALLS",
    "N_POPULATION",
    "STATUS_BUDGET",
    "DECallRow",
    "DEInvariantError",
    "DEReport",
    "DEResult",
    "DERoundRow",
    "TrialBatch",
    "generate_trials",
    "run_de",
]

F = 0.5
CR = 0.9

Point = tuple[float, float]


class DEInvariantError(AssertionError):
    """Điều kiện bất biến của DE bị vi phạm (raise tường minh, không tắt bởi ``python -O``)."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DEInvariantError(message)


# ---------------------------------------------------------------------------
# Một thế hệ: tạo cá thể thử
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialBatch:
    """Các cá thể thử của một thế hệ, tạo từ quần thể thế hệ trước.

    ``trials``: mảng ``(N, 2)`` sau khi chặn về hộp bao; ``donors[i] = (j1, j2, j3)``; ``from_mutant[i][l]``
    đúng khi tọa độ ``l`` lấy từ vector đột biến; ``clipped[i, l]`` đúng khi thành phần đó nằm
    ngoài hẳn ``[alpha_l, beta_l]`` và bị chặn.
    """

    trials: np.ndarray
    donors: tuple[tuple[int, int, int], ...]
    from_mutant: tuple[tuple[bool, bool], ...]
    clipped: np.ndarray


def generate_trials(rng: Any, x: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> TrialBatch:
    """Tạo ``N`` cá thể thử từ quần thể ``x`` (mảng ``(N, 2)``): đột biến, lai ghép, chặn về hộp bao.
    Không sửa ``x``.

    ``rng`` cần các phương thức ``choice``, ``integers``, ``random`` của ``numpy.random.Generator``.
    """
    n = x.shape[0]
    _require(n >= 4, "DE cần N >= 4 để chọn ba chỉ số khác nhau và khác i")
    trials = np.empty_like(x)
    clipped = np.zeros(x.shape, dtype=bool)
    donors: list[tuple[int, int, int]] = []
    masks: list[tuple[bool, bool]] = []
    for i in range(n):
        picks = rng.choice(n - 1, size=3, replace=False)
        j1, j2, j3 = (int(c) + (1 if int(c) >= i else 0) for c in picks)
        l_rand = int(rng.integers(0, 2))
        theta = rng.random(2)
        mutant = x[j1] + F * (x[j2] - x[j3])
        take = theta <= CR
        take[l_rand] = True
        u = np.where(take, mutant, x[i])
        below = u < alpha
        above = u > beta
        trials[i] = np.where(below, alpha, np.where(above, beta, u))
        clipped[i] = below | above
        donors.append((j1, j2, j3))
        masks.append((bool(take[0]), bool(take[1])))
    return TrialBatch(trials=trials, donors=tuple(donors), from_mutant=tuple(masks), clipped=clipped)


# ---------------------------------------------------------------------------
# Kết quả và nhật ký
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DECallRow:
    """Trạng thái ghi ngay sau một lần gọi DP.

    ``k``: thế hệ (0 là khởi tạo); ``individual``, ``x``: cá thể và vị trí vừa đánh giá.
    ``value = V^↑``, ``v_down = V^↓``, ``shift_bound = D(x)`` lấy từ chính lần gọi này.
    ``donors``, ``from_mutant``: ba chỉ số và các tọa độ lấy từ vector đột biến (``None`` ở khởi tạo).
    ``accepted``: cá thể thử thay cá thể cũ (luôn đúng ở khởi tạo). ``best_*``: nghiệm tốt nhất đã thấy.
    """

    n_calls: int
    elapsed: float
    k: int
    individual: int
    x: Point
    value: float
    v_down: float
    shift_bound: float
    donors: tuple[int, int, int] | None
    from_mutant: tuple[bool, bool] | None
    accepted: bool
    best_value: float
    best_x: Point
    best_individual: int


@dataclass(frozen=True, slots=True)
class DERoundRow:
    """Trạng thái sau khởi tạo (``k = 0``) hoặc sau thế hệ ``k``.

    ``best_*``: cá thể tốt nhất của quần thể; ``dispersion``: ``max_i ||x_i - x̄||_2``;
    ``clipped``: số thành phần bị chặn trong thế hệ, theo tọa độ 1 và 2; ``accepted``: số cá thể
    thử được chấp nhận (0 ở khởi tạo).
    """

    k: int
    n_calls: int
    elapsed: float
    best_value: float
    best_x: Point
    best_individual: int
    dispersion: float
    clipped: tuple[int, int]
    accepted: int


@dataclass(frozen=True, eq=False)
class DEReport:
    """Cặp báo cáo ``(x̂_A, U_A)`` tại mốc và khoảng ``[g_lower, g_upper]`` chứa ``G(x̂_A)``.

    Mọi giá trị lấy từ cùng một lần đánh giá ``evaluation``; ``g_upper = u = V^↑(x̂_A)``.
    """

    x: Point
    u: float
    g_lower: float
    g_upper: float
    individual: int
    n_calls: int
    elapsed: float
    evaluation: PointEvaluation


@dataclass(frozen=True, eq=False)
class DEResult:
    """Kết quả một lượt DE.

    ``best``: lần đánh giá của cá thể tốt nhất lúc kết thúc; ``positions``, ``values``: quần thể
    lúc kết thúc (mảng chỉ đọc). ``config``: tham số đã dùng.
    """

    status: str
    rounds: int
    alpha: Point
    beta: Point
    best: PointEvaluation
    best_individual: int
    n_calls: int
    elapsed: float
    n_clipped: tuple[int, int]
    n_accepted: int
    call_log: tuple[DECallRow, ...]
    round_log: tuple[DERoundRow, ...]
    report: DEReport
    positions: np.ndarray
    values: np.ndarray
    config: dict[str, Any]

    @property
    def x_best(self) -> Point:
        return self.best.x

    @property
    def u(self) -> float:
        """``V^↑`` của cá thể tốt nhất lúc kết thúc."""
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
        self.positions = np.zeros((N_POPULATION, 2))
        self.values = np.full(N_POPULATION, np.inf)
        self.evals: list[PointEvaluation | None] = [None] * N_POPULATION
        self.call_log: list[DECallRow] = []
        self.round_log: list[DERoundRow] = []
        self.snapshot: DEReport | None = None

    def best_index(self) -> int:
        """Cá thể có ``V^↑`` nhỏ nhất, hòa lấy chỉ số nhỏ nhất (``argmin`` trả về vị trí đầu tiên)."""
        return int(np.argmin(self.values))

    def report(self, b: int) -> DEReport:
        pt = self.evals[b]
        return DEReport(x=pt.x, u=pt.value, g_lower=pt.g_lower, g_upper=pt.g_upper, individual=b,
                        n_calls=self.n_calls, elapsed=self.elapsed, evaluation=pt)

    def evaluate(self, k: int, i: int, xi: np.ndarray, donors: tuple[int, int, int] | None,
                 from_mutant: tuple[bool, bool] | None) -> bool:
        pt = self.ev.at_point((float(xi[0]), float(xi[1])))
        self.n_calls += 1
        self.elapsed = self.clock() - self.t0
        _require(math.isfinite(pt.value), f"V^↑ không hữu hạn tại {pt.x}")
        accepted = pt.value <= self.values[i]  # khởi tạo: so với +inf; thế hệ k: chấp nhận khi hòa
        if accepted:
            self.values[i] = pt.value
            self.positions[i] = pt.x
            self.evals[i] = pt
        b = self.best_index()
        best = self.evals[b]
        self.call_log.append(DECallRow(self.n_calls, self.elapsed, k, i, pt.x, pt.value, pt.v_down,
                                       pt.shift_bound, donors, from_mutant, bool(accepted),
                                       best.value, best.x, b))
        if self.n_calls == self.milestone_calls:
            self.snapshot = self.report(b)
        return bool(accepted)

    def record_round(self, k: int, clipped: tuple[int, int], accepted: int) -> int:
        b = self.best_index()
        best = self.evals[b]
        self.round_log.append(DERoundRow(k, self.n_calls, self.elapsed, best.value, best.x, b,
                                         dispersion(self.positions), clipped, accepted))
        return b


def run_de(
    evaluator: Evaluator,
    rng: np.random.Generator,
    rounds: int = DEFAULT_ROUNDS,
    *,
    milestone_calls: int = MILESTONE_CALLS,
    clock: Callable[[], float] = time.perf_counter,
) -> DEResult:
    """Một lượt DE/rand/1/bin trên hộp bao với ``rounds`` thế hệ sau khởi tạo.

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

    x0 = rng.uniform(alpha, beta, size=(N_POPULATION, 2))
    for i in range(N_POPULATION):
        run.evaluate(0, i, x0[i], None, None)
    g = run.record_round(0, (0, 0), 0)

    total_clipped = np.zeros(2, dtype=np.int64)
    total_accepted = 0
    for k in range(1, rounds + 1):
        batch = generate_trials(rng, run.positions.copy(), alpha, beta)  # quần thể thế hệ k - 1
        counts = batch.clipped.sum(axis=0)
        total_clipped += counts
        accepted = 0
        for i in range(N_POPULATION):
            accepted += run.evaluate(k, i, batch.trials[i], batch.donors[i], batch.from_mutant[i])
        total_accepted += accepted
        g = run.record_round(k, (int(counts[0]), int(counts[1])), accepted)

    _require(run.n_calls == N_POPULATION * (rounds + 1), "số lần gọi DP khác 20 + 20 · rounds")
    report = run.snapshot if run.snapshot is not None else run.report(g)
    return DEResult(
        status=STATUS_BUDGET,
        rounds=rounds,
        alpha=alpha_t,
        beta=beta_t,
        best=run.evals[g],
        best_individual=g,
        n_calls=run.n_calls,
        elapsed=run.elapsed,
        n_clipped=(int(total_clipped[0]), int(total_clipped[1])),
        n_accepted=total_accepted,
        call_log=tuple(run.call_log),
        round_log=tuple(run.round_log),
        report=report,
        positions=_readonly(run.positions),
        values=_readonly(run.values),
        config={
            "n_population": N_POPULATION,
            "F": F,
            "CR": CR,
            "rounds": rounds,
            "milestone_calls": milestone_calls,
        },
    )
