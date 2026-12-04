"""Sinh, lưu và đọc bộ dữ liệu thực nghiệm.

Mỗi bộ gồm vị trí kho ``a``, thời điểm sẵn sàng tại kho ``sigma``, vận tốc ``v``, thời gian xử lý
``p`` và xác suất xuất hiện ``q``. Có năm kịch bản phân bố: ``deu``, ``hai_cum``, ``cum_va_kho_le``,
``gan_thang_hang``, ``deu_hai_nhom_san_sang`` (chỉ số ``k = 0, ..., 4``). Các bộ có ``n`` khác 20
dùng miền co giãn ``[-25n, 25n]^2``: tọa độ kho được nhân với ``n/20``, các tham số khác giữ nguyên.

Dữ liệu lưu dạng JSON; số thực ghi bằng ``repr`` nên đọc lại đúng từng bit. Tệp trong thư mục
``data/`` là bản gốc của dữ liệu dùng trong luận văn.
"""

from __future__ import annotations

import json
import math
import operator
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "A_HIGH",
    "A_LOW",
    "D1",
    "D2",
    "DOMAIN_REFERENCE_N",
    "DP_CHECK_K_VALUES",
    "DP_CHECK_N_VALUES",
    "DRAW_ORDERS",
    "E_ISOLATED",
    "FORMAT",
    "FORMAT_VERSION",
    "FORMAT_VERSION_SCALED",
    "Instance",
    "K_VALUES",
    "N_VALUES",
    "PURPOSES",
    "PURPOSE_CALIBRATION",
    "PURPOSE_DP_CHECK",
    "PURPOSE_PILOT",
    "PURPOSE_TEST",
    "P_HIGH",
    "P_LOW",
    "Q_CONFIGS",
    "Q_HIGH",
    "Q_LOW",
    "R1",
    "R2",
    "SCALED_DOMAIN_N_VALUES",
    "SCALED_DOMAIN_REUSED_N",
    "SCALED_DOMAIN_RUN_N_VALUES",
    "SCENARIOS",
    "SIGMA_PER_JOB",
    "SCALABILITY_N_VALUES",
    "S_EARLY",
    "S_LATE",
    "THETA",
    "THETA_SCENARIOS",
    "T_LINE",
    "V_HIGH",
    "V_LOW",
    "W_LINE",
    "check_generation_domain",
    "check_scenario_features",
    "data_key",
    "data_rng",
    "domain_half_side",
    "domain_scale",
    "draw_scenario",
    "generate_instance",
    "instance_from_dict",
    "instance_to_dict",
    "is_official_instance",
    "is_official_key",
    "is_scalability_instance",
    "is_scalability_key",
    "is_scaled_domain_instance",
    "is_scaled_domain_key",
    "load_instance",
    "official_keys",
    "save_instance",
    "scalability_keys",
    "scale_coordinates",
    "scale_instance",
    "scaled_domain_keys",
    "scenario_of",
    "with_unit_q",
]

# Mục đích trong khóa dữ liệu.
PURPOSE_TEST = 1
PURPOSE_CALIBRATION = 2
PURPOSE_PILOT = 3
PURPOSE_DP_CHECK = 5
PURPOSES: dict[int, str] = {
    PURPOSE_TEST: "thử nghiệm",
    PURPOSE_CALIBRATION: "hiệu chỉnh",
    PURPOSE_PILOT: "chạy thử",
    PURPOSE_DP_CHECK: "kiểm định DP",
}

# Năm kịch bản: chỉ số trong bộ là k của khóa (1, n, k).
SCENARIOS: tuple[str, ...] = ("deu", "hai_cum", "cum_va_kho_le", "gan_thang_hang", "deu_hai_nhom_san_sang")

# Thiết kế chính: 4 mức n x 5 kịch bản = 20 bộ.
N_VALUES: tuple[int, ...] = (10, 20, 50, 100)
K_VALUES: tuple[int, ...] = tuple(range(len(SCENARIOS)))
# Đợt mở rộng quy mô: 2 mức n x 5 kịch bản = 10 bộ, cùng quy luật
# và khóa (1, n, k).
SCALABILITY_N_VALUES: tuple[int, ...] = (200, 500)
# Đợt miền co giãn [-25n, 25n]^2: sáu mức n, hệ số n/20 so với miền
# gốc [-500, 500]^2. Ở n = 20 hệ số bằng 1.
DOMAIN_REFERENCE_N = 20
SCALED_DOMAIN_N_VALUES: tuple[int, ...] = (10, 20, 50, 100, 200, 500)
SCALED_DOMAIN_REUSED_N = 20
SCALED_DOMAIN_RUN_N_VALUES: tuple[int, ...] = tuple(n for n in SCALED_DOMAIN_N_VALUES if n != SCALED_DOMAIN_REUSED_N)
DP_CHECK_N_VALUES: tuple[int, ...] = (5, 10, 12)
DP_CHECK_K_VALUES: tuple[int, ...] = tuple(range(10))

# Miền giá trị.
A_LOW, A_HIGH = -500.0, 500.0
SIGMA_PER_JOB = 25  # sigma_i thuộc {0, ..., 25n}
V_LOW, V_HIGH = 0.5, 1.0
P_LOW, P_HIGH = 1, 50
Q_LOW, Q_HIGH = 0.2, 1.0

# Tham số kịch bản.
THETA = math.pi / 6  # radian; lưu trong JSON phiên bản 2 với các kịch bản dưới đây
THETA_SCENARIOS: tuple[str, ...] = ("hai_cum", "cum_va_kho_le", "gan_thang_hang")
D1, R1 = 250.0, 150.0  # hai_cum
D2, R2, E_ISOLATED = 200.0, 150.0, 400.0  # cum_va_kho_le
T_LINE, W_LINE = 450.0, 20.0  # gan_thang_hang
S_EARLY, S_LATE = 5, 20  # deu_hai_nhom_san_sang: sigma nhóm sớm {0..5n}, nhóm muộn {20n..25n}

# Cấu hình xác suất: "main" = q_i ~ U[0.2, 1]; "q_one" = đối chứng q_i = 1.
Q_CONFIGS: tuple[str, ...] = ("main", "q_one")

FORMAT = "scheloc-instance"
FORMAT_VERSION = 2  # phiên bản 2 thêm "scenario" và "theta"; phiên bản 1 vẫn đọc được
FORMAT_VERSION_SCALED = 3  # bộ miền co giãn, dựng từ bộ phiên bản 2 bằng scale_instance
_READABLE_VERSIONS = (1, 2, 3)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SCALE_TRANSFORM_NOTE = "a_i = RN(a_i^gốc · n/20), làm tròn gần nhất của tích chính xác; sigma, v, p, q giữ nguyên"
_GENERATOR_NOTE = "numpy.random.Generator(PCG64(SeedSequence(key)))"
DRAW_ORDERS: dict[str, str] = {
    "deu": "a (n,2) theo hàng, sigma, v, p, q",
    "hai_cum": "rho (n), phi (n), sigma, v, p, q",
    "cum_va_kho_le": "rho (n-1), phi (n-1), sigma, v, p, q",
    "gan_thang_hang": "t (n), s (n), sigma, v, p, q",
    "deu_hai_nhom_san_sang": "a (n,2) theo hàng, sigma nhóm sớm (ceil(n/2)), sigma nhóm muộn, v, p, q",
}
_ARRAY_FIELDS = ("a", "sigma", "v", "p", "q")
#: Sai số tuyệt đối khi kiểm tra đặc trưng hình học (khoảng cách cỡ 10^2, sai số làm tròn cỡ 10^-13).
_GEOMETRY_TOL = 1e-9


# ---------------------------------------------------------------------------
# Khóa, kịch bản và bộ sinh số ngẫu nhiên
# ---------------------------------------------------------------------------


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} phải là số nguyên, không phải bool")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} phải là số nguyên, nhận {type(value).__name__}") from None


def data_key(purpose: int, n: int, k: int) -> tuple[int, int, int]:
    """Khóa dữ liệu ``(mục đích, n, k)`` đã kiểm tra, gồm ba số nguyên Python."""
    purpose = _as_int(purpose, "purpose")
    if purpose not in PURPOSES:
        raise ValueError(f"mục đích phải thuộc {sorted(PURPOSES)}, nhận {purpose}")
    n = _as_int(n, "n")
    if n < 1:
        raise ValueError(f"n phải >= 1, nhận {n}")
    k = _as_int(k, "k")
    if k < 0:
        raise ValueError(f"k phải >= 0, nhận {k}")
    return (purpose, n, k)


def official_keys() -> tuple[tuple[int, int, int], ...]:
    """20 khóa chính thức ``(1, n, k)``, ``n`` thuộc ``N_VALUES``, ``k`` thuộc ``K_VALUES``."""
    return tuple((PURPOSE_TEST, n, k) for n in N_VALUES for k in K_VALUES)


def is_official_key(key: tuple[int, int, int]) -> bool:
    purpose, n, k = data_key(*key)
    return purpose == PURPOSE_TEST and n in N_VALUES and k in K_VALUES


def scalability_keys() -> tuple[tuple[int, int, int], ...]:
    """10 khóa của đợt mở rộng quy mô ``(1, n, k)``, ``n`` thuộc ``SCALABILITY_N_VALUES``, ``k`` thuộc
    ``K_VALUES``. Cùng kịch bản và cùng cách tạo hạt giống như khóa chính thức.
    """
    return tuple((PURPOSE_TEST, n, k) for n in SCALABILITY_N_VALUES for k in K_VALUES)


def is_scalability_key(key: tuple[int, int, int]) -> bool:
    purpose, n, k = data_key(*key)
    return purpose == PURPOSE_TEST and n in SCALABILITY_N_VALUES and k in K_VALUES


def scaled_domain_keys() -> tuple[tuple[int, int, int], ...]:
    """25 khóa ``(1, n, k)`` của đợt miền co giãn: ``n`` thuộc ``SCALED_DOMAIN_RUN_N_VALUES``
    (sáu mức trừ ``n = 20``, mức có hệ số 1), ``k`` thuộc ``K_VALUES``.
    """
    return tuple((PURPOSE_TEST, n, k) for n in SCALED_DOMAIN_RUN_N_VALUES for k in K_VALUES)


def is_scaled_domain_key(key: tuple[int, int, int]) -> bool:
    purpose, n, k = data_key(*key)
    return purpose == PURPOSE_TEST and n in SCALED_DOMAIN_RUN_N_VALUES and k in K_VALUES


def domain_scale(n: int) -> Fraction:
    """Hệ số co giãn ``n / 20`` (số hữu tỉ chính xác) của miền ``[-25n, 25n]^2`` so với ``[-500, 500]^2``."""
    n = _as_int(n, "n")
    if n < 1:
        raise ValueError(f"n phải >= 1, nhận {n}")
    return Fraction(n, DOMAIN_REFERENCE_N)


def domain_half_side(n: int) -> Fraction:
    """Nửa cạnh ``500 · n/20 = 25n`` của miền co giãn (số hữu tỉ; nguyên khi ``n`` nguyên)."""
    return Fraction(int(A_HIGH)) * domain_scale(n)


def scale_coordinates(a: Any, n: int) -> np.ndarray:
    """``RN(a_ij · n/20)``: làm tròn gần nhất của tích **chính xác** từng tọa độ (mảng mới, chỉ đọc).

    Tích được tính bằng ``Fraction`` và đổi sang double bằng phép chia số nguyên của Python (làm tròn
    đúng), nên mỗi tọa độ chịu đúng một lần làm tròn kể cả khi ``n/20`` không biểu diễn chính xác
    (ví dụ ``n = 12``). Khi ``n/20`` biểu diễn chính xác (mọi ``n`` của đợt miền co giãn), kết quả
    trùng phép nhân double ``a * (n/20)``; hàm kiểm tra điều này.
    """
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"a phải là mảng (n, 2) hữu hạn, nhận hình dạng {arr.shape}")
    c = domain_scale(n)
    # Kết quả bằng 0 lấy dấu của tọa độ (c > 0), như phép nhân IEEE: -0.0 · c = -0.0.
    out = np.array([[math.copysign(float(Fraction(t) * c), t) for t in row] for row in arr.tolist()],
                   dtype=np.float64).reshape(arr.shape)
    c_float = float(c)
    if Fraction(c_float) == c and not _same_bits(out, arr * c_float):
        raise AssertionError("RN(a · n/20) khác phép nhân double với hệ số chính xác")
    out.setflags(write=False)
    return out


def scenario_of(key: tuple[int, int, int]) -> str | None:
    """Tên kịch bản sinh ra bộ có khóa ``key``.

    Khóa chính thức hoặc khóa mở rộng quy mô ``(1, n, k)``: ``SCENARIOS[k]``. Khóa mục đích 2, 3, 5:
    ``"deu"``. Khóa mục đích 1 khác: ``None`` (không thuộc thiết kế; không sinh được).
    """
    purpose, _, k = data_key(*key)
    if purpose != PURPOSE_TEST:
        return "deu"
    return SCENARIOS[k] if is_official_key(key) or is_scalability_key(key) else None


def data_rng(key: tuple[int, int, int]) -> np.random.Generator:
    """``Generator(PCG64(SeedSequence(khóa)))`` cho khóa dữ liệu."""
    key = data_key(*key)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def _directions() -> tuple[np.ndarray, np.ndarray]:
    """``u = (cos theta, sin theta)`` và ``u_perp = (-sin theta, cos theta)`` với ``theta = THETA``."""
    c, s = math.cos(THETA), math.sin(THETA)
    return np.array([c, s]), np.array([-s, c])


def _disk(rng: np.random.Generator, centre: np.ndarray, radius: float, m: int) -> np.ndarray:
    """``m`` điểm đều trong hình tròn: rút ``rho`` (m số) rồi ``phi`` (m số)."""
    rho = rng.random(m)
    phi = rng.random(m)
    r = radius * np.sqrt(rho)
    angle = 2.0 * np.pi * phi
    return centre + r[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def draw_scenario(rng: np.random.Generator, n: int, scenario: str) -> dict[str, np.ndarray]:
    """Rút ``a, sigma, v, p, q`` của một kịch bản theo thứ tự ở ``DRAW_ORDERS``.

    Dùng được với mọi ``n >= 1`` (``hai_cum`` và ``cum_va_kho_le`` cần ``n >= 2``) để kiểm tra
    quy tắc chia nhóm; :func:`generate_instance` chỉ gọi với khóa hợp lệ của thiết kế.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"kịch bản phải thuộc {SCENARIOS}, nhận {scenario!r}")
    n = _as_int(n, "n")
    if n < 1 or (scenario in ("hai_cum", "cum_va_kho_le") and n < 2):
        raise ValueError(f"kịch bản {scenario!r} không sinh được với n = {n}")
    h = (n + 1) // 2  # ceil(n/2): nhóm đầu
    u, u_perp = _directions()
    sigma = None
    if scenario in ("deu", "deu_hai_nhom_san_sang"):
        a = rng.uniform(A_LOW, A_HIGH, size=(n, 2))
        if scenario == "deu_hai_nhom_san_sang":
            early = rng.integers(0, S_EARLY * n, size=h, endpoint=True)
            late = rng.integers(S_LATE * n, SIGMA_PER_JOB * n, size=n - h, endpoint=True)
            sigma = np.concatenate((early, late))
    elif scenario == "hai_cum":
        rho = rng.random(n)
        phi = rng.random(n)
        centres = np.where((np.arange(n) < h)[:, None], -D1 * u, D1 * u)
        r = R1 * np.sqrt(rho)
        angle = 2.0 * np.pi * phi
        a = centres + r[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    elif scenario == "cum_va_kho_le":
        a = np.vstack((_disk(rng, -D2 * u, R2, n - 1), E_ISOLATED * u))
    else:  # gan_thang_hang
        t = rng.uniform(-T_LINE, T_LINE, size=n)
        s = rng.uniform(-W_LINE, W_LINE, size=n)
        a = t[:, None] * u + s[:, None] * u_perp
    if sigma is None:
        sigma = rng.integers(0, SIGMA_PER_JOB * n, size=n, endpoint=True)
    v = rng.uniform(V_LOW, V_HIGH, size=n)
    p = rng.integers(P_LOW, P_HIGH, size=n, endpoint=True)
    q = rng.uniform(Q_LOW, Q_HIGH, size=n)
    return {"a": a, "sigma": sigma, "v": v, "p": p, "q": q}


# ---------------------------------------------------------------------------
# Bộ dữ liệu
# ---------------------------------------------------------------------------


def _check_q_config(q_config: str) -> str:
    if q_config not in Q_CONFIGS:
        raise ValueError(f"q_config phải thuộc {Q_CONFIGS}, nhận {q_config!r}")
    return q_config


def _float_array(values: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "fiu":
        raise TypeError(f"{name} phải là mảng số thực, nhận kiểu {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name} phải có hình dạng {shape}, nhận {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} phải hữu hạn")
    out.setflags(write=False)
    return out


def _int_array(values: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu":
        raise TypeError(f"{name} phải là mảng số nguyên, nhận kiểu {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name} phải có hình dạng {shape}, nhận {arr.shape}")
    if np.any(arr > np.iinfo(np.int64).max):
        raise ValueError(f"{name} vượt phạm vi int64")
    out = np.array(arr, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


def _same_bits(x: np.ndarray, y: np.ndarray) -> bool:
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


@dataclass(frozen=True, eq=False)
class Instance:
    """Một bộ dữ liệu: kho ``a`` (n, 2), ``sigma``, ``v``, ``p``, ``q``.

    Các mảng được sao chép và đặt chỉ đọc. Hai bộ bằng nhau khi cùng khóa, cùng cấu hình ``q`` và
    mọi mảng trùng nhau từng bit. ``numpy_version`` và ``format_version`` (1, 2: bộ gốc; 3: bộ miền
    co giãn) dùng để truy vết, không dùng khi so sánh. Bộ phiên bản 3 có thể ghi tệp gốc
    (``source_file``, ``source_sha256``).
    """

    key: tuple[int, int, int]
    q_config: str
    a: np.ndarray
    sigma: np.ndarray
    v: np.ndarray
    p: np.ndarray
    q: np.ndarray
    numpy_version: str | None = field(default=None)
    format_version: int = field(default=FORMAT_VERSION)
    source_file: str | None = field(default=None)
    source_sha256: str | None = field(default=None)

    def __post_init__(self) -> None:
        key = data_key(*self.key)
        q_config = _check_q_config(self.q_config)
        if type(self.format_version) is not int or self.format_version not in _READABLE_VERSIONS:
            raise ValueError(f"format_version phải thuộc {_READABLE_VERSIONS}, nhận {self.format_version!r}")
        if self.format_version == FORMAT_VERSION_SCALED:
            if not (is_official_key(key) or is_scalability_key(key)):
                raise ValueError(f"bộ miền co giãn cần khóa chính thức hoặc mở rộng quy mô, nhận {key}")
            if (self.source_file is None) != (self.source_sha256 is None):
                raise ValueError("source_file và source_sha256 phải cùng có hoặc cùng không")
            if self.source_file is not None and not (
                    isinstance(self.source_file, str) and self.source_file
                    and isinstance(self.source_sha256, str) and _SHA256_RE.fullmatch(self.source_sha256)):
                raise ValueError("source_file phải là chuỗi khác rỗng, source_sha256 là 64 chữ số hex thường")
        elif self.source_file is not None or self.source_sha256 is not None:
            raise ValueError(f"chỉ bộ miền co giãn (phiên bản {FORMAT_VERSION_SCALED}) mới ghi tệp gốc")
        n = key[1]
        a = _float_array(self.a, (n, 2), "a")
        sigma = _int_array(self.sigma, (n,), "sigma")
        v = _float_array(self.v, (n,), "v")
        p = _int_array(self.p, (n,), "p")
        q = _float_array(self.q, (n,), "q")
        # Ràng buộc của mô hình.
        if np.any(sigma < 0):
            raise ValueError("sigma phải >= 0")
        if np.any(v <= 0.0):
            raise ValueError("v phải > 0")
        if np.any(p < 1):
            raise ValueError("p phải >= 1")
        if np.any(q <= 0.0) or np.any(q > 1.0):
            raise ValueError("q phải thuộc (0, 1]")
        if q_config == "q_one" and not np.all(q == 1.0):
            raise ValueError("cấu hình 'q_one' đòi q_i = 1 với mọi i")
        if self.numpy_version is not None and not isinstance(self.numpy_version, str):
            raise TypeError("numpy_version phải là chuỗi hoặc None")
        for name, value in (("key", key), ("a", a), ("sigma", sigma), ("v", v), ("p", p), ("q", q)):
            object.__setattr__(self, name, value)

    @property
    def n(self) -> int:
        return self.key[1]

    @property
    def scenario(self) -> str | None:
        """Quy luật đã sinh dữ liệu: ``"deu"`` với định dạng phiên bản 1; :func:`scenario_of` của khóa
        với phiên bản 2.
        """
        return "deu" if self.format_version == 1 else scenario_of(self.key)

    @property
    def theta(self) -> float | None:
        """Góc hướng (radian) của kịch bản: ``THETA`` với ``hai_cum``, ``cum_va_kho_le``,
        ``gan_thang_hang``; ``None`` với các kịch bản khác."""
        return THETA if self.scenario in THETA_SCENARIOS else None

    @property
    def is_legacy(self) -> bool:
        """Dữ liệu theo định dạng cũ (phiên bản 1)."""
        return self.format_version < FORMAT_VERSION

    @property
    def domain_scale(self) -> Fraction:
        """Hệ số co giãn của miền kho: ``n/20`` với bộ miền co giãn (phiên bản 3), 1 với bộ khác."""
        return domain_scale(self.n) if self.format_version == FORMAT_VERSION_SCALED else Fraction(1)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Instance):
            return NotImplemented
        return (
            self.key == other.key
            and self.q_config == other.q_config
            and all(_same_bits(getattr(self, f), getattr(other, f)) for f in _ARRAY_FIELDS)
        )

    __hash__ = None  # type: ignore[assignment]


def generate_instance(purpose: int, n: int, k: int, q_config: str = "main") -> Instance:
    """Sinh bộ dữ liệu cho khóa ``(purpose, n, k)``.

    Mục đích 1 chỉ nhận các khóa chính thức và khóa mở rộng quy mô, sinh theo kịch bản
    ``SCENARIOS[k]``; mục đích 2, 3, 5 sinh theo quy luật đều.
    ``q_config="q_one"`` cho cấu hình đối chứng: cùng ``a``, ``sigma``, ``v``, ``p`` và ``q_i = 1``.
    """
    key = data_key(purpose, n, k)
    q_config = _check_q_config(q_config)
    scenario = scenario_of(key)
    if scenario is None:
        raise ValueError(
            f"khóa thử nghiệm {key} không thuộc 20 bộ chính thức (n thuộc {N_VALUES}) hay 10 bộ mở rộng "
            f"quy mô (n thuộc {SCALABILITY_N_VALUES}), với k thuộc {K_VALUES}"
        )
    arrays = draw_scenario(data_rng(key), key[1], scenario)
    if q_config == "q_one":
        arrays["q"] = np.ones(key[1])
    return Instance(key, q_config, **arrays, numpy_version=np.__version__)


def is_official_instance(instance: Instance) -> bool:
    """Bộ thuộc thiết kế chính: định dạng phiên bản 2 và khóa thuộc :func:`official_keys`."""
    return instance.format_version == FORMAT_VERSION and is_official_key(instance.key)


def is_scalability_instance(instance: Instance) -> bool:
    """Bộ của đợt mở rộng quy mô: định dạng phiên bản 2 **và** khóa thuộc :func:`scalability_keys`."""
    return instance.format_version == FORMAT_VERSION and is_scalability_key(instance.key)


def is_scaled_domain_instance(instance: Instance) -> bool:
    """Bộ của đợt miền co giãn: định dạng phiên bản 3 và khóa thuộc
    :func:`scaled_domain_keys`.
    """
    return instance.format_version == FORMAT_VERSION_SCALED and is_scaled_domain_key(instance.key)


def scale_instance(source: Instance, *, source_file: str | None = None,
                   source_sha256: str | None = None) -> Instance:
    """Bộ miền co giãn (phiên bản 3) dựng từ bộ gốc phiên bản 2 (chính thức hoặc mở rộng quy mô).

    ``a := RN(a^gốc · n/20)`` (:func:`scale_coordinates`); ``sigma``, ``v``, ``p``, ``q``, khóa, cấu hình
    ``q`` và ``numpy_version`` giữ nguyên (cùng mảng, từng bit). ``source_file``, ``source_sha256`` ghi
    tệp gốc để truy vết. Với ``n = 20`` (hệ số 1), mọi mảng trùng bộ gốc.
    """
    if not isinstance(source, Instance):
        raise TypeError(f"cần data.Instance, nhận {type(source).__name__}")
    if not (is_official_instance(source) or is_scalability_instance(source)):
        raise ValueError(f"chỉ co giãn bộ gốc phiên bản 2 chính thức hoặc mở rộng quy mô, nhận khóa {source.key} "
                         f"phiên bản {source.format_version}")
    return Instance(
        source.key, source.q_config, scale_coordinates(source.a, source.n), source.sigma, source.v, source.p,
        source.q, numpy_version=source.numpy_version, format_version=FORMAT_VERSION_SCALED,
        source_file=source_file, source_sha256=source_sha256,
    )


def with_unit_q(instance: Instance) -> Instance:
    """Bản đối chứng ``q_i = 1`` dùng cùng ``a``, ``sigma``, ``v``, ``p`` và cùng nguồn gốc."""
    return Instance(
        instance.key, "q_one", instance.a, instance.sigma, instance.v, instance.p,
        np.ones(instance.n), numpy_version=instance.numpy_version, format_version=instance.format_version,
        source_file=instance.source_file, source_sha256=instance.source_sha256,
    )


def check_generation_domain(instance: Instance) -> None:
    """Kiểm tra các trường nằm trong miền giá trị đóng (báo ValueError nếu sai).

    Đoạn đóng là cần thiết vì ``Generator.uniform`` có thể trả về đúng biên trên do làm tròn. Với bộ
    miền co giãn, miền kho là ``[-25n, 25n]^2``.
    """
    n = instance.n
    problems = []
    c = instance.domain_scale
    a_low, a_high = Fraction(A_LOW) * c, Fraction(A_HIGH) * c  # chính xác: 500 · n/20 = 25n
    if a_low.denominator == 1 and a_high.denominator == 1 and abs(a_high) <= 2**53:
        a_low, a_high = float(a_low), float(a_high)
    else:
        raise ValueError(f"nửa cạnh miền {a_high} của n = {n} không phải số nguyên biểu diễn chính xác")
    if not np.all((instance.a >= a_low) & (instance.a <= a_high)):
        problems.append(f"a ngoài [{a_low}, {a_high}]")
    if not np.all((instance.sigma >= 0) & (instance.sigma <= SIGMA_PER_JOB * n)):
        problems.append(f"sigma ngoài {{0, ..., {SIGMA_PER_JOB * n}}}")
    if not np.all((instance.v >= V_LOW) & (instance.v <= V_HIGH)):
        problems.append(f"v ngoài [{V_LOW}, {V_HIGH}]")
    if not np.all((instance.p >= P_LOW) & (instance.p <= P_HIGH)):
        problems.append(f"p ngoài {{{P_LOW}, ..., {P_HIGH}}}")
    if instance.q_config == "main" and not np.all((instance.q >= Q_LOW) & (instance.q <= Q_HIGH)):
        problems.append(f"q ngoài [{Q_LOW}, {Q_HIGH}]")
    if problems:
        raise ValueError("dữ liệu ngoài miền Mục 3.4.2: " + "; ".join(problems))


def check_scenario_features(instance: Instance) -> None:
    """Kiểm tra đặc trưng hình học của kịch bản ứng với khóa; báo ValueError nếu sai.

    ``hai_cum``: mỗi kho cách tâm nhóm không quá ``R1`` và hai nhóm cách nhau ít nhất
    ``2 D1 - 2 R1``. ``cum_va_kho_le``: cụm chính trong hình tròn ``R2``, kho cuối cách
    ``E_ISOLATED u`` không quá sai số. ``gan_thang_hang``: ``|a_i . u| <= T_LINE`` và
    ``|a_i . u_perp| <= W_LINE``. ``deu_hai_nhom_san_sang``: ``sigma`` của hai nhóm nằm đúng khoảng.
    Khoảng cách được so với sai số tuyệt đối ``1e-9``. Với bộ miền co giãn, mọi độ dài hình học và sai
    số được nhân với ``n/20``; ``sigma`` không đổi.
    """
    scenario = instance.scenario
    n = instance.n
    a = instance.a
    h = (n + 1) // 2
    u, u_perp = _directions()
    c = float(instance.domain_scale)  # 1.0 với bộ phiên bản 1, 2
    tol = _GEOMETRY_TOL * c
    d1, r1, d2, r2, e_iso = D1 * c, R1 * c, D2 * c, R2 * c, E_ISOLATED * c
    t_line, w_line = T_LINE * c, W_LINE * c
    problems = []
    if scenario == "hai_cum":
        if n < 2:
            problems.append("hai_cum cần n >= 2")
        else:
            for rows, centre in ((a[:h], -d1 * u), (a[h:], d1 * u)):
                if np.max(np.hypot(*(rows - centre).T)) > r1 + tol:
                    problems.append("có kho nằm ngoài hình tròn của nhóm")
            gap = np.min(np.hypot(*(a[:h, None, :] - a[None, h:, :]).transpose(2, 0, 1)))
            if gap < 2 * d1 - 2 * r1 - tol:
                problems.append(f"hai cụm cách nhau {gap} < {2 * d1 - 2 * r1}")
    elif scenario == "cum_va_kho_le":
        if n < 2:
            problems.append("cum_va_kho_le cần n >= 2")
        else:
            main, isolated = a[:-1], a[-1]
            if np.max(np.hypot(*(main + d2 * u).T)) > r2 + tol:
                problems.append("có kho của cụm chính nằm ngoài hình tròn")
            if math.hypot(*(isolated - e_iso * u)) > tol:
                problems.append(f"kho biệt lập {isolated.tolist()} lệch khỏi {(e_iso * u).tolist()}")
            gap = np.min(np.hypot(*(main - isolated).T))
            if gap < d2 + e_iso - r2 - tol:
                problems.append(f"kho biệt lập cách cụm chính {gap} < {d2 + e_iso - r2}")
    elif scenario == "gan_thang_hang":
        if np.max(np.abs(a @ u)) > t_line + tol or np.max(np.abs(a @ u_perp)) > w_line + tol:
            problems.append("có kho lệch khỏi dải quanh đường thẳng")
    elif scenario == "deu_hai_nhom_san_sang":
        early, late = instance.sigma[:h], instance.sigma[h:]
        if not np.all((early >= 0) & (early <= S_EARLY * n)):
            problems.append(f"sigma nhóm sớm ngoài {{0, ..., {S_EARLY * n}}}")
        if not np.all((late >= S_LATE * n) & (late <= SIGMA_PER_JOB * n)):
            problems.append(f"sigma nhóm muộn ngoài {{{S_LATE * n}, ..., {SIGMA_PER_JOB * n}}}")
    if problems:
        raise ValueError(f"bộ {instance.key} không đúng đặc trưng kịch bản {scenario!r}: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# Lưu và đọc (JSON)
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = {"format", "version", "key", "q_config", "n", *_ARRAY_FIELDS}
_OPTIONAL_FIELDS = {"numpy_version", "generator", "draw_order", "scenario", "theta",
                    "domain_scale", "domain_half_side", "source", "transform"}
_V2_ONLY_FIELDS = ("scenario", "theta")
_V3_ONLY_FIELDS = ("domain_scale", "domain_half_side", "source")


def instance_to_dict(instance: Instance) -> dict[str, Any]:
    """Biểu diễn JSON của bộ dữ liệu theo **định dạng nguồn gốc** của nó; số thực là ``float``,
    số nguyên là ``int``.

    Phiên bản 2 ghi thêm ``scenario`` và ``theta`` (radian; ``null`` khi kịch bản không có hướng).
    Bộ có nguồn gốc phiên bản 1 được ghi lại đúng bố cục phiên bản 1 (không có hai trường đó).
    Phiên bản 3 (miền co giãn) ghi thêm ``domain_scale = [n, 20]``, ``domain_half_side = 25n``,
    ``source = {"file", "sha256"}`` (bắt buộc) và ``transform`` (mô tả phép co giãn).
    """
    scenario = instance.scenario
    if instance.format_version == FORMAT_VERSION_SCALED and instance.source_file is None:
        raise ValueError("bộ miền co giãn chỉ được ghi tệp khi có tệp gốc (source_file, source_sha256)")
    out: dict[str, Any] = {
        "format": FORMAT,
        "version": instance.format_version,
        "key": list(instance.key),
        "q_config": instance.q_config,
        "n": instance.n,
    }
    if instance.format_version >= 2:
        out["scenario"] = scenario
        out["theta"] = instance.theta
    if instance.format_version == FORMAT_VERSION_SCALED:
        half = domain_half_side(instance.n)
        out["domain_scale"] = [instance.n, DOMAIN_REFERENCE_N]
        out["domain_half_side"] = int(half) if half.denominator == 1 else float(half)
        out["source"] = {"file": instance.source_file, "sha256": instance.source_sha256}
        out["transform"] = _SCALE_TRANSFORM_NOTE
    out.update({
        "a": instance.a.tolist(),
        "sigma": instance.sigma.tolist(),
        "v": instance.v.tolist(),
        "p": instance.p.tolist(),
        "q": instance.q.tolist(),
        "numpy_version": instance.numpy_version,
        "generator": _GENERATOR_NOTE,
        "draw_order": DRAW_ORDERS.get(scenario),
    })
    return out


_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _json_int(value: Any, name: str) -> int:
    """Số nguyên JSON trong phạm vi int64; ngoài phạm vi báo ValueError (không để OverflowError lọt ra)."""
    if type(value) is not int:
        raise ValueError(f"{name}: cần số nguyên JSON, nhận {value!r}")
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise ValueError(f"{name}: số nguyên ngoài phạm vi int64")
    return value


def _json_float(value: Any, name: str) -> float:
    """Số JSON đổi sang double; số nguyên quá lớn cho double báo ValueError thay vì OverflowError."""
    if type(value) not in (int, float):
        raise ValueError(f"{name}: cần số JSON, nhận {value!r}")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{name}: số nguyên quá lớn, không biểu diễn được bằng double") from None


def _json_list(value: Any, length: int, name: str) -> list:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name}: cần danh sách độ dài {length}")
    return value


def instance_from_dict(data: Any) -> Instance:
    """Dựng lại bộ dữ liệu từ biểu diễn JSON (phiên bản 1, 2 hoặc 3), kiểm tra cấu trúc và kiểu.

    Phiên bản 2 bắt buộc ``scenario`` và ``theta``. Phiên bản 1 không có hai trường này. Phiên bản 3
    (miền co giãn) cần thêm ``domain_scale == [n, 20]``, ``domain_half_side == 25n`` và ``source``
    gồm ``file`` và ``sha256``.
    """
    if not isinstance(data, dict):
        raise ValueError("tệp dữ liệu phải là một đối tượng JSON")
    missing = _REQUIRED_FIELDS - data.keys()
    unknown = data.keys() - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
    if missing or unknown:
        raise ValueError(f"trường thiếu {sorted(missing)}, trường lạ {sorted(unknown)}")
    if data["format"] != FORMAT or data["version"] not in _READABLE_VERSIONS or type(data["version"]) is not int:
        raise ValueError(f"định dạng không hỗ trợ: {data['format']!r} phiên bản {data['version']!r}")
    key_list = _json_list(data["key"], 3, "key")
    key = data_key(*(_json_int(x, "key") for x in key_list))
    version = data["version"]
    if version != FORMAT_VERSION_SCALED:
        present = [f for f in (*_V3_ONLY_FIELDS, "transform") if f in data]
        if present:
            raise ValueError(f"định dạng phiên bản {version} không có trường {present}")
    source_file = source_sha256 = None
    if version == 1:
        present = [f for f in _V2_ONLY_FIELDS if f in data]
        if present:
            raise ValueError(f"định dạng phiên bản 1 không có trường {present}")
    else:
        missing_v2 = [f for f in _V2_ONLY_FIELDS if f not in data]
        if missing_v2:
            raise ValueError(f"định dạng phiên bản {version} cần trường {missing_v2}")
        if version == FORMAT_VERSION_SCALED:
            missing_v3 = [f for f in _V3_ONLY_FIELDS if f not in data]
            if missing_v3:
                raise ValueError(f"định dạng phiên bản {version} cần trường {missing_v3}")
            if not (is_official_key(key) or is_scalability_key(key)):
                raise ValueError(f"bộ miền co giãn cần khóa chính thức hoặc mở rộng quy mô, nhận {key}")
            scale = data["domain_scale"]
            if not (isinstance(scale, list) and len(scale) == 2 and all(type(t) is int for t in scale)
                    and scale == [key[1], DOMAIN_REFERENCE_N]):
                raise ValueError(f"domain_scale phải là [{key[1]}, {DOMAIN_REFERENCE_N}], nhận {scale!r}")
            half = data["domain_half_side"]
            if type(half) not in (int, float) or half != domain_half_side(key[1]):
                raise ValueError(f"domain_half_side phải bằng {domain_half_side(key[1])}, nhận {half!r}")
            source = data["source"]
            if not (isinstance(source, dict) and set(source) == {"file", "sha256"}
                    and isinstance(source["file"], str) and source["file"]
                    and isinstance(source["sha256"], str) and _SHA256_RE.fullmatch(source["sha256"])):
                raise ValueError("source phải gồm đúng 'file' (chuỗi khác rỗng) và 'sha256' (64 chữ số hex thường)")
            if "transform" in data and data["transform"] != _SCALE_TRANSFORM_NOTE:
                raise ValueError("trường transform không khớp phép co giãn đã quy định")
            source_file, source_sha256 = source["file"], source["sha256"]
        scenario = scenario_of(key)
        if data["scenario"] != scenario:
            raise ValueError(f"trường scenario {data['scenario']!r} không khớp khóa {key} ({scenario!r})")
        theta = data["theta"]
        if scenario in THETA_SCENARIOS:
            # So sánh trực tiếp (int và float so sánh chính xác, không ép kiểu) để số rất lớn không gây OverflowError.
            if type(theta) not in (int, float) or theta != THETA:
                raise ValueError(f"trường theta khác THETA = {THETA!r} (radian) của kịch bản {scenario!r}")
        elif theta is not None:
            raise ValueError(f"kịch bản {scenario!r} không có hướng: trường theta phải là null")
    n = _json_int(data["n"], "n")
    if n != key[1]:
        raise ValueError(f"n = {n} không khớp khóa {key}")
    a = [
        [_json_float(c, "a") for c in _json_list(row, 2, "a[i]")]
        for row in _json_list(data["a"], n, "a")
    ]
    sigma = [_json_int(x, "sigma") for x in _json_list(data["sigma"], n, "sigma")]
    v = [_json_float(x, "v") for x in _json_list(data["v"], n, "v")]
    p = [_json_int(x, "p") for x in _json_list(data["p"], n, "p")]
    q = [_json_float(x, "q") for x in _json_list(data["q"], n, "q")]
    numpy_version = data.get("numpy_version")
    if numpy_version is not None and not isinstance(numpy_version, str):
        raise ValueError("numpy_version: cần chuỗi hoặc null")
    return Instance(
        key, data["q_config"],
        np.array(a, dtype=np.float64), np.array(sigma, dtype=np.int64),
        np.array(v, dtype=np.float64), np.array(p, dtype=np.int64), np.array(q, dtype=np.float64),
        numpy_version=numpy_version, format_version=version,
        source_file=source_file, source_sha256=source_sha256,
    )


def save_instance(instance: Instance, path: str | Path, *, overwrite: bool = False) -> None:
    """Ghi bộ dữ liệu ra tệp JSON (UTF-8) theo định dạng của bộ (:func:`instance_to_dict`).

    Mặc định không ghi đè tệp đã có.
    """
    text = json.dumps(instance_to_dict(instance), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "w" if overwrite else "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _reject_constant(token: str) -> float:
    raise ValueError(f"tệp dữ liệu chứa giá trị không hữu hạn {token!r}")


def load_instance(path: str | Path, *, check_domain: bool = True) -> Instance:
    """Đọc bộ dữ liệu từ tệp JSON (phiên bản 1, 2 hoặc 3).

    Mặc định kiểm tra thêm miền giá trị (:func:`check_generation_domain`) và đặc trưng của kịch bản
    (:func:`check_scenario_features`). Tệp phiên bản 3 được kiểm tra trên miền ``[-25n, 25n]^2``.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=_reject_constant)
    instance = instance_from_dict(data)
    if check_domain:
        check_generation_domain(instance)
        check_scenario_features(instance)
    return instance
