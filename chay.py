"""Chạy BSSS, PSO, DE trên các bộ dữ liệu của luận văn.

Ví dụ:
    python chay.py --thuat-toan bsss --n 20 --k 0
    python chay.py --thuat-toan bsss --tat-ca --luu ket_qua_bsss.csv
    python chay.py --thuat-toan pso --n 20 --k 0 --chuan l2 --seed 1 2 3
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parent
sys.path.insert(0, str(GOC / "src"))

from scheloc import data as D  # noqa: E402
from scheloc import rounding as R  # noqa: E402
from scheloc.bsss import MODE_BAO_LOI, run_bsss  # noqa: E402
from scheloc.de import run_de  # noqa: E402
from scheloc.evaluator import Evaluator  # noqa: E402
from scheloc.pso import run_pso  # noqa: E402

CAC_N = (10, 20, 50, 100, 200, 500)
CAC_K = (0, 1, 2, 3, 4)
# Thành phần "thuật toán" trong khóa sinh số ngẫu nhiên (4, n, k, thuật toán, seed).
MA_THUAT_TOAN = {"pso": 1, "de": 2}


def doc_bo(n, k):
    return D.load_instance(GOC / "data" / f"n{n:03d}_k{k}_{D.SCENARIOS[k]}.json")


def chay_mot_luot(thuat_toan, n, k, chuan, seed):
    bo = doc_bo(n, k)
    # Dung sai eps = L_xl / 1000 (làm tròn xuống) và lưới thời gian tương ứng.
    eps = R.tolerance(R.lxl_lower(bo.q, bo.p), 1000)
    luoi = R.grid_from_tolerance(eps)
    danh_gia = Evaluator.from_instance(bo, chuan, luoi)
    dong = {"thuat_toan": thuat_toan, "n": n, "k": k, "chuan": chuan, "seed": seed,
            "eps": eps, "buoc_luoi": luoi.h}

    if thuat_toan == "bsss":
        kq = run_bsss(danh_gia, eps, mode=MODE_BAO_LOI)
        x = kq.x_c
        dong.update(L_ref=kq.lb_glob, U=kq.u_final,
                    do_chenh_phan_tram=100 * (kq.u_final - kq.lb_glob) / kq.lb_glob)
    else:
        khoa = (4, n, k, MA_THUAT_TOAN[thuat_toan], seed)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(khoa)))
        kq = (run_pso if thuat_toan == "pso" else run_de)(danh_gia, rng)
        x = kq.x_best
        dong.update(U=kq.u)

    dong.update(x1=float(x[0]), x2=float(x[1]), so_lan_goi_dp=kq.n_calls,
                thoi_gian_giay=kq.elapsed, trang_thai=kq.status)
    return dong


def main():
    # Windows dùng mã cp1252 khi đầu ra bị chuyển hướng: ép UTF-8 để in được tiếng Việt.
    for luong in (sys.stdout, sys.stderr):
        if hasattr(luong, "reconfigure"):
            luong.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thuat-toan", choices=("bsss", "pso", "de"), default="bsss")
    ap.add_argument("--n", type=int, nargs="+", choices=CAC_N, default=[20])
    ap.add_argument("--k", type=int, nargs="+", choices=CAC_K, default=[0], help="cấu hình dữ liệu")
    ap.add_argument("--chuan", choices=("l1", "l2"), nargs="+", default=["l1", "l2"])
    ap.add_argument("--seed", type=int, nargs="+", default=[1], help="chỉ dùng cho PSO và DE (luận văn: 1..30)")
    ap.add_argument("--tat-ca", action="store_true", help="chạy mọi n và k")
    ap.add_argument("--luu", help="ghi kết quả ra tệp CSV")
    a = ap.parse_args()

    cac_n = CAC_N if a.tat_ca else a.n
    cac_k = CAC_K if a.tat_ca else a.k
    cac_seed = [None] if a.thuat_toan == "bsss" else a.seed

    ket_qua = []
    for n in cac_n:
        for k in cac_k:
            for chuan in a.chuan:
                for seed in cac_seed:
                    d = chay_mot_luot(a.thuat_toan, n, k, chuan, seed)
                    ket_qua.append(d)
                    print("  ".join(f"{ten}={gia_tri}" for ten, gia_tri in d.items() if gia_tri is not None),
                          flush=True)
                    if a.luu:  # ghi lại sau mỗi lượt để không mất kết quả khi bị ngắt
                        with open(a.luu, "w", newline="", encoding="utf-8-sig") as f:
                            w = csv.DictWriter(f, fieldnames=list(d))
                            w.writeheader()
                            w.writerows(ket_qua)


if __name__ == "__main__":
    main()
