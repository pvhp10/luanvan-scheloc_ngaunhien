# Bài toán lập lịch - vị trí ngẫu nhiên trên mặt phẳng

Mã nguồn thuật toán và dữ liệu thử nghiệm của luận văn tốt nghiệp (Đại học Cần Thơ).
Bài toán: đặt một máy trên mặt phẳng sao cho kỳ vọng makespan tối ưu nhỏ nhất,
với khoảng cách Manhattan (`l1`) hoặc Euclid (`l2`).

## Các tệp

| Tệp | Chức năng |
|---|---|
| `chay.py` | Chương trình chính: chọn thuật toán, bộ dữ liệu, chuẩn khoảng cách và chạy |
| `src/scheloc/bsss.py` | Thuật toán BSSS có chứng nhận, gồm cắt tỉa theo bao lồi |
| `src/scheloc/pso.py` | Thuật toán PSO |
| `src/scheloc/de.py` | Thuật toán DE |
| `src/scheloc/dp.py` | Quy hoạch động trên lưới thời gian, tính kỳ vọng makespan |
| `src/scheloc/evaluator.py` | Tính cận của hàm mục tiêu tại một vị trí và trên một ô |
| `src/scheloc/rounding.py` | Làm tròn có hướng, chọn bước lưới, cận thời điểm sẵn sàng |
| `src/scheloc/data.py` | Đọc và kiểm tra bộ dữ liệu |
| `src/scheloc/config.py`, `__init__.py` | Tham số dùng chung, khai báo gói |
| `data/` | 30 bộ dữ liệu: n = 10, 20, 50, 100, 200, 500, mỗi n gồm 5 cấu hình k = 0, ..., 4 |
| `requirements.txt` | Thư viện cần cài |

## Cài đặt

Kết quả trong luận văn được chạy với Python 3.13.3 và NumPy 2.5.5 trên Windows 11.

```
pip install -r requirements.txt
```

## Chạy

```
# BSSS trên bộ n = 20, k = 0, cả hai chuẩn
python chay.py --thuat-toan bsss --n 20 --k 0

# BSSS trên cả 30 bộ, lưu ra tệp
python chay.py --thuat-toan bsss --tat-ca --luu bsss.csv

# PSO, một bộ, seed 1
python chay.py --thuat-toan pso --n 20 --k 0 --chuan l2 --seed 1

# DE, một bộ, ba seed
python chay.py --thuat-toan de --n 20 --k 0 --chuan l1 --seed 1 2 3
```

Luận văn chạy PSO và DE với seed từ 1 đến 30 trên mỗi bộ và mỗi chuẩn. Thời gian chạy phụ thuộc cấu hình máy.

## Đọc kết quả

| Trường | Ý nghĩa |
|---|---|
| `eps`, `buoc_luoi` | Dung sai tuyệt đối và bước lưới thời gian |
| `L_ref` | Cận dưới toàn cục cuối lượt (BSSS) |
| `U` | Cận trên của giá trị mục tiêu tại vị trí trả về |
| `do_chenh_phan_tram` | 100 (U - L_ref) / L_ref (BSSS) |
| `x1`, `x2` | Vị trí đặt máy trả về |
| `so_lan_goi_dp`, `thoi_gian_giay` | Số lần gọi quy hoạch động và thời gian chạy |
