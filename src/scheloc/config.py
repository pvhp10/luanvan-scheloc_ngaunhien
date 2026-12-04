"""Ngân sách thực nghiệm dùng chung cho BSSS, PSO và DE."""

POPULATION_SIZE = 20  # PSO và DE
DEFAULT_ROUNDS = 120  # Số vòng cập nhật sau khởi tạo của PSO và DE
MILESTONE_CALLS = POPULATION_SIZE * (1 + DEFAULT_ROUNDS)  # Mốc báo cáo, kể cả BSSS
