# Scorecard tín dụng – Home Credit Default Risk

Xây dựng scorecard tín dụng theo phương pháp WoE – hồi quy logistic trên bộ dữ liệu
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle),
kết hợp bảng hồ sơ hiện tại với lịch sử tín dụng từ `bureau` và `previous_application`.

## Kết quả

| Chỉ số | Train (215.257 hồ sơ) | Test (92.254 hồ sơ) |
| --- | --- | --- |
| AUC | 0,749 | 0,747 |
| Gini | 0,498 | 0,495 |
| KS | 0,370 | 0,369 |
| PSI của điểm (train → test) | – | 0,0002 |

- 20 biến trong mô hình, chọn từ 105 biến ứng viên.
- Thang điểm: 600 điểm ứng với odds tốt:xấu 50:1, cộng 20 điểm (PDO) thì odds tăng gấp đôi.
- 10% hồ sơ điểm thấp nhất (≤ 530) vỡ nợ 25,3%; 10% điểm cao nhất (> 603) vỡ nợ 1,3%.

![Kiểm định scorecard](figures/scorecard_validation.png)

## Quy trình

1. Làm sạch `application_train`, tạo biến tỷ lệ (tín dụng/thu nhập, trả góp/thu nhập, giá hàng/khoản vay…).
2. Tổng hợp 16 biến từ `bureau` và 12 biến từ `previous_application` theo từng khách hàng.
3. Chia train/test 70/30, phân tầng theo `TARGET`, seed 42.
4. Chia nhóm: 20 nhóm phân vị → gộp cho tỷ lệ vỡ nợ đơn điệu, mỗi nhóm ≥ 5% mẫu, tối đa 6 nhóm; tính WoE/IV trên tập train.
5. Chọn biến: IV ≥ 0,02 → loại tương quan WoE ≥ 0,6 → logistic, loại biến sai dấu hoặc p-value > 0,05 → tối đa 20 biến.
6. Quy đổi điểm theo PDO; kiểm định AUC, Gini, KS, PSI, CSI và bảng dải điểm.

Giới tính (`CODE_GENDER`) không được dùng để tránh phân biệt đối xử.

## Cấu trúc thư mục

```
├── home_credit_scorecard.py   # toàn bộ pipeline
├── requirements.txt
├── figures/
│   └── scorecard_validation.png
├── output/                    # kết quả do script tạo ra
│   ├── scorecard.csv                 # thẻ điểm: điểm của từng nhóm của 20 biến
│   ├── binning_model_variables.csv   # bảng chia nhóm, WoE, IV
│   ├── model_coefficients.csv        # hệ số, p-value, IV, CSI
│   ├── score_bands_test.csv          # tỷ lệ vỡ nợ theo 10 nhóm điểm
│   └── iv_all_variables.csv          # IV của mọi biến ứng viên
└── data/                      # KHÔNG đưa lên GitHub, tự tải từ Kaggle
```

## Cách chạy

1. Tải `application_train.csv`, `bureau.csv`, `previous_application.csv` từ
   [trang cuộc thi trên Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)
   và đặt vào thư mục `data/`.
2. Cài thư viện và chạy:

```bash
pip install -r requirements.txt
python home_credit_scorecard.py --data data --out output
```

Script chạy dưới 1 phút trên máy 4 GB RAM.

## Hạn chế

- Ba điểm nguồn ngoài `EXT_SOURCE_1/2/3` đóng góp nhiều nhất nhưng không được Home Credit mô tả.
- Chỉ kiểm định ngẫu nhiên (out-of-sample), chưa có out-of-time vì dữ liệu không có ngày nộp hồ sơ.
- Chưa dùng `installments_payments`, `POS_CASH_balance`, `credit_card_balance`, `bureau_balance`.
