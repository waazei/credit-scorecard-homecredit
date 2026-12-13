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

## Mở rộng: scorecard cho khách "hồ sơ mỏng"

Nhiều người vay ở Việt Nam chưa từng có khoản vay nào, nên không có lịch sử tín dụng ở CIC.
Các công ty tài chính tiêu dùng phải chấm điểm họ bằng dữ liệu thay thế. Phần mở rộng
(`thin_file_analysis.py`) trả lời ba câu hỏi: không có lịch sử tín dụng thì mất bao nhiêu
sức dự báo, dữ liệu thay thế lấy lại được bao nhiêu, và mô hình có bất lợi cho người thu nhập
thấp hay không.

### Cách làm

105 biến ứng viên được chia thành bốn nhóm (`output/thin_file/feature_groups.csv`):

| Nhóm | Số biến | Ví dụ |
| --- | --- | --- |
| Hồ sơ vay cơ bản | 24 | tuổi, thâm niên, nghề nghiệp, học vấn, số tiền vay, giá hàng |
| Dữ liệu thay thế | 44 | điện thoại và email (7), mạng lưới xã hội (4), nơi ở và khu vực (27), hành vi nộp hồ sơ và giấy tờ (6) |
| Lịch sử tín dụng | 34 | bureau (16), số lần tra cứu bureau (6), hồ sơ vay cũ tại Home Credit (12) |
| Điểm tín dụng bên ngoài | 3 | EXT_SOURCE_1/2/3 |

Năm scorecard dùng cùng quy trình chia nhóm, chọn biến và cùng tập train/test, chỉ khác nhau
ở nhóm biến được phép dùng. Khoảng tin cậy 95% lấy từ 500 lần bootstrap ghép cặp trên tập test.

### Kết quả: dữ liệu thay thế chỉ lấy lại khoảng 1/5 sức dự báo bị mất

| Mô hình | Nhóm biến được dùng | Số biến | Gini test (KTC 95%) | Gini ở khách không có bureau |
| --- | --- | --- | --- | --- |
| M1 | Hồ sơ cơ bản | 9 | 0,302 (0,290–0,315) | 0,295 |
| M2 | M1 + dữ liệu thay thế | 15 | 0,339 (0,328–0,351) | 0,338 |
| M3 | M2 + lịch sử tín dụng | 20 | 0,407 (0,396–0,419) | 0,356 |
| M4 | M3 + điểm bên ngoài (đầy đủ) | 20 | 0,496 (0,483–0,506) | 0,420 |
| M5 | M2 + điểm bên ngoài | 17 | 0,478 (0,466–0,489) | 0,405 |

- Khi chỉ có hồ sơ mỏng (M2 so với M4), mô hình mất 0,156 Gini (KTC 95%: 0,144–0,166).
- Dữ liệu thay thế lấy lại **19%** khoảng cách Gini giữa M1 và M4 (KTC 95%: 16–22%). Nếu không
  tính điểm bên ngoài (so với M3), con số là 35% (30–41%).
- Thêm điểm tín dụng bên ngoài vào M2 (mô hình M5) lấy lại **91%** khoảng cách (89–93%). Ở bộ
  dữ liệu này, mua được một điểm tín dụng từ bên thứ ba đáng giá hơn toàn bộ dữ liệu thay thế.
- Sáu biến thay thế được M2 chọn: xếp hạng vùng sống, số năm từ lần đổi số điện thoại, số năm
  từ lần đổi giấy tờ tuỳ thân, số tầng toà nhà, số năm từ lần đổi đăng ký cư trú, và cờ địa chỉ
  thường trú khác thành phố đang sống. Không biến mạng lưới xã hội nào được chọn.
- Trong 13.184 khách test thực sự không có dữ liệu bureau (tỷ lệ vỡ nợ 9,8%), M2 đạt Gini
  0,338 so với 0,420 của M4.

![Gini của chuỗi mô hình](figures/thin_file_gini.png)

### Công bằng với nhóm thu nhập thấp

Nhóm thu nhập thấp gồm những người có `AMT_INCOME_TOTAL` ≤ 112.500 (phân vị 25% trên tập
train, chiếm 32,8% tập test). Tỷ lệ vỡ nợ thực tế của nhóm này gần bằng nhóm còn lại (8,3% so
với 8,0%). Mỗi mô hình duyệt 80% hồ sơ, ngưỡng đặt trên tập train.

| Mô hình | Tỷ lệ duyệt: thu nhập thấp / còn lại | Tỷ số tỷ lệ duyệt (AIR) | Chênh lệch tỷ lệ duyệt khách tốt | PD dự báo / thực tế: thu nhập thấp; còn lại |
| --- | --- | --- | --- | --- |
| M4 đầy đủ | 77,4% / 80,9% | 0,96 (0,95–0,96) | −3,5 điểm % (−3,9 đến −2,9) | 1,06; 0,97 |
| M2 hồ sơ mỏng | 74,4% / 82,5% | 0,90 (0,89–0,91) | −7,8 điểm % (−8,4 đến −7,3) | 1,09; 0,96 |
| M2c hồ sơ mỏng, hiệu chỉnh | 77,8% / 80,9% | 0,96 (0,96–0,97) | −3,0 điểm % (−3,6 đến −2,4) | 1,02; 0,99 |

- Mọi mô hình đều qua ngưỡng 4/5 (AIR > 0,8). Tuy vậy, mô hình hồ sơ mỏng làm khoảng cách duyệt
  khách tốt tăng gấp đôi: khách tốt thu nhập thấp bị duyệt ít hơn 7,8 điểm %.
- Nguyên nhân là mô hình M2 thổi phồng xác suất vỡ nợ của nhóm thu nhập thấp thêm 9%. Không
  mô hình nào dùng trực tiếp biến thu nhập, nên độ lệch này nhiều khả năng đến từ các biến
  tương quan với thu nhập như giá hàng, nghề nghiệp, học vấn, tuổi xe.
- M2c hiệu chỉnh lại PD của M2 trên tập train bằng logit(PD) và cờ thu nhập thấp. Cách này đưa
  chênh lệch duyệt khách tốt về −3,0 điểm % mà không làm giảm Gini (0,341). Đổi lại, tỷ lệ vỡ nợ
  trong số khách thu nhập thấp được duyệt tăng từ 6,0% lên 6,2%, ngang nhóm còn lại (6,1%).

![Công bằng theo nhóm thu nhập](figures/thin_file_fairness.png)

### Giới hạn

- Dữ liệu thay thế ở đây chỉ là các biến có sẵn trong hồ sơ Home Credit. Dữ liệu viễn thông, ví
  điện tử hay hoá đơn điện nước thực sự có thể cho kết quả khác.
- Không rõ EXT_SOURCE được tính từ đâu. Nếu chúng dựa trên dữ liệu bureau, kịch bản M5 không khả thi
  với khách thực sự chưa có lịch sử tín dụng.
- Giả lập hồ sơ mỏng bằng cách bỏ biến vẫn huấn luyện trên những người có lịch sử tín dụng; nhóm
  thực sự chưa từng vay có thể khác (ví dụ tỷ lệ vỡ nợ 9,8% so với 8,1%).
- Khoảng tin cậy chỉ phản ánh dao động của tập test, chưa tính dao động khi huấn luyện lại.

## Cấu trúc thư mục

```
├── home_credit_scorecard.py   # scorecard gốc
├── thin_file_analysis.py      # mở rộng: hồ sơ mỏng và công bằng
├── requirements.txt
├── figures/
│   ├── scorecard_validation.png
│   ├── thin_file_gini.png
│   └── thin_file_fairness.png
├── output/                    # kết quả do script tạo ra
│   ├── scorecard.csv                 # thẻ điểm: điểm của từng nhóm của 20 biến
│   ├── binning_model_variables.csv   # bảng chia nhóm, WoE, IV
│   ├── model_coefficients.csv        # hệ số, p-value, IV, CSI
│   ├── score_bands_test.csv          # tỷ lệ vỡ nợ theo 10 nhóm điểm
│   ├── iv_all_variables.csv          # IV của mọi biến ứng viên
│   └── thin_file/
│       ├── feature_groups.csv               # nhóm của từng biến, IV, có trong mô hình nào
│       ├── model_comparison.csv             # Gini, KTC, KS, biến của từng mô hình
│       ├── recovery.csv                     # tỷ lệ khôi phục Gini và KTC
│       ├── subgroups.csv                    # cỡ mẫu, tỷ lệ vỡ nợ của các nhóm con
│       ├── fairness_low_income.csv          # chỉ số công bằng theo nhóm thu nhập
│       ├── fairness_by_income_quintile.csv  # theo ngũ phân vị thu nhập
│       └── summary.json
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
python thin_file_analysis.py --data data --out output/thin_file --figures figures
```

Scorecard gốc chạy dưới 1 phút, phần hồ sơ mỏng khoảng 3 phút (500 lần bootstrap) trên máy 4 GB RAM.

## Hạn chế

- Ba điểm nguồn ngoài `EXT_SOURCE_1/2/3` đóng góp nhiều nhất nhưng không được Home Credit mô tả.
- Chỉ kiểm định ngẫu nhiên (out-of-sample), chưa có out-of-time vì dữ liệu không có ngày nộp hồ sơ.
- Chưa dùng `installments_payments`, `POS_CASH_balance`, `credit_card_balance`, `bureau_balance`.
