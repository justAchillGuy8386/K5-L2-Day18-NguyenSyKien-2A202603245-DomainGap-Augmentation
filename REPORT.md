# Báo cáo Day 18

Mã số: 2A202603245
Link fork GitHub: https://github.com/justAchillGuy8386/K5-L2-Day18-NguyenSyKien-2A202603245-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab — GPU T4 (device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà từng ảnh bằng công cụ ngoại tuyến và chạy lệnh `python scripts/lab.py labels`, kết quả đối chiếu với nhãn gán sẵn của YOLO26x như sau:

- Tập so cấu hình `test_real` (24 ảnh): còn **107 `car`, 28 `person`** (tổng 135 box) — so với gán sẵn: **giữ nguyên 127, chỉnh 3, thêm 5, xóa 13**.
- Tập huấn luyện `real_train` (30 ảnh): còn **144 `car`, 12 `person`** (tổng 156 box) — so với gán sẵn: **giữ nguyên 153, chỉnh 1, thêm 2, xóa 23**.

Các lỗi phổ biến của nhãn gán sẵn đã phát hiện và xử lý:
- **Gán nhầm nắp ca-pô xe gắn camera thành `car`**: ở mép dưới nhiều ảnh train như `r045.jpg`, `r047.jpg`, `r050.jpg`, `r058.jpg`, `r061.jpg` (và `r019.jpg`, `r030.jpg` ở tập test), YOLO26x tạo 1–2 box `car` lớn phủ lên phần nắp ca-pô của chính xe quay phim; đây là nguyên nhân chính khiến phải xóa tới 23 box ở `real_train`.
- **Gán nhầm người đang đi xe đạp thành `person`**: ở `r011.jpg`, mô hình gán nhãn `person` cho hai người đạp xe ở lề phải (đã xóa theo quy tắc), đồng thời bỏ sót một người đi bộ nhỏ gần giữa ảnh (đã thêm).
- **Bỏ sót vật thể nhỏ/xa và tạo box trùng khi bị che khuất**: phải thêm xe/người bị sót ở `r016.jpg`, `r029.jpg`, `r058.jpg`, `r060.jpg`, và ở `r032.jpg` phải xóa 2 box trùng lặp rồi chỉnh lại 2 box `car` ôm sát phần nhìn thấy.

Trường hợp khó quyết định nhất là vùng bóng tối dưới tán cây bên phải của `r027.jpg`, nơi dáng người đi bộ rất nhỏ, thiếu sáng và lẫn vào nền tối nên khó xác định chính xác số lượng và đường biên (phải xóa 1 box gán lệch và vẽ lại 2 box `person` sát phần nhìn thấy); tương tự ở `r032.jpg`, các xe đỗ chồng lên nhau phía sau vật cản dễ gây phân vân khi tách box. Ngoài ra, tập `real_train` chỉ có 12 box `person` so với 28 `person` trong `test_real`, cho thấy sự mất cân bằng lớp rất rõ nếu chỉ train bằng ảnh thật.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.3 | 66.4 | 38.2 | 81.1 |
| synth_only | 33.7 | 38.7 | 28.7 | 95.5 |

Mô hình `synth_only` học rất tốt trên ảnh mô phỏng (`AP50 synth = 95.5`), nhưng khi đánh giá trên 24 ảnh thật thì `AP50 thật` tụt xuống chỉ còn **33.7**, tạo ra **domain gap 61.8 điểm AP50** (Recall trên ảnh thật chỉ đạt 25.9%, thấp hơn nhiều so với `real_only` đạt 52.3 AP50). Đáng chú ý là ở cả hai baseline, lớp `person` đều thấp hơn nhiều so với `car` (`real_only` chỉ đạt 38.2 cho `person` do `real_train` có rất ít mẫu người).

Quan sát `results/synth_only_misses.jpg`, tình trạng bỏ sót diễn ra nghiêm trọng trên ảnh thật: ở `r028.jpg`, mô hình bỏ sót toàn bộ **16/16 vật thể** (12 `car`, 4 `person`), bao gồm cả chiếc xe bán tải/SUV trắng rất lớn ở góc phải gần camera lẫn hàng xe và người đi bộ phía trước; ở `r011.jpg`, mô hình bỏ sót 8/9 vật thể kể cả chiếc xe tải thùng trắng (Penske) ngay giữa đường và 3 người đi bộ trên vỉa hè; ở `r015.jpg`, mô hình bỏ sót 9/10 vật thể gồm xe bán tải đi trước và các xe/người nằm trong vùng bóng cây tối.

Khác biệt rõ rệt giữa ảnh thật và ảnh mô phỏng tạo ra domain gap này nằm ở cả **điều kiện ánh sáng/thời tiết** lẫn **bối cảnh vật thể**: trong 448 ảnh synthetic của CARLA, có tới 336 ảnh (75%) là cảnh ban đêm, mưa ướt phản chiếu mặt đường hoặc sương mù dày, và mỗi ảnh thường chỉ có 1–2 vật thể lớn đứng tách biệt trên đường trống với kết cấu 3D mịn; ngược lại, toàn bộ ảnh thật đều là cảnh đường phố ban ngày có độ tương phản nắng–bóng cây gắt, ánh phản chiếu kính lái, mật độ xe/người dày đặc (nhiều ảnh có 9–16 vật), kích thước nhỏ ở xa và che khuất nhau liên tục.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

### Lượt 1: `thu1` (trộn 200 ảnh synthetic không lọc)
- **Giả thuyết**: Trộn thêm 200 ảnh synthetic vào 30 ảnh thật (`real: 1`, `synth.count: 200`, không lọc) sẽ bổ sung thêm nhiều mẫu huấn luyện, nhất là lớp `person` vốn rất ít trong `real_train` (12 box), từ đó cải thiện AP50 trên ảnh thật so với `real_only`.
- **Thay đổi so với `real_only`**: Đặt `synth.count = 200`, giữ nguyên `real: 1`, `iterations: 400`, `imgsz: 480`, `freeze: 10`, không augmentation.
- **Kết quả**: `AP50 thật` tăng từ **52.3 lên 56.8 (+4.5)** (`car`: 66.4 → 71.3, `person`: 38.2 → 42.3), Precision tăng (79.3 → 85.7), Recall giảm nhẹ (54.1 → 53.3), `AP50 synth` đạt 99.6.
- **Soát ảnh**: Trên `results/thu1_batch.jpg`, toàn bộ 8 ảnh mẫu đều là ảnh synthetic (do ảnh thật chỉ chiếm 30/230 ≈ 13%), gồm nhiều ảnh đêm/mưa/sương (`train-s-01-0010.jpg`, `train-s-02-0075.jpg`, `train-s-02-0009.jpg`) và xe buýt CARLA không gán nhãn (`train-s-04-0058.jpg`). Trên `results/thu1_misses.jpg`, mô hình vẫn bỏ sót 14/16 vật ở `r028.jpg` và 2 người đi bộ lớn ở `r024.jpg`.
- **Quyết định tiếp theo**: Thử giảm `synth.count` từ `200` xuống `100` ở `thu2` để xem tăng tỉ trọng ảnh thật có giúp giảm lệch miền không.

### Lượt 2: `thu2` (giảm xuống 100 ảnh synthetic không lọc)
- **Giả thuyết**: Giảm `synth.count` từ 200 xuống 100 giúp tỉ trọng ảnh thật tăng từ 13% lên 23% (30/130), hạn chế việc mô hình bị kéo quá mạnh về miền CARLA.
- **Thay đổi so với `thu1`**: Giảm `synth.count` từ `200` xuống `100`, giữ nguyên các tham số khác và chưa lọc điều kiện thời tiết.
- **Kết quả**: `AP50 thật` đạt **53.6** (+1.3 so với `real_only`, nhưng giảm -3.2 so với `thu1`; `car`: 66.1, `person`: 41.1, Recall 51.9, Precision 76.9).
- **Soát ảnh**: Trên `results/thu2_batch.jpg`, ảnh thật đã bắt đầu xuất hiện trong batch (`r059.jpg`, `r046.jpg`), nhưng phần ảnh synthetic vẫn bị lẫn nhiều ảnh ban đêm, mưa và sương mù (`train-s-01-0056.jpg`, `train-s-01-0030.jpg`, `val-s-02-0004.jpg`, `train-s-01-0065.jpg`). Khi cắt giảm tổng số ảnh mà không lọc, số ảnh synthetic ban ngày hữu ích bị giảm theo.
- **Quyết định tiếp theo**: Giữ mức 100 ảnh synthetic nhưng lọc bỏ hoàn toàn ảnh đêm, mưa và sương mù ở `thu3` để đo trực tiếp tác động của việc lọc miền dữ liệu.

### Lượt 3: `thu3` (lọc 100 ảnh synthetic ban ngày, trời quang)
- **Giả thuyết**: Vì toàn bộ ảnh thật đều là cảnh ban ngày khô ráo, lọc chỉ lấy 100/112 ảnh synthetic ban ngày trời quang (`night: 0, rain: 0, fog: 0`) sẽ loại bỏ nhiễu lệch miền và cải thiện AP50 thật so với `thu2`.
- **Thay đổi so với `thu2`**: Thêm bộ lọc `"night": 0, "rain": 0, "fog": 0` trong `synth`, giữ nguyên `synth.count = 100`, `real: 1`, không augmentation.
- **Kết quả**: `AP50 thật` tăng mạnh từ **53.6 lên 57.2 (+3.6 so với `thu2` và +4.9 so với `real_only`)** — vượt cả `thu1` dù chỉ dùng một nửa số ảnh synthetic. Lớp `person` tăng rõ rệt từ 41.1 lên **46.1**, Recall đạt 54.8 và Precision đạt 81.3.
- **Soát ảnh**: Trên `results/thu3_batch.jpg`, toàn bộ 6 ảnh synthetic (`train-s-03-*`, `val-s-03-0002.jpg`) đều là cảnh ban ngày nắng ráo khớp ánh sáng với ảnh thật (`r059.jpg`, `r046.jpg`). Trên `results/thu3_misses.jpg`, ở `r024.jpg` mô hình đã nhận đủ 2 người đi bộ sang đường và giảm bỏ sót ở `r020.jpg` (còn 4/13 thay vì 7/13 ở `thu2`), nhưng vẫn sót nhiều vật nhỏ, che khuất ở `r028.jpg` (12/16) và `r032.jpg` (6/9).
- **Quyết định tiếp theo**: Giữ bộ dữ liệu lọc sạch của `thu3`, bật từng mức augmentation từ đơn giản (`thu5`) đến nâng cao (`thu4`, `thu6`).

### Lượt 4 (nhóm augmentation đơn giản riêng): `thu5` (nền `thu3` + lật ngang, HSV, dịch chuyển, thu phóng, không `mosaic`)
- **Giả thuyết**: Chỉ bật augmentation đơn giản (`fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.4`, tắt hoàn toàn ghép ảnh nâng cao) sẽ giúp mô hình thích nghi tốt hơn với sự chênh lệch ánh sáng–bóng râm và kích thước vật thể trên ảnh thật.
- **Thay đổi so với `thu3`**: Giữ nguyên `real: 1` và 100 ảnh synthetic ban ngày trời quang, chỉ thêm 6 phép augmentation đơn giản trong `augment`.
- **Kết quả**: `AP50 thật` tăng từ **57.2 lên 61.7 (+4.5 so với `thu3` và +9.4 so với `real_only`)**, trong đó `car` tăng 68.2 → 70.4, `person` tăng mạnh 46.1 → **52.9**, Recall tăng lên 55.6, Precision 79.8.
- **Soát ảnh**: Trên `results/thu5_batch.jpg`, các ảnh thật (`r059.jpg`, `r046.jpg`) và ảnh synthetic (`train-s-03-*`) sau khi lật, thu phóng và biến đổi màu HSV vẫn giữ độ tự nhiên, vật thể dễ nhận diện và box ôm sát đối tượng. Trên `results/thu5_misses.jpg`, số bỏ sót `person` ở `r028.jpg` giảm từ 3 xuống 2 và ở `r024.jpg` không còn sót người nào, nhưng vẫn còn sót xe trắng lớn góc phải `r028.jpg` và các xe xa ở `r020.jpg` (6/13).
- **Quyết định tiếp theo**: Giữ toàn bộ augmentation đơn giản của `thu5`, bật thêm ghép ảnh nâng cao `mosaic` (`thu4`) để mô phỏng bối cảnh nhiều vật thể nhỏ và bị cắt rìa.

### Lượt 5 (nhóm augmentation nâng cao online): `thu4` (nền `thu5` + thêm `mosaic: 0.8`)
- **Giả thuyết**: Ảnh CARLA có mật độ vật thể rất thưa (1–2 vật lớn/ảnh), khác với ảnh thật nhiều xe nhỏ chen chúc. Thêm `mosaic: 0.8` lên nền augmentation đơn giản của `thu5` sẽ tạo ra khung hình dày đặc, nhiều vật thể cỡ nhỏ và bị cắt rìa giống đường phố thật hơn.
- **Thay đổi so với `thu5`**: Giữ nguyên dữ liệu và toàn bộ augmentation đơn giản, bổ sung `"mosaic": 0.8` trong `augment`. *(Lưu ý về đặt tên: trong quá trình chạy, file `thu4` được chạy bản có `mosaic` còn `thu5` được chạy lại bản đơn giản không `mosaic` để tách riêng đóng góp của từng mức.)*
- **Kết quả**: `AP50 thật` tăng thêm **+2.3 điểm từ 61.7 lên 64.0 (+11.7 so với `real_only`)**; `car` tăng lên **73.2** (+6.8 so với `real_only`), `person` lên **54.8** (+16.6 so với `real_only`), Recall 54.8, Precision 81.3.
- **Soát ảnh**: Trên `results/thu4_batch.jpg`, `mosaic` ghép trực tiếp ảnh thật (`r046.jpg`, `r059.jpg`) cùng ảnh synthetic ban ngày, thu nhỏ vật thể đa dạng kích cỡ mà box vẫn bám sát đối tượng. Trên `results/thu4_misses.jpg`, `r024.jpg` biến mất khỏi top 6 bỏ sót, `r015.jpg` đã bắt đúng cả hai xe trắng và bạc ở góc phải (khung xanh), lỗi còn lại chủ yếu là các xe rất nhỏ ở đường chân trời (`r028.jpg`, `r020.jpg`).
- **Quyết định tiếp theo**: Thử thêm augmentation nâng cao dạng offline (`style: "fda"` + dán vật thể `paste_car`, `paste_person`) ở `thu6` để kiểm tra xem có tiếp tục cải thiện recall không.

### Lượt 6 (nhóm augmentation nâng cao offline): `thu6` (nền `thu4` + `style: "fda"`, `paste_car: 3`, `paste_person: 2`)
- **Giả thuyết**: Tạo thêm 1 bản sao offline cho 100 ảnh synthetic (`apply_to: "synth", copies: 1`) bằng Fourier Domain Adaptation (`style: "fda"`) để mượn phân bố màu từ `real_train`, kết hợp dán thêm xe/người cỡ nhỏ (`paste_car: 3`, `paste_person: 2`) nhằm tăng mật độ mẫu nhỏ và thu hẹp khoảng cách màu sắc.
- **Thay đổi so với `thu4`**: Giữ toàn bộ cấu hình của `thu4`, thêm khối `offline` tạo 100 ảnh biến đổi (tổng tập train tăng từ 130 lên 230 ảnh: 30 thật + 100 synth + 100 synth offline).
- **Kết quả**: `AP50 thật` giảm từ **64.0 xuống 59.0 (-5.0 so với `thu4`)** (`car`: 68.5, `person`: 49.5, Recall 54.1, Precision 80.2).
- **Soát ảnh**: Mở `results/thu6_augmented.jpg` giải thích rất rõ nguyên nhân giảm điểm: (1) phép đổi phong cách `fda` tạo ra các vệt loang màu xanh–vàng–tím gắt bất thường phủ lên bầu trời, mặt đường và thân xe buýt (hàng giữa và hàng dưới), làm méo đặc trưng màu thực tế; (2) ở hàng trên cùng, `paste_car` dán 3 chiếc xe mờ viền đè sát lên bánh và thân xe buýt CARLA thiếu tự nhiên; (3) việc thêm 100 ảnh synthetic biến đổi làm tỉ trọng ảnh thật tụt trở lại từ 23% xuống 13% (30/230), kéo mô hình nghiêng lại về miền synthetic (trên `results/thu6_misses.jpg`, `r015.jpg` lại bỏ sót hai xe góc phải và `r026.jpg` sót tới 4 `person`).
- **Quyết định tiếp theo**: Loại bỏ khối `offline` FDA + paste, quay lại nền `thu4` để giải quyết hai điểm nghẽn còn lại: tỉ trọng ảnh thật còn thấp (30 vs 100) và độ phân giải 480 còn làm mờ xe/người ở xa.

### Lượt 7: `thu7` (tối ưu trên nền `thu4`: `real: 3`, `imgsz: 640`, `iterations: 800`)
- **Giả thuyết**: Lặp 30 ảnh thật 3 lần (`real: 3` → 90 lượt ảnh thật, gần cân bằng 47%–53% với 100 ảnh synthetic ban ngày), nâng `imgsz` từ 480 lên 640 để giữ chi tiết cho xe và người ở xa, đồng thời tăng `iterations` từ 400 lên 800 để mô hình hội tụ tốt hơn trên tập 190 ảnh có `mosaic`.
- **Thay đổi so với `thu4`**: Giữ nguyên bộ lọc synthetic và toàn bộ `augment` của `thu4`, nâng `real: 1 → 3`, `imgsz: 480 → 640`, `iterations: 400 → 800`.
- **Kết quả**: `AP50 thật` đạt mức cao nhất **66.9 (+2.9 so với `thu4` và +14.6 so với `real_only`)**; `car` đạt **77.6** (+11.2 so với `real_only`), `person` đạt **56.2** (+18.0 so với `real_only`), đặc biệt **Recall nhảy vọt từ 54.8% lên 63.7%** (tăng từ 74 lên 86 vật phát hiện đúng) trong khi Precision vẫn giữ vững ở **80.4%**.
- **Soát ảnh**: Trên `results/thu7_batch.jpg`, tỉ lệ ảnh thật và ảnh synthetic cân bằng rõ rệt (4/8 ảnh mẫu là ảnh thật `r061.jpg`, `r057.jpg`, `r052.jpg`, `r060.jpg` ghép cùng 4 ảnh synthetic ban ngày `m068.jpg`, `mix-s-03-0008.jpg`, `m072.jpg`, `train-s-03-0029.jpg`), hình ảnh sắc nét ở cỡ 640 và box bám sát vật thể. Trên `results/thu7_misses.jpg`, cả `r011.jpg`, `r024.jpg` và `r032.jpg` đều rời khỏi top 6 bỏ sót; `r028.jpg` giảm bỏ sót từ 12/16 xuống còn 9/16 (nhận đúng cả xe bán tải trắng, SUV phía sau và nhiều xe ở rìa trái), `r020.jpg` giảm từ 8/13 xuống 5/13 (bắt được xe van trắng bên trái), và `r026.jpg` nhận đủ 100% xe (`car` sót 0).
- **Quyết định tiếp theo**: Chốt `thu7` làm cấu hình cuối cùng vì đạt AP50 và Recall cao nhất trên cả hai lớp, cải thiện đồng đều và có bằng chứng trực quan rõ ràng trên ảnh soát lỗi.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.3 | 66.4 | 38.2 | 54.1 | 79.3 | 81.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.7 | 38.7 | 28.7 | 25.9 | 83.3 | 95.5 |
| thu7 | 90+100+0 | 800 | 640 | 10 | 66.9 | 77.6 | 56.2 | 63.7 | 80.4 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 64.0 | 73.2 | 54.8 | 54.8 | 81.3 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 61.7 | 70.4 | 52.9 | 55.6 | 79.8 | 100.0 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 59.0 | 68.5 | 49.5 | 54.1 | 80.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 57.2 | 68.2 | 46.1 | 54.8 | 81.3 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.8 | 71.3 | 42.3 | 53.3 | 85.7 | 99.6 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.6 | 66.1 | 41.1 | 51.9 | 76.9 | 100.0 |

**Cấu hình đã chọn**: `thu7` (`real: 3`, 100 ảnh synthetic ban ngày trời quang `night: 0, rain: 0, fog: 0`, `augment` gồm `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.4`, `mosaic: 0.8`, `iterations: 800`, `imgsz: 640`, `freeze: 10`). Cấu hình này đạt **66.9 điểm AP50** trên 24 ảnh thật, **tăng +14.6 điểm AP50** so với baseline `real_only` (52.3): lớp `car` tăng +11.2 (66.4 → 77.6), lớp `person` tăng mạnh +18.0 (38.2 → 56.2) và Recall tăng +9.6 điểm phần trăm (54.1 → 63.7). Quá trình thử nghiệm cho thấy các bước tạo đóng góp rõ ràng và tích lũy liên tiếp là: lọc ảnh synthetic ban ngày trời quang (`thu2` → `thu3`: +3.6), bật augmentation đơn giản (`thu3` → `thu5`: +4.5), thêm `mosaic` (`thu5` → `thu4`: +2.3) và cân bằng tỉ lệ ảnh thật cùng tăng độ phân giải/số bước (`thu4` → `thu7`: +2.9); trong khi `offline` FDA + paste ở `thu6` gây loang màu và làm loãng ảnh thật nên giảm 5.0 điểm.

**Giới hạn của bằng chứng**: Toàn bộ việc so sánh 7 cấu hình thử nghiệm và chọn `thu7` đều dựa trên cùng một tập **24 ảnh thật (`test_real`)** chỉ gồm 135 vật thể (trong đó chỉ có 28 `person` và 107 `car`). Do cỡ mẫu nhỏ, chỉ cần 1–2 dự đoán đúng/sai thay đổi (nhất là ở lớp `person`) đã có thể làm AP50 dao động vài điểm; việc lặp đi lặp lại việc tinh chỉnh và chọn mô hình cao điểm nhất trên đúng 24 ảnh này dễ tạo thiên lệch chọn mẫu (overfit vào tập so sánh) và mức tăng +14.6 điểm AP50 chưa chắc giữ nguyên trên tập chấm riêng của Coach. Ngoài ra, toàn bộ các lượt mới chạy với một `seed = 0`, nên vẫn có dao động ngẫu nhiên giữa các lần khởi tạo; vì vậy mỗi bước cải tiến đều được đối chiếu bằng cơ sở dữ liệu rõ ràng và kiểm chứng trực quan trên ảnh `*_batch.jpg`, `*_augmented.jpg`, `*_misses.jpg` thay vì chỉ chạy theo điểm số đơn thuần.
