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
- **Giả thuyết**: Trộn thêm 200 ảnh synthetic vào 30 ảnh thật (`real: 1`, `synth.count: 200`) sẽ cung cấp thêm nhiều mẫu huấn luyện, đặc biệt bổ sung mẫu `person` vốn rất thiếu trong `real_train` (chỉ có 12 box), từ đó tăng AP50 trên ảnh thật so với `real_only`.
- **Thay đổi so với `real_only`**: Đặt `synth.count = 200` (không lọc thời tiết hay danh sách loại trừ), giữ nguyên `real: 1`, `iterations: 400`, `imgsz: 480`, `freeze: 10`, chưa dùng augmentation.
- **Kết quả**: `AP50 thật` tăng từ **52.3 lên 56.8 (+4.5)**; cả `car` (66.4 → 71.3) và `person` (38.2 → 42.3) đều cải thiện, Precision tăng từ 79.3 lên 85.7 nhưng Recall giảm nhẹ từ 54.1 xuống 53.3, trong khi `AP50 synth` đạt 99.6.
- **Soát ảnh**: Trên `results/thu1_batch.jpg`, toàn bộ 8 ảnh mẫu đều là ảnh synthetic (vì ảnh thật chỉ chiếm 30/230 ≈ 13%), trong đó có nhiều ảnh đêm, mưa, sương mù (`train-s-01-0010.jpg`, `train-s-02-0075.jpg`, `train-s-02-0009.jpg`) và xe buýt CARLA cỡ lớn không gán nhãn (`train-s-04-0058.jpg`, `train-s-01-0030.jpg`); box trên ảnh synthetic vẫn bám sát vật thể nhưng bối cảnh lệch xa ảnh thật. Trên `results/thu1_misses.jpg`, so với `synth_only` mô hình đã bắt được nhiều xe gần hơn ở `r015.jpg` và `r011.jpg`, nhưng vẫn bỏ sót 14/16 vật ở `r028.jpg`, bỏ sót hai người đi bộ lớn đang sang đường ở `r024.jpg` và các xe/người nhỏ bị che khuất ở `r032.jpg`.
- **Quyết định tiếp theo**: Giảm tỉ lệ ảnh synthetic so với ảnh thật ở `thu2` (`synth.count = 100`) để kiểm tra xem việc giảm bớt ảnh mô phỏng có giúp mô hình bớt lệch miền và cải thiện AP50 thật hơn nữa không, trước khi thử lọc điều kiện ban ngày/trời quang và bật dần augmentation đơn giản rồi nâng cao.

*(Ghi chú: Bổ sung tiếp các mục `thu2`, `thu3`, `thu4` và các lượt kết hợp/tối ưu ngay sau khi chạy xong trên GPU và giải nén `ket_qua.zip` mới.)*

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

*(Bảng hiện tại sau đợt chạy đầu — cần cập nhật lại bảng đầy đủ từ `python scripts/lab.py compare` và cấu hình tốt nhất sau khi chạy xong các lượt tiếp theo.)*

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.3 | 66.4 | 38.2 | 54.1 | 79.3 | 81.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.7 | 38.7 | 28.7 | 25.9 | 83.3 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.8 | 71.3 | 42.3 | 53.3 | 85.7 | 99.6 |

**Cấu hình đã chọn (tạm thời sau đợt 1)**: `thu1`, đạt **56.8 điểm AP50** trên 24 ảnh thật, tăng **+4.5 điểm AP50** so với baseline `real_only` (52.3). Việc bổ sung ảnh synthetic đã giúp giảm phần nào tình trạng thiếu dữ liệu (nhất là lớp `person`), nhưng mức tăng mới dừng ở +4.5 do tỉ lệ ảnh thật còn thấp và chưa lọc ảnh đêm/mưa/sương cũng như chưa áp dụng augmentation.

**Giới hạn của bằng chứng**: Toàn bộ quá trình so sánh và chọn cấu hình đều dựa trên cùng một tập 24 ảnh thật (`test_real`) với chỉ 135 vật thể (trong đó chỉ có 28 `person`). Khi cỡ mẫu nhỏ như vậy, chỉ cần mô hình nhận diện thêm hoặc sót đi 1–2 vật thể (đặc biệt là `person`) cũng đủ làm AP50 dao động vài điểm. Nếu thử nhiều cấu hình rồi chọn cấu hình cao điểm nhất trên đúng 24 ảnh này, kết quả dễ bị thiên lệch chọn mẫu (overfit vào tập so sánh) và mức tăng AP50 chưa chắc giữ nguyên trên tập chấm riêng của Coach; do đó cần ưu tiên những thay đổi có lý do dữ liệu rõ ràng, đối chiếu lỗi trực quan trên `*_misses.jpg` và kiểm chứng thêm với seed khác cho cấu hình tốt nhất.
