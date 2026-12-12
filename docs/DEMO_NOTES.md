# Ghi chú demo SECNet (11/12/2026)

Demo đã chạy được trọn: tải video lên, sau vài giây ra cảm xúc của từng câu, theo từng người nói, theo thời gian. Toàn bộ luồng đã chạy thử trên 4 video (3 video mẫu của Tuấn và 1 video ghép dài 89 giây), qua cả dòng lệnh lẫn giao diện (bấm thật bằng trình duyệt). Có 83/83 test đạt.

## 1. Chạy thế nào

```bash
# một lần
pip install -r requirements-demo.txt
python scripts/download_demo_models.py        # 2 mô hình ONNX tách người nói (~30 MB)

# giao diện
python -m demo.app                            # mở http://127.0.0.1:7860
python -m demo.app --share --auth ten:matkhau # link công khai tạm thời *.gradio.live (máy bạn phải bật app), có mật khẩu
python -m demo.app --host 0.0.0.0 --auth ten:matkhau  # cho máy khác cùng mạng LAN/wifi vào http://<IP máy bạn>:7860

# dòng lệnh
python -m demo.pipeline video.mp4 --num_speakers 2
python -m demo.pipeline --from_result outputs/demo/run_xxx/result.json    # chạy lại riêng bước cảm xúc
python -m demo.pipeline video.mp4 --checkpoint outputs/08_full_s42/best.pt   # bản GloVe (không cần RoBERTa)
```

Trên Windows nên đặt `PYTHONIOENCODING=utf-8` (hoặc chạy `python -X utf8 ...`) để console in được tiếng Việt.

**Cần có trên máy** (không có trong git):

| Thứ | Ở đâu | Ghi chú |
| --- | --- | --- |
| `meta.json`, `vocab.json` | `data/meld_processed/` | bản GloVe cần thêm `embedding_matrix.npy` |
| Checkpoint SECNet | `outputs/secnet_roberta_s44/best.pt` | đổi ở `configs/demo.yaml` → `emotion.checkpoint` |
| 5 checkpoint RoBERTa | `outputs/roberta_ft/fold{0..4}.pt` | ~250 MB mỗi cái; chia sẻ qua Drive hoặc chạy `scripts/finetune_roberta.py` |
| Tokenizer `roberta-base` | cache Hugging Face | tự tải lần đầu |
| faster-whisper `base.en` | cache Hugging Face | tự tải lần đầu chạy video (~140 MB) |
| Video mẫu | `outputs/demo_examples/examples/` | giải nén từ nhánh của Tuấn, xem mục 5 |

## 2. Đã làm gì

### 2.1. Ghép phần của Tuấn (thành viên D)

- Nhánh `origin/feat/nguyen-minh-tuan-week1` chỉ có một commit (`d0d3ab6`). Phần PELD, `prev_idx` và `dataset.py` đã được ghép vào `main` từ tuần 1. Phần demo (`demo/preprocess_video.py`, `configs/week1.yaml`, `scripts/download_demo_models.py`, `scripts/verify_week1_demo.py`, `requirements-week1-demo.txt`, `docs/WEEK1_README.md`) đã nằm sẵn trong thư mục làm việc. Mình đã so với nhánh: giống hệt, chỉ khác ký tự xuống dòng. **Mình không sửa file nào của Tuấn.**
- Ba test về ghép câu trong `tests/test_week1.py` của Tuấn được chép sang `tests/test_demo.py`. Các test còn lại trong file đó dùng giao diện `dataset.py` cũ nên không chép.
- Video mẫu `deliverables/week1/Tuan1_Video_Mau.zip` (trong nhánh, không ở `main`) được giải nén ra `outputs/demo_examples/examples/`.
- **Chưa tạo commit merge.** Xem mục 7 để commit.

Bước 1–4 của Tuấn:
1. ffmpeg (bản đi kèm `imageio-ffmpeg`) tách âm thanh thành wav 16 kHz mono.
2. sherpa-onnx tách người nói (pyannote segmentation 3.0 + WeSpeaker ResNet34, chạy ONNX trên CPU, không cần token Hugging Face).
3. faster-whisper `base.en` (CPU, int8) chuyển giọng nói thành chữ, có mốc thời gian từng từ. Mỗi từ được gán cho người nói trùng thời gian nhiều nhất.
4. Ghép câu: ngắt khi đổi người nói, gặp dấu `. ! ?`, nghỉ quá 0,7 giây, hoặc câu dài quá 10 giây; gộp câu ngắn (< 1,5 giây) liền nhau cùng người.

### 2.2. File mới

| File | Nội dung |
| --- | --- |
| `src/preprocess.py` | `clean_text`, `tokenize`, `token_ids`, `logmel`, `normalize_logmel`. **Chép nguyên** từ code chuẩn bị dữ liệu (`MELD_SECNet/src/meld_preprocess/text.py` và `audio.py` trong `MELD_SECNet_Drive_Delivery.zip`), không viết lại. |
| `src/roberta_features.py` | `UttClassifier` (tách ra từ `scripts/finetune_roberta.py`, script giờ import từ đây) và `RobertaFeaturizer`: đọc các `fold{k}.pt`, biến câu thành vector 768 chiều, lấy trung bình các fold. |
| `demo/pipeline.py` | `EmotionModel` (checkpoint → dự đoán cho danh sách câu), `DemoPipeline` (video → bước 1–4 → `EmotionModel`), `windows()` (cửa sổ trượt), CLI. Ghi `emotion_result.json` và `emotions.csv` vào thư mục run. |
| `demo/app.py` | Giao diện Gradio, xem 2.4. |
| `configs/demo.yaml` | `_base_: week1.yaml` cộng khối `emotion:` (checkpoint, đường dẫn RoBERTa, fold, thiết bị, cửa sổ). |
| `requirements-demo.txt` | Viết lại: `-r requirements-week1-demo.txt` + gradio 5 + plotly + ghim `huggingface-hub<1`. |
| `tests/test_demo.py` | 15 test, xem mục 4. |

Đã sửa: `scripts/finetune_roberta.py` (chỉ đổi chỗ import `UttClassifier`, `encode`), README mục 4 và 9, CLAUDE.md mục 2 và 7.

### 2.3. Bước 5: từ câu đến cảm xúc

Với mỗi câu do bước 4 trả về (start, end, speaker, text), mạng nhận **đúng loại đầu vào như lúc train**:

| Đầu vào | Cách tạo trong demo | Giống lúc train ở chỗ |
| --- | --- | --- |
| Chữ (bản RoBERTa) | `clean_text` → 5 mô hình RoBERTa fold → trung bình 5 vector `<s>` | `text_fold_agg: mean`, cách dev/test được đánh giá. Đã kiểm tra trên 40 câu dev: vector tính lại khớp vector đã lưu (cosine ≥ 0,99999, lệch tối đa 0,008 do fp16) |
| Chữ (bản GloVe) | `token_ids` với `vocab.json`, cắt 50 token | Khớp 100% `token_ids` của cả train/dev/test (13.708 câu) |
| Âm thanh | cắt đúng đoạn [start, end] của câu từ wav → log-mel (librosa, cùng tham số trong `meta.json` `CONFIG`) → mean/std của train → tối đa 640 khung | Cùng hàm log-mel, cùng chuẩn hóa, cùng `data.max_frames` |
| Người nói | `speaker_local` theo thứ tự xuất hiện (trong cửa sổ) | Như `annotate_speakers` |
| Tính cách | `has_personality = False`, `speaker_global = 6` | Demo không biết tên thật |

Câu có đoạn âm thanh ngắn hơn 0,05 giây được đánh dấu `has_audio = False` (giống 2 câu thiếu âm thanh trong MELD).

**Checkpoint:** `outputs/secnet_roberta_s44/best.pt`, vì seed 44 có dev wF1 cao nhất trong 5 seed (0,621; chọn theo dev, không nhìn test).

**Hội thoại dài:** lúc train, hội thoại dài nhất có 24 câu. Video có hơn 24 câu được chạy theo cửa sổ 24 câu, bước 12: cửa sổ k dự đoán 12 câu mới và nhìn thêm 12 câu trước đó làm ngữ cảnh. Mỗi câu được dự đoán đúng một lần. Vì khối 5 có tính nhân quả, các câu trong cửa sổ bắt đầu từ câu 0 cho kết quả **y hệt** chạy một lượt (có test kiểm tra). Thử trên video 89 giây (36 câu): 3 cửa sổ, mỗi cửa sổ 12 câu.

**Kết quả mỗi câu:** `emotion`, `confidence`, xác suất 7 lớp, `shift_prob` (xác suất đổi cảm xúc so với câu trước của cùng người, từ khối 6b; để trống ở lượt đầu tiên của người đó trong cửa sổ), `has_audio`, `n_frames`, `n_tokens`, `window`.

### 2.4. Giao diện (`demo/app.py`)

- **Trên cùng:** tải video lên hoặc chọn 1 trong 4 video mẫu; chọn số người nói (Tự động hoặc 1–6); nút "Phân tích cảm xúc". Bên phải là tóm tắt (số câu, số người, thời gian xử lý, mô hình, bảng theo người nói: số câu, cảm xúc nhiều nhất, số lần đổi cảm xúc; cảnh báo câu có người nói chưa chắc chắn) và 2 file tải về.
- **Tab "Lời thoại":** bảng thời gian, người nói, câu, cảm xúc (kèm tiếng Việt), độ tin cậy, đổi cảm xúc. Cột câu và cảm xúc được tô nền nhạt theo màu cảm xúc. **Bấm vào một dòng thì phát lại đúng đoạn video đó** ở khung bên phải (ffmpeg cắt đoạn, lưu `clip_XXX.mp4` trong thư mục run).
- **Tab "Cảm xúc theo thời gian":** mỗi người nói một hàng, mỗi câu một thanh từ lúc bắt đầu đến lúc kết thúc, tô màu theo cảm xúc. Rê chuột để xem câu và độ tin cậy.
- **Tab "Tỉ lệ cảm xúc":** thanh 100% xếp chồng cho từng người.
- **Tab "Đổi tên người nói":** điền tên (SPEAKER_00 → Ross), bấm "Áp dụng tên"; bảng, biểu đồ và tóm tắt đổi theo.

Màu cảm xúc: neutral xám, joy vàng, sadness xanh dương, surprise cam, fear tím, disgust xanh lá, anger đỏ. Thứ tự trong chú thích và trong thanh xếp chồng đã được chạy qua bộ kiểm tra bảng màu, để các màu đứng cạnh nhau vẫn phân biệt được với người mù màu. Vàng và cam có độ tương phản thấp trên nền trắng, nên tên cảm xúc luôn được ghi bằng chữ trong bảng và trong khung rê chuột.

## 3. Kết quả chạy thử

Máy: RTX 2000 Ada 8 GB. Bước 1–4 chạy CPU, RoBERTa và SECNet chạy GPU.

| Video | Dài | Số câu | Bước 1–4 | Bước cảm xúc |
| --- | --- | --- | --- | --- |
| `dev_dialogue_5.mp4` | 29 s | 10 | 5,4 s | 4,5 s (lần đầu, có khởi tạo CUDA) |
| `dev_dialogue_6.mp4` | 33 s | 12 | 4,6 s | 0,8 s |
| `dev_dialogue_7.mp4` | 27 s | 11–12 | 4,1 s | 0,7 s |
| `long_3_dialogues.mp4` (ghép 3 video trên) | 89 s | 36 (3 cửa sổ) | 15,2 s | 10,3 s (CLI, có nạp RoBERTa) |

- Nạp 5 RoBERTa lần đầu khoảng 9 giây. App nạp sẵn khi khởi động, nên mỗi video qua giao diện mất khoảng 8 giây.
- Lần đầu chạy video, faster-whisper tự tải mô hình `base.en`.
- Kịch bản bấm thật trong Chrome (Playwright) đạt: chọn video mẫu → chọn 2 người nói → phân tích (8,5 s) → bảng 10 dòng → bấm dòng 3 → khung phát đoạn video tải được `clip_002.mp4` → hai tab biểu đồ hiện đúng → đổi tên thành Ross/Rachel → bảng hiện tên mới. Ảnh chụp ở `outputs/demo_check/ui/`.

**Chất lượng (nhận xét, chưa đo được thành số):**
- **Chuyển giọng nói thành chữ khá đúng.** Ví dụ "You had no right to tell me…" ra "No right to tell me…", "This ship has sailed" ra "this ship has saved".
- **Tách người nói ở chế độ tự động hay tách thừa:** đoạn Ross–Rachel (2 người) ra 5 người. Chọn đúng số người thì tốt hơn nhiều, nhưng vẫn có câu bị gán nhầm người và có `UNKNOWN`. Video mẫu là âm thanh MELD dev, đã cắt và ghép từ phim, có tiếng cười khán giả, nên đây là ca khó.
- **Ranh giới câu của demo không trùng với MELD.** Bước 4 cắt theo dấu câu và khoảng lặng, nên có câu gộp lời của hai lượt nói. Vì vậy không so trực tiếp được với nhãn MELD. Ví dụ dev 5 (MELD gắn gần hết là anger): demo ra anger ở các câu "No right to tell me…", "I don't need this right now…", "I don't need your stupid ship", nhưng ra joy/neutral ở các câu bị ASR và ghép câu làm sai ("I'm happy this ship has saved").
- Mô hình được train trên *Friends*. Với video khác (giọng, bối cảnh khác), kết quả chỉ mang tính minh họa; giao diện có ghi chú điều này.

## 4. Test

`pytest tests/` → **83 passed** (68 cũ + 15 mới trong `tests/test_demo.py`):

- Tách từ, làm sạch chữ, token id, log-mel (shape, chuẩn hóa, sai tần số lấy mẫu thì báo lỗi).
- `test_text_preprocessing_reproduces_training_data`: `clean_text` và `token_ids` khớp đúng từng câu của dev (bỏ qua nếu máy không có dữ liệu).
- `windows()`: mọi câu được dự đoán đúng một lần, ngữ cảnh đủ 12 câu, với n = 0, 1, 24, 25, 50, 61.
- `EmotionModel` trên SECNet ngẫu nhiên nhỏ và thư mục dữ liệu giả: xác suất cộng bằng 1, câu không có âm thanh, `shift_prob` trống ở lượt đầu, danh sách rỗng.
- Cửa sổ trượt cho kết quả y hệt chạy một lượt ở các câu có cùng ngữ cảnh.
- 3 test ghép câu của Tuấn.

Đã kiểm tra thêm ngoài pytest: `RobertaFeaturizer` tái tạo vector dev đã lưu, và demo chạy được với checkpoint GloVe (`08_full_s42`).

## 5. Môi trường đã cài vào `.venv`

`faster-whisper 1.2.1`, `sherpa-onnx 2.0.3`, `imageio-ffmpeg 0.8.1`, `gradio 5.50.0`, `plotly 7.2.0`. Ngoài ra có `kaleido` và `playwright` (chỉ dùng để chụp ảnh và test giao diện, không cần cho demo).

**Lưu ý xung đột:** `pip install gradio` (bản 6) kéo `huggingface-hub` lên 1.x, làm `import transformers` (4.57) báo lỗi. Đã hạ về `gradio 5.50` và `huggingface-hub 0.36`; `requirements-demo.txt` ghim sẵn. Gradio in cảnh báo "css parameter will be removed in Gradio 6.0": không ảnh hưởng vì đã ghim < 6.

Video mẫu: trong nhánh của Tuấn, file `deliverables/week1/Tuan1_Video_Mau.zip`. Lấy ra bằng:

```bash
git show origin/feat/nguyen-minh-tuan-week1:deliverables/week1/Tuan1_Video_Mau.zip > Tuan1_Video_Mau.zip
# giải nén thư mục examples/ vào outputs/demo_examples/
```

`long_3_dialogues.mp4` là 3 video đó ghép lại (ffmpeg concat), để thử cửa sổ trượt.

## 6. Giới hạn và việc có thể làm tiếp

1. **Tách người nói:** ngưỡng `cluster_threshold: 0.35` trong `week1.yaml` tách thừa người. Có thể dò lại ngưỡng, hoặc khuyên người dùng luôn chọn số người nói.
2. **Ranh giới câu:** có thể cắt câu theo lượt nói (turn) của bước tách người nói trước, rồi mới cắt theo dấu câu, để một câu không chứa lời của hai người.
3. **ASR:** `base.en` nhanh nhưng sai vài từ. `small.en` chính xác hơn và chậm hơn khoảng 3 lần trên CPU; đổi bằng `asr_model` trong `configs/week1.yaml`. faster-whisper trên GPU cần thư viện CUDA của CTranslate2, chưa thử.
4. **Tính cách:** demo không biết tên thật nên không dùng khối 4b. Mô hình chính không bật tính cách, nên không mất gì.
5. **Nhẹ hơn:** đặt `emotion.roberta_folds: [0]` để chỉ dùng 1 RoBERTa (nhanh gấp 5, chỉ cần chép 1 file 250 MB), đổi lại vector hơi khác lúc đánh giá.
6. **Âm thanh:** như kết quả ablation, mô hình gần như không dùng âm thanh. Demo vẫn đưa âm thanh vào đúng cách; nếu sau này nhóm cải thiện khối 2 thì demo dùng được ngay.

## 7. Commit

Mình không commit. Các file của demo:

```bash
git add demo/ configs/week1.yaml configs/demo.yaml docs/WEEK1_README.md docs/DEMO_NOTES.md \
        requirements-week1-demo.txt requirements-demo.txt \
        scripts/download_demo_models.py scripts/verify_week1_demo.py scripts/finetune_roberta.py \
        src/preprocess.py src/roberta_features.py tests/test_demo.py README.md
git commit -m "Demo: merge Tuan's video preprocessing (steps 1-4), add emotion pipeline, Gradio app, shared preprocessing"
git push
```

Nếu chưa commit phần ablation RoBERTa thì thêm `configs/ablation_roberta/ scripts/run_ablation.py` vào lệnh `git add`. Video, checkpoint và `outputs/` đều đã nằm trong `.gitignore`.

## 8. Tuần 3 của D (Tuấn, 12/12/2026): thử thêm video, đo, video dự phòng

Chạy trên laptop **chỉ có CPU** (không GPU), checkpoint `secnet_roberta_s44/best.pt` + 5 fold RoBERTa lấy từ `secnet_demo_files.zip` trên Drive nhóm. `pytest tests/`: 83 đạt, 3 bỏ qua (cần CUDA).

### 8.1. Video thử có nhãn

`scripts/make_demo_videos.py` dựng video sóng âm từ **âm thanh thật** của MELD (các wav của bước chuẩn bị dữ liệu), mỗi video là một hội thoại phát liền, kèm file JSON ghi người nói, câu và cảm xúc thật của từng câu. Không tổng hợp giọng nói.

- 5 video **test** (hội thoại 2, 3, 4, 8, 13; 22–36 giây; 2–3 người; mỗi video ≥ 3 cảm xúc): dùng để báo cáo.
- 6 video **dev** (hội thoại 2, 6, 7, 9, 10, 11): chỉ dùng để thử tham số, không nhìn test khi chọn.

5 video test đã được thêm vào mục video mẫu của app (thư mục `outputs/demo_examples/examples/`, không có trong git).

### 8.2. Kết quả (`scripts/evaluate_demo.py`)

Mỗi câu thật lấy cảm xúc của câu demo trùng thời gian nhiều nhất. "Ranh giới đúng" là cùng checkpoint chạy trên chính các câu thật (chữ, người nói, đoạn âm thanh của MELD), tức bước 1–4 hoàn hảo.

| 5 video test, 42 câu | Khớp người nói | WER | Acc cảm xúc | wF1 cảm xúc |
| --- | --- | --- | --- | --- |
| Chọn đúng số người nói | 0,573 | 0,241 | 0,381 | 0,378 |
| Số người nói "Tự động" | 0,556 | 0,241 | 0,310 | 0,311 |
| Ranh giới đúng (không qua bước 1–4) | | | 0,619 | 0,600 |

Mẫu rất nhỏ (42 câu), chỉ để kiểm tra demo, không thay cho kết quả trên tập test. Kết luận: mô hình trên câu chuẩn cho wF1 0,60, khớp với kết quả đánh giá của nhóm; bước 1–4 làm mất khoảng 22 điểm; nên chọn số người nói thay vì để "Tự động".

Chạy lại trong môi trường cài mới theo README (8.8), cùng video, cùng checkpoint: dòng "ranh giới đúng" giữ nguyên (0,619 / 0,600; dev 0,690 / 0,685), còn các dòng demo dao động vì bản thư viện tách người nói/ASR khác:

| 5 video test, môi trường mới | Khớp người nói | WER | Acc | wF1 |
| --- | --- | --- | --- | --- |
| Chọn đúng số người nói | 0,606 | 0,231 | 0,333 | 0,337 |
| Số người nói "Tự động" | 0,418 | 0,230 | 0,286 | 0,299 |

Nên báo cáo demo dưới dạng khoảng (wF1 khoảng 0,34–0,38 khi chọn đúng số người nói), không phải một con số.

### 8.3. Mất điểm ở đâu (trên dev, 58 câu)

| Đầu vào cho mô hình | Acc | wF1 |
| --- | --- | --- |
| Câu thật: chữ thật, người nói thật | 0,690 | 0,685 |
| Thay người nói bằng kết quả tách người nói | 0,707 | 0,703 |
| Thay chữ bằng chữ của ASR | 0,534 | 0,488 |
| Thay cả hai | 0,569 | 0,538 |
| Demo đầy đủ (thêm ghép câu của bước 4) | 0,483 | 0,445 |

- **Người nói gán sai gần như không làm giảm cảm xúc.** Ngưỡng phân cụm 0,15–0,35 cho độ khớp người nói 0,52–0,61, không ngưỡng nào hơn hẳn 0,35, nên giữ nguyên.
- **ASR:** WER của `base.en` 0,238, `small.en` 0,226, `medium.en` 0,225 (chậm hơn 2 và 4 lần). Phần lớn "lỗi" còn lại do chính nhãn MELD lệch với âm thanh (ví dụ nhãn chỉ ghi "A" trong khi audio nói "A play-doh barber shop?", hoặc một câu bị lặp do cắt clip chồng nhau), nên đổi mô hình ASR không đáng. Giữ `base.en`.
- **VAD của ASR:** ở `test_dialogue_4`, VAD cắt mất 4 câu đầu (tiếng kêu ngắn "Ohh!", "What?"); tắt VAD lấy lại đủ 9/9 câu và WER của video đó giảm 0,40 → 0,31. Nhưng trên 6 video dev, tắt VAD làm WER tăng 0,252 → 0,263 (lặp từ); tắt VAD + `condition_on_previous_text` được 0,244, hơn không đáng kể. Giữ VAD.
- **Ghép câu:** bỏ việc ngắt ở dấu câu (để một câu = một lượt nói như MELD) làm acc giảm còn 0,40–0,43; nới khoảng nghỉ lên 1,0 giây không đổi acc. Giữ quy tắc hiện tại.

Vì vậy **không đổi tham số nào của bước 1–4**: các thay đổi thử đều không tốt hơn rõ rệt trên dev.

Thời gian trên CPU (video 22–36 giây): bước 1–4 từ 8 đến 35 giây; cảm xúc 2–9 giây, riêng video đầu tiên của mỗi lần chạy 26–35 giây vì phải nạp 5 RoBERTa.

### 8.4. Giao diện

- Video mẫu có nhãn tên file (video sóng âm bắt đầu bằng khung đen nên ảnh thu nhỏ trước đây đều đen, không phân biệt được).
- Nới cột "Người nói" để `SPEAKER_00` không bị xuống dòng.

### 8.5. Video demo dự phòng

`scripts/record_demo.py` điều khiển app thật bằng Playwright (Chrome) và quay màn hình (không có tiếng): chọn video `test_dialogue_13` → 2 người nói → phân tích → bấm một dòng để phát lại → biểu đồ theo thời gian → tỉ lệ cảm xúc → đổi tên Roger/Phoebe. Kết quả: `outputs/demo_backup/demo_backup_test_dialogue_13.mp4` (1 phút 25 giây, 1440×900, đã giải mã trọn), cùng 11 ảnh chụp từng bước. Khoảng 40 giây giữa video là thời gian xử lý thật trên CPU.

Bản có tiếng: `demo_backup_test_dialogue_13_with_sound.mp4` (1 phút 55 giây) phát đoạn hội thoại gốc có âm thanh thật trước (35,8 giây), rồi tới phần quay app (không tiếng). Đã kiểm tra: có luồng âm thanh AAC, đoạn đầu có tiếng (mean −37 dB), đoạn quay app im lặng, giải mã trọn không lỗi.

Trong video này có lỗi thật để lưu ý khi thuyết trình: 3 câu cuối của Roger ("you're all like, oh, define me… I need love") bị gán cho Phoebe. Quay lại lần hai vẫn ra lỗi này. Chạy dòng lệnh ở môi trường mới (8.8) thì 3 câu đó lại gán đúng cho Roger, tức kết quả tách người nói phụ thuộc bản thư viện.

### 8.6. Nghe kiểm tra (chưa làm)

`scripts/make_listening_sheet.py` tạo `outputs/demo_eval/listening_sheet.csv`: 42 câu demo của 5 video test, mỗi dòng có câu MELD trùng thời gian, kèm 2 cột để điền `transcript_ok`, `speaker_ok`. **Chưa có người nghe xác nhận**; các số ở 8.2 là so tự động với nhãn MELD.

### 8.7. Video thật có hình người (không có nhãn)

Hai video phỏng vấn tiếng Anh giấy phép CC BY 3.0 trên Wikimedia Commons (không đưa vào git), kiểm SHA1 khớp Commons:

| Video | Thời lượng | Câu | Bước 1–4 / cảm xúc (CPU) |
| --- | --- | --- | --- |
| "Interview with Barbara Firth.webm" (656×480, vp8/vorbis) | 139 s | 24–25 | 82–119 s / 33–39 s |
| "Emma Stone talks The Amazing Spiderman @ Comicon.webm" (1280×720, vp9/opus) | 92 s | 12 | 69 s / 31–35 s |

Demo chạy trọn với cả "Tự động" và 2 người nói, đọc được webm có hình. Chữ ASR đọc hợp lý. Tách người nói **có thể sai** (chưa nghe xác nhận): video Emma Stone chỉ có một người trả lời, nhưng hai đoạn bị gán `SPEAKER_01`, trong đó một chỗ đổi người nói ngay giữa câu ("…and it's is because | there are so many people…"). Cảm xúc chủ yếu joy/neutral, hợp với nội dung, nhưng không có nhãn để đo.

### 8.8. Cài lại từ đầu theo README

Bản sao sạch của repo (chỉ file trong git) + venv mới trên máy này, cài `requirements.txt` và `requirements-demo.txt`, tải model ONNX bằng `scripts/download_demo_models.py` (hash khớp `sources.json`), giải nén `secnet_demo_files.zip`. Phát hiện và sửa 2 lỗi:

- `av` 19 bỏ tham số `metadata_errors` mà `faster-whisper` 1.2.1 truyền vào, nên bước ASR báo `TypeError: open() got an unexpected keyword argument 'metadata_errors'`. Đã ghim `av>=11,<19` trong `requirements-week1-demo.txt`.
- `test_text_preprocessing_reproduces_training_data` chỉ kiểm `vocab.json` nhưng lại đọc `dev_utterances.csv`, nên lỗi khi chỉ có file từ zip. Đã đổi điều kiện bỏ qua.

Sau khi sửa: 82 test đạt, 4 bỏ qua; dòng lệnh demo và `evaluate_demo.py` chạy trọn. Vẫn là máy Windows CPU này, chưa thử trên máy khác.

```bash
python scripts/make_demo_videos.py --wav-root <thư mục wav của bước chuẩn bị dữ liệu> --split test --count 5
python scripts/evaluate_demo.py outputs/demo_videos --num_speakers true      # hoặc auto
python scripts/make_listening_sheet.py outputs/demo_eval/demo_videos_true.json
python -m demo.app --port 7861 &   python scripts/record_demo.py --url http://127.0.0.1:7861 \
    --video outputs/demo_examples/examples/test_dialogue_13.mp4 --speakers 2 --names Roger Phoebe --row 6
```
