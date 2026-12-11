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
