# GraphRAG trên Luật Nghĩa vụ quân sự

Dự án tái lập một phần thí nghiệm trong bài báo *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* trên Luật Nghĩa vụ quân sự. Phạm vi hiện tại gồm tiền xử lý PDF, EDA, công cụ chọn kích thước chunk và giao diện Flask. Đồ thị, Neo4j và đánh giá GraphRAG thuộc phần tiếp theo.

## Yêu cầu

- Python 3.15 trên Windows.
- Ollama chạy local, có mô hình `qwen2.5:3b` và `bge-m3` khi sinh câu hỏi gợi ý hoặc đánh giá chunk.
- PDF đặt tại `data/raw/nvqs.pdf`.
- Cài các gói Python trong môi trường ảo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Tùy chọn sửa `.env` để cấu hình đường dẫn, địa chỉ Ollama, tên mô hình, chế độ fake và hệ số ký tự trên token. Đường dẫn tương đối được tính từ thư mục dự án. Không đưa PDF luật và cache embedding vào Git.

## Thứ tự chạy

1. Trích xuất PDF và tạo dữ liệu Điều:

```powershell
python -m data.src.preprocess
```

Lệnh này tạo `data/processed/text_clean.txt`, `articles.jsonl` và `preprocess_log.json`. Log ghi số dòng chú thích bị bỏ, số tham chiếu bị gỡ, ví dụ làm sạch và cảnh báo kiểm tra Điều.

2. Tính thống kê, báo cáo và biểu đồ:

```powershell
python -m data.src.eda
```

Kết quả nằm trong `data/eda/`, gồm `eda_stats.json`, `eda_report.md` và các biểu đồ PNG trong `figures/`.

3. Chuẩn bị bộ câu hỏi kiểm tra. Nếu có file cũ `legacy/questions.csv` với cả hai cột `question` và `article_id`, chép file vào `data/chunk_eval/questions.csv`. Nếu chưa có bộ câu hỏi, có thể sinh gợi ý bằng mô hình local:

```powershell
python -m data.src.make_questions
```

Lệnh chỉ ghi `data/chunk_eval/questions_suggested.csv`. Nhóm cần duyệt câu hỏi thủ công và chép câu đã chọn vào `questions.csv`. Không dùng thẳng câu gợi ý làm dữ liệu kiểm tra.

4. Chạy đánh giá và chọn chunk size. Cần Ollama với mô hình embedding đã cấu hình:

```powershell
python -m data.src.eval_chunk_size --k 4 --sizes 200,250,300,350,400,500,600,800,1000,1250,1500,1800,2200,3000
```

Có thể truyền đường dẫn câu hỏi khác bằng `--questions`. Lệnh kiểm tra schema và mã Điều, in cảnh báo nếu có dưới 40 câu, ghi kết quả và khoảng tin cậy bootstrap vào `data/chunk_eval/`.

5. Tạo chunk chính thức theo kích thước đã chọn:

```powershell
python -m data.src.build_chunks
```

Để thử thủ công một kích thước, truyền `--max-chars 800`. Để tạo thêm chunk so sánh theo cửa sổ token ước lượng:

```powershell
python -m data.src.build_chunks --tokens 600 --overlap 100
```

Chunk chính nằm trong `data/processed/chunks.jsonl`, bản so sánh nằm trong `chunks_paper600.jsonl`.

6. Chạy kiểm thử offline:

```powershell
python -m pytest -q
```

7. Mở giao diện:

```powershell
$env:USE_FAKE_SERVICE = "1"
python -m frontend.app
```

Giao diện dev chạy tại `http://127.0.0.1:5000`. Dịch vụ thật sẽ được cài ở phần tiếp theo. Khi chạy production có thể dùng:

```powershell
waitress-serve --call frontend.app:create_app
```

Các trang gồm Trang chủ, Dữ liệu và EDA, Chunk size, Hỏi đáp. Endpoint `/healthz` trả trạng thái JSON.

## Cấu trúc chính

```text
config.py
data/
  raw/nvqs.pdf
  processed/
  eda/
  chunk_eval/
  src/
backend/
frontend/
tests/
```

## Giả định

- Hệ số 2.3 ký tự trên mỗi token là ước lượng cho văn bản tiếng Việt. Không dùng tokenizer riêng của mô hình.
- Khi chia văn bản không có khoản hoặc điểm, ưu tiên ranh giới câu, sau đó mới chia theo khoảng trắng.
- Câu hỏi do mô hình sinh ra là gợi ý. Người dùng phải duyệt trước khi đưa vào tập đánh giá.
- Các báo cáo và biểu đồ được sinh trực tiếp từ `articles.jsonl`, không chứa số liệu ước lượng thủ công.

## Hạn chế đã biết

- Kết quả đánh giá chunk size chỉ đáng tin cậy khi bộ câu hỏi đại diện và có đủ câu. Ngưỡng dưới 40 câu được cảnh báo, nhưng không bị chặn.
- Bootstrap dùng khoảng tin cậy 95% với 2000 lần lấy mẫu có hoàn lại. Tương đương được xác định khi khoảng tin cậy ghép cặp của cả Hit rate và MRR chứa 0.
- Chunk theo token dùng số ký tự trên token ước lượng, không khớp chính xác tokenization của bài báo.
- Bộ dữ liệu câu hỏi cũ không được cung cấp trong thư mục `legacy/`. Cho tới khi câu hỏi gợi ý được duyệt và lưu vào `questions.csv`, chưa thể tạo `selection.json` hoặc chunk chính thức từ kết quả thực nghiệm.
- `backend.service.get_service()` là hợp đồng khung và chủ ý báo `NotImplementedError`. Chế độ fake chỉ để kiểm tra giao diện, không phải kết quả GraphRAG.
- PyMuPDF có thể phát cảnh báo deprecation từ thư viện phụ thuộc khi pytest chạy.
