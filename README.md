# GraphRAG trên podcast

Bản mẫu nghiên cứu xử lý bản ghi podcast, đánh giá kích thước chunk và cung cấp giao diện hỏi đáp. Dữ liệu podcast đầu vào là các tệp JSON UTF-8 trong `data/raw/podcast/`, mỗi tệp có trường `episode` và `text`. Bộ dữ liệu là bản chép lời các tập *Behind the Tech* từ BenchmarkQED.

## Yêu cầu

- Python và môi trường ảo cài các gói trong `requirements.txt`
- Ollama chạy cục bộ với `qwen2.5:3b` và `bge-m3` cho sinh câu hỏi, embedding và đánh giá
- Docker Desktop nếu dùng Neo4j ở các pha GraphRAG

Không sử dụng API trả phí. Các mô hình Ollama chạy tại máy của bạn.

### Tải dữ liệu

Nếu cần tải lại bộ dữ liệu, dùng môi trường riêng để không cài `benchmark-qed` vào `.venv` của dự án:

```powershell
python -m venv D:\bqed-venv
D:\bqed-venv\Scripts\python.exe -m pip install benchmark-qed
D:\bqed-venv\Scripts\benchmark-qed.exe data download podcast D:\graphrag-nvqs\data\raw\podcast
```

Sau khi tải, đặt các tệp JSON vào `data/raw/podcast/`. Dữ liệu hiện có gồm một JSON cho mỗi tập, với tiêu đề ở `episode` và bản chép lời ở `text`.

## Quy trình dữ liệu

```powershell
python -m data.src.load_data
python -m data.src.preprocess
python -m data.src.eda
python -m data.src.make_questions
python -m data.src.eval_chunk_size --k 4
python -m data.src.build_chunks
python -m data.src.build_chunks --tokens 600 --overlap 100
```

`load_data` sắp xếp các tệp JSON theo tên và mặc định chọn năm tập đầu; có thể đổi số tập bằng `--episodes N`. `preprocess` chuẩn hóa Unicode NFC, gộp khoảng trắng, bỏ ký tự điều khiển và chuẩn hóa dấu nháy, đồng thời giữ lại tên người nói và nhãn lượt thoại. `eda` tạo thống kê theo tập, tổng quan, từ khóa phổ biến đã loại từ dừng và biểu đồ PNG. Kết quả được ghi vào `data/processed/`, `data/eda/` và `data/chunk_eval/`.

`make_questions` tạo bộ câu hỏi gợi ý để đánh giá truy hồi. Bộ lọc tự động không thay thế khâu duyệt của con người; các câu chưa được duyệt được lưu với `reviewed=false`. Không xem câu hỏi tự sinh là đã được người duyệt.

`eval_chunk_size` so sánh các kích thước chunk bằng Hit@k và MRR@k, khoảng tin cậy 95%, đồng thời ghi kích thước được chọn vào `data/chunk_eval/selection.json`. `build_chunks` dùng kích thước đã chọn; lệnh thứ hai tạo bộ paper600 riêng với cửa sổ 600 token và overlap 100 token. Mỗi chunk giữ mã tập cùng vị trí ký tự trong tài liệu nguồn.

## GraphRAG

Lập chỉ mục Neo4j chỉ dùng `data/processed/chunks_paper600.jsonl`; bộ `chunks.jsonl` vẫn dành cho quy trình chunk và giao diện podcast. Chạy `python -m backend.indexing.index_pipeline --estimate-time` để xem ước lượng, `--limit-chunks 3` để chạy pilot, rồi chạy không tham số để lập chỉ mục đầy đủ. Pipeline lưu cache và trạng thái ở `data/processed/graph_cache/` và `data/processed/graph_index_state.json` để tiếp tục sau gián đoạn.

Báo cáo cộng đồng chấp nhận từ 1 đến 5 findings. Mô hình được thử lại tối đa hai lần để sửa JSON; nếu vẫn không đạt, pipeline giữ phần hợp lệ và đánh dấu `low_quality=true` thay vì dừng. C0 là cấp cộng đồng thô nhất. Cửa sổ Ollama là 8192 token, có thể cấu hình qua `CTX_TOKENS`; ngân sách báo cáo dành riêng chỗ cho prompt và tối đa 1024 token đầu ra.

## Đánh giá mù

Sau khi có đồ thị, chạy `python -m evaluate.generate_questions`, duyệt thủ công bộ câu hỏi nếu cần, rồi chạy `python -m evaluate.generate_answers` và `python -m evaluate.build_pending`. Trong lúc chấm chỉ dùng `python -m evaluate.tools`; không mở `evaluate/work/key.json`, `evaluate/answers/` hoặc `evaluate/results/`. Sau khi chấm hết, chạy lần lượt `python -m evaluate.aggregate`, `python -m evaluate.compare_with_paper`, `python -m evaluate.human_calibration` và `python -m evaluate.report`. Mẫu hiệu chuẩn chưa được chấm tay sẽ không có kappa.

## Kiểm thử

```powershell
pytest
```

Các bài kiểm thử đơn vị không cần gọi Ollama. Quy trình tạo embedding và đánh giá trên dữ liệu thật cần Ollama cùng các mô hình nêu trên.

## Giao diện

```powershell
python -m frontend.app
```

Ứng dụng Flask mặc định phục vụ tại `http://127.0.0.1:5000`. Dữ liệu thống kê, kết quả đánh giá và chunk được hiển thị nếu các bước tương ứng đã tạo tệp đầu ra. Dịch vụ hỏi đáp giả chỉ dành cho kiểm tra giao diện; bật `USE_FAKE_SERVICE=1` trong môi trường phát triển.

Để chạy bằng Waitress:

```powershell
waitress-serve --call frontend.app:create_app
```

## Ghi chú

- Không đưa dữ liệu podcast, kết quả đánh giá, cache hoặc log cục bộ vào kho mã nguồn.
- `benchmark-qed` không thuộc môi trường ảo của dự án; chỉ cài trong môi trường riêng nếu cần tái lập benchmark ngoài quy trình này.
- Kết quả hiện tại và các giới hạn của lần chạy được ghi riêng trong `docs/RUN_REPORT.md` trên máy thực hiện.
