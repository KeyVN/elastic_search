# Hướng Dẫn Cài Đặt và Triển Khai Hệ Thống Elasticsearch Tiếng Việt

Tài liệu này hướng dẫn chi tiết từng bước cài đặt môi trường, triển khai cụm **Elasticsearch**, nạp dữ liệu và chạy hệ thống tìm kiếm từ con số 0.

---

## 1. Yêu Cầu Hệ Thống (System Requirements)

* **Hệ điều hành:** Windows 10/11, Ubuntu 20.04/22.04+ hoặc macOS.
* **Bộ nhớ RAM:** Tối thiểu 4GB RAM (khuyến nghị từ 8GB trở lên để chạy mượt cả 2 bộ dữ liệu).
* **Dung lượng đĩa trống:** Tối thiểu 10GB (chứa cache Hugging Face và chỉ mục Elasticsearch).
* **Phần mềm cần có:**
  - **Python 3.10+** (đã tích hợp `pip`)
  - **Docker & Docker Compose** (khuyến nghị dùng Docker Desktop trên Windows/macOS)

---

## 2. Bước 1: Cài Đặt Môi Trường Python

### 1.1. (Tùy chọn) Khởi tạo Virtual Environment
Nên tạo môi trường ảo để tránh xung đột thư viện:

```bash
# Trên Windows:
python -m venv venv
venv\Scripts\activate

# Trên Linux/macOS:
python3 -m venv venv
source venv/bin/activate
```

### 1.2. Cài đặt các thư viện cần thiết
Dự án đã có sẵn file [requirements.txt](file:///d:/New/elastic_search/requirements.txt):

```bash
pip install -r requirements.txt
```

*Các gói thư viện gồm:*
* `elasticsearch`: Client Python chính thức kết nối Elasticsearch 8.x.
* `datasets`: Thư viện Hugging Face tải tập dữ liệu nhanh bằng định dạng Arrow/Parquet.
* `numpy`: Tính toán chỉ số thống kê (Percentile, Latency, Recall).
* `tabulate`: Hiển thị bảng biểu kết quả đẹp mắt trên Terminal.
* `pyvi`: Thư viện phân tách từ tiếng Việt (Vietnamese Word Segmentation) cho BM25.
* `sentence-transformers`: Tải và suy luận các mô hình Bi-Encoder và Cross-Encoder Re-ranker.
* `torch`: Framework PyTorch (tự động nhận GPU NVIDIA qua CUDA để tăng tốc độ mã hóa và xếp hạng gấp 15-20 lần so với CPU).

---

## 3. Bước 2: Cài Đặt & Khởi Động Elasticsearch

Có 2 cách triển khai Elasticsearch:

### Cách 1: Sử dụng Docker & Docker Compose (Khuyến nghị - Nhanh & Tiện nhất)

Dự án đã chuẩn bị sẵn file [docker-compose.yml](file:///d:/New/elastic_search/docker-compose.yml).

1. **Khởi động Elasticsearch:**
   ```bash
   docker compose up -d
   ```

2. **Kiểm tra trạng thái container:**
   ```bash
   docker compose ps
   ```

3. **Kiểm tra kết nối Elasticsearch:**
   ```bash
   curl http://localhost:9200
   ```
   *Nếu hiển thị thông tin JSON có `"tagline": "You Know, for Search"` là thành công.*

4. **Các lệnh quản trị container thường dùng:**
   * Xem log hoạt động: `docker compose logs -f`
   * Dừng container: `docker compose stop`
   * Khởi động lại: `docker compose start`
   * Xóa container (giữ nguyên dữ liệu volume): `docker compose down`

---

### Cách 2: Cài Đặt Trực Tiếp (Standalone Binary - Không Dùng Docker)

Nếu không sử dụng Docker, bạn có thể tải bản binary trực tiếp từ Elastic:

1. Tải **Elasticsearch 8.10.x** (hoặc mới hơn) dạng `.zip` từ trang chủ Elastic:  
   👉 [https://www.elastic.co/downloads/elasticsearch](https://www.elastic.co/downloads/elasticsearch)
2. Giải nén vào thư mục, ví dụ: `C:\elasticsearch-8.10.1`.
3. Mở file cấu hình `config\elasticsearch.yml` và chỉnh sửa/thêm các dòng sau (để tắt yêu cầu mật khẩu/SSL nội bộ):
   ```yaml
   cluster.name: local-cluster
   discovery.type: single-node
   xpack.security.enabled: false
   xpack.security.http.ssl.enabled: false
   http.port: 9200
   ```
4. Khởi động Elasticsearch:
   * Trên Windows: Chạy file `bin\elasticsearch.bat`
   * Trên Linux/macOS: Chạy `./bin/elasticsearch`
5. Kiểm tra tại trình duyệt: `http://localhost:9200`.

---

## 4. Bước 3: Tải & Lập Chỉ Mục Dữ Liệu (Indexing)

Sau khi Elasticsearch đã chạy, tiến hành nạp dữ liệu từ Hugging Face Hub:

### 4.1. Lập chỉ mục bộ dữ liệu Zalo AI Legal (61.4K văn bản)
```bash
# Lập chỉ mục Hybrid toàn diện (PyVi + BKAI 768 dims, tự động chạy GPU CUDA ~10-15 phút):
python es_retrieval.py index --dataset zalo --recreate

# (Tùy chọn) Nếu chỉ lập chỉ mục văn bản thuần BM25:
python es_retrieval.py index --dataset zalo --skip-embedding --recreate
```

### 4.2. Lập chỉ mục bộ dữ liệu Natural Questions VN (2.68M văn bản)
```bash
# Lập chỉ mục BM25 toàn bộ 2.68 triệu văn bản Wikipedia:
python es_retrieval.py index --dataset nq --skip-embedding --recreate
```
*(Sử dụng tối ưu hóa luồng đa nhiệm, hoàn tất toàn bộ 2.68 triệu văn bản trong ~2.6 phút).*

> **Mẹo test thử nhanh:** Nếu muốn nạp thử một số lượng tài liệu giới hạn để thử nghiệm:
> ```bash
> python es_retrieval.py index --dataset nq --limit 10000 --recreate
> ```

---

## 5. Bước 4: Kiểm Tra Hoạt Động & Benchmark

### 5.1. Thử nghiệm tìm kiếm một câu hỏi
```bash
# Chế độ Hybrid tối ưu (Khuyến nghị cho production):
python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự là bao lâu?" --mode hybrid --no-rerank

# Chế độ Two-Stage (có Re-ranker):
python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự là bao lâu?" --mode hybrid
```

### 5.2. Chạy thử nghiệm chế độ gõ câu hỏi tương tác (Interactive)
```bash
python es_retrieval.py interactive --dataset zalo --mode hybrid --no-rerank
```

### 5.3. Chạy Benchmark đo lường Recall@K, Latency và Throughput (QPS)
```bash
# Đo toàn bộ trên bộ dữ liệu Zalo (Hybrid BKAI 768d + PyVi):
python benchmark.py --dataset zalo --mode hybrid --no-rerank --save-json benchmark_full_zalo_hybrid.json

# Đo Two-Stage Retrieval (kèm BGE Re-ranker):
python benchmark.py --dataset zalo --mode hybrid --save-json benchmark_full_zalo_reranked.json
```

---

## 6. Xử Lý Các Sự Cố Thường Gặp (Troubleshooting)

### 1. Lỗi `failed to connect to the docker API`
* **Nguyên nhân:** Ứng dụng Docker Desktop chưa được mở hoặc dịch vụ Docker daemon bị tắt.
* **Cách xử lý:** Mở ứng dụng **Docker Desktop** từ menu Start/Applications và đợi biểu tượng Docker chuyển sang màu xanh lá (*Engine running*).

### 2. Lỗi `max virtual memory areas vm.max_map_count [...] is too low` (trên WSL2 / Linux)
* **Nguyên nhân:** Elasticsearch yêu cầu `vm.max_map_count` tối thiểu là `262144`.
* **Cách xử lý:** Chạy lệnh sau trên terminal máy chủ (hoặc trong WSL):
  ```bash
  sudo sysctl -w vm.max_map_count=262144
  ```
  Để lưu vĩnh viễn, thêm dòng `vm.max_map_count=262144` vào cuối file `/etc/sysctl.conf`.

### 3. Lỗi UnicodeEncodeError trên Command Prompt Windows
* **Nguyên nhân:** Mặc định Windows CMD dùng bảng mã `cp1252` hoặc `cp437` không in được tiếng Việt có dấu.
* **Cách xử lý:** Code đã được tích hợp sẵn cấu hình tự động chuyển sang UTF-8. Bạn cũng có thể chủ động chuyển codepage terminal trước khi chạy:
  ```bash
  chcp 65001
  ```

### 4. Bị giới hạn tốc độ tải từ Hugging Face Hub (Rate Limit)
* **Khắc phục:** Đặt biến môi trường `HF_TOKEN` chứa token của bạn:
  * PowerShell: `$env:HF_TOKEN = "your_huggingface_token"`
  * CMD: `set HF_TOKEN=your_huggingface_token`
  * Linux/macOS: `export HF_TOKEN="your_huggingface_token"`

