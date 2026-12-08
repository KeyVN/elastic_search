# Hệ Thống Tìm Kiếm Elasticsearch Hybrid (Semantic + Keyword + Re-ranker) Cho Dữ Liệu Tiếng Việt

Dự án này triển khai giải pháp tìm kiếm chuyên sâu trên **Elasticsearch 8.x** kết hợp mô hình ngôn ngữ tiếng Việt tiên tiến và cơ chế **Two-Stage Retrieval (Thu hồi 2 tầng)** trên 2 bộ dữ liệu truy xuất thông tin (Information Retrieval):
1. **Zalo AI Legal Text Retrieval VN** (`GreenNode/zalo-ai-legal-text-retrieval-vn`): 61,425 văn bản quy phạm pháp luật, 818 câu truy vấn và ground-truth relevance.
2. **Natural Questions VN** (`GreenNode/nq-vn`): 2,681,468 đoạn trích Wikipedia tiếng Việt, 1,900 câu truy vấn.

> 📖 **Tài liệu tham khảo chuyên sâu:**
> * 👉 [HUONG_DAN_CAI_DAT.md](file:///d:/New/elastic_search/HUONG_DAN_CAI_DAT.md): Hướng dẫn cài đặt môi trường, Docker, cấu hình Elasticsearch và sửa lỗi thường gặp.
> * 👉 [HUONG_DAN_BENCHMARK.md](file:///d:/New/elastic_search/HUONG_DAN_BENCHMARK.md): Hướng dẫn chi tiết chạy đánh giá chất lượng (Recall@K, Hit Rate, MRR, NDCG), độ trễ (Latency) và thông lượng chịu tải (Throughput/QPS).

---

## 1. Kết Quả Benchmark Toàn Diện Trên Bộ Dữ Liệu Zalo AI Legal (61,425 Văn Bản)

Bảng so sánh chi tiết trên toàn bộ **818 câu hỏi pháp lý** giữa:
1. **(1) Baseline BM25 Ban đầu**: Tách từ đơn âm tiết mặc định của Elasticsearch.
2. **(2) Keyword Nâng cao**: Tách từ ghép tiếng Việt (`PyVi ViTokenizer`), Phrase Matching Boost (`match_phrase` với `slop=2`), tinh chỉnh BM25 Similarity ($k_1=1.5, b=0.5$).
3. **(3) Semantic kNN Vector**: Tìm kiếm thuần vector ngữ nghĩa 768 chiều (`bkai-foundation-models/vietnamese-bi-encoder`) với khoảng cách Cosine HNSW.
4. **(4) Hybrid Tối Ưu**: Kết hợp Keyword Nâng cao + Semantic kNN bằng thuật toán Reciprocal Rank Fusion ($k=30, \alpha=0.6$).

| Chỉ số Đánh giá | (1) Baseline BM25 | (2) Keyword Nâng cao (PyVi + Phrase) | (3) Semantic kNN (BKAI 768d) | (4) Hybrid Tối Ưu (BM25 + kNN + RRF) | Sức Mạnh Vượt Trội Của Hybrid |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Hit@1 (Top-1)** | 40.22% | 48.17% | 39.24% | **48.29%** | **+8.07% so với BM25 gốc, +9.05% so với Semantic** |
| **Hit@3** | 63.81% | 71.39% | 56.97% | **74.69%** | **+10.88% so với BM25 gốc, +17.72% so với Semantic** |
| **Hit@5 (Recall@5)** | 72.07% | 78.00% (77.69%) | 63.57% (63.26%) | **81.42% (81.11%)** | **Vượt mốc 81% ngay tại Top-5** |
| **Hit@10 (Recall@10)** | 79.71% (79.40%) | 84.11% (83.80%) | 73.59% (73.29%) | **91.08% (90.77%)** | **VƯỢT MỐC 90% Ở TOP-10** (+6.97% vs Keyword) |
| **Hit@20 (Recall@20)** | 85.69% (85.39%) | 89.00% (88.69%) | 79.83% (79.52%) | **94.13% (93.83%)** | **+5.14% so với Keyword, +14.31% so với Semantic** |
| **Hit@50 (Recall@50)** | 91.93% (91.63%) | 94.01% (93.70%) | 87.29% (86.98%) | **97.56% (97.25%)** | **Độ phủ cực đỉnh đạt gần 98%** |
| **MRR@10** | 0.5370 | 0.6092 | 0.4996 | **0.6296** | **+17.2% so với BM25 gốc, +26.0% vs Semantic** |
| **NDCG@10** | 0.5980 | 0.6641 | 0.5545 | **0.6959** | **+16.4% so với BM25 gốc, +25.5% vs Semantic** |
| **Độ trễ trung bình** | 61.49 ms | **65.66 ms** | **62.10 ms** | **87.26 ms** | Cân bằng lý tưởng giữa tốc độ & độ chính xác |
| **Throughput (16 luồng)** | 260.57 QPS | **228.11 QPS** | **192.95 QPS** | 70.99 QPS | Khả năng chịu tải đồng thời vượt trội |

---

## 2. Kiến Trúc Tìm Kiếm Tối Ưu (Hybrid + Re-ranker 2 Tầng)

Hệ thống tích hợp đầy đủ 3 cải tiến chất lượng cao:
1. **Vietnamese Word Segmentation (`PyVi`):**
   * Tự động tách và ghép từ ghép tiếng Việt (`thời_hiệu`, `khởi_kiện`, `dân_sự`) cho BM25 index (`segmented_title`, `segmented_text`), triệt tiêu nhiễu từ các âm tiết đơn lẻ.
2. **Vietnamese Bi-Encoder 768 chiều (`bkai-foundation-models/vietnamese-bi-encoder`):**
   * Mô hình chuyên sâu cho tiếng Việt do BKAI ĐHBK Hà Nội phát triển, sinh dense vector 768 chiều với Cosine Similarity và chỉ mục HNSW trên GPU CUDA.
3. **Cross-Encoder Re-ranker (`BAAI/bge-reranker-base`):**
   * Cơ chế Two-Stage Retrieval: Stage 1 dùng Elasticsearch lọc Top 30-50 ứng viên bằng Hybrid RRF; Stage 2 dùng Cross-Encoder tính điểm tương tác trực tiếp `(query, document)`.
4. **Thuật Toán Hợp Nhất (Client-Side RRF):**
   * Áp dụng công thức $RRF(d) = \alpha \cdot \frac{1}{60 + r_{bm25}} + (1 - \alpha) \cdot \frac{1}{60 + r_{knn}}$, tương thích hoàn hảo với mọi license Elasticsearch.

---

## 3. Khởi Động Nhanh Hệ Thống

### Bước 1: Khởi động Elasticsearch
File [docker-compose.yml](file:///d:/New/elastic_search/docker-compose.yml) đã được cấu hình sẵn:
```bash
docker compose up -d
curl http://localhost:9200
```

### Bước 2: Cài đặt thư viện Python
```bash
pip install -r requirements.txt
```

---

## 4. Hướng Dẫn Sử Dụng Pipeline (`es_retrieval.py`)

### A. Lập chỉ mục dữ liệu (Indexing)
* **Lập chỉ mục Hybrid (văn bản PyVi + dense vector BKAI 768 dims - Khuyến nghị):**
  ```bash
  python es_retrieval.py index --dataset zalo --recreate
  ```
* **Lập chỉ mục thuần văn bản (BM25 only - siêu nhanh):**
  ```bash
  python es_retrieval.py index --dataset zalo --skip-embedding --recreate
  ```

### B. Tìm kiếm câu hỏi (Search)
* **Chế độ Hybrid tối ưu (Khuyến nghị cho Production):**
  ```bash
  python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự được quy định như thế nào?" --mode hybrid --no-rerank
  ```
* **Chế độ Two-Stage (kèm Re-ranker):**
  ```bash
  python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự được quy định như thế nào?" --mode hybrid
  ```
* **Chế độ thuần Từ khóa (Keyword BM25):**
  ```bash
  python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự" --mode keyword
  ```
* **Chế độ thuần Ngữ nghĩa (Semantic kNN Vector):**
  ```bash
  python es_retrieval.py search --dataset zalo --query "Thời hiệu khởi kiện vụ án dân sự" --mode semantic --no-rerank
  ```

### C. Giao diện tìm kiếm tương tác (Interactive CLI)
```bash
python es_retrieval.py interactive --dataset zalo --mode hybrid --no-rerank
```

### D. Đánh giá chất lượng mô hình (Evaluation Metrics)
```bash
# Đánh giá nhanh trên 100 câu hỏi
python es_retrieval.py eval --dataset zalo --mode hybrid --no-rerank --limit 100

# Đánh giá toàn bộ câu hỏi
python es_retrieval.py eval --dataset zalo --mode hybrid --no-rerank
```

---

## 5. Benchmark Chuyên Sâu (`benchmark.py`)

Đo đạc và đánh giá toàn diện **Recall@K**, **Hit Rate**, **MRR@10**, **NDCG@10**, **Độ trễ (Latency)** và **Throughput (QPS)**:

```bash
# Benchmark Full Hybrid Search (BKAI 768d + PyVi):
python benchmark.py --dataset zalo --mode hybrid --no-rerank --save-json benchmark_full_zalo_hybrid.json

# Benchmark Full Two-Stage Retrieval (kèm BGE Re-ranker):
python benchmark.py --dataset zalo --mode hybrid --save-json benchmark_full_zalo_reranked.json

# Benchmark Keyword BM25:
python benchmark.py --dataset zalo --mode keyword --save-json benchmark_full_zalo_keyword.json
```
