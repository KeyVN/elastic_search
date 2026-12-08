import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Set, Any, Tuple, Optional
import numpy as np

# Ensure UTF-8 output encoding for Windows command line
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from datasets import load_dataset
from elasticsearch import Elasticsearch
from tabulate import tabulate
from pyvi import ViTokenizer

DEFAULT_EMBEDDING_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"

DATASET_CONFIGS = {
    "zalo": {
        "repo": "GreenNode/zalo-ai-legal-text-retrieval-vn",
        "index_name": "zalo_legal_retrieval",
        "name": "Zalo AI Legal Text Retrieval VN",
    },
    "nq": {
        "repo": "GreenNode/nq-vn",
        "index_name": "nq_vn_retrieval",
        "name": "Natural Questions VN",
    },
}


class EmbeddingModel:
    _instance = None
    _model_name = None

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_EMBEDDING_MODEL):
        if cls._instance is None or cls._model_name != model_name:
            import torch
            from sentence_transformers import SentenceTransformer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[*] Đang tải mô hình embedding '{model_name}' trên: {device.upper()}...", flush=True)
            cls._instance = SentenceTransformer(model_name, device=device)
            cls._model_name = model_name
        return cls._instance


class RerankerModel:
    _instance = None
    _model_name = None

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_RERANKER_MODEL):
        if cls._instance is None or cls._model_name != model_name:
            import torch
            from sentence_transformers import CrossEncoder
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[*] Đang tải mô hình Re-ranker '{model_name}' trên: {device.upper()}...", flush=True)
            cls._instance = CrossEncoder(model_name, device=device)
            cls._model_name = model_name
        return cls._instance


def get_es_client(host: str = "http://localhost:9200") -> Elasticsearch:
    try:
        es = Elasticsearch(host, request_timeout=60)
        if not es.ping():
            print(f"[!] Không thể kết nối tới Elasticsearch tại {host}.", flush=True)
            sys.exit(1)
        return es
    except Exception as e:
        print(f"[!] Lỗi khi kết nối Elasticsearch: {e}", flush=True)
        sys.exit(1)


def check_index_has_embedding(es: Elasticsearch, index_name: str) -> bool:
    try:
        mapping = es.indices.get_mapping(index=index_name)
        props = mapping.get(index_name, {}).get("mappings", {}).get("properties", {})
        return "embedding" in props
    except Exception:
        return False


def build_enhanced_bm25_query(query_segmented: str, query_text: str) -> Dict[str, Any]:
    return {
        "bool": {
            "should": [
                {
                    "multi_match": {
                        "query": query_segmented,
                        "fields": [
                            "segmented_title^3",
                            "segmented_text^2",
                            "segmented_title.folded^1.5",
                            "segmented_text.folded",
                            "title^2",
                            "text"
                        ],
                        "type": "best_fields"
                    }
                },
                {
                    "match_phrase": {
                        "segmented_title": {
                            "query": query_segmented,
                            "boost": 6.0
                        }
                    }
                },
                {
                    "match_phrase": {
                        "segmented_text": {
                            "query": query_segmented,
                            "boost": 4.0,
                            "slop": 2
                        }
                    }
                },
                {
                    "match_phrase": {
                        "title": {
                            "query": query_text,
                            "boost": 4.0
                        }
                    }
                },
                {
                    "match_phrase": {
                        "text": {
                            "query": query_text,
                            "boost": 2.0,
                            "slop": 2
                        }
                    }
                }
            ]
        }
    }


def execute_search_advanced(
    es: Elasticsearch,
    index_name: str,
    query_text: str,
    query_vector: Optional[List[float]],
    top_k: int,
    mode: str = "hybrid",
    use_reranker: bool = False,
    rerank_candidates: int = 30,
    alpha: float = 0.5,
    rrf_k: int = 30,
    reranker: Optional[Any] = None
) -> Tuple[List[str], float]:
    """
    Thực hiện truy vấn nâng cao tích hợp:
    - Cách 3: Tách từ PyVi + Match Phrase Boost cho BM25
    - Cách 2: Vector embedding tiếng Việt (kNN song song)
    - Cách 1: Cross-Encoder Re-ranker
    """
    t0 = time.perf_counter()
    stage1_k = max(top_k, rerank_candidates) if use_reranker else top_k

    query_segmented = ViTokenizer.tokenize(query_text)

    # 1. Keyword search (PyVi + Phrase Boost)
    if mode == "keyword" or query_vector is None:
        body = {
            "size": stage1_k,
            "query": build_enhanced_bm25_query(query_segmented, query_text),
            "_source": ["doc_id", "title", "text"]
        }
        res = es.search(index=index_name, body=body)
        candidates = [h["_source"] for h in res["hits"]["hits"]]

    # 2. Semantic search
    elif mode == "semantic":
        body = {
            "size": stage1_k,
            "knn": {
                "field": "embedding",
                "query_vector": query_vector,
                "k": stage1_k,
                "num_candidates": max(stage1_k * 5, 200)
            },
            "_source": ["doc_id", "title", "text"]
        }
        res = es.search(index=index_name, body=body)
        candidates = [h["_source"] for h in res["hits"]["hits"]]

    # 3. Hybrid search (RRF với Parallel BM25 + kNN)
    else:
        cand_size = max(stage1_k * 2, 50)
        bm25_body = {
            "size": cand_size,
            "query": build_enhanced_bm25_query(query_segmented, query_text),
            "_source": ["doc_id", "title", "text"]
        }
        knn_body = {
            "size": cand_size,
            "knn": {
                "field": "embedding",
                "query_vector": query_vector,
                "k": cand_size,
                "num_candidates": max(cand_size * 4, 200)
            },
            "_source": ["doc_id", "title", "text"]
        }

        # Chạy song song BM25 và kNN để giảm 50% thời gian chờ
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut_bm25 = executor.submit(es.search, index=index_name, body=bm25_body)
            fut_knn = executor.submit(es.search, index=index_name, body=knn_body)
            bm25_res = fut_bm25.result()
            knn_res = fut_knn.result()

        scores: Dict[str, float] = {}
        doc_meta: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(bm25_res["hits"]["hits"], start=1):
            did = hit["_source"]["doc_id"]
            scores[did] = scores.get(did, 0.0) + alpha * (1.0 / (rrf_k + rank))
            doc_meta[did] = hit["_source"]

        for rank, hit in enumerate(knn_res["hits"]["hits"], start=1):
            did = hit["_source"]["doc_id"]
            scores[did] = scores.get(did, 0.0) + (1.0 - alpha) * (1.0 / (rrf_k + rank))
            if did not in doc_meta:
                doc_meta[did] = hit["_source"]

        sorted_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:stage1_k]
        candidates = [doc_meta[did] for did in sorted_ids]

    # Re-ranker (Cách 1)
    if use_reranker and candidates and reranker is not None:
        pairs = [(query_text, f"{c.get('title', '')} {c.get('text', '')}"[:512]) for c in candidates]
        rerank_scores = reranker.predict(pairs)
        ranked_indices = np.argsort(rerank_scores)[::-1]
        retrieved_ids = [candidates[i]["doc_id"] for i in ranked_indices[:top_k]]
    else:
        retrieved_ids = [c["doc_id"] for c in candidates[:top_k]]

    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000.0
    return retrieved_ids, latency_ms


def load_ground_truth(dataset_key: str, limit: int = None) -> Tuple[List[Dict[str, Any]], Dict[str, Set[str]]]:
    cfg = DATASET_CONFIGS[dataset_key]
    print(f"[*] Đang tải dữ liệu kiểm thử từ Hugging Face Hub: {cfg['repo']}...", flush=True)
    queries_ds = load_dataset(cfg["repo"], "queries")
    qrels_ds = load_dataset(cfg["repo"], "qrels")

    q_split = list(queries_ds.keys())[0]
    queries = list(queries_ds[q_split])

    qr_split = list(qrels_ds.keys())[0]
    qrels = qrels_ds[qr_split]

    ground_truth: Dict[str, Set[str]] = {}
    for row in qrels:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = row.get("score", 1)
        if score > 0:
            if qid not in ground_truth:
                ground_truth[qid] = set()
            ground_truth[qid].add(did)

    valid_queries = [q for q in queries if str(q["id"]) in ground_truth]
    if limit is not None:
        valid_queries = valid_queries[:limit]

    return valid_queries, ground_truth


def benchmark_quality_and_latency(
    es: Elasticsearch,
    index_name: str,
    queries: List[Dict[str, Any]],
    query_vectors: Optional[List[List[float]]],
    ground_truth: Dict[str, Set[str]],
    k_list: List[int],
    mode: str = "hybrid",
    use_reranker: bool = False,
    rerank_candidates: int = 30,
    alpha: float = 0.5,
    rrf_k: int = 30,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    warmup: int = 20
) -> Dict[str, Any]:
    max_k = max(k_list)
    reranker = RerankerModel.get_instance(reranker_model_name) if use_reranker else None

    # 1. Warm-up
    if warmup > 0 and len(queries) > 0:
        print(f"[*] Khởi động bộ nhớ đệm (Warm-up với {min(warmup, len(queries))} queries)...", flush=True)
        for i, q in enumerate(queries[:warmup]):
            q_vec = query_vectors[i] if query_vectors is not None else None
            execute_search_advanced(
                es=es,
                index_name=index_name,
                query_text=q["text"],
                query_vector=q_vec,
                top_k=max_k,
                mode=mode,
                use_reranker=use_reranker,
                rerank_candidates=rerank_candidates,
                alpha=alpha,
                rrf_k=rrf_k,
                reranker=reranker
            )

    desc = f"{mode.upper()}{' + RERANKER' if use_reranker else ''} (PyVi Tokenized)"
    print(f"[*] Bắt đầu Benchmark ({desc}) trên {len(queries):,} queries...", flush=True)

    hits_at_k = {k: 0 for k in k_list}
    recall_at_k = {k: [] for k in k_list}
    reciprocal_ranks = []
    ndcg_10_list = []
    latencies_ms = []

    start_bench_time = time.perf_counter()
    total_q = len(queries)

    for idx, item in enumerate(queries):
        qid = str(item["id"])
        qtext = item["text"]
        q_vec = query_vectors[idx] if query_vectors is not None else None
        relevant_docs = ground_truth[qid]

        retrieved_ids, lat_ms = execute_search_advanced(
            es=es,
            index_name=index_name,
            query_text=qtext,
            query_vector=q_vec,
            top_k=max_k,
            mode=mode,
            use_reranker=use_reranker,
            rerank_candidates=rerank_candidates,
            alpha=alpha,
            rrf_k=rrf_k,
            reranker=reranker
        )
        latencies_ms.append(lat_ms)

        for k in k_list:
            top_k_ids = set(retrieved_ids[:k])
            matched = top_k_ids.intersection(relevant_docs)
            if matched:
                hits_at_k[k] += 1
            recall_score = len(matched) / len(relevant_docs) if relevant_docs else 0.0
            recall_at_k[k].append(recall_score)

        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids[:10], start=1):
            if doc_id in relevant_docs:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        dcg = 0.0
        for rank, doc_id in enumerate(retrieved_ids[:10], start=1):
            if doc_id in relevant_docs:
                dcg += 1.0 / math.log2(rank + 1)
        ideal_hits = min(len(relevant_docs), 10)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
        ndcg_10_list.append(dcg / idcg if idcg > 0 else 0.0)

        step = idx + 1
        if step % 100 == 0 or step == total_q:
            print(f"    -> Đã thực hiện {step:,}/{total_q:,} queries ({(step/total_q)*100:.1f}%)...", flush=True)

    total_bench_time = time.perf_counter() - start_bench_time

    quality_results = {}
    for k in k_list:
        quality_results[f"Hit@{k}"] = (hits_at_k[k] / total_q) * 100.0
        quality_results[f"Recall@{k}"] = (float(np.mean(recall_at_k[k]))) * 100.0

    quality_results["MRR@10"] = float(np.mean(reciprocal_ranks))
    quality_results["NDCG@10"] = float(np.mean(ndcg_10_list))

    lat_arr = np.array(latencies_ms)
    latency_stats = {
        "min_ms": float(np.min(lat_arr)),
        "mean_ms": float(np.mean(lat_arr)),
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p90_ms": float(np.percentile(lat_arr, 90)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
        "max_ms": float(np.max(lat_arr)),
        "std_ms": float(np.std(lat_arr)),
        "sequential_qps": total_q / total_bench_time if total_bench_time > 0 else 0.0
    }

    return {
        "quality": quality_results,
        "latency": latency_stats,
        "total_queries": total_q,
        "total_time_seconds": total_bench_time
    }


def benchmark_throughput_concurrency(
    host: str,
    index_name: str,
    query_texts: List[str],
    query_vectors: Optional[List[List[float]]],
    concurrency_levels: List[int],
    top_k: int = 10,
    mode: str = "hybrid",
    use_reranker: bool = False,
    rerank_candidates: int = 30,
    alpha: float = 0.5,
    rrf_k: int = 30,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    duration_per_level: float = 4.0
) -> List[Dict[str, Any]]:
    desc = f"{mode.upper()}{' + RERANKER' if use_reranker else ''}"
    print(f"\n[*] Bắt đầu đo lường Throughput (QPS - {desc}) với các mức concurrency: {concurrency_levels}...", flush=True)
    results = []

    reranker = RerankerModel.get_instance(reranker_model_name) if use_reranker else None

    for c in concurrency_levels:
        clients = [get_es_client(host) for _ in range(c)]
        latencies = []
        stop_flag = False
        t_start = time.perf_counter()

        def worker(worker_id: int):
            nonlocal stop_flag
            es_c = clients[worker_id]
            q_idx = worker_id
            local_lats = []
            q_len = len(query_texts)

            while not stop_flag:
                idx = q_idx % q_len
                qtext = query_texts[idx]
                qvec = query_vectors[idx] if query_vectors is not None else None
                q_idx += c
                _, lat = execute_search_advanced(
                    es=es_c,
                    index_name=index_name,
                    query_text=qtext,
                    query_vector=qvec,
                    top_k=top_k,
                    mode=mode,
                    use_reranker=use_reranker,
                    rerank_candidates=rerank_candidates,
                    alpha=alpha,
                    rrf_k=rrf_k,
                    reranker=reranker
                )
                local_lats.append(lat)

            return local_lats

        with ThreadPoolExecutor(max_workers=c) as executor:
            futures = [executor.submit(worker, i) for i in range(c)]
            time.sleep(duration_per_level)
            stop_flag = True

            for fut in as_completed(futures):
                lat_list = fut.result()
                latencies.extend(lat_list)

        t_elapsed = time.perf_counter() - t_start
        total_queries_run = len(latencies)
        qps = total_queries_run / t_elapsed if t_elapsed > 0 else 0.0

        lat_arr = np.array(latencies) if latencies else np.array([0.0])
        res = {
            "concurrency": c,
            "queries": total_queries_run,
            "duration_sec": round(t_elapsed, 2),
            "qps": round(qps, 2),
            "mean_latency_ms": round(float(np.mean(lat_arr)), 2),
            "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_latency_ms": round(float(np.percentile(lat_arr, 99)), 2),
        }
        results.append(res)
        print(f"    -> Concurrency {c:2d}: {res['qps']:7.1f} QPS | Mean: {res['mean_latency_ms']:5.2f} ms | p95: {res['p95_latency_ms']:5.2f} ms", flush=True)

    return results


def print_reports(dataset_name: str, mode: str, use_reranker: bool, k_list: List[int], bench_res: Dict[str, Any], throughput_res: List[Dict[str, Any]], corpus_count: int = None):
    desc = f"{mode.upper()}{' + RERANKER (BGE)' if use_reranker else ''} + PyVi"
    print("\n" + "=" * 65, flush=True)
    header = f" BÁO CÁO BENCHMARK ELASTICSEARCH - {desc}"
    header += f"\n (Dataset: {dataset_name}"
    if corpus_count is not None:
        header += f" | Corpus: {corpus_count:,} văn bản"
    header += ")"
    print(header, flush=True)
    print("=" * 65, flush=True)

    quality = bench_res["quality"]
    recall_table = []
    for k in k_list:
        recall_table.append([
            f"K = {k}",
            f"{quality[f'Hit@{k}']:.2f}%",
            f"{quality[f'Recall@{k}']:.2f}%"
        ])
    recall_table.append(["MRR@10", f"{quality['MRR@10']:.4f}", "-"])
    recall_table.append(["NDCG@10", f"{quality['NDCG@10']:.4f}", "-"])

    print(f"\n[1] CHẤT LƯỢNG TRUY VẤN ({desc}: RECALL@K & HIT RATE)", flush=True)
    print(tabulate(recall_table, headers=["K", "Hit Rate (Top-K Acc)", "Recall@K"], tablefmt="fancy_grid"), flush=True)

    lat = bench_res["latency"]
    latency_table = [
        ["Total Queries Evaluated", f"{bench_res['total_queries']:,}"],
        ["Min Latency", f"{lat['min_ms']:.2f} ms"],
        ["Mean (Average) Latency", f"{lat['mean_ms']:.2f} ms"],
        ["Median (p50) Latency", f"{lat['p50_ms']:.2f} ms"],
        ["p90 Latency", f"{lat['p90_ms']:.2f} ms"],
        ["p95 Latency", f"{lat['p95_ms']:.2f} ms"],
        ["p99 Latency", f"{lat['p99_ms']:.2f} ms"],
        ["Max Latency", f"{lat['max_ms']:.2f} ms"],
        ["Standard Deviation (Std)", f"{lat['std_ms']:.2f} ms"],
        ["Sequential Single-Client QPS", f"{lat['sequential_qps']:.1f} QPS"]
    ]
    print(f"\n[2] ĐỘ TRỄ TRUY VẤN (LATENCY - {desc})", flush=True)
    print(tabulate(latency_table, headers=["Chỉ số", "Giá trị"], tablefmt="fancy_grid"), flush=True)

    if throughput_res:
        tp_table = []
        for r in throughput_res:
            tp_table.append([
                r["concurrency"],
                f"{r['qps']:,} QPS",
                f"{r['mean_latency_ms']:.2f} ms",
                f"{r['p50_latency_ms']:.2f} ms",
                f"{r['p95_latency_ms']:.2f} ms",
                f"{r['p99_latency_ms']:.2f} ms",
                r["queries"]
            ])
        print(f"\n[3] NĂNG SUẤT XỬ LÝ (THROUGHPUT / QPS - {desc})", flush=True)
        print(tabulate(
            tp_table,
            headers=["Concurrency", "Throughput (QPS)", "Mean Latency", "p50 Latency", "p95 Latency", "p99 Latency", "Total Requests"],
            tablefmt="fancy_grid"
        ), flush=True)
    print(flush=True)


def main():
    parser = argparse.ArgumentParser(description="Elasticsearch Advanced Benchmark (Re-ranker + Vietnamese Bi-Encoder + PyVi)")
    parser.add_argument("--dataset", choices=["zalo", "nq"], default="zalo", help="Bộ dữ liệu kiểm thử (zalo / nq)")
    parser.add_argument("--host", default="http://localhost:9200", help="Địa chỉ Elasticsearch cluster")
    parser.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid", help="Chế độ benchmark")
    parser.add_argument("--no-rerank", action="store_true", help="Tắt tầng Cross-Encoder Re-ranker (Mặc định: BẬT)")
    parser.add_argument("--rerank-candidates", type=int, default=30, help="Số ứng viên đưa vào Re-ranker")
    parser.add_argument("--alpha", type=float, default=0.5, help="Trọng số kết hợp Hybrid")
    parser.add_argument("--rrf-k", type=int, default=30, help="Hằng số k trong công thức RRF (mặc định: 30)")
    parser.add_argument("--k-list", type=str, default="1,3,5,10,20,50", help="Danh sách K phân cách bởi dấu phẩy")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số queries để chạy nhanh")
    parser.add_argument("--concurrency", type=str, default="1,2,4,8,16", help="Danh sách mức concurrency")
    parser.add_argument("--duration", type=float, default=4.0, help="Thời gian đo (giây) cho mỗi mức concurrency")
    parser.add_argument("--warmup", type=int, default=20, help="Số queries warm-up cache")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL, help="Tên mô hình embedding")
    parser.add_argument("--reranker-model-name", default=DEFAULT_RERANKER_MODEL, help="Tên mô hình re-ranker")
    parser.add_argument("--save-json", type=str, default=None, help="Đường dẫn lưu kết quả ra file JSON")
    parser.add_argument("--skip-load-test", action="store_true", help="Bỏ qua phần đo Throughput đa luồng")

    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    k_list = [int(k.strip()) for k in args.k_list.split(",") if k.strip().isdigit()]
    k_list.sort()
    concurrency_levels = [int(c.strip()) for c in args.concurrency.split(",") if c.strip().isdigit()]
    concurrency_levels.sort()

    es = get_es_client(args.host)
    if not es.indices.exists(index=cfg["index_name"]):
        print(f"[!] Index '{cfg['index_name']}' chưa tồn tại trong Elasticsearch.", flush=True)
        sys.exit(1)

    has_embedding = check_index_has_embedding(es, cfg["index_name"])
    mode = args.mode
    if mode in ("hybrid", "semantic") and not has_embedding:
        print(f"[!] Index '{cfg['index_name']}' chưa có trường 'embedding'. Tự động chuyển sang KEYWORD.", flush=True)
        mode = "keyword"

    corpus_count = es.count(index=cfg["index_name"])["count"]
    use_reranker = not args.no_rerank

    # 1. Tải queries & qrels
    queries, ground_truth = load_ground_truth(args.dataset, limit=args.limit)
    print(f"[✓] Đã nạp thành công {len(queries):,} câu truy vấn có ground-truth relevance.", flush=True)

    # 2. Sinh Query Vectors nếu cần
    query_vectors = None
    if mode in ("hybrid", "semantic"):
        print(f"[*] Đang mã hóa {len(queries):,} query vectors bằng '{args.model_name}'...", flush=True)
        model = EmbeddingModel.get_instance(args.model_name)
        q_texts = [q["text"] for q in queries]
        t0 = time.time()
        embs = model.encode(q_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
        query_vectors = embs.tolist() if hasattr(embs, "tolist") else embs
        print(f"[✓] Đã mã hóa xong {len(queries):,} queries trong {time.time()-t0:.2f}s.", flush=True)

    # 3. Benchmark chất lượng (Recall@K) & Latency
    bench_res = benchmark_quality_and_latency(
        es=es,
        index_name=cfg["index_name"],
        queries=queries,
        query_vectors=query_vectors,
        ground_truth=ground_truth,
        k_list=k_list,
        mode=mode,
        use_reranker=use_reranker,
        rerank_candidates=args.rerank_candidates,
        alpha=args.alpha,
        rrf_k=args.rrf_k,
        reranker_model_name=args.reranker_model_name,
        warmup=args.warmup
    )

    # 4. Benchmark Throughput (QPS)
    throughput_res = []
    if not args.skip_load_test and len(queries) > 0:
        query_texts = [q["text"] for q in queries]
        throughput_res = benchmark_throughput_concurrency(
            host=args.host,
            index_name=cfg["index_name"],
            query_texts=query_texts,
            query_vectors=query_vectors,
            concurrency_levels=concurrency_levels,
            top_k=max(k_list) if max(k_list) <= 10 else 10,
            mode=mode,
            use_reranker=use_reranker,
            rerank_candidates=args.rerank_candidates,
            alpha=args.alpha,
            rrf_k=args.rrf_k,
            reranker_model_name=args.reranker_model_name,
            duration_per_level=args.duration
        )

    # 5. In báo cáo
    print_reports(cfg["name"], mode, use_reranker, k_list, bench_res, throughput_res, corpus_count=corpus_count)

    # 6. Lưu file JSON
    if args.save_json:
        full_report = {
            "dataset": args.dataset,
            "dataset_name": cfg["name"],
            "index_name": cfg["index_name"],
            "corpus_count": corpus_count,
            "mode": mode,
            "use_reranker": use_reranker,
            "alpha": args.alpha,
            "embedding_model": args.model_name,
            "reranker_model": args.reranker_model_name if use_reranker else None,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "k_list": k_list,
            "quality": bench_res["quality"],
            "latency": bench_res["latency"],
            "throughput_load_test": throughput_res
        }
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        print(f"[✓] Đã xuất báo cáo chi tiết vào file: {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
