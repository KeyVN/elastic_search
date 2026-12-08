import argparse
import sys
import time
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Set, Any, Optional

# Ensure UTF-8 output encoding for Windows command line
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from datasets import load_dataset
from elasticsearch import Elasticsearch, helpers
from tabulate import tabulate
from pyvi import ViTokenizer

DEFAULT_EMBEDDING_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
EMBEDDING_DIM = 768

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

INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "refresh_interval": "-1",
        "index.translog.durability": "async",
        "index.translog.sync_interval": "15s",
        "analysis": {
            "analyzer": {
                "vi_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase"]
                },
                "vi_folded_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding"]
                }
            }
        },
        "similarity": {
            "default": {
                "type": "BM25",
                "k1": 1.5,
                "b": 0.5
            }
        }
    },
    "mappings": {
        "properties": {
            "doc_id": {"type": "keyword"},
            "title": {"type": "text"},
            "text": {"type": "text"},
            # Trường tách từ PyVi cho BM25 (Cách 3)
            "segmented_title": {
                "type": "text",
                "analyzer": "vi_analyzer",
                "fields": {
                    "folded": {
                        "type": "text",
                        "analyzer": "vi_folded_analyzer"
                    }
                }
            },
            "segmented_text": {
                "type": "text",
                "analyzer": "vi_analyzer",
                "fields": {
                    "folded": {
                        "type": "text",
                        "analyzer": "vi_folded_analyzer"
                    }
                }
            },
            # Trường Dense Vector Embedding tiếng Việt (Cách 2)
            "embedding": {
                "type": "dense_vector",
                "dims": EMBEDDING_DIM,
                "index": True,
                "similarity": "cosine"
            }
        }
    }
}


class EmbeddingModel:
    """Singleton quản lý mô hình Bi-Encoder embedding tiếng Việt (Cách 2)."""
    _instance = None
    _model_name = None

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_EMBEDDING_MODEL):
        if cls._instance is None or cls._model_name != model_name:
            import torch
            from sentence_transformers import SentenceTransformer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[*] Đang tải mô hình embedding '{model_name}' trên thiết bị: {device.upper()}...", flush=True)
            cls._instance = SentenceTransformer(model_name, device=device)
            cls._model_name = model_name
        return cls._instance


class RerankerModel:
    """Singleton quản lý mô hình Cross-Encoder Re-ranker (Cách 1)."""
    _instance = None
    _model_name = None

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_RERANKER_MODEL):
        if cls._instance is None or cls._model_name != model_name:
            import torch
            from sentence_transformers import CrossEncoder
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[*] Đang tải mô hình Re-ranker '{model_name}' trên thiết bị: {device.upper()}...", flush=True)
            cls._instance = CrossEncoder(model_name, device=device)
            cls._model_name = model_name
        return cls._instance


def get_es_client(host: str = "http://localhost:9200") -> Elasticsearch:
    try:
        es = Elasticsearch(host, request_timeout=60)
        if not es.ping():
            print(f"[!] Không thể kết nối tới Elasticsearch tại {host}.", flush=True)
            print("    Vui lòng kiểm tra container Elasticsearch đã chạy chưa: docker compose up -d", flush=True)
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


def create_index_if_needed(es: Elasticsearch, index_name: str, recreate: bool = False, with_embedding: bool = True):
    if es.indices.exists(index=index_name):
        if recreate:
            print(f"[*] Xóa index cũ: {index_name}...", flush=True)
            es.indices.delete(index=index_name)
        else:
            mapping = es.indices.get_mapping(index=index_name)
            props = mapping.get(index_name, {}).get("mappings", {}).get("properties", {})
            has_emb = "embedding" in props
            current_dims = props.get("embedding", {}).get("dims")
            if with_embedding and (not has_emb or current_dims != EMBEDDING_DIM):
                print(f"[!] Index '{index_name}' cần cập nhật cấu trúc vector ({EMBEDDING_DIM} dims). Đang tạo lại...", flush=True)
                es.indices.delete(index=index_name)
            else:
                print(f"[*] Index '{index_name}' đã tồn tại (Hỗ trợ Vector: {has_emb}, Dims: {current_dims}).", flush=True)
                return

    mapping_def = dict(INDEX_MAPPING["mappings"])
    if not with_embedding:
        mapping_def["properties"] = {k: v for k, v in mapping_def["properties"].items() if k != "embedding"}

    desc = f"Hybrid (BM25 PyVi + Dense Vector {EMBEDDING_DIM} dims)" if with_embedding else "BM25 PyVi Keyword"
    print(f"[*] Tạo index mới '{index_name}' chế độ {desc}...", flush=True)
    es.indices.create(
        index=index_name,
        settings=INDEX_MAPPING["settings"],
        mappings=mapping_def
    )
    print(f"[✓] Đã tạo index '{index_name}' thành công.", flush=True)


def generate_docs(corpus, index_name: str, with_embedding: bool = True, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 256, limit: int = None):
    """
    Sinh documents kết hợp cả 3 kỹ thuật:
    - Cách 3: Tách từ PyVi (segmented_title, segmented_text)
    - Cách 2: Vector embedding từ mô hình tiếng Việt chuyên biệt (embedding)
    """
    model = None
    if with_embedding:
        model = EmbeddingModel.get_instance(model_name)

    total = len(corpus) if limit is None else min(limit, len(corpus))

    for i in range(0, total, batch_size):
        end_idx = min(i + batch_size, total)
        batch_rows = [corpus[j] for j in range(i, end_idx)]

        # Tách từ tiếng Việt qua PyVi cho cả tiêu đề và nội dung
        seg_titles = [ViTokenizer.tokenize(r.get("title", "") or "") for r in batch_rows]
        seg_texts = [ViTokenizer.tokenize(r.get("text", "") or "") for r in batch_rows]

        if with_embedding and model is not None:
            # Dùng văn bản gốc (hoặc tách từ) để sinh embedding
            texts_to_embed = [
                f"{r.get('title', '') or ''} {r.get('text', '') or ''}"[:512].strip()
                for r in batch_rows
            ]
            embeddings = model.encode(texts_to_embed, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
        else:
            embeddings = [None] * len(batch_rows)

        for j, row in enumerate(batch_rows):
            doc_id = str(row.get("id", ""))
            doc_source = {
                "doc_id": doc_id,
                "title": row.get("title", "") or "",
                "text": row.get("text", "") or "",
                "segmented_title": seg_titles[j],
                "segmented_text": seg_texts[j],
            }
            emb = embeddings[j]
            if emb is not None:
                doc_source["embedding"] = emb.tolist() if hasattr(emb, "tolist") else emb

            yield {
                "_index": index_name,
                "_id": doc_id,
                "_source": doc_source
            }


def index_data(
    dataset_key: str,
    host: str = "http://localhost:9200",
    recreate: bool = False,
    with_embedding: bool = True,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    limit: int = None,
    chunk_size: int = 1000
):
    cfg = DATASET_CONFIGS[dataset_key]
    es = get_es_client(host)
    create_index_if_needed(es, cfg["index_name"], recreate=recreate, with_embedding=with_embedding)

    print(f"\n[*] Đang nạp dữ liệu corpus cho bộ '{cfg['name']}'...", flush=True)
    ds = load_dataset(cfg["repo"], "corpus")
    split_name = list(ds.keys())[0]
    corpus = ds[split_name]
    total_docs = len(corpus) if limit is None else min(limit, len(corpus))

    print(f"[*] Bắt đầu lập chỉ mục ({'HYBRID + PyVi' if with_embedding else 'KEYWORD PyVi'}) cho {total_docs:,} văn bản...", flush=True)
    start_time = time.time()

    success_count = 0
    actions = generate_docs(
        corpus=corpus,
        index_name=cfg["index_name"],
        with_embedding=with_embedding,
        model_name=model_name,
        batch_size=256 if with_embedding else 2500,
        limit=limit
    )

    log_interval = 5000 if with_embedding else 25000

    for ok, info in helpers.parallel_bulk(
        es,
        actions,
        chunk_size=chunk_size,
        thread_count=4 if with_embedding else 6,
        queue_size=4,
        raise_on_error=False
    ):
        if ok:
            success_count += 1
            if success_count % log_interval == 0 or success_count == total_docs:
                elapsed = time.time() - start_time
                docs_per_sec = success_count / elapsed if elapsed > 0 else 0
                pct = (success_count / total_docs) * 100
                remaining_docs = total_docs - success_count
                eta_min = (remaining_docs / docs_per_sec) / 60 if docs_per_sec > 0 else 0
                print(
                    f"    -> Đã index {success_count:,}/{total_docs:,} docs ({pct:.1f}%) | "
                    f"Tốc độ: {docs_per_sec:,.0f} docs/s | ETA: {eta_min:.1f} phút",
                    flush=True
                )

    print(f"[*] Đang hoàn thiện index...", flush=True)
    es.indices.put_settings(
        index=cfg["index_name"],
        settings={
            "index": {
                "refresh_interval": "1s",
                "translog.durability": "request"
            }
        }
    )
    es.indices.refresh(index=cfg["index_name"])

    elapsed = time.time() - start_time
    print(f"[✓] HOÀN TẤT: Đã index toàn bộ {success_count:,} văn bản trong {elapsed/60:.2f} phút ({success_count/elapsed:,.0f} docs/s).\n", flush=True)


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


def search(
    dataset_key: str,
    query_text: str,
    top_k: int = 5,
    mode: str = "hybrid",          # "hybrid", "keyword", "semantic"
    use_reranker: bool = True,     # Bật Re-ranker (Cách 1)
    rerank_candidates: int = 30,   # Số lượng ứng viên Stage 1 đưa vào Stage 2
    alpha: float = 0.5,
    rrf_k: int = 30,
    fusion: str = "rrf",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    host: str = "http://localhost:9200",
    es: Optional[Elasticsearch] = None
) -> List[Dict[str, Any]]:
    """
    Tìm kiếm 2 tầng (Two-Stage Retrieval):
    - Tầng 1: Elasticsearch Hybrid (BM25 PyVi + BKAI Dense Vector với RRF) lọc ra Top N ứng viên.
    - Tầng 2 (Nâng cao): Cross-Encoder Re-ranker chấm điểm chi tiết và xếp lại thứ hạng Top-1.
    """
    cfg = DATASET_CONFIGS[dataset_key]
    if es is None:
        es = get_es_client(host)

    index_name = cfg["index_name"]
    has_embedding = check_index_has_embedding(es, index_name)

    if mode in ("hybrid", "semantic") and not has_embedding:
        if mode == "semantic":
            raise ValueError(f"Index '{index_name}' chưa có trường 'embedding'. Hãy lập chỉ mục lại trước khi dùng mode=semantic.")
        print(f"[!] Chú ý: Index '{index_name}' chưa có trường 'embedding'. Tự động fallback sang Keyword (BM25) search.", flush=True)
        mode = "keyword"

    # Cách 3: Tách từ tiếng Việt qua PyVi cho câu truy vấn
    query_segmented = ViTokenizer.tokenize(query_text)

    # Nếu dùng re-ranker, Stage 1 cần lấy nhiều ứng viên hơn (ví dụ: top 30 hoặc top 50)
    stage1_k = max(top_k, rerank_candidates) if use_reranker else top_k

    # 1. Chế độ Thuần Keyword (PyVi + Match Phrase Boost)
    if mode == "keyword":
        body = {
            "size": stage1_k,
            "query": build_enhanced_bm25_query(query_segmented, query_text),
            "_source": ["doc_id", "title", "text"]
        }
        res = es.search(index=index_name, body=body)
        candidates = []
        for rank, hit in enumerate(res["hits"]["hits"], start=1):
            candidates.append({
                "rank": rank,
                "score": round(hit["_score"], 4),
                "doc_id": hit["_source"]["doc_id"],
                "title": hit["_source"].get("title", ""),
                "text": hit["_source"].get("text", "")
            })

    # 2. Chế độ Thuần Semantic
    elif mode == "semantic":
        model = EmbeddingModel.get_instance(model_name)
        query_vector = model.encode(query_text, normalize_embeddings=True).tolist()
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
        candidates = []
        for rank, hit in enumerate(res["hits"]["hits"], start=1):
            candidates.append({
                "rank": rank,
                "score": round(hit["_score"], 4),
                "doc_id": hit["_source"]["doc_id"],
                "title": hit["_source"].get("title", ""),
                "text": hit["_source"].get("text", "")
            })

    # 3. Chế độ HYBRID (Cách 2 + Cách 3)
    else:
        model = EmbeddingModel.get_instance(model_name)
        query_vector = model.encode(query_text, normalize_embeddings=True).tolist()

        if fusion == "linear":
            body = {
                "size": stage1_k,
                "query": build_enhanced_bm25_query(query_segmented, query_text),
                "knn": {
                    "field": "embedding",
                    "query_vector": query_vector,
                    "k": stage1_k,
                    "num_candidates": max(stage1_k * 5, 200),
                    "boost": 1.0 - alpha
                },
                "_source": ["doc_id", "title", "text"]
            }
            res = es.search(index=index_name, body=body)
            candidates = []
            for rank, hit in enumerate(res["hits"]["hits"], start=1):
                candidates.append({
                    "rank": rank,
                    "score": round(hit["_score"], 4),
                    "doc_id": hit["_source"]["doc_id"],
                    "title": hit["_source"].get("title", ""),
                    "text": hit["_source"].get("text", "")
                })
        else:
            # fusion == "rrf"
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

            # Chạy song song BM25 và kNN để giảm độ trễ
            with ThreadPoolExecutor(max_workers=2) as executor:
                fut_bm25 = executor.submit(es.search, index=index_name, body=bm25_body)
                fut_knn = executor.submit(es.search, index=index_name, body=knn_body)
                bm25_res = fut_bm25.result()
                knn_res = fut_knn.result()

            rrf_scores: Dict[str, float] = {}
            doc_meta: Dict[str, Dict[str, Any]] = {}

            for rank, h in enumerate(bm25_res["hits"]["hits"], start=1):
                did = h["_source"]["doc_id"]
                rrf_scores[did] = rrf_scores.get(did, 0.0) + alpha * (1.0 / (rrf_k + rank))
                doc_meta[did] = h["_source"]

            for rank, h in enumerate(knn_res["hits"]["hits"], start=1):
                did = h["_source"]["doc_id"]
                rrf_scores[did] = rrf_scores.get(did, 0.0) + (1.0 - alpha) * (1.0 / (rrf_k + rank))
                if did not in doc_meta:
                    doc_meta[did] = h["_source"]

            sorted_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:stage1_k]
            candidates = []
            for rank, did in enumerate(sorted_ids, start=1):
                candidates.append({
                    "rank": rank,
                    "score": round(rrf_scores[did], 6),
                    "doc_id": did,
                    "title": doc_meta[did].get("title", ""),
                    "text": doc_meta[did].get("text", "")
                })

    # TẦNG 2: Cross-Encoder Re-ranker (Cách 1)
    if use_reranker and candidates:
        reranker = RerankerModel.get_instance(reranker_model_name)
        # Chuẩn bị cặp (query, doc_text)
        pairs = [
            (query_text, f"{c['title']} {c['text']}"[:512])
            for c in candidates
        ]
        rerank_scores = reranker.predict(pairs)

        for i, c in enumerate(candidates):
            c["rerank_score"] = float(rerank_scores[i])

        # Sắp xếp lại theo điểm re-ranker giảm dần
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Cập nhật lại rank và score mới
        for new_rank, c in enumerate(candidates, start=1):
            c["rank"] = new_rank
            c["stage1_score"] = c["score"]
            c["score"] = round(c["rerank_score"], 4)

    return candidates[:top_k]


def run_evaluation(
    dataset_key: str,
    host: str = "http://localhost:9200",
    top_k: int = 10,
    mode: str = "hybrid",
    use_reranker: bool = True,
    rerank_candidates: int = 30,
    alpha: float = 0.5,
    rrf_k: int = 30,
    fusion: str = "rrf",
    limit: int = None
):
    cfg = DATASET_CONFIGS[dataset_key]
    es = get_es_client(host)

    print(f"\n[*] Tải queries và qrels cho bộ '{cfg['name']}'...", flush=True)
    queries_ds = load_dataset(cfg["repo"], "queries")
    qrels_ds = load_dataset(cfg["repo"], "qrels")

    q_split = list(queries_ds.keys())[0]
    queries = queries_ds[q_split]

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

    query_items = [q for q in queries if str(q["id"]) in ground_truth]
    if limit is not None:
        query_items = query_items[:limit]

    desc = f"{mode.upper()} + RE-RANKER (BGE)" if use_reranker else f"{mode.upper()}"
    print(f"[*] Đang đánh giá chất lượng ({desc} + PyVi) trên {len(query_items):,} queries...", flush=True)
    start_time = time.time()

    total_eval_queries = 0
    hit_1 = 0
    hit_5 = 0
    hit_10 = 0
    reciprocal_ranks = []
    ndcg_list = []

    for idx, item in enumerate(query_items, start=1):
        qid = str(item["id"])
        qtext = item["text"]
        relevant_docs = ground_truth.get(qid, set())
        if not relevant_docs:
            continue

        total_eval_queries += 1
        search_results = search(
            dataset_key=dataset_key,
            query_text=qtext,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
            rerank_candidates=rerank_candidates,
            alpha=alpha,
            rrf_k=rrf_k,
            fusion=fusion,
            host=host,
            es=es
        )
        retrieved_ids = [r["doc_id"] for r in search_results]

        if any(doc_id in relevant_docs for doc_id in retrieved_ids[:1]):
            hit_1 += 1
        if any(doc_id in relevant_docs for doc_id in retrieved_ids[:5]):
            hit_5 += 1
        if any(doc_id in relevant_docs for doc_id in retrieved_ids[:10]):
            hit_10 += 1

        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_docs:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        dcg = 0.0
        for rank, doc_id in enumerate(retrieved_ids[:top_k], start=1):
            if doc_id in relevant_docs:
                dcg += 1.0 / math.log2(rank + 1)

        ideal_hits = min(len(relevant_docs), top_k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ndcg_list.append(ndcg)

        if idx % 50 == 0 or idx == len(query_items):
            print(f"    -> Đã đánh giá {idx:,}/{len(query_items):,} queries...", flush=True)

    elapsed = time.time() - start_time
    table_data = [
        ["Search Pipeline", f"{desc} (PyVi Tokenized)"],
        ["Total Evaluated Queries", f"{total_eval_queries:,}"],
        ["Hit@1 (Top-1 Accuracy)", f"{hit_1 / total_eval_queries * 100:.2f}%"],
        ["Recall@5 / Hit@5", f"{hit_5 / total_eval_queries * 100:.2f}%"],
        ["Recall@10 / Hit@10", f"{hit_10 / total_eval_queries * 100:.2f}%"],
        ["MRR@10", f"{sum(reciprocal_ranks) / total_eval_queries:.4f}"],
        ["NDCG@10", f"{sum(ndcg_list) / total_eval_queries:.4f}"],
        ["Evaluation Time", f"{elapsed:.2f}s ({(total_eval_queries/elapsed):.1f} q/s)"]
    ]

    print("\n" + "=" * 55, flush=True)
    print(f" KẾT QUẢ ĐÁNH GIÁ PIPELINE NÂNG CẤP ({cfg['name']})", flush=True)
    print("=" * 55, flush=True)
    print(tabulate(table_data, headers=["Chỉ số", "Giá trị"], tablefmt="fancy_grid"), flush=True)


def interactive_mode(dataset_key: str, mode: str = "hybrid", use_reranker: bool = True, host: str = "http://localhost:9200"):
    cfg = DATASET_CONFIGS[dataset_key]
    rerank_str = "+ Re-ranker (BGE)" if use_reranker else ""
    print(f"\n=== TÌM KIẾM TƯƠNG TÁC (Dataset: {cfg['name']} | Mode: {mode.upper()} {rerank_str}) ===", flush=True)
    print("Gõ câu truy vấn của bạn (nhập 'exit' hoặc 'quit' để thoát).\n", flush=True)

    es = get_es_client(host)

    while True:
        try:
            query = input("Tìm kiếm: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("Tạm biệt!", flush=True)
                break

            results = search(
                dataset_key=dataset_key,
                query_text=query,
                top_k=5,
                mode=mode,
                use_reranker=use_reranker,
                host=host,
                es=es
            )
            if not results:
                print("[-] Không tìm thấy kết quả phù hợp.", flush=True)
                continue

            print(f"\n[*] Tìm thấy {len(results)} kết quả hàng đầu:\n", flush=True)
            for r in results:
                print(f"[{r['rank']}] ID: {r['doc_id']} | Score: {r['score']}")
                if r['title']:
                    print(f"    Tiêu đề: {r['title']}")
                snippet = r['text'].replace('\n', ' ')
                if len(snippet) > 200:
                    snippet = snippet[:200] + "..."
                print(f"    Nội dung: {snippet}")
                print("-" * 50)
            print()
        except (KeyboardInterrupt, EOFError):
            print("\nTạm biệt!", flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description="Elasticsearch Advanced Search Pipeline (Re-ranker + Vietnamese Bi-Encoder + PyVi)")
    subparsers = parser.add_subparsers(dest="command", help="Lệnh thực thi")

    # Command: index
    index_parser = subparsers.add_parser("index", help="Lập chỉ mục văn bản vào Elasticsearch")
    index_parser.add_argument("--dataset", choices=["zalo", "nq"], default="zalo", help="Chọn bộ dữ liệu (zalo / nq)")
    index_parser.add_argument("--host", default="http://localhost:9200", help="Địa chỉ Elasticsearch")
    index_parser.add_argument("--recreate", action="store_true", help="Xóa và tạo lại index nếu đã tồn tại")
    index_parser.add_argument("--skip-embedding", action="store_true", help="Chỉ lập chỉ mục text thuần BM25")
    index_parser.add_argument("--limit", type=int, default=None, help="Giới hạn số lượng docs để test nhanh")
    index_parser.add_argument("--batch-size", type=int, default=1000, help="Số docs trong 1 batch bulk request")
    index_parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL, help="Tên mô hình embedding")

    # Command: search
    search_parser = subparsers.add_parser("search", help="Tìm kiếm câu truy vấn (Hỗ trợ Re-ranker + Hybrid + PyVi)")
    search_parser.add_argument("--dataset", choices=["zalo", "nq"], default="zalo", help="Chọn bộ dữ liệu")
    search_parser.add_argument("--query", required=True, type=str, help="Câu truy vấn cần tìm")
    search_parser.add_argument("--top-k", type=int, default=5, help="Số lượng tài liệu trả về")
    search_parser.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid", help="Chế độ tìm kiếm (Mặc định: hybrid)")
    search_parser.add_argument("--no-rerank", action="store_true", help="Tắt tầng Cross-Encoder Re-ranker")
    search_parser.add_argument("--rerank-candidates", type=int, default=30, help="Số ứng viên Stage 1 đưa vào Re-ranker")
    search_parser.add_argument("--alpha", type=float, default=0.5, help="Trọng số kết hợp Hybrid")
    search_parser.add_argument("--rrf-k", type=int, default=30, help="Hằng số k trong RRF (mặc định: 30)")
    search_parser.add_argument("--fusion", choices=["rrf", "linear"], default="rrf", help="Phương pháp kết hợp điểm số")
    search_parser.add_argument("--host", default="http://localhost:9200", help="Địa chỉ Elasticsearch")

    # Command: eval
    eval_parser = subparsers.add_parser("eval", help="Đánh giá chất lượng retrieval (MRR, Recall, NDCG)")
    eval_parser.add_argument("--dataset", choices=["zalo", "nq"], default="zalo", help="Chọn bộ dữ liệu")
    eval_parser.add_argument("--top-k", type=int, default=10, help="Top-K tài liệu đánh giá")
    eval_parser.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid", help="Chế độ tìm kiếm")
    eval_parser.add_argument("--no-rerank", action="store_true", help="Tắt tầng Cross-Encoder Re-ranker")
    eval_parser.add_argument("--rerank-candidates", type=int, default=30, help="Số ứng viên Stage 1 đưa vào Re-ranker")
    eval_parser.add_argument("--alpha", type=float, default=0.5, help="Trọng số kết hợp Hybrid")
    eval_parser.add_argument("--rrf-k", type=int, default=30, help="Hằng số k trong RRF (mặc định: 30)")
    eval_parser.add_argument("--fusion", choices=["rrf", "linear"], default="rrf", help="Phương pháp kết hợp")
    eval_parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu queries để đánh giá")
    eval_parser.add_argument("--host", default="http://localhost:9200", help="Địa chỉ Elasticsearch")

    # Command: interactive
    interactive_parser = subparsers.add_parser("interactive", help="Tìm kiếm câu hỏi tương tác")
    interactive_parser.add_argument("--dataset", choices=["zalo", "nq"], default="zalo", help="Chọn bộ dữ liệu")
    interactive_parser.add_argument("--mode", choices=["hybrid", "keyword", "semantic"], default="hybrid", help="Chế độ tìm kiếm")
    interactive_parser.add_argument("--no-rerank", action="store_true", help="Tắt tầng Cross-Encoder Re-ranker")
    interactive_parser.add_argument("--host", default="http://localhost:9200", help="Địa chỉ Elasticsearch")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "index":
        index_data(
            dataset_key=args.dataset,
            host=args.host,
            recreate=args.recreate,
            with_embedding=not args.skip_embedding,
            model_name=args.model_name,
            limit=args.limit,
            chunk_size=args.batch_size
        )
    elif args.command == "search":
        results = search(
            dataset_key=args.dataset,
            query_text=args.query,
            top_k=args.top_k,
            mode=args.mode,
            use_reranker=not args.no_rerank,
            rerank_candidates=args.rerank_candidates,
            alpha=args.alpha,
            rrf_k=args.rrf_k,
            fusion=args.fusion,
            host=args.host
        )
        print(f"\n[*] Kết quả tìm kiếm ({args.mode.upper()}{' + RERANKER' if not args.no_rerank else ''}) cho: '{args.query}'\n", flush=True)
        for r in results:
            print(f"[{r['rank']}] Doc ID: {r['doc_id']} | Score: {r['score']}")
            if r['title']:
                print(f"    Tiêu đề: {r['title']}")
            snippet = r['text'].replace('\n', ' ')
            if len(snippet) > 250:
                snippet = snippet[:250] + "..."
            print(f"    Trích đoạn: {snippet}")
            print("-" * 50, flush=True)
    elif args.command == "eval":
        run_evaluation(
            dataset_key=args.dataset,
            host=args.host,
            top_k=args.top_k,
            mode=args.mode,
            use_reranker=not args.no_rerank,
            rerank_candidates=args.rerank_candidates,
            alpha=args.alpha,
            rrf_k=args.rrf_k,
            fusion=args.fusion,
            limit=args.limit
        )
    elif args.command == "interactive":
        interactive_mode(
            dataset_key=args.dataset,
            mode=args.mode,
            use_reranker=not args.no_rerank,
            host=args.host
        )


if __name__ == "__main__":
    main()
