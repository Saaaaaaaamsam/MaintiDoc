import json
import os
import re
from datetime import datetime, timezone
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

HITL_LOG_PATH = "step1_rag/hitl_validations.json"

def load_maintidoc_index(persist_dir: str = "step1_rag/storage", images_json: str = "step1_rag/image_records.json"):
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context, embed_model=embed_model)
    with open(images_json, "r", encoding="utf-8") as f:
        image_records = json.load(f)
    return index, image_records

def search_maintenance_docs(index, image_records: list, query: str, top_k: int = 4) -> dict:
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    passages = []
    associated_images = []
    for rank, res in enumerate(nodes, start=1):
        meta = dict(res.node.metadata)
        page_num = meta.get("page")
        page_imgs = [img["image_path"] for img in image_records if img.get("page") == page_num]
        for p_img in page_imgs:
            if p_img not in associated_images:
                associated_images.append(p_img)
        passages.append({
            "rank": rank,
            "score": round(float(res.score), 4),
            "modality": meta.get("modality", "text"),
            "page": page_num,
            "source": meta.get("source"),
            "page_images": page_imgs,
            "content": res.node.get_content(),
        })
    return {"query": query, "passages": passages, "associated_images": associated_images}

def extract_keywords(question: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_-]{4,}", question)
    stop_words = {"what", "which", "where", "when", "does", "with", "from", "that", "this", "have", "show", "shows"}
    return [w for w in words if w.lower() not in stop_words][:5]

def agentic_rag_query(index, image_records: list, question: str, top_k: int = 4, min_top_score: float = 0.65) -> dict:
    trace = []
    first_pass = search_maintenance_docs(index, image_records, question, top_k=top_k)
    top_score = first_pass["passages"][0]["score"] if first_pass["passages"] else 0.0
    trace.append({"step": "initial_retrieval", "query": question, "top_score": top_score, "num_passages": len(first_pass["passages"])})

    all_passages = {(p["page"], p["modality"], p["content"][:120]): p for p in first_pass["passages"]}
    all_images = list(first_pass["associated_images"])

    keywords = extract_keywords(question)
    need_refinement = top_score < min_top_score or any(
        w.lower() in question.lower() for w in ["figure", "diagram", "table", "image", "schema", "panne"]
    )
    if need_refinement and keywords:
        refined_query = f"{question} {' '.join(keywords[:3])}"
        second_pass = search_maintenance_docs(index, image_records, refined_query, top_k=top_k)
        trace.append({"step": "targeted_refinement", "query": refined_query, "num_passages": len(second_pass["passages"])})
        for p in second_pass["passages"]:
            key = (p["page"], p["modality"], p["content"][:120])
            if key not in all_passages:
                all_passages[key] = p
        for img_path in second_pass["associated_images"]:
            if img_path not in all_images:
                all_images.append(img_path)

    ranked_passages = sorted(all_passages.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    citations = sorted({p["page"] for p in ranked_passages if p["page"] is not None})
    summary_lines = [
        f"- [Page {p['page']} | {p['modality']} | score={p['score']}] {p['content'][:260].strip().replace(chr(10), ' ')}..."
        for p in ranked_passages
    ]
    draft_answer = f"Question : {question}\nPages consultées : {citations}\nÉléments clés extraits :\n" + "\n".join(summary_lines)
    return {
        "question": question,
        "draft_answer": draft_answer,
        "citations_pages": citations,
        "associated_images": all_images,
        "trace": trace,
    }

def human_in_the_loop_review(agent_result: dict, decision: str = "APPROVE", reviewer_note: str = "", edited_answer: str | None = None) -> dict:
    decision = decision.upper().strip()
    assert decision in {"APPROVE", "EDIT", "REJECT"}
    if decision == "EDIT" and edited_answer:
        final_answer = edited_answer
    elif decision == "REJECT":
        final_answer = "[REJETÉ PAR L'OPÉRATEUR — Vérification manuelle requise sur le document original]"
    else:
        final_answer = agent_result["draft_answer"]

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": agent_result["question"],
        "decision": decision,
        "reviewer_note": reviewer_note,
        "citations_pages": agent_result["citations_pages"],
        "associated_images": agent_result["associated_images"],
        "final_answer": final_answer,
    }
    history = []
    if os.path.exists(HITL_LOG_PATH):
        with open(HITL_LOG_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
    history.append(record)
    with open(HITL_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    return record
