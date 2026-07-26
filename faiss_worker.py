"""FAISS worker dùng JSON Lines. Được Node.js khởi động và giữ trong bộ nhớ."""
import json
import os
import sys

import faiss
import numpy as np


index = None
index_path = None


def reply(request_id, **payload):
    print(json.dumps({"requestId": request_id, **payload}), flush=True)


def normalize(vectors):
    values = np.asarray(vectors, dtype="float32")
    if values.ndim == 1:
        values = values.reshape(1, -1)
    faiss.normalize_L2(values)
    return values


def load_or_create(path, dimension):
    global index, index_path
    if index is not None and index_path == path:
        return
    index_path = path
    if os.path.exists(path):
        index = faiss.read_index(path)
    else:
        index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))


for raw_line in sys.stdin:
    try:
        request = json.loads(raw_line)
        request_id = request.get("requestId")
        operation = request["operation"]
        path = request["indexPath"]

        if operation == "reset":
            dimension = int(request["dimension"])
            index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
            index_path = path
            if os.path.exists(path):
                os.remove(path)
            reply(request_id, ok=True, total=0)
            continue

        if operation == "add":
            vectors = normalize(request["vectors"])
            ids = np.asarray(request["ids"], dtype="int64")
            load_or_create(path, vectors.shape[1])
            index.remove_ids(ids)
            index.add_with_ids(vectors, ids)
            faiss.write_index(index, path)
            reply(request_id, ok=True, total=int(index.ntotal))
            continue

        if operation == "remove":
            ids = np.asarray(request["ids"], dtype="int64")
            if index is None:
                load_or_create(path, int(request.get("dimension", 1024)))
            index.remove_ids(ids)
            faiss.write_index(index, path)
            reply(request_id, ok=True, total=int(index.ntotal))
            continue

        if operation == "search":
            query = normalize(request["vector"])
            load_or_create(path, query.shape[1])
            if index.ntotal == 0:
                reply(request_id, ok=True, matches=[])
                continue
            scores, ids = index.search(query, min(int(request.get("limit", 10)), index.ntotal))
            matches = [
                {"id": int(vector_id), "score": float(score)}
                for score, vector_id in zip(scores[0], ids[0]) if vector_id >= 0
            ]
            reply(request_id, ok=True, matches=matches)
            continue

        if operation == "stats":
            if index is None:
                reply(request_id, ok=True, total=0)
            else:
                reply(request_id, ok=True, total=int(index.ntotal))
            continue

        raise ValueError(f"Unsupported operation: {operation}")
    except Exception as error:
        reply(locals().get("request_id"), ok=False, error=str(error))
