#!/usr/bin/env python3
"""
Embedding Quality & Speed Evaluation Harness
Measures:
1. Single string latency (sec)
2. Batch 10 throughput (vectors/sec, tokens/sec)
3. Cosine Similarity & Retrieval Discrimination Margin:
   - Match Pair A (Paris Capital)
   - Match Pair B (Machine Learning)
   - Distractor Pair C (Cookie Recipe)
   - Discrimination Margin = Similarity(Match A) - Similarity(Distractor C)
"""

import sys, time, json, math, urllib.request, argparse

def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

def run_eval(repo, file_name, api_key, worker_id, proxy_url):
    model_id = f"{repo}/{file_name}"
    url = f"{proxy_url.rstrip('/')}/v1/embeddings"
    headers = {
        'Authorization': f'Bearer {api_key}',
        'X-Worker-Id': worker_id,
        'Content-Type': 'application/json'
    }

    print(f"\n==================================================")
    print(f"EVALUATING MODEL: {model_id}")
    print(f"==================================================")

    # 1. Cosine Similarity Test Texts
    query_a = "What is the capital of France?"
    doc_a_match = "Paris is the capital city and most populous municipality of France."
    doc_c_distractor = "The recipe for chocolate chip cookies requires flour, sugar, butter, and baking soda."

    query_b = "How do machine learning algorithms work?"
    doc_b_match = "Artificial intelligence and neural networks learn patterns from training data using backpropagation."

    eval_inputs = [query_a, doc_a_match, doc_c_distractor, query_b, doc_b_match]

    req_sim = urllib.request.Request(
        url,
        data=json.dumps({'model': model_id, 'input': eval_inputs}).encode('utf-8'),
        headers=headers
    )

    t0 = time.time()
    with urllib.request.urlopen(req_sim) as resp:
        res_sim = json.loads(resp.read().decode('utf-8'))
    t1 = time.time()

    vectors = [item['embedding'] for item in res_sim.get('data', [])]
    dim = len(vectors[0]) if vectors else 0

    vec_q_a, vec_d_a, vec_d_c, vec_q_b, vec_d_b = vectors[0], vectors[1], vectors[2], vectors[3], vectors[4]

    sim_a = cosine_similarity(vec_q_a, vec_d_a)
    sim_distractor = cosine_similarity(vec_q_a, vec_d_c)
    margin_a = sim_a - sim_distractor

    sim_b = cosine_similarity(vec_q_b, vec_d_b)

    # 2. Batch Throughput Test (10 Items)
    base_para = "The rapid development of artificial intelligence and deep learning models requires efficient representation vectors for semantic search and retrieval augmented generation."
    batch_inputs = [f"[{i}] {base_para}" for i in range(10)]

    req_batch = urllib.request.Request(
        url,
        data=json.dumps({'model': model_id, 'input': batch_inputs}).encode('utf-8'),
        headers=headers
    )

    t2 = time.time()
    with urllib.request.urlopen(req_batch) as resp:
        res_batch = json.loads(resp.read().decode('utf-8'))
    t3 = time.time()

    batch_elapsed = t3 - t2
    usage = res_batch.get('usage', {})
    prompt_tokens = usage.get('prompt_tokens', 0)

    vec_per_sec = len(batch_inputs) / batch_elapsed if batch_elapsed > 0 else 0
    tok_per_sec = prompt_tokens / batch_elapsed if batch_elapsed > 0 else 0

    results = {
        'repo': repo,
        'file_name': file_name,
        'model_id': model_id,
        'dimension': dim,
        'sim_match_a': round(sim_a, 4),
        'sim_distractor_c': round(sim_distractor, 4),
        'discrimination_margin': round(margin_a, 4),
        'sim_match_b': round(sim_b, 4),
        'single_request_latency_s': round(t1 - t0, 3),
        'batch10_latency_s': round(batch_elapsed, 3),
        'vectors_per_sec': round(vec_per_sec, 2),
        'tokens_per_sec': round(tok_per_sec, 1),
        'prompt_tokens_batch10': prompt_tokens
    }

    print(json.dumps(results, indent=2))
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--file', required=True)
    parser.add_argument('--api-key', default='sk-change-me-client-key')
    parser.add_argument('--worker-id', default='worker-1')
    parser.add_argument('--proxy-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()

    run_eval(args.repo, args.file, args.api_key, args.worker_id, args.proxy_url)
