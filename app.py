#!/usr/bin/env python3
"""Local presentation app. Run with .venv/bin/python app.py --open."""
import argparse
import copy
import json
import math
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import networkx as nx
import torch
from src.motifs import MOTIFS, candidates, exact_matches
from src.train import DEFAULT_MODEL, load_trained_model, train_model_simple
from src.inference import compare, benchmark
from src.query_model import MODEL_PATH as QUERY_MODEL_PATH, load_ranker, train_ranker
from src.query_service import run_search, run_roles, query_benchmark

ROOT = Path(__file__).resolve().parent
LOCK = threading.RLock()
MODEL, REPORT = (load_trained_model() if DEFAULT_MODEL.exists() else (None, None))
JOB = dict(running=False, history=[], error=None, stage='Hazır')
BENCH = dict(running=False, rows=[], error=None)
QUERY_MODEL, QUERY_REPORT = load_ranker() if QUERY_MODEL_PATH.exists() else (None,None)
QUERY_JOB = dict(running=False,history=[],error=None,stage='Hazır')
QUERY_BENCH = dict(running=False,rows=[],error=None)
torch.set_num_threads(2)


def jobs_running():
    return any(job['running'] for job in (JOB,BENCH,QUERY_JOB,QUERY_BENCH))


def query_train_job(epochs,seed):
    global QUERY_MODEL,QUERY_REPORT
    try:
        def progress(row):
            with LOCK:
                QUERY_JOB['stage']=row.get('stage','Eğitiliyor')
                if row['epoch']:
                    QUERY_JOB['history'].append(row)
        model,report=train_ranker(epochs=epochs,seed=seed,progress=progress)
        with LOCK:
            QUERY_MODEL,QUERY_REPORT=model,report
            QUERY_JOB.update(running=False,stage='Tamamlandı')
            QUERY_BENCH.update(rows=[])
    except Exception as error:
        with LOCK:QUERY_JOB.update(running=False,error=str(error),stage='Başarısız')


def query_benchmark_job(model):
    try:
        rows=query_benchmark(model)
        (ROOT/'outputs').mkdir(exist_ok=True)
        (ROOT/'outputs'/'query_benchmark.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        with LOCK:QUERY_BENCH.update(running=False,rows=rows)
    except Exception as error:
        with LOCK:QUERY_BENCH.update(running=False,error=str(error))


def integer(value, low, high, name):
    if isinstance(value, bool) or int(value) != float(value) or not low <= int(value) <= high:
        raise ValueError(f'{name}: {low}–{high} arasında tam sayı girin.')
    return int(value)


def build_graph(params):
    kind = params.get('kind', 'karate')
    n = integer(params.get('n', 18), 3, 45, 'Düğüm sayısı')
    seed = integer(params.get('seed', 42), 0, 999999, 'Tohum')
    probability = float(params.get('p', .25))
    if not 0 <= probability <= 1:
        raise ValueError('Bağlantı olasılığı 0–1 arasında olmalı.')
    if kind == 'karate':
        graph = nx.karate_club_graph()
    elif kind == 'random':
        graph = nx.erdos_renyi_graph(n, probability, seed=seed)
    elif kind == 'smallworld':
        graph = nx.watts_strogatz_graph(n, min(4, n - 1 if (n - 1) % 2 == 0 else n - 2), probability, seed=seed)
    elif kind == 'complete':
        graph = nx.complete_graph(n)
    elif kind == 'path':
        graph = nx.path_graph(n)
    elif kind == 'custom':
        graph = nx.Graph()
        for node in re.split(r'[,;\s]+', str(params.get('nodes', '')).strip()):
            if node:
                graph.add_node(node)
        for line in str(params.get('edges', '')).splitlines():
            if not line.strip():
                continue
            pair = re.split(r'[,;\s]+', line.strip())
            if len(pair) != 2:
                raise ValueError('Her satıra iki düğüm yazın: örneğin A B')
            if pair[0] == pair[1]:
                raise ValueError('Öz döngü desteklenmiyor.')
            graph.add_edge(*pair)
    else:
        raise ValueError('Bilinmeyen graf türü.')
    if len(graph) > 45:
        raise ValueError('Sunum uygulaması en fazla 45 düğüm destekler.')
    return graph


def graph_json(graph):
    nodes = list(graph.nodes())
    lookup = {n: i for i, n in enumerate(nodes)}
    positions = nx.spring_layout(graph, seed=42, iterations=90) if nodes else {}
    return dict(nodes=[dict(id=lookup[n], label=str(n), degree=graph.degree(n),
                            x=float(positions[n][0]), y=float(positions[n][1])) for n in nodes],
                edges=[[lookup[a], lookup[b]] for a, b in graph.edges()],
                density=nx.density(graph), clustering=nx.average_clustering(graph) if nodes else 0)


def analyze(params):
    graph = build_graph(params)
    motif = params.get('motif', 'triangle')
    if motif not in MOTIFS:
        raise ValueError('Bilinmeyen motif.')
    threshold = float(params.get('threshold', .5))
    if not 0 <= threshold <= 1:
        raise ValueError('Eşik 0–1 arasında olmalı.')
    domain = candidates(graph, len(MOTIFS[motif][1]))
    lookup = {node: i for i, node in enumerate(graph.nodes())}
    method = params.get('method', 'exact')
    if method not in ('exact', 'gnn', 'compare'):
        raise ValueError('Bilinmeyen yöntem.')
    start = time.perf_counter()
    if method == 'exact':
        truth = exact_matches(graph, motif)
        matches = truth
        scores, metrics = [], None
        exact_seconds = time.perf_counter() - start
        seconds = exact_seconds
    else:
        with LOCK:
            model = MODEL
        if model is None:
            raise ValueError('Önce Model eğitimi bölümünden modeli eğitin.')
        result = compare(model, graph, motif, threshold)
        truth, matches, scores, metrics = result['truth'], result['matches'], result['scores'], result['metrics']
        exact_seconds, seconds = result['exact_seconds'], result['seconds']
    true_sets, found_sets = {frozenset(x) for x in truth}, {frozenset(x) for x in matches}
    def pack(nodes, score=None):
        return dict(nodes=sorted(lookup[n] for n in nodes), score=score,
                    status='exact' if method == 'exact' else ('tp' if frozenset(nodes) in true_sets else 'fp'))
    rows = [pack(nodes, scores[i] if scores else None) for i, nodes in enumerate(matches)]
    missed = [dict(nodes=sorted(lookup[n] for n in nodes), score=None, status='fn') for nodes in truth if frozenset(nodes) not in found_sets]
    return dict(graph=graph_json(graph), motif=motif, method=method, threshold=threshold,
                matches=rows, missed=missed, exact_count=len(truth), predicted_count=len(matches),
                candidates=len(domain), complete=True, metrics=metrics, seconds=seconds,
                exact_seconds=exact_seconds)


def train_job(epochs, seed):
    global MODEL, REPORT
    try:
        def progress(row):
            with LOCK:
                JOB['stage'] = 'Eğitiliyor'
                JOB['history'].append(row)
        model, report = train_model_simple(epochs=epochs, seed=seed, progress=progress)
        with LOCK:
            MODEL, REPORT = model, report
            JOB.update(running=False, stage='Eğitim tamamlandı')
            BENCH.update(rows=[])
    except Exception as error:
        with LOCK:
            JOB.update(running=False, error=str(error), stage='Eğitim başarısız')


def benchmark_job(model):
    try:
        rows = benchmark(model)
        (ROOT / 'outputs').mkdir(exist_ok=True)
        (ROOT / 'outputs' / 'benchmark.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        with LOCK:
            BENCH.update(running=False, rows=rows)
    except Exception as error:
        with LOCK:
            BENCH.update(running=False, error=str(error))


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        content = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/health':
            return self.send_json(dict(app='gnn-motif-lab', ready=True))
        if path == '/api/state':
            with LOCK:
                state = copy.deepcopy(dict(model_ready=MODEL is not None, report=REPORT, training=JOB, benchmark=BENCH, query_model_ready=QUERY_MODEL is not None, query_report=QUERY_REPORT, query_training=QUERY_JOB, query_benchmark=QUERY_BENCH))
            return self.send_json(state)
        files = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/query.js':'query.js'}
        if path not in files:
            return self.send_json(dict(error='Bulunamadı'), 404)
        content = (ROOT / 'web' / files[path]).read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', {'/': 'text/html; charset=utf-8', '/app.js': 'application/javascript; charset=utf-8', '/style.css': 'text/css; charset=utf-8', '/query.js':'application/javascript; charset=utf-8'}[path])
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        global JOB, BENCH, QUERY_JOB, QUERY_BENCH
        try:
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host'):
                return self.send_json(dict(error='Bu işlem yerel uygulamadan yapılmalı.'), 403)
            length = int(self.headers.get('Content-Length', '0'))
            if length > 1000000:
                raise ValueError('İstek çok büyük.')
            params = json.loads(self.rfile.read(length) or '{}')
            if not isinstance(params,dict):raise ValueError('İstek bir JSON nesnesi olmalı.')
            path = urlparse(self.path).path
            if path == '/api/query-search':
                with LOCK:model=QUERY_MODEL
                return self.send_json(run_search(params,model))
            if path == '/api/roles':
                return self.send_json(run_roles(params))
            if path == '/api/train-query':
                epochs=integer(params.get('epochs',100),1,300,'Epoch')
                seed=integer(params.get('seed',73),0,999999,'Tohum')
                with LOCK:
                    if jobs_running():raise ValueError('Devam eden işlemi bekleyin.')
                    QUERY_JOB=dict(running=True,history=[],error=None,stage='Graf çiftleri hazırlanıyor',epochs=epochs)
                threading.Thread(target=query_train_job,args=(epochs,seed),daemon=True).start()
                return self.send_json(dict(started=True))
            if path == '/api/query-benchmark':
                with LOCK:
                    if jobs_running():raise ValueError('Devam eden işlemi bekleyin.')
                    if QUERY_MODEL is None:raise ValueError('Önce arama modelini eğitin.')
                    QUERY_BENCH=dict(running=True,rows=[],error=None)
                    model=QUERY_MODEL
                threading.Thread(target=query_benchmark_job,args=(model,),daemon=True).start()
                return self.send_json(dict(started=True))
            if path == '/api/analyze':
                return self.send_json(analyze(params))
            if path == '/api/train':
                epochs = integer(params.get('epochs', 100), 1, 300, 'Epoch')
                seed = integer(params.get('seed', 42), 0, 999999, 'Tohum')
                with LOCK:
                    if jobs_running():
                        raise ValueError('Devam eden işlemin tamamlanmasını bekleyin.')
                    JOB = dict(running=True, history=[], error=None, stage='Ayrı eğitim ve doğrulama grafları hazırlanıyor', epochs=epochs)
                threading.Thread(target=train_job, args=(epochs, seed), daemon=True).start()
                return self.send_json(dict(started=True))
            if path == '/api/benchmark':
                with LOCK:
                    if jobs_running():
                        raise ValueError('Devam eden işlemin tamamlanmasını bekleyin.')
                    if MODEL is None:
                        raise ValueError('Önce modeli eğitin.')
                    BENCH = dict(running=True, rows=[], error=None)
                    model = MODEL
                threading.Thread(target=benchmark_job, args=(model,), daemon=True).start()
                return self.send_json(dict(started=True))
            return self.send_json(dict(error='Bulunamadı'), 404)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self.send_json(dict(error=str(error)), 400)
        except Exception as error:
            self.send_json(dict(error=str(error)), 500)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{args.port}'
    print(f'GNN Motif Lab: {url}', flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
