"""Векторный поиск: OpenAI-compatible embeddings, Markdown, NumPy + JSON."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Некорректные размеры или значения векторов.')
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if not norm:
        raise ValueError('Нулевой вектор.')
    return float(np.dot(a, b) / norm)


def chunk_markdown(path, size=800, overlap=150):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError('Нужно size > overlap >= 0.')
    text = Path(path).read_text(encoding='utf-8-sig')
    title, body, result = Path(path).stem, [], []

    def flush():
        section = '\n'.join(body).strip()
        for start in range(0, len(section), size - overlap):
            part = section[start:start + size]
            if part.strip():
                result.append({'file': Path(path).name, 'title': title, 'text': part})
            if start + size >= len(section):
                break

    for line in text.splitlines():
        heading = re.match(r'^#{1,3}\s+(.+?)\s*#*$', line)
        if heading:
            flush()
            title, body = heading.group(1), []
        else:
            body.append(line)
    flush()
    return result


class RAG:
    def __init__(self, workspace=None, index_dir=None, *, size=None, overlap=None,
                 min_score=None, model=None, client=None):
        self.workspace = Path(workspace or ROOT / 'workspace').resolve()
        self.index_dir = Path(index_dir or ROOT / 'index')
        self.size = int(size if size is not None else os.getenv('CHUNK_SIZE', '800'))
        self.overlap = int(overlap if overlap is not None else os.getenv('CHUNK_OVERLAP', '150'))
        self.min_score = float(min_score if min_score is not None else os.getenv('MIN_SCORE', '0.46'))
        if self.size <= 0 or not 0 <= self.overlap < self.size or not -1 <= self.min_score <= 1:
            raise ValueError('Некорректные настройки RAG.')
        self.model = model or os.getenv('EMBED_MODEL', 'bge-m3')
        self.base_url = os.getenv('EMBED_BASE_URL', 'http://localhost:11434/v1')
        self.query_prefix = os.getenv('EMBED_QUERY_PREFIX', '')
        self.doc_prefix = os.getenv('EMBED_DOCUMENT_PREFIX', '')
        self.client = client

    def embed(self, texts):
        if not texts:
            return []
        owned = self.client is None
        client = self.client or OpenAI(base_url=self.base_url,
            api_key=os.getenv('EMBED_API_KEY', 'ollama'), timeout=120, max_retries=0)
        try:
            rows = sorted(client.embeddings.create(model=self.model, input=texts).data, key=lambda x: x.index)
            if [row.index for row in rows] != list(range(len(texts))):
                raise ValueError('API вернул неполный набор эмбеддингов.')
            vectors = [row.embedding for row in rows]
            self.validate_vectors(vectors, len(texts))
            return vectors
        finally:
            if owned:
                client.close()

    @staticmethod
    def validate_vectors(vectors, count):
        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
            raise ValueError('Некорректная матрица эмбеддингов.')
        if not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise ValueError('Нулевые или нечисловые эмбеддинги.')
        return matrix

    def load_or_build_index(self):
        start = time.perf_counter()
        docs = self.workspace / 'docs'
        if docs.resolve() != docs or not docs.is_dir():
            raise ValueError('Отсутствует локальный каталог workspace/docs.')
        sources, chunks = [], []
        for path in sorted(docs.rglob('*.md')):
            if not path.is_file() or not path.resolve().is_relative_to(docs):
                continue
            if path.stat().st_size > 50000:
                raise ValueError(f'Документ превышает 50000 байт: {path.name}')
            relative = path.relative_to(docs).as_posix()
            sources.append([relative, path.read_text(encoding='utf-8-sig')])
            for chunk in chunk_markdown(path, self.size, self.overlap):
                chunk['file'] = relative
                chunks.append(chunk)
        signature = [2, self.model, self.base_url, self.doc_prefix, self.query_prefix,
                     self.size, self.overlap, sources]
        digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()
        path = self.index_dir / 'docs_index.json'
        try:
            cached = json.loads(path.read_text(encoding='utf-8'))
            if cached['hash'] == digest and cached['chunks'] == chunks and cached['model'] == self.model:
                if chunks:
                    self.validate_vectors(cached['vectors'], len(chunks))
                elif cached['vectors'] != []:
                    raise ValueError('Повреждён пустой индекс.')
                print(f'INDEX: cache hit, {len(chunks)} chunks, {time.perf_counter()-start:.3f}s')
                return cached
        except (OSError, ValueError, KeyError, TypeError):
            pass
        vectors = []
        for offset in range(0, len(chunks), 32):
            vectors.extend(self.embed([self.doc_prefix + c['title'] + '\n' + c['text']
                                       for c in chunks[offset:offset+32]]))
        if vectors:
            self.validate_vectors(vectors, len(chunks))
        result = {'hash': digest, 'model': self.model, 'size': self.size,
                  'overlap': self.overlap, 'chunks': chunks, 'vectors': vectors}
        self.index_dir.mkdir(parents=True, exist_ok=True)
        # Уникальный временный файл: параллельные процессы не мешают записи.
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.index_dir,
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, ensure_ascii=False)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'INDEX: rebuilt, {len(chunks)} chunks, {time.perf_counter()-start:.3f}s')
        return result

    def retrieve(self, query, limit=3):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Нужен непустой поисковый запрос.')
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError('limit должен быть целым числом от 1 до 5.')
        index = self.load_or_build_index()
        if not index['chunks']:
            return []
        vector = self.embed([self.query_prefix + query])[0]
        scores = [cosine(vector, item) for item in index['vectors']]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [dict(index['chunks'][i], score=scores[i]) for i in order[:limit]
                if scores[i] >= self.min_score]

    def search_docs(self, query, limit=3):
        hits = self.retrieve(query, limit)
        if not hits:
            # Различаем пустой корпус и отсутствие релевантных результатов.
            if not self.load_or_build_index()['chunks']:
                return 'ОШИБКА: docs/ пуста или не содержит текстовых разделов.'
            return 'ОШИБКА: нет похожих фрагментов выше MIN_SCORE. Ответ в документации не найден.'
        return '\n\n'.join(f"[{h['file']} § {h['title']}] cos={h['score']:.3f}\n{h['text'][:400]}" for h in hits)


def embed(texts):
    return RAG().embed(texts)


def load_or_build_index():
    return RAG().load_or_build_index()


def search_docs(query, limit=3):
    return RAG().search_docs(query, limit)
