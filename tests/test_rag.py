import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.rag import RAG, chunk_markdown, cosine
from agent.eval_search import hit_at_k


class FakeEmbeddings:
    def __init__(self): self.calls=[]
    def create(self, model, input):
        self.calls.append((model,list(input)))
        return SimpleNamespace(data=[SimpleNamespace(index=i,embedding=[1.,float(len(text)%5+1),.5])
                                     for i,text in reversed(list(enumerate(input)))])


class TestRAG(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.workspace=self.root/'workspace'
        (self.workspace/'docs').mkdir(parents=True)
        self.file=self.workspace/'docs'/'one.md'
        self.file.write_text('# Пустой\n## Текст\n'+'абвгде'*100,encoding='utf-8')
        self.fake=FakeEmbeddings()
        self.rag=RAG(self.workspace,self.root/'index',size=80,overlap=15,
                     client=SimpleNamespace(embeddings=self.fake),min_score=-1,model='test')

    def test_chunk_overlap_and_metadata(self):
        rows=chunk_markdown(self.file,80,15)
        self.assertTrue(all(0<len(r['text'])<=80 and r['title']=='Текст' and r['file']=='one.md' for r in rows))
        self.assertEqual(rows[0]['text'][-15:],rows[1]['text'][:15])
        self.assertEqual(600,sum(len(r['text']) for r in rows)-15*(len(rows)-1))
        with self.assertRaises(ValueError): chunk_markdown(self.file,10,10)

    def test_cache_invalidation_and_corruption(self):
        self.rag.load_or_build_index(); count=len(self.fake.calls)
        self.rag.load_or_build_index(); self.assertEqual(count,len(self.fake.calls))
        for change in ('content','size','model','delete'):
            if change=='content': self.file.write_text('# Новое\nДругой текст',encoding='utf-8')
            elif change=='size': self.rag.size=40
            elif change=='model': self.rag.model='different'
            else: self.file.unlink()
            old=json.loads((self.root/'index/docs_index.json').read_text())['hash']
            new=self.rag.load_or_build_index()
            self.assertNotEqual(old,new['hash'])
        self.assertEqual(new['chunks'],[])
        self.file.write_text('# Раздел\nТекст',encoding='utf-8')
        (self.root/'index/docs_index.json').write_text('{broken')
        self.assertTrue(self.rag.load_or_build_index()['chunks'])

    def test_search_empty_threshold_and_validation(self):
        result=self.rag.search_docs('Текст')
        self.assertIn('[one.md § Текст]',result)
        self.assertIn('cos=',result)
        self.rag.min_score=1.0
        self.assertTrue(self.rag.search_docs('xyz').startswith('ОШИБКА:'))
        for limit in (0,6,True):
            with self.assertRaises(ValueError): self.rag.search_docs('a',limit)
        with self.assertRaises(ValueError): self.rag.search_docs(' ')
        self.file.unlink()
        self.assertIn('docs/ пуста', self.rag.search_docs('test'))

    def test_symlink_not_indexed(self):
        outside=self.root/'outside.md';outside.write_text('# Secret\nHidden')
        try: (self.workspace/'docs'/'escape.md').symlink_to(outside)
        except OSError: self.skipTest('symlink unavailable')
        self.assertNotIn('escape.md',[c['file'] for c in self.rag.load_or_build_index()['chunks']])

    def test_cosine_and_metrics(self):
        self.assertAlmostEqual(1,cosine([1,2],[2,4]))
        self.assertAlmostEqual(0,cosine([1,0],[0,1]))
        with self.assertRaises(ValueError): cosine([0,0],[1,1])
        with self.assertRaises(ValueError): cosine([1],[1,2])
        self.assertEqual(.5,hit_at_k(lambda q,k:['a'],3,[('q','a'),('q2','b')]))


if __name__=='__main__': unittest.main()
