import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import rag, eval_search


class TestEvaluation(unittest.TestCase):
    def test_report_pipeline_without_network(self):
        # Проверяет скрипт целиком; искусственные числа не используются как результаты ЛР.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            shutil.copytree(rag.ROOT/'workspace/docs',root/'workspace/docs')
            def fake(self,texts):
                return [[1.,float(len(text)%7+1),2.] for text in texts]
            with patch.object(rag,'ROOT',root), patch.object(eval_search,'ROOT',root), \
                 patch.object(rag.RAG,'embed',fake), contextlib.redirect_stdout(io.StringIO()):
                data=eval_search.run(SimpleNamespace(live=False,calibrate=True))
            self.assertEqual(10,len(data['rows']))
            self.assertEqual(6,len(data['pairs']))
            self.assertEqual([300,800,1500],[r['size'] for r in data['sizes']])
            self.assertEqual(4,len(data['tokens']))
            self.assertIn('Не выполнены',eval_search.report(data,root/'test.txt'))
            self.assertEqual({},data['live'])
