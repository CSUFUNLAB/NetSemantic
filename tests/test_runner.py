"""Run with python -m unittest discover -s tests. Never contacts an API."""
import csv
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from netsemantic.diagnosis import describe, longest, offline, pool
from netsemantic.evaluation import evaluate
from netsemantic.experiments import demo_cases, read_logs
from netsemantic.extensions import FEATURES, load_flows
from netsemantic.model import Model, centrality, parse, read_api_key
from netsemantic.sources import archived_predictions, discover, read_node, read_numeric
import run

CFG = json.loads((run.ROOT / "settings.json").read_text(encoding="utf-8"))


class BasicTests(unittest.TestCase):
    def test_csv_first_row_and_tail(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "sample.csv"
            x = np.arange(96 * 48).reshape(96, 48)
            np.savetxt(str(path), x, fmt="%d", delimiter=",")
            seconds, tail = read_node(path, 5, "raw")
            self.assertEqual((seconds.shape, tail), ((19, 6, 6), 1))
            np.testing.assert_array_equal(seconds[0].ravel(), x[:5, 5:41].sum(0))
            np.testing.assert_array_equal(read_numeric(path), x)
            path.write_text("1,0.5\n2,-3.1\n", encoding="utf-8-sig")
            np.testing.assert_allclose(read_numeric(path), [[1, .5], [2, -3.1]])
            path.write_text("1,2\n3,\n")
            with self.assertRaises(ValueError):
                read_numeric(path)

    def test_windows(self):
        np.testing.assert_allclose(pool(np.array([[1., 2., 4., 2.]]), 2), [[1.5, 3, 3]])
        runs, ends = longest(np.array([1, 1, 0, 1, 1, 1], dtype=bool)[None, :, None])
        self.assertEqual((int(runs[0, 0]), int(ends[0, 0])), (3, 6))

    def test_legacy_and_logs(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            p = root / "legacy.csv"
            p.write_text("numeric header\n" + ",".join(["7"] * 36) + "\n")
            data, tail = read_node(p, 5, "legacy-seconds")
            self.assertEqual((tail, data.shape, data.max()), (0, (1, 6, 6), 7))
            folder = root / "fault_data_9to12" / "log" / "normal"
            folder.mkdir(parents=True)
            (folder / "normal_1_0.csv").write_bytes("节点日志".encode("gbk"))
            self.assertIn("节点日志", read_logs(root, "9to12", "normal", 1, [0]))

    def test_flow_features_exclude_targets(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "flow.csv"
            with p.open("w", encoding="utf-8", newline="") as f:
                rows = csv.writer(f)
                rows.writerow(["IPV4_SRC_ADDR", *FEATURES, "Label", "Attack"])
                for _ in range(10):
                    rows.writerow(["address", *range(10), 99, "Benign"])
            samples, seen = load_flows(p, 2, 3, 42)
            self.assertEqual(seen["Benign"], 10)
            self.assertEqual(len(set(row for row, _ in samples["Benign"])), 5)
            self.assertEqual(samples["Benign"][0][1], list(range(10)))

    def test_all_classes(self):
        for expected, _, (ids, x, _, topo) in demo_cases():
            case = describe(ids, x, CFG, topo)
            self.assertEqual(offline(case)["label"], expected)
            self.assertNotIn("y_true", case)

    def test_metrics(self):
        m = np.array([[3, 1, 0], [1, 2, 2], [0, 1, 0]])
        stats = evaluate(m, ["normal", "a", "b"], "normal")
        self.assertEqual(stats["detection"]["confusion"], [[3, 1], [1, 5]])
        self.assertEqual(stats["detection"]["fnr"], 1/6)
        self.assertEqual(stats["detection"]["fpr"], 1/4)
        self.assertEqual(stats["classification"]["accuracy"], .5)
        self.assertIsNone(evaluate(np.array([[3, 0], [0, 0]]), ["normal", "a"], "normal")["detection"]["recall"])

    def test_reject_other_pickles(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "other.pkl"
            p.write_bytes(pickle.dumps([0, 1]))
            with self.assertRaises(ValueError):
                list(archived_predictions(p))

    def test_centrality(self):
        self.assertEqual(centrality([[1., 0], [1., 0], [0, 1]]), [.5, .5, 0.])
        with self.assertRaises(ValueError):
            parse('{"label":"wrong"}', ["label"], ["normal"])

    def test_end_to_end(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "fault_data_c9to12" / "normal"
            folder.mkdir(parents=True)
            for suffix in ("2_5", "2_1", "10_1"):
                np.savetxt(str(folder / f"normal_{suffix}.csv"), np.ones((96, 48)), fmt="%d", delimiter=",")
            groups = next(discover(root, ["9to12"]))[2]
            self.assertEqual(list(groups), [2, 10])
            self.assertEqual(sorted(groups[2]), [1, 5])
            out = root / "results"
            with patch("sys.argv", ["run.py", "--task", "ns3", "--scale", "9to12", "--label", "normal",
                                    "--data", d, "--output", str(out), "--export"]):
                run.run()
            self.assertTrue((out / "index.html").is_file())
            records = next(out.glob("*/instructions.jsonl")).read_text(encoding="utf-8").splitlines()
            combined = json.loads(next(out.glob("*/all.json")).read_text(encoding="utf-8"))
            self.assertEqual(combined, [json.loads(row) for row in records])
            self.assertEqual(len(records), 2)
            self.assertNotIn("normal_2", json.loads(records[0])["input"])
            with next(out.glob("*/ns3_local/predictions.csv")).open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)


class FakeService:
    status = 200
    requests = []

    def __init__(self, *args, **kwargs):
        pass

    def request(self, method, endpoint, body, headers):
        assert method == "POST" and endpoint.endswith("/chat/completions")
        self.content = json.loads(body)["messages"][1]["content"]
        self.requests.append(self.content)

    def getresponse(self):
        return self

    def read(self):
        result = {"label": "normal", "summary": "正常观测", "explanation": "观察", "solution": "核查",
                  "phenomenon": "稳定", "plan": "检查"}
        return json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode()

    def close(self):
        pass


class ModelTests(unittest.TestCase):
    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    @patch("sys.stdin")
    @patch("getpass.getpass")
    def test_temporary_key(self, ask, stdin):
        stdin.isatty.return_value = True
        ask.return_value = "  temporary-test-token  "
        self.assertEqual(read_api_key(), "temporary-test-token")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "")
        ask.return_value = ""
        with self.assertRaisesRegex(ValueError, "未发送请求"):
            read_api_key()
        stdin.isatty.return_value = False
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            read_api_key()
        self.assertEqual(ask.call_count, 2)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-value", "OPENAI_BASE_URL": "https://test.invalid/v1"})
    @patch("http.client.HTTPSConnection", FakeService)
    def test_model_and_cache(self):
        with TemporaryDirectory() as d:
            FakeService.requests.clear()
            model = Model(CFG, run.ROOT, Path(d))
            ids, x, _, topo = next(demo_cases())[2]
            case = describe(ids, x, CFG, topo)
            for variant in ("full", "net", "no-symbol", "no-kg"):
                result = model.diagnose(case, variant, "ensemble")
                self.assertEqual(result["label"], "normal")
                last = FakeService.requests[-1]
                self.assertEqual('"triples"' in last, variant in ("full", "no-symbol"))
                self.assertEqual('"symbolic"' in last, variant in ("full", "no-kg"))
                self.assertNotIn("y_true", last)
            calls = len(FakeService.requests)
            self.assertEqual(calls, 12)
            model.diagnose(case, "full", "ensemble")
            self.assertEqual(len(FakeService.requests), calls)
            self.assertEqual(model.usage, {"attempts": 12, "successes": 12, "cache_hits": 18})
            for f in Path(d).glob("*.json"):
                self.assertNotIn("offline-test-value", f.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
