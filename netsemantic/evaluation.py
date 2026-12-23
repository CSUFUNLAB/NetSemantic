"""Accumulate predictions once. All tables and plots use the resulting counts."""
import csv
import json
from collections import defaultdict

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def rate(n, d):
    return float(n) / float(d) if d else None


def scores(matrix, positive=None):
    total = int(matrix.sum())
    per_class = []
    for i in range(len(matrix)):
        tp = int(matrix[i, i])
        count = int(matrix[i].sum())
        fp = int(matrix[:, i].sum()) - tp
        per_class.append(dict(n=count, precision=rate(tp, tp + fp), recall=rate(tp, count),
                              fnr=rate(count - tp, count), fpr=rate(fp, total - count)))
    summary = {"accuracy": rate(matrix.trace(), total)}
    for key in ("precision", "recall", "fnr", "fpr"):
        valid = [row[key] for row in per_class if row[key] is not None]
        summary[key] = per_class[positive][key] if positive is not None else rate(sum(valid), len(valid))
    return dict(summary, count=total, confusion=matrix.tolist(), per_class=per_class)


def evaluate(matrix, labels, normal):
    result = {"classification": scores(matrix)}
    if normal is not None:
        i = labels.index(normal)
        tn = matrix[i, i]
        fp, fn = matrix[i].sum() - tn, matrix[:, i].sum() - tn
        tp = matrix.sum() - tn - fp - fn
        result["detection"] = scores(np.array([[tn, fp], [fn, tp]]), positive=1)
    return result


class Results:
    def __init__(self, root, key, title, labels, normal, note):
        self.folder = root / key
        self.folder.mkdir(parents=True)
        self.title, self.labels, self.normal, self.note = title, labels, normal, note
        self.matrices = defaultdict(lambda: np.zeros((len(labels), len(labels)), dtype=np.int64))
        self.example = None

    def __enter__(self):
        self.predictions = (self.folder / "predictions.csv").open("w", encoding="utf-8-sig", newline="")
        self.reports = (self.folder / "reports.jsonl").open("w", encoding="utf-8")
        self.rows = csv.writer(self.predictions)
        self.rows.writerow(["group", "sample", "y_true", "y_pred", "correct"])
        return self

    def add(self, group, sample, truth, report, case=None):
        pred = report["label"]
        self.matrices[group][self.labels.index(truth), self.labels.index(pred)] += 1
        self.rows.writerow([group, sample, truth, pred, int(truth == pred)])
        if case is not None:
            record = dict(group=group, sample=sample, y_true=truth, diagnosis=report, evidence=case)
            self.reports.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if self.example is None or (self.example["diagnosis"]["label"] == self.normal and pred != self.normal):
                self.example = record

    def __exit__(self, exc, value, tb):
        self.predictions.close()
        self.reports.close()
        if exc:
            return
        if not self.matrices:
            raise ValueError(self.title + " 没有有效样本，请核对路径与筛选条件。")
        combined = {"overall": sum(self.matrices.values()), **self.matrices}
        self.metrics = {k: evaluate(m, self.labels, self.normal) for k, m in combined.items()}
        write_json(self.folder / "metrics.json", {"labels": self.labels, "normal": self.normal,
                    "note": self.note, "groups": self.metrics})
        if self.example:
            write_json(self.folder / "example.json", self.example)
        else:
            (self.folder / "reports.jsonl").unlink()
        with (self.folder / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.writer(f)
            keys = ("count", "accuracy", "precision", "recall", "fnr", "fpr")
            out.writerow(["group", "task", *keys])
            for group, tasks in self.metrics.items():
                for task, result in tasks.items():
                    out.writerow([group, task, *(result[k] for k in keys)])
        result = self.metrics["overall"]["classification"]
        print(f"  {self.title}   {result['count']} 条   分类准确率 {result['accuracy']:.2%}", flush=True)
