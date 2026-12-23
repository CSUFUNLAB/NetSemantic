"""Input adapters. One NS-3 case contains all observed nodes with the same run ID."""
import csv
import os
import pickletools
import re
import struct
from collections import defaultdict

import numpy as np

LABELS = ("normal", "appdown", "congest", "malicious", "nodedown", "obstacle", "out")


def locate(root, candidates):
    for candidate in candidates:
        path = (root / candidate).resolve()
        if path.exists():
            return path
    return None


def discover(root, scales, labels=LABELS):
    """Index only the named class directories. Ignore staged copies and plots."""
    for scale in scales:
        base = root / ("fault_data_c" + scale)
        if root.name in ("fault_data_c" + scale, "fault_data_" + scale):
            base = root
        if not base.is_dir():
            base = root / ("fault_data_" + scale)
        if (base / "time").is_dir():
            base = base / "time"
        for label in labels:
            folder = base / label
            if not folder.is_dir():
                continue
            pattern = re.compile(label + r"_(\d+)_(\d+)\.csv$", re.I)
            grouped = defaultdict(dict)
            for name in os.listdir(str(folder)):
                match = pattern.fullmatch(name)
                if match:
                    sample, node = map(int, match.groups())
                    if node in grouped[sample]:
                        raise ValueError("同一实验存在重复节点 " + str(folder / name))
                    grouped[sample][node] = folder / name
            if grouped:
                yield scale, label, dict(sorted(grouped.items()))


def read_numeric(path, header=False):
    rows = path.read_bytes().splitlines()
    if rows and rows[0].startswith(b"\xef\xbb\xbf"):
        rows[0] = rows[0][3:]
    if header:
        rows = rows[1:]
    if not rows or not rows[0]:
        raise ValueError("空文件 " + str(path))
    width = rows[0].count(b",") + 1
    if any(row.count(b",") != width - 1 for row in rows):
        raise ValueError("列数不一致 " + str(path))
    try:
        raw = b" ".join(rows).replace(b",", b" ")
        if not raw.translate(None, b"0123456789 "):
            values = np.fromstring(raw, sep=" ", dtype=np.int64).astype(float)
        else:
            values = np.array([row.split(b",") for row in rows], dtype=float)
        if values.size != len(rows) * width or not np.isfinite(values).all():
            raise ValueError
        return values.reshape(len(rows), width)
    except ValueError:
        raise ValueError("CSV 存在缺失或非数值 " + str(path)) from None


def read_node(path, rate, layout):
    # Raw data have no header. Legacy pandas CSVs have numeric, mangled headers.
    arr = read_numeric(path, header=layout.startswith("legacy"))
    width = arr.shape[1]
    if width == 48 and layout == "raw":
        arr = arr[:, 5:41]
    elif width != 36:
        raise ValueError("需要 48 列原始数据或 36 列交互数据 " + str(path))
    if (arr < 0).any():
        raise ValueError("KPI 不能为负数 " + str(path))
    if layout in ("seconds", "legacy-seconds"):
        rate = 1
    seconds, remainder = divmod(len(arr), rate)
    if not seconds:
        raise ValueError("不足一秒 " + str(path))
    # Same 5-row sum as 2.py. Do not treat an incomplete final bin as one second.
    data = arr[:seconds * rate].reshape(seconds, rate, 6, 6).sum(axis=1)
    return data, remainder


def read_network(nodes, rate, layout):
    ordered = sorted(nodes)
    parsed = [read_node(nodes[n], rate, layout) for n in ordered]
    if len({(a.shape, tail) for a, tail in parsed}) != 1:
        raise ValueError("同一实验的节点时长不一致 " + str(nodes[ordered[0]]))
    return ordered, np.stack([a for a, tail in parsed]), parsed[0][1]


def device_summary(base):
    if base is None or not (base / "device.csv").is_file():
        return ""
    with (base / "device.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ""
    fields = ("CPU Usage (%)", "Memory Usage (%)", "Network Usage (%)", "Temperature (°C)")
    ranges = []
    for key in fields:
        if key in rows[0]:
            values = [float(row[key]) for row in rows]
            ranges.append(f"{key}={min(values):g}~{max(values):g}")
    return "设备清单（仅作背景，未与节点对齐） " + ", ".join(ranges)


def topology(base, label, sample, node_ids):
    path = base / "topology" / label / f"{label}_{sample}.csv" if base else None
    if not path or not path.is_file():
        return {"source": "unavailable", "symbols": [f"Observed(Node{n})" for n in node_ids]}
    m = read_numeric(path)
    if (len(m) != m.shape[1] or not np.array_equal(m, m.T)
            or not np.isin(m, (0, 1)).all() or m.diagonal().any()):
        raise ValueError("拓扑不是对称的 0/1 邻接矩阵 " + str(path))
    edges = [f"Edge(Node{i},Node{j})" for i, j in zip(*np.nonzero(np.triu(m, 1)))]
    return {"source": "adjacency_csv", "size": len(m), "symbols": edges}


def archived_predictions(path):
    """Read the two integer buffers of this project's protocol-3 DataFrames.

    No pickle.load, pandas internals or user-defined constructors are executed.
    Reject other layouts rather than guessing the prediction column.
    """
    ops = list(pickletools.genops(path.read_bytes()))
    strings = [arg for op, arg, _ in ops if op.name == "BINUNICODE"]
    arrays = [arg for op, arg, _ in ops if op.name == "BINBYTES"]
    check = [s for s in strings if s in ("i4", "i8", "y_true", "y_pred")]
    if (ops[0][1] != 3 or check != ["i4", "i8", "y_true", "y_pred"]
            or len(arrays) != 2 or len(arrays[1]) != 2 * len(arrays[0])
            or not arrays[0] or len(arrays[0]) % 4):
        raise ValueError("不支持的历史文件格式，请使用原 pkl 子目录 " + str(path))
    for (value,) in struct.iter_unpack("<q", arrays[1]):
        if not 0 <= value < len(LABELS):
            raise ValueError("历史预测越界 " + str(path))
        yield LABELS[value]
