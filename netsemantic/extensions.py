"""Additional datasets. Labels are separated before constructing model requests."""
import csv
import random
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .evaluation import Results, write_json

FLOW = ("Analysis", "Backdoor", "Benign", "DoS", "Exploits", "Fuzzers", "Generic",
        "Reconnaissance", "Shellcode", "Worms")
FEATURES = ("L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "OUT_BYTES",
            "IN_PKTS", "OUT_PKTS", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS")
PCIE = {"normal": "normal", "fault_1": "fault/fault_1", "fault_2": "fault/fault_2"}
FLIGHT = ("normal", "impact", "short_circuit", "scale", "drift", "noise")


def load_flows(path, n, train_cap, seed):
    """Bounded per-class reservoir. The row number is for audit only."""
    rng = random.Random(seed)
    seen, samples = Counter(), defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        header = next(rows, [])
        indices = [header.index(name) for name in FEATURES]
        target = header.index("Attack")
        for row_id, row in enumerate(rows, 2):
            if not row:
                continue
            label = row[target]
            if label not in FLOW:
                raise ValueError(f"第 {row_id} 行含未知类别")
            seen[label] += 1
            size = n + train_cap
            slot = len(samples[label]) if seen[label] <= size or not n else rng.randrange(seen[label])
            if n and slot >= size:
                continue
            entry = (row_id, [float(row[j]) for j in indices])
            if slot == len(samples[label]):
                samples[label].append(entry)
            else:
                samples[label][slot] = entry
    for label in FLOW:
        rng.shuffle(samples[label])
    return samples, seen


def flows(path, out, cfg, args, model, warnings):
    limit = args.limit if model else args.limit or cfg["nb15_test_per_class"]
    train_cap = 0 if model else cfg["nb15_train_per_class"]
    samples, seen = load_flows(path, limit, train_cap, cfg["seed"])
    train, tests, split = {}, [], {}
    for label in FLOW:
        entries = samples[label]
        if not entries or (not model and len(entries) < 2):
            warnings.append("NB15 样本不足，未纳入 " + label)
            continue
        n = len(entries) if not limit else min(limit, len(entries) - (0 if model else 1))
        tests.extend((label, item) for item in entries[:n])
        if not model:
            x = np.log1p(np.asarray([v for _, v in entries[n:]]))
            # Diagonal Gaussian likelihood with empirical priors and variance smoothing.
            train[label] = (len(x), x.mean(0), x.var(0) + 1e-8)
        split[label] = {"available": seen[label], "test": n, "train": len(entries) - n}
    method = cfg["model"] if model else "GaussianNB 基线"
    note = (f"源文件共 {sum(seen.values()):,} 行。按类别抽样，随机种子 {cfg['seed']}，仅使用十个数值特征。"
            "已排除 IP 地址、Label、Attack。")
    if not model:
        note += "训练与测试按行分离，未进行跨流或时间去重。"
    with Results(out, "nb15", "NF-UNSW-NB15 · " + method, FLOW, "Benign", note) as result:
        write_json(result.folder / "split.json", split)
        for truth, (row, values) in tests:
            features = dict(zip(FEATURES, values))
            if model:
                report = model.classify("根据单条 NetFlow 记录进行流量分类。", features, FLOW)
            else:
                x = np.log1p(np.asarray(values))
                scores = {k: np.log(n) - 0.5 * np.sum(np.log(var) + (x - mu) ** 2 / var)
                          for k, (n, mu, var) in train.items()}
                report = {"label": max(scores, key=scores.get)}
            result.add("flows", row, truth, report, features)
    return result


def pcie_features(path):
    import openpyxl
    book = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    try:
        rows = book.active.values
        fields = next(rows)
        keys = ["baddllperrors", "badtlperrors", "portreceivererrors", "recoverydiagnosticserrors"]
        cols = [fields.index(k) for k in keys]
        data = np.array([[r[i] for i in cols] for r in rows if any(v is not None for v in r)], float)
    finally:
        book.close()
    if len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("PCIe 数值缺失 " + str(path))
    features = {}
    for k, series in zip(keys, data.T):
        features[k] = {"mean": round(float(series.mean()), 3), "min": float(series.min()),
                       "max": float(series.max()), "max_drop": float(max(0, -np.diff(series).min()))}
    features["consecutive_65535"] = max((sum(1 for _ in g) for v, g in groupby(data[:, -1])
                                         if v == 65535), default=0)
    return features


def pcie(root, out, cfg, args, model, warnings):
    method = cfg["model"] if model else "离线规则"
    note = ("目录包含与旧生成脚本同名的样本，可能混有合成数据。每个工作簿算一例。"
            "不能据此推断真实生产环境准确率。")
    prompt = ("诊断 PCIe 链路。recoverydiagnosticserrors 连续出现 65535 提示 fault_2，"
              "明显断崖式下降且峰值不是 65535 提示 fault_1，否则为 normal。")
    with Results(out, "pcie", "PCIe 链路 · " + method, tuple(PCIE), "normal", note) as result:
        for label, folder in PCIE.items():
            paths = sorted(p for p in (root / folder).glob("*.xlsx") if not p.name.startswith("~"))
            if not paths:
                warnings.append("PCIe 缺少类别 " + label)
            for path in paths[:args.limit or None]:
                features = pcie_features(path)
                if model:
                    report = model.classify(prompt, features, tuple(PCIE))
                else:
                    recovery = features["recoverydiagnosticserrors"]
                    if features["consecutive_65535"] >= 2:
                        pred = "fault_2"
                    elif recovery["max_drop"] >= 100 and recovery["max"] != 65535:
                        pred = "fault_1"
                    else:
                        pred = "normal"
                    report = {"label": pred, "summary": f"恢复计数最大降幅 {recovery['max_drop']:g}，"
                              f"连续饱和 {features['consecutive_65535']} 次。"}
                result.add("workbooks", path.stem, label, report, features)
    return result


def fusd(root, out, cfg, args, model, warnings):
    note = "按标签目录读取已经分段的数值遥测 CSV，每份文件代表一次飞行样本。"
    with Results(out, "fusd", "FUSD · " + cfg["model"], FLIGHT, "normal", note) as result:
        for label in FLIGHT:
            files = sorted((root / label).glob("*.csv"))
            if not files:
                warnings.append("FUSD 缺少类别 " + label)
            for path in files[:args.limit or None]:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = csv.reader(f)
                    names = next(rows)
                    if any(n.lower().strip() in ("label", "fault", "class", "target", "id") for n in names):
                        raise ValueError("FUSD 输入只应含数值遥测，不应包含标签或样本 ID")
                    x = np.asarray(list(rows), float)
                if x.ndim != 2 or len(x) < 2 or len(names) != x.shape[1] or not np.isfinite(x).all():
                    raise ValueError("无效的飞行记录 " + path.name)
                data = {k: np.round([v.mean(), v.std(), v.min(), v.max(), v[-1] - v[0],
                                     np.abs(np.diff(v)).max()], 5).tolist() for k, v in zip(names, x.T)}
                report = model.classify("判断无人机故障。各列依次为均值、标准差、最小、最大、"
                                        "首尾差及最大单步变化。", data, FLIGHT)
                result.add("flights", path.stem, label, report, data)
    return result


def extension(task, root, out, cfg, args, model, warnings):
    return {"nb15": flows, "pcie": pcie, "fusd": fusd}[task](root, out, cfg, args, model, warnings)
