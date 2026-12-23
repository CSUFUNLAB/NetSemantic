"""Network experiments, archive replay and an explicitly synthetic portability check."""
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np

from .diagnosis import describe, instruction, offline
from .evaluation import Results
from .sources import (LABELS, archived_predictions, device_summary, discover,
                      read_network, topology)


def read_logs(root, scale, label, sid, ids):
    """Optional original GBK or UTF-8 logs. Omit file names from inference."""
    folder = root / ("fault_data_" + scale) / "log" / label
    parts = []
    for node in ids:
        path = folder / f"{label}_{sid}_{node}.csv"
        if not path.is_file():
            continue
        raw = path.read_bytes().strip()
        if raw:
            try:
                line = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                line = raw.decode("gb18030")
            parts.append(f"节点{node} 日志节选 " + " ".join(line.split())[:320])
    return "\n".join(parts)


def demo_cases():
    """Seven constructed signals. For installation tests only."""
    for i, label in enumerate(LABELS):
        x = np.full((3, 19, 6, 6), 30.0)
        x[..., 4] = 1
        x[..., 5] = 100
        if label == "appdown":
            x[0, 4:14, :, :4] = 0
        elif label == "congest":
            x[:2, :, :, 4] = 1800
        elif label == "malicious":
            x[:2, 5:16, :, :2] = 16000
        elif label == "nodedown":
            x[0, 3:10, :, 5] = 18000
        elif label == "obstacle":
            x[:, 8:, :, :4] *= .3
            x[:, 8:, :, 5] *= 3
        elif label == "out":
            x[0, 6:13, 0, 2:4] = 0
            x[0, 6:13, 0, 4] = 100
        yield label, i, ([0, 1, 2], x, 0, {"source": "demo", "symbols": ["Edge(Node0,Node1)", "Edge(Node1,Node2)"]})


def network_runs(out, cfg, paths, args, warnings, model=None, demo=False):
    scales = [args.scale] if args.scale else cfg["scales"]
    labels = [args.label] if args.label else LABELS
    variants = ["local"] if not model else (["full", "no-kg", "no-symbol", "net"]
                                           if args.variant == "ablation" else [args.variant])
    counts = {}
    with ExitStack() as stack:
        results = []
        for variant in variants:
            key = ("demo" if demo else "ns3") + "_" + variant
            engine = (cfg["model"] + " / " + variant) if model else "离线规则"
            name = ("合成信号自检" if demo else "NS-3 网络诊断") + " · " + engine
            note = ("人工构造的七种信号，仅供自检。" if demo else
                    "按规模、类别和实验编号合并节点，每个网络样本只计一次。")
            if not model:
                note += "依据旧脚本阈值的规则基线，未调用大模型。"
            results.append(stack.enter_context(Results(out, key, name, LABELS, "normal", note)))
        if args.export:
            export = stack.enter_context((out / "instructions.jsonl").open("w", encoding="utf-8"))
            merged = stack.enter_context((out / "all.json").open("w", encoding="utf-8"))
            merged.write("[\n")

        def process(scale, label, sid, data, device):
            ids, x, tail, topo = data
            case = describe(ids, x, cfg, topo, device, detailed=bool(model or args.export))
            if args.logs and not demo:
                logs = read_logs(args.logs, scale, label, sid, ids)
                if logs:
                    case["semantic"] += "\n" + logs
            case["unused_tail_rows_per_node"] = tail
            case["observed_nodes"] = ids
            if args.export:
                row = dict(instruction(case), output=label)
                line = json.dumps(row, ensure_ascii=False)
                if export.tell():
                    merged.write(",\n")
                merged.write(line)
                export.write(line + "\n")
            for variant, result in zip(variants, results):
                if model:
                    report = model.diagnose(case, variant, args.prompt)
                else:
                    report = offline(case)
                result.add(scale, f"{label}_{sid}", label, report, case)

        if demo:
            for label, sid, data in demo_cases():
                process("synthetic", label, sid, data, "")
        else:
            seen = set()
            missing_topo, mismatch_topo = 0, 0
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
            for scale, label, groups in discover(paths["ns3"], scales, labels):
                seen.add((scale, label))
                counts[scale, label] = len(groups)
                items = list(groups.items())
                if args.limit:
                    items = items[:args.limit]
                print(f"  {scale:>6}  {label:<10} {len(items):>4} / {len(groups)}", flush=True)
                context = paths.get("context")
                base = context / ("fault_data_" + scale) if context else None
                device = device_summary(base)

                def read(item):
                    sid, files = item
                    nodes, x, tail = read_network(files, cfg["rows_per_second"], args.layout)
                    return nodes, x, tail, topology(base, label, sid, nodes)

                # Keep memory bounded even on large corpora or slow model calls.
                for offset in range(0, len(items), 32):
                    batch = items[offset:offset + 32]
                    for (sid, _), data in zip(batch, pool.map(read, batch)):
                        topo = data[-1]
                        if "size" not in topo:
                            missing_topo += 1
                        elif not int(scale.split("to")[0]) <= topo["size"] <= int(scale.split("to")[1]):
                            mismatch_topo += 1
                        process(scale, label, sid, data, device)
            absent = sorted(set((s, k) for s in scales for k in labels) - seen)
            if absent:
                warnings.append("未找到的规模和类别 " + ", ".join("/".join(a) for a in absent))
            if missing_topo:
                warnings.append(f"{missing_topo} 个网络样本缺少拓扑，只记录观测节点。")
            if mismatch_topo:
                warnings.append(f"{mismatch_topo} 个邻接矩阵的维数超出了目录标注的规模。"
                                "保留原矩阵作为补充信息，按原始目录分组，未将邻位强行映射为节点。")
        if args.export:
            merged.write("\n]\n")
    return results, counts


def history(out, root, cfg, args, counts, warnings):
    note = ("按原绘图脚本从文件名取真实类别，从 pkl 子目录取 y_pred。原文件 y_true 不能区分七类。"
            "旧脚本含随机改写预测的操作，存档来源无法独立验证。仅复算已有记录，不作为模型重跑结果。")
    with Results(out, "history", "历史预测复算", LABELS, "normal", note) as result:
        for scale in ([args.scale] if args.scale else cfg["scales"]):
            for label in ([args.label] if args.label else LABELS):
                path = root / f"{label}_fault_data_c{scale}.pkl"
                if not path.is_file():
                    warnings.append("缺少历史文件 " + path.name)
                    continue
                predictions = list(archived_predictions(path))
                count = counts.get((scale, label))
                if count is not None and count != len(predictions):
                    warnings.append(f"{scale} / {label} 原始样本 {count} 个，存档预测 {len(predictions)} 条。"
                                    "两套结果单独统计，没有按行配对。")
                for i, pred in enumerate(predictions):
                    result.add(scale, f"{label}_row{i+1}", label, {"label": pred})
    return result
