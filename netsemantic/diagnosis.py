"""LNSG statistics and a deterministic, explicitly labelled offline baseline."""
import numpy as np

from .sources import LABELS

# Ordered by the original label IDs. Each item yields typed graph triples.
KNOWLEDGE = {
    "normal": ("steady", "未触发故障规则", "未见充分异常证据", "继续监测并核对数据覆盖范围"),
    "appdown": ("silence", "应用交互中断", "应用进程可能停止响应", "核对进程、服务日志与收发计数"),
    "congest": ("delay", "网络拥塞", "多节点排队时延偏高", "检查队列长度、链路利用率和带宽"),
    "malicious": ("surge", "异常高流量", "发送字节和包量同时激增", "核对流量来源与业务负载"),
    "nodedown": ("gap", "节点失联", "接收间隔持续异常，可能存在设备故障", "核对供电、接口及设备心跳"),
    "obstacle": ("decline", "无线传输受阻", "收发减少且接收间隔上升", "核对信号强度与传播路径"),
    "out": ("partial", "部分链路失联", "可能超出通信范围", "核对节点位置和邻居可达性"),
}
NAMES = ("发送字节", "发送包", "接收字节", "接收包", "延迟", "接收间隔")
PRIORITY = ("malicious", "congest", "appdown", "nodedown", "out", "obstacle")


def pool(x, width):
    """Equation 1. Unit stride, no padding, time on axis 1."""
    width = min(width, x.shape[1])
    cs = np.concatenate((np.zeros_like(x[:, :1]), np.cumsum(x, axis=1)), axis=1)
    return (cs[:, width:] - cs[:, :-width]) / width


def longest(mask):
    """Longest consecutive run and its 1-based end second per node and direction."""
    seconds = np.arange(1, mask.shape[1] + 1).reshape(1, -1, 1)
    runs = seconds - np.maximum.accumulate(np.where(mask, 0, seconds), axis=1)
    return runs.max(axis=1), runs.argmax(axis=1) + 1


def interval(run, ids):
    lengths, ends = run
    i, j = np.unravel_index(lengths.argmax(), lengths.shape)
    span, end = int(lengths[i, j]), int(ends[i, j])
    if not span:
        return "无"
    side = "本端" if j % 2 == 0 else "对端"
    return f"节点{ids[i]}·邻位{j//2+1}{side} 第{end-span+1}–{end}秒（{span}秒）"


def rules_text(t):
    return {
        "malicious": f"MeanSentBytes & MeanSentPackets > {t['mean_sent']} AND both peaks > {t['peak_sent']}",
        "congest": f"Count(nodes with a direction MeanDelay > {t['mean_delay']}) >= 2",
        "appdown": f"ConsecutiveNoTx > {t['idle_seconds']}s AND ConsecutiveNoRx > {t['idle_seconds']}s on same endpoint",
        "nodedown": f"Consecutive(Gap > {t['receive_gap']}) > {t['gap_seconds']}s AND MedianDelay <= {t['low_delay']}",
        "out": f"One but not all local links with NoRx > {t['partial_seconds']}s AND MeanDelay > {t['low_delay']}",
        "obstacle": f"0 < late traffic < {t['traffic_ratio']} * early AND late gap > {t['interval_ratio']} * early",
    }


def evaluate_conditions(values, t, use_z3):
    """Ground symbolic predicates. The optional solver checks the same conjunctions."""
    if use_z3:
        import z3
        v = {name: z3.RealVal(str(x)) for name, x in values.items()}
        conjunction = z3.And
    else:
        v = values
        conjunction = lambda *xs: all(xs)
    expressions = {
        "malicious": v["surge_links"] >= 1,
        "congest": v["slow_nodes"] >= 2,
        "appdown": v["silence"] > t["idle_seconds"],
        "nodedown": conjunction(v["gap"] > t["gap_seconds"], v["median_delay"] <= t["low_delay"]),
        "out": v["partial_nodes"] > 0,
        "obstacle": v["declining_nodes"] > 0,
    }
    if use_z3:
        solver = z3.Solver()
        for key, condition in expressions.items():
            solver.add(z3.Bool(key) == condition)
        if solver.check() != z3.sat:
            raise ValueError("符号约束不一致")
        model = solver.model()
        return {key: z3.is_true(model.eval(z3.Bool(key))) for key in expressions}
    return {key: bool(x) for key, x in expressions.items()}


def describe(ids, x, config, topology, devices="", detailed=False):
    """x[node, second, neighbour direction, KPI]. No file names or ground truth."""
    t = config["thresholds"]
    short, long = [pool(x, w) for w in config["windows"]]
    mean, peak = x.mean(axis=1), x.max(axis=1)
    no_tx = longest((x[..., 0] == 0) & (x[..., 1] == 0))
    no_rx = longest((x[..., 2] == 0) & (x[..., 3] == 0))
    gap = longest(x[..., 5] > t["receive_gap"])
    surge = (mean[..., :2] > t["mean_sent"]).all(2) & (peak[..., :2] > t["peak_sent"]).all(2)
    slow = (mean[..., 4] > t["mean_delay"]).any(1)
    missing = no_rx[0][:, ::2] > t["partial_seconds"]
    partial = (missing & (mean[:, ::2, 4] > t["low_delay"])).any(1) & ~missing.all(1)
    early, late = long[:, 0].mean(1), long[:, -1].mean(1)
    decline = ((late[:, :4] < t["traffic_ratio"] * early[:, :4]).all(1)
               & (late[:, :4] > 0).all(1) & (late[:, 5] > t["interval_ratio"] * early[:, 5]))
    values = dict(surge_links=int(surge.sum()), slow_nodes=int(slow.sum()),
                  silence=int(np.minimum(no_tx[0], no_rx[0]).max()),
                  gap=int(gap[0].max()), median_delay=float(np.median(mean[..., 4])),
                  partial_nodes=int(partial.sum()), declining_nodes=int(decline.sum()))
    decisions = evaluate_conditions(values, t, config["use_z3"])
    flags = [name for name in PRIORITY if decisions[name]]
    summary = [
        f"{len(ids)} 个观测节点，{x.shape[1]} 秒。每节点 3 个邻位，每个邻位含本端与对端。位置与真实节点编号未绑定。",
        f"最长停发 {interval(no_tx, ids)}；最长停收 {interval(no_rx, ids)}。",
        f"接收间隔超过 {t['receive_gap']} 的最长区间 {interval(gap, ids)}。",
    ]
    # Track the direction with the highest short-scale peak for each KPI.
    for k, name in enumerate(NAMES):
        i, _, j = np.unravel_index(short[..., k].argmax(), short[..., k].shape)
        series = x[i, :, j, k]
        trend = long[i, :, j, k]
        side = "本端" if j % 2 == 0 else "对端"
        summary.append(f"{name}·节点{ids[i]}邻位{j//2+1}{side} 均值{series.mean():.2f}，"
                       f"标准差{series.std():.2f}，最小{series.min():g}@{series.argmin()+1}s，"
                       f"最大{series.max():g}@{series.argmax()+1}s，短窗峰值{short[i,:,j,k].max():.2f}，"
                       f"长窗均值{trend[0]:.2f}→{trend[-1]:.2f}。")
    if detailed:
        for i, node in enumerate(ids):
            summary.append(f"节点{node} 按指标顺序，六个方向中最高均值 / 峰值 / 最长停发与停收秒数 "
                           f"{mean[i].max(0).round(2).tolist()} / {peak[i].max(0).tolist()} / "
                           f"{int(no_tx[0][i].max())},{int(no_rx[0][i].max())}")
    return {"semantic": "\n".join(summary), "topology": topology, "devices": devices,
            "measurements": values, "rules": rules_text(t), "matched": flags}


def subgraph(case, ranked=None):
    """Traverse event -> symptom -> fault -> cause/check. Rebuild per snapshot."""
    seeds = ranked if ranked is not None else case["matched"] or ["normal"]
    graph = []
    for key in seeds:
        entity, mode, reason, action = KNOWLEDGE[key]
        graph.extend([("观察", "关联指标", entity), (entity, "提示", key),
                      (key, "故障模式", mode), (key, "可能原因", reason),
                      (key, "检查步骤", action)])
    return graph


def offline(case):
    label = next(iter(case["matched"]), "normal")
    graph = subgraph(case)
    plan = [tail for _, rel, tail in graph if rel == "检查步骤"]
    _, mode, cause, solution = KNOWLEDGE[label]
    return {"label": label, "phenomenon": mode, "explanation": cause, "plan": plan,
            "summary": f"{mode}。候选类别 {', '.join(case['matched']) or 'normal'}。",
            "solution": solution, "graph": graph}


def instruction(case):
    names = "、".join(f"{k}（{KNOWLEDGE[k][1]}）" for k in LABELS)
    return {"instruction": "根据观测和约束选择一类网络状态，并给出依据和建议。可选 " + names,
            "input": case["semantic"] + "\n" + case["devices"] + "\n"
                     + " ∧ ".join(case["topology"]["symbols"]) + "\n"
                     + "\n".join(k + " " + v for k, v in case["rules"].items())}
