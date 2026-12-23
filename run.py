"""Single CLI entry point. All relative settings are anchored here."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

from netsemantic.evaluation import write_json
from netsemantic.experiments import history, network_runs
from netsemantic.sources import LABELS, locate

ROOT = Path(__file__).resolve().parent


def options():
    parser = argparse.ArgumentParser(description="NetSemantic 实验入口。默认只进行本地运算。")
    parser.add_argument("--task", choices=["all", "ns3", "history", "nb15", "pcie", "fusd", "demo"], default="all")
    parser.add_argument("--engine", choices=["local", "llm"], default="local")
    parser.add_argument("--limit", type=int, help="各规模每类样本上限。0 全量。历史复算始终读取完整文件。")
    parser.add_argument("--scale", choices=["9to12", "13to16", "17to20"])
    parser.add_argument("--label", choices=LABELS)
    parser.add_argument("--data", type=Path, help="指定单项任务的数据根目录或 NB15 CSV")
    parser.add_argument("--context", type=Path, help="包含 fault_data_9to12 等目录的拓扑与设备根目录")
    parser.add_argument("--logs", type=Path, help="附加节点日志根目录，模型模式下日志摘要也会发送给接口")
    parser.add_argument("--layout", choices=["raw", "seconds", "legacy", "legacy-seconds"], default="raw")
    parser.add_argument("--export", action="store_true", help="导出合并后的 instruction/input/output 数据集")
    parser.add_argument("--variant", choices=["full", "no-kg", "no-symbol", "net", "ablation"], default="full")
    parser.add_argument("--prompt", choices=["ensemble", "zero-shot", "general-info", "expertise", "self-heuristic"],
                        default="ensemble")
    parser.add_argument("--model", help="覆盖 settings.json 中的模型名")
    parser.add_argument("--workers", type=int, default=6, help="并行读取文件的线程数，不会并发请求模型")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.task == "all":
        args.export = True
    if args.limit is None:
        args.limit = 1 if args.engine == "llm" else 0
    if args.limit < 0 or not 1 <= args.workers <= 32:
        parser.error("limit 必须非负，workers 为 1 至 32")
    if args.data and args.task in ("all", "demo"):
        parser.error("使用 --data 时请用 --task 指定数据集")
    if args.engine == "local" and (args.variant != "full" or args.model or args.prompt != "ensemble"):
        parser.error("模型、消融和提示词实验需使用 --engine llm")
    if args.engine == "local" and args.task == "fusd":
        parser.error("FUSD 需要标签目录和 --engine llm")
    if args.task == "history" and args.engine == "llm":
        parser.error("历史预测复算使用 --engine local")
    return args


def run():
    args = options()
    cfg = json.loads((ROOT / "settings.json").read_text(encoding="utf-8-sig"))
    local = ROOT / "settings.local.json"
    if local.exists():
        for key, value in json.loads(local.read_text(encoding="utf-8-sig")).items():
            if key not in cfg:
                raise ValueError("未知本地配置项 " + key)
            if isinstance(cfg[key], dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    if args.model:
        cfg["model"] = args.model
    if cfg["rows_per_second"] < 1 or not 0 < cfg["windows"][0] < cfg["windows"][1]:
        raise ValueError("请检查采样频率和短、长窗口")
    paths = {k: locate(ROOT, v) for k, v in cfg["paths"].items()}
    if args.data:
        paths[args.task] = args.data.resolve() if args.data.exists() else None
        paths["context"] = None
    if args.context:
        if not args.context.is_dir():
            raise ValueError("拓扑目录不存在")
        paths["context"] = args.context.resolve()
    if args.logs and not args.logs.is_dir():
        raise ValueError("日志根目录不存在")
    if args.task not in ("all", "demo") and not paths[args.task]:
        raise ValueError("找不到 " + args.task + " 数据，请核对 --data 或 settings.json")
    tasks, warnings = [], []
    if args.task == "all":
        for name in ["ns3", "history", "pcie", "nb15", "fusd"]:
            if name == "fusd" and args.engine != "llm":
                warnings.append("FUSD 需要带标签的飞行记录和模型模式，未计入。")
            elif paths[name]:
                tasks.append(name)
            else:
                warnings.append(f"未找到 {name} 数据，已跳过。")
        if not tasks:
            if args.engine == "llm":
                raise ValueError("没有可用数据，未调用模型")
            tasks.append("demo")
            warnings.append("未发现外部数据，本次仅运行合成信号自检。")
    else:
        tasks = [args.task]
    model = None
    if args.engine == "llm":
        from netsemantic.model import Model
        print(f"模型模式 {cfg['model']}  每规模每类上限 {args.limit or '全量'}，将发送特征并可能计费。")
        model = Model(cfg, ROOT, args.output / ".cache")
    out = args.output.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("本次结果目录", out, flush=True)
    write_json(out / "run.json", {"tasks": tasks, "options": vars_as_text(args),
               "parameters": {k: v for k, v in cfg.items() if k not in ("api_base", "paths")},
               "paths": vars_as_text(paths), "python": sys.version})
    results, counts = [], {}
    for task in tasks:
        print("\n开始", task, flush=True)
        if task in ("ns3", "demo"):
            group, counts = network_runs(out, cfg, paths, args, warnings, model, task == "demo")
            results.extend(group)
        elif task == "history":
            results.append(history(out, paths[task], cfg, args, counts, warnings))
        else:
            from netsemantic.extensions import extension
            results.append(extension(task, paths[task], out, cfg, args, model, warnings))
    from netsemantic.report import render
    usage = model.usage if model else None
    if usage is not None:
        write_json(out / "api_usage.json", usage)
        print(f"API 请求尝试 {usage['attempts']} 次，成功 {usage['successes']} 次，缓存命中 {usage['cache_hits']} 次。")
    render(out, results, warnings, usage)
    for warning in warnings:
        print("提示", warning)
    print("\n运行完成。查看报告", out / "index.html")


def vars_as_text(values):
    if isinstance(values, argparse.Namespace):
        values = vars(values)
    return {k: str(v) if isinstance(v, Path) else v for k, v in values.items()}


if __name__ == "__main__":
    try:
        run()
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        sys.exit("运行中止 · " + str(exc))
    except KeyboardInterrupt:
        sys.exit("已中止，已完成的模型请求保留在本地缓存。")
