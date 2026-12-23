"""Portable, self-contained report. No CDN, JS runtime or GUI libraries."""
from html import escape
from datetime import datetime

from .evaluation import write_json

CSS = """
*{box-sizing:border-box}body{background:#f1f5f7;color:#153142;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1150px;margin:auto;padding:38px 24px 76px}header{border-top:5px solid #00786e;padding:24px 0 12px}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:32px;letter-spacing:-.8px}h2{font-size:22px}h3{font-size:16px}
small,.sub{color:#526a79}nav,a{color:#006a60;text-underline-offset:4px}nav{display:flex;gap:22px;flex-wrap:wrap}
section,aside{background:white;border:1px solid #dde6e9;border-radius:12px;padding:24px;margin-top:24px}
aside{background:#fff9e9;border-color:#ecdfbd}aside p:last-child{margin-bottom:0}
.nums{display:flex;flex-wrap:wrap;gap:30px;margin:20px 0}.nums b{display:block;font:600 28px/1.4 Consolas,monospace}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;text-align:right}
th,td{padding:9px 12px;border-bottom:1px solid #e2eaef;white-space:nowrap}th{color:#456070;background:#f6f9fa}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto;margin:12px 0 20px}
.matrix{text-align:center;font-size:13px}.matrix td{padding:11px 6px;border:2px solid white}
.matrix td:first-child{font-weight:bold}.matrix th{text-align:center}.matrix th:first-child{text-align:left}
details{margin:14px 0}summary{cursor:pointer;color:#006a60;font-weight:bold}
pre{white-space:pre-wrap;font-family:inherit;font-size:14px;line-height:1.8;color:#365668;overflow-wrap:anywhere}
.bar{display:inline-block;background:#088978;height:8px;border-radius:2px}
.track{display:inline-block;width:90px;line-height:8px;text-align:left;background:#e2eeef;border-radius:2px;margin-right:12px}
footer{margin-top:28px;color:#526a79}a:hover{color:#16374b}@media(max-width:660px){main,section,aside{padding:14px}h1{font-size:25px}}
@media print{body{background:white}section{break-inside:avoid}nav{display:none}}
"""


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def matrix_html(counts, labels):
    html = '<div class="scroll"><table class="matrix"><tr><th>真实 ↓ &nbsp; 预测 →</th>'
    html += "".join(f"<th>{escape(k)}</th>" for k in labels) + "</tr>"
    for label, row in zip(labels, counts):
        html += "<tr><td>" + escape(label) + "</td>"
        for count in row:
            share = count / sum(row) if sum(row) else None
            bg = f"rgba(0,111,108,{(share or 0)*.92+.04:.3f})"
            color = "#fff" if (share or 0) > .6 else "#183b49"
            text = f"{share:.1%}" if share is not None else "—"
            html += f'<td style="background:{bg};color:{color}">{text}<br>{count:,}</td>'
        html += "</tr>"
    return html + "</table></div>"


def section(result, base):
    link = base + result.folder.name + "/"
    totals = result.metrics["overall"]
    multi = totals["classification"]
    title = escape(result.title)
    html = (f'<section id="{result.folder.name}"><h2>{title}</h2><p class="sub">{escape(result.note)}</p>'
            f'<div class="nums"><div>样本量<b>{multi["count"]:,}</b></div>'
            f'<div>分类准确率<b>{pct(multi["accuracy"])}</b></div>')
    if "detection" in totals:
        html += f'<div>异常检测准确率<b>{pct(totals["detection"]["accuracy"])}</b></div>'
    html += ('</div><div class="scroll"><table><tr><th>分组</th><th>任务</th><th>样本</th>'
             '<th>准确率</th><th>精确率</th><th>召回率</th><th>漏报率</th><th>误报率</th></tr>')
    for group, tasks in result.metrics.items():
        if group != "overall" and len(result.metrics) == 2:
            continue
        name = "全部" if group == "overall" else escape(group).replace("to", "–")
        for k, values in tasks.items():
            task = "异常检测" if k == "detection" else "多分类"
            html += f'<tr><td>{name}</td><td>{task}</td><td>{values["count"]:,}</td>'
            html += (f'<td><span class="track"><span class="bar" style="width:{values["accuracy"]:.2%}">'
                     f'</span></span>{pct(values["accuracy"])}</td>')
            for metric in ("precision", "recall", "fnr", "fpr"):
                html += f'<td>{pct(values[metric])}</td>'
            html += "</tr>"
    html += '</table></div><details open><summary>混淆矩阵 · 行百分比与样本数</summary>'
    html += matrix_html(multi["confusion"], result.labels)
    if "detection" in totals:
        html += matrix_html(totals["detection"]["confusion"], ["正常", "异常"])
    html += "</details>"
    if result.example and "summary" in result.example["diagnosis"]:
        record = result.example
        diag = record["diagnosis"]
        title = escape(str(record["sample"]))
        html += f'<details><summary>诊断示例 · {title}</summary>'
        html += f'<p>真实类别 {escape(record["y_true"])}　预测类别 {escape(diag["label"])}</p>'
        for k in ("summary", "explanation", "solution"):
            if k in diag:
                html += "<p>" + escape(diag[k]) + "</p>"
        html += "<pre>" + escape(record["evidence"].get("semantic", "")) + "</pre></details>"
    files = {"metrics.csv": "指标表", "predictions.csv": "逐样本预测", "metrics.json": "完整矩阵",
             "reports.jsonl": "诊断记录", "example.json": "示例详情", "split.json": "抽样统计"}
    html += "<nav>" + "".join(f'<a href="{link}{k}">{name}</a>' for k, name in files.items()
                               if (result.folder / k).exists()) + "</nav></section>"
    return html


def render(out, results, warnings, usage=None):
    write_json(out / "warnings.json", warnings)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for path, base in [(out / "index.html", ""), (out.parent / "index.html", out.name + "/")]:
        html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>NetSemantic 实验报告</title><style>{CSS}</style><main><header>'
                f'<small>NETSEMANTIC　 /　 {timestamp}</small><h1>网络诊断实验报告</h1>'
                '<p class="sub">各实验独立统计。异常检测以故障为正类，多分类的精确率、召回率和错误率按类别宏平均。'
                '分母为零的指标用 — 表示，计算宏平均时略去。</p></header><nav>')
        html += "".join(f'<a href="#{r.folder.name}">{escape(r.title)}</a>' for r in results)
        html += "</nav>"
        if usage is not None:
            html += (f'<section><h3>模型调用</h3><p>API 请求尝试 {usage["attempts"]} 次（含重试），'
                     f'成功 {usage["successes"]} 次，缓存命中 {usage["cache_hits"]} 次。</p>'
                     f'<a href="{base}api_usage.json">查看请求统计</a></section>')
        if warnings:
            html += "<aside><h3>数据与范围说明</h3>" + "".join("<p>" + escape(w) + "</p>" for w in warnings) + "</aside>"
        html += "".join(section(r, base) for r in results)
        html += f'<footer><a href="{base}run.json">运行配置</a>'
        if (out / "instructions.jsonl").exists():
            html += f'　<a href="{base}all.json">指令数据 JSON</a>　<a href="{base}instructions.jsonl">逐行 JSONL</a>'
        html += "</footer></main></html>"
        path.write_text(html, encoding="utf-8")
