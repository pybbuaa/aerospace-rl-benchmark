"""Regenerate the Chinese development report from the audited CSV files."""
from pathlib import Path
import csv
from statistics import mean

root = Path('results/e45_dev')
def read(name):
    return list(csv.DictReader((root / name).open(encoding="utf-8")))



labels = dict(default="经典控制器", scaled="固定缩放 ×0.9", noise="加噪 σ=0.05", zero="零动作",
              residual_off="关闭残差", residual_ppo="残差 PPO", bc_only="仅 BC", bc_ppo="BC → PPO",
              ppo_scratch="从头 PPO", fine="学习率 1e−5", pinned="1e−5 + 冻结归一化",
              slow="学习率 1e−4", bc_weights_final_norm="BC 权重 + 更新后统计",
              final_weights_bc_norm="更新后权重 + BC 统计")

def table(rows, arms):
    html = """<div class="scroll"><table><thead><tr><th>方法</th><th>成功次数 / 256</th><th>成功率</th>
    <th>违规</th><th>超时</th><th>共同成功</th><th>代价差</th><th>时间差 s</th><th>近饱和率</th></tr></thead><tbody>"""
    for arm in arms:
        a = [r for r in rows if r["arm"]==arm]
        if not a:
            continue
        def avg(k):
            return mean(float(r[k]) for r in a)
        def delta(k, scale=1):
            if not all(r[k] and int(r["common"]) >= 10 for r in a):
                return "—"
            return f"{avg(k)*scale:+.2f}"
        html += ("<tr><td>"+labels[arm]+"</td><td>"+" / ".join(r["success"] for r in a)
                 +f'</td><td><b>{avg("success")/256:.2%}</b></td><td>{avg("violation"):.1f}</td>'
                 +f'<td>{avg("timeout"):.1f}</td><td>{avg("common"):.1f}</td>'
                 +'<td>'+delta("cost_pct")+('%' if delta("cost_pct")!="—" else '')+'</td>'
                 +'<td>'+delta("seconds_delta")+f'</td><td>{avg("saturation"):.1%}</td></tr>')
    return html+"</tbody></table></div>"

def render():
    e4 = read("E4.csv")
    it = [r for r in read("E5_iterations.csv") if r["reference"] == "default"]
    def metric(arm, key):
        return mean(float(r[key]) for r in it if r["scene"]=="9417" and r["tier"]=="T0" and r["arm"]==arm)
    old = metric("bc_ppo","success")/256
    new = metric("pinned","success")/256
    ref = (metric("pinned","common")+metric("pinned","losses"))/256
    seconds = metric("pinned","seconds_delta")
    body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>E4 / E5　工程代价与控制器先验</title><style>
    body{margin:auto;padding:32px 5%;max-width:1120px;font:16px/1.75 "Microsoft YaHei",sans-serif;background:#f6f8fa;color:#132941}
    header{background:#12344d;color:white;padding:28px 32px;border-radius:14px}
    h1{font-size:clamp(25px,3vw,36px);margin:.25em 0}h2{margin:32px 0 12px;border-top:2px solid #adc3d2;padding-top:15px}
    strong,small,a{color:#08786e}header small{color:#8cddd1;letter-spacing:2px}.scroll{overflow:auto}
    table{border-collapse:collapse;min-width:900px;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
    th,td{text-align:right;padding:8px;border-bottom:1px solid #d9e4ea}th{background:#dfeaf0}
    td:first-child,th:first-child{text-align:left}tr{background:white}tr:hover{background:#e2f6f2}
    button{padding:9px 18px;border:0;border-radius:6px;margin-right:10px;cursor:pointer;background:#dfebef;color:#173753}
    button.on{background:#076c68;color:white}nav{position:sticky;top:0;background:#f6f8fa;padding:12px 0}
    footer{padding:25px 0;font-size:14px;color:#345}
    </style><header><small>AEROSPACE RL · E4 / E5 · 开发验证　2026.12.17</small>
    <h1>交会微调恢复了成功率，仍落后于经典控制</h1>
    36 次短训练 · 43,520 条首回合记录 · 3 个任务 · 2 种环境条件</header>
    <p>新场景下，交会 BC → PPO 的标称成功率从 {old:.2%} 上升到 {new:.2%}。经典控制器为 {ref:.2%}。改进模型在共同成功时仍平均多用 {seconds:.1f} 秒。保留为候选，暂不更换默认控制器。</p>
    <nav><button class="on" onclick="view(0)">T0　标称</button><button onclick="view(1)">T1　参数随机化</button> <a href="live.html">训练监控</a></nav>
    <p>学习方法按种子 11 / 22 / 33 列成功次数。其余数值为各训练种子等权平均，未训练的控制器只评一次。代价差与时间差均相对同一行共同成功场景的经典控制器。任一种子的共同成功不足 10 个时，表中隐藏差值，完整结果见 CSV。时间为仿真秒数。</p>"""
    body = body.replace("{old:.2%}",f"{old:.2%}").replace("{new:.2%}",f"{new:.2%}").replace("{ref:.2%}",f"{ref:.2%}").replace("{seconds:.1f}",f"{seconds:.1f}")
    for tier in ["T0","T1"]:
        body+=f'<section id="{tier}" '+("hidden" if tier=="T1" else "")+'>'
        body+='<h2>E5　交会任务的三轮改进</h2><h3>复核场景 9417</h3>'
        body+=table([r for r in it if r["tier"]==tier and r["scene"]=="9417"],["bc_only","bc_ppo","fine","pinned"])
        body+='<p>原始学习率为 1e−3。先降到 1e−4，再降到 1e−5，随后冻结策略和价值网络的观测归一化统计量。以上三轮的初始策略与价值权重逐项一致。复核集也用于后续查看冻结版结果，仅作开发证据。</p><h3>开发场景 733　权重与归一化交叉替换</h3>'
        body+=table([r for r in it if r["tier"]==tier and r["scene"]=="733"],["bc_only","bc_weights_final_norm","final_weights_bc_norm","bc_ppo","slow","fine","pinned"])
        body+='<p>仅换统计量时成功率保持较高，换成更新后权重则明显下降。该结果支持检查策略更新幅度。学习率同时作用于策略与价值网络，仍无法将原因唯一归结为某一网络。</p><h2>E4　同场景下的可靠性和工程代价</h2>'
        for task, title in [("docking","对接 · 推进剂质量"),("rendezvous","交会 · 推进剂质量"),("satellite","姿态 · 框架角速率平方积分")]:
            body+='<h3>'+title+'</h3>'+table([r for r in e4 if r["tier"]==tier and r["task"]==task],list(labels)[:9])
        body+='</section>'
    body+="""
    <h2>判读与复现</h2>
    <p>近饱和率按任一归一化动作通道绝对值达到 0.99 的首回合步数占比计算。固定缩放天然压低该指标。角速率平方积分是指令代价代理量，不能换算为节电比例。随机扰动经限幅后也可能降低该代价。</p>
    <p>所有训练采用标称环境，128 个并行副本 × 32 步 × 16 次 PPO 更新。每次 65,536 个在线交互。BC 额外使用对接 64,000、交会 128,000、姿态 153,600 个专家样本，拟合 12 轮。主实验 29,184 回合，交叉替换 3,072，三轮改进 4,608，复核 6,656。重复使用的场景和检查点存在相关性，不能将这些回合视为独立训练重复。</p>
    <p>本页只展示短预算结果。尚未运行正式留出测试或长程收敛测试，未设工程非劣界限。T1 仅改变基础物理参数，未覆盖全部工程失配。</p>
    <footer><a href="E4.csv">E4 原表</a>　<a href="E5.csv">E5 配对表</a>　<a href="E5_iterations.csv">迭代复核</a>　<a href="budgets.csv">训练预算</a></footer>
    <script>function view(i){for(let j=0;j<2;j++){document.getElementById('T'+j).hidden=i!==j;document.querySelectorAll('button')[j].classList.toggle('on',i===j)}}</script></html>"""
    (root/"report.html").write_text(body, encoding="utf-8")


if __name__ == "__main__":
    render()
