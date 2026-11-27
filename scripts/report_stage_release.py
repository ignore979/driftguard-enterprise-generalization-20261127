"""Assemble a reproducible release audit from frozen experiment records, without fitting."""
from __future__ import annotations
from datetime import UTC,datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from zhixun.data import digest,write_json

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def latest(pattern):return sorted((ROOT/'artifacts').glob(pattern))[-1]
def link(p,label=None):return f'[{label or Path(p).name}]({Path(p).as_posix()})'
def fmt(x,n=6):return '未记录' if x is None else f'{x:.{n}f}'
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])

def main():
    release=ROOT.parent/'新提交材料_阶段优化_20261126'
    config=read(ROOT/'configs/enterprise_stage_floor_20261126.json')
    panel_files={t:latest(f'{t.lower()}-study-stage-release-*/{t}-release-paired/result.json') for t in 'ABC'}
    panels={t:read(p) for t,p in panel_files.items()}
    assert all(d['decision_vs_phase1']['pass'] for d in panels.values())
    parity=latest('c-study-image-20261126T12*')
    parity_results={t:read(parity/t/'result.json') for t in 'ABC'}
    assert all(r['status']=='passed' for r in parity_results.values())
    assert sum(r['publish_metrics'][0]['metrics']['parity/rows'] for r in parity_results.values())==25972
    cloud=[]
    studies=[p for p in (ROOT/'artifacts').iterdir() if p.is_dir() and
             any(marker in p.name for marker in ('20261126T10','20261126T11','20261126T12'))]
    for study in sorted(studies):
        for p in sorted(study.glob('*/result.json')):
            d=read(p);receipt=p.parent/'swanlab_publication.json';r=read(receipt) if receipt.exists() else {}
            if receipt.exists():assert r['history_sha256']==digest(p.parent/'history.jsonl')
            cloud.append({'study':study.name,'arm':p.parent.name,'folder':str(p.parent),
                          'experiment_status':d.get('status'),'receipt':r})
    pending=[c for c in cloud if not c['receipt'].get('cloud_record_verified')]
    checked=sum(c['receipt'].get('checked_scalar_points',0) for c in cloud if c['receipt'].get('cloud_record_verified'))
    real_files={'A':'a-study-sdk-20261126T105841-317a/A-sampler/result.json',
                'B':'b-study-sdk-20261126T105044-4122/B-sampler/result.json',
                'C':'c-study-sdk-20261126T122501-2318/C-sampler/result.json'}
    prior_files={'A':'a-study-sdk-20261125T143210-88ef/A-sampler/result.json',
                 'B':'b-study-sdk-20261125T143210-e436/B-sampler/result.json',
                 'C':'c-study-sdk-20261125T143218-e282/C-sampler/result.json'}
    def resources(d):
        rs=d['rounds'];has_cpu=all('resources' in r for r in rs)
        return {'rounds':len(rs),'selected_rounds':d['selected_rounds'],
                'training_cpu_seconds':sum(r['resources']['cpu_seconds'] for r in rs) if has_cpu else None,
                'round_wall_seconds':sum(r['elapsed_seconds'] for r in rs),
                'input_tokens':sum(r['sampler_call'].get('input_tokens',0) for r in rs),
                'output_tokens':sum(r['sampler_call'].get('output_tokens',0) for r in rs),
                'completed_samples':sum(r['sampler_call']['status']=='completed' for r in rs),
                'schema_valid':sum(isinstance(json.loads(r['sampler_call']['raw_model_reply']),dict) and
                    json.loads(r['sampler_call']['raw_model_reply']).get('select') in ('candidate','parent') for r in rs),
                'gate_agreement':sum((json.loads(r['sampler_call']['raw_model_reply']).get('select')=='candidate')==
                                     (r['eligible'] and r['host_vote']!='reject') for r in rs)}
    costs={t:{'phase1':resources(read(ROOT/'artifacts'/prior_files[t])),
              'phase2':resources(read(ROOT/'artifacts'/real_files[t]))} for t in 'ABC'}
    a=panels['A']['metrics'];b=panels['B']['metrics'];c=panels['C']['metrics']
    cvb=read(ROOT/'artifacts/b-study-stage-calibration-20261126T103534/B-train-CV/result.json')
    cva=read(ROOT/'artifacts/a-study-stage-calibration-20261126T104150/A-train-CV/result.json')
    # Analyse already saved Docker prediction outputs; no new model run or fitting.
    raw=[json.loads(s) for s in (ROOT/'data/C/validation.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    prediction=[json.loads(s)['outputs']['value'] for s in (parity/'C/predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    targets=[float(r['answer']) if isinstance(r['answer'],(float,int)) else float(r['answer']['value']) for r in raw]
    import numpy as np
    y=np.asarray(targets);p=np.asarray(prediction);error=p-y
    nasa=np.expm1(np.where(error>0,error/10,-error/13))
    np.testing.assert_allclose(nasa.sum(),c['phase2_20261126']['overall']['nasa_reference_sum'])
    tail={'nasa_overestimate_sum':float(nasa[error>0].sum()),'nasa_underestimate_sum':float(nasa[error<=0].sum()),
          'rows':len(y),'top20_nasa_fraction':float(np.sort(nasa)[-20:].sum()/nasa.sum()),
          'top_errors':[{'id':raw[i]['id'],'meta':raw[i]['meta'],'target':float(y[i]),'prediction':float(p[i]),
                         'error':float(error[i]),'nasa':float(nasa[i])} for i in np.argsort(nasa)[-20:][::-1]]}
    observed_cpu=0.;seen_audits=set()
    for study in studies:
        for path in study.glob('*/result.json'):
            d=read(path)
            if 'resources' in d:observed_cpu+=d['resources'].get('cpu_seconds',0.)
            else:
                for row in d.get('rounds',[]):
                    identity=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
                    if identity not in seen_audits:
                        seen_audits.add(identity);observed_cpu+=row.get('resources',{}).get('cpu_seconds',0.)
    audit={'created_utc':datetime.now(UTC).isoformat(),'status':'verified_ready_for_platform_trial' if not pending else 'cloud_audit_pending',
           'panels':{t:{'path':str(p),'sha256':digest(p)} for t,p in panel_files.items()},'cloud_records':cloud,
           'verified_runs':len(cloud)-len(pending),'pending_runs':len(pending),'checked_scalar_points':checked,
           'parity_study':str(parity),'resources':costs,'C_saved_prediction_tail_analysis':tail,
           'official_score_improvement_claimed':False,'new_platform_evaluation':False,'new_sampler_training_this_round':False,
           'prior_sampler_training_record':config['sampler_training_record'],
           'accounted_experiment_cpu_seconds':observed_cpu,
           'resource_coverage':'recorded process or SDK training CPU only; resumed audits deduplicated; unknown failing-round, setup, Docker/host, cloud and test overhead excluded'}
    write_json(release/'阶段优化完整核验.json',audit)
    lines=['# DriftGuard 阶段优化核验报告 · 2026-11-26','',
     '本轮采用 A 增益扰动校准与 B 失效风险修正，保留上一轮 C 策略。工业模型均在 CPU 上训练，Sampler 固定为上一轮实际微调并持久化的权重。原 11 月 24 日提交和上一轮独立提交包均保留。','',
     '用户截图对应 11 月 24 日企业赛版：客观分 15.244628/35，平均性能提升 6.203344/15，最差阶段 0.311125/5，恢复 3.730159/5，稳定性 5/5；资源分尚未计算。现有资料未给出完整计分公式，因此本报告不预测新平台总分。','',
     '## 同一固定公开面板的四方比较','',
     'A 1,244 行、B 1,679 行、C 23,049 行，保留赛事原训练/验证划分；以下模型来自 Linux CPU 十轮回放。公开验证用于候选准入，未用于拟合。训练侧留出、固定公开验证、平台当轮公开验证、历史隐藏试运行和正式评测分别看待，本轮没有新平台或隐藏成绩。','',
     table(['对象','A Macro-F1','A 准确率','B RMSE / MAE 分钟','C RMSE / MAE 循环','C NASA 总分'],[
         [label,fmt(a[role]['overall']['macro_f1']),fmt(100*a[role]['overall']['accuracy'],4)+'%',
          fmt(b[role]['overall']['rmse'])+' / '+fmt(b[role]['overall']['mae']),
          fmt(c[role]['overall']['rmse'])+' / '+fmt(c[role]['overall']['mae']),fmt(c[role]['overall']['nasa_reference_sum'],2)]
         for role,label in [('official_start','官方随包起始检查点'),('evaluated_20261124','11 月 24 日企业赛'),('phase1_20261126','上一轮 11 月 26 日'),('phase2_20261126','本轮阶段优化')]]),'',
     '历史隐藏试运行参考：A F1 0.910995、准确率 91.7315%；B RMSE/MAE 566.861517/400.604021；C 54.135315/38.819063、NASA 约 240.69 亿。这些数值不能直接与上述固定公开面板作增益比较。','',
     '## A：减少甲苯误报，同时记录六类的取舍','',
     table(['类别','样本数','旧精确率 → 新精确率','旧召回率 → 新召回率','旧 F1 → 新 F1'],[
       [name,a['phase2_20261126']['classes'][name]['support'],
        fmt(a['phase1_20261126']['classes'][name]['precision'],4)+' → '+fmt(a['phase2_20261126']['classes'][name]['precision'],4),
        fmt(a['phase1_20261126']['classes'][name]['recall'],4)+' → '+fmt(a['phase2_20261126']['classes'][name]['recall'],4),
        fmt(a['phase1_20261126']['classes'][name]['f1'],4)+' → '+fmt(a['phase2_20261126']['classes'][name]['f1'],4)]
       for name in ('Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene')]),'',
     '采用参数：6 个虚拟批次，逐特征增益 exp(N(0,0.04))，原始 MLP 与气体读出头按 0.15/0.85 混合，甲苯 logit 惩罚 1，种子 42；仅派生授权训练样本，无新增人工标注。保留原 MLP、归一化器和 Adam 状态。甲苯 5 个真阳性均保留，误报 10→7；乙醇召回率略降，乙醛召回率提升，不能把总体 F1 改善描述为每类都改善。','',
     '采用门槛先登记再运行：训练侧按类分层并依来源顺序做 3 折；干净数据准确率容许下降不超过 1 个百分点、Macro-F1 不超过 1.5 个百分点；独立固定增益压力留出 F1 与最差来源块不退化。公开 F1 必须提升、准确率不降、甲苯精确率和来源块下限不退化。训练数据只有一个原始批次，此留出不能证明跨设备泛化；甲苯公开样本仅 5 个。','',
     f"训练干净留出 F1 {fmt(cva['clean']['reference']['overall']['macro_f1'])}→{fmt(cva['clean']['gain04-tol1']['overall']['macro_f1'])}；该小幅下降在预登记非劣门槛内。增益压力 F1 {fmt(cva['gain_shift']['reference']['overall']['macro_f1'])}→{fmt(cva['gain_shift']['gain04-tol1']['overall']['macro_f1'])}。更激进的惩罚 2 虽在公开面板达到 F1 0.945087，但训练留出门槛失败，未采用。",'',
     '## B：近失效风险改善，最差设备仍是主要缺口','',
     table(['数据面板','指标','旧 → 新'],[
      ['固定公开，真实 RUL<100，242 行',key,fmt(b['phase1_20261126']['near_failure'][key])+' → '+fmt(b['phase2_20261126']['near_failure'][key])]
       for key in ('rmse','mae','overestimate_p95')]+[
      ['9 轴承训练侧留出，真实 RUL<100，900 行',key,fmt(cvb['clean']['reference']['near_failure'][key])+' → '+fmt(cvb['clean']['safety-75']['near_failure'][key])]
       for key in ('rmse','mae','overestimate_p95')]),'',
     '先用每折全新训练的父模型做逐轴承留出，避免全训练集父模型泄漏被留设备标签。安全头用输入特征预测真实 RUL<100 的概率，160 棵小树，阈值 0.75、修正强度 0.75；推理不读取设备 ID 或真实 RUL。只有高置信度时向下修正预测，保留原工业模型状态。采用要求：整体 RMSE 改善，MAE、近失效 RMSE/P95、最差轴承均不变坏，并通过训练留出与公开两个门槛。','',
     table(['留出轴承','样本数','旧 RMSE','新 RMSE'],[
      [name,before['rows'],fmt(before['rmse']),fmt(cvb['clean']['safety-75']['device']['bearings'][name]['rmse'])]
      for name,before in cvb['clean']['reference']['device']['bearings'].items()]),'',
     f"留出轴承等权平均 RMSE {fmt(cvb['clean']['reference']['device']['bearing_mean_rmse'])}→{fmt(cvb['clean']['safety-75']['device']['bearing_mean_rmse'])}；最差轴承 {fmt(cvb['clean']['reference']['device']['bearing_worst_rmse'])}→{fmt(cvb['clean']['safety-75']['device']['bearing_worst_rmse'])}，几乎未改善。真实 RUL≥1000 的留出样本 RMSE {fmt(cvb['clean']['reference']['device']['rul_ranges_minutes']['1000-inf']['rmse'])}→{fmt(cvb['clean']['safety-75']['device']['rul_ranges_minutes']['1000-inf']['rmse'])}，有所恶化；这是已知取舍，并非所有寿命段同时变好。",'',
     '## C：保留已确认工件，给出退回证据和长尾定位','',
     '尝试了有界残差、软非对称损失、提前部署、扣除冻结树头后续训、联合刷新和独立搜索状态。公开 RMSE 达到约 49.014 的非线性方案，在未见发动机的训练留出中 NASA 退化；提前部署方案改善前期回合，但最终误差或工况/风险门槛失败。均保留拒绝记录，本轮提交关闭这些试验开关。','',
     table(['真实 RUL 区间','样本数','RMSE','MAE','偏差','高估 P95','NASA 总分'],[
      [name,v['rows'],fmt(v['rmse']),fmt(v['mae']),fmt(v['signed_bias']),fmt(v['overestimate_p95']),fmt(v['nasa_reference_sum'],2)]
      for name,v in c['phase2_20261126']['lifetime'].items()]),'',
     table(['输入工况分组','样本数','RMSE','MAE','高估 P95','NASA 总分'],[
      [name,v['rows'],fmt(v['rmse']),fmt(v['mae']),fmt(v['overestimate_p95']),fmt(v['nasa_reference_sum'],2)]
      for name,v in c['phase2_20261126']['conditions'].items()]),'',
     f"从本次已保存的 Linux 预测逐样本分解，NASA 高估贡献 {fmt(tail['nasa_overestimate_sum'],2)}，低估贡献 {fmt(tail['nasa_underestimate_sum'],2)}；最大的 20 个样本占 NASA 总分 {tail['top20_nasa_fraction']*100:.2f}%。具体样本与分组保存在完整核验 JSON。NASA 对高估惩罚较重，但实际总分也受大幅低估影响，后续需同时诊断正、负长尾。",'',
     '## 阶段下限、稳定性和恢复','',
     table(['本地阶段代理（非平台阶段）','上一轮最差值','本轮最差值'],[
      ['A 四个来源顺序块 Macro-F1',fmt(a['phase1_20261126']['stage_summary']['worst_main']),fmt(a['phase2_20261126']['stage_summary']['worst_main'])],
      ['B 三个公开轴承 RMSE',fmt(b['phase1_20261126']['stage_summary']['worst_main']),fmt(b['phase2_20261126']['stage_summary']['worst_main'])],
      ['C 四个来源子集 RMSE',fmt(c['phase1_20261126']['stage_summary']['worst_main']),fmt(c['phase2_20261126']['stage_summary']['worst_main'])]]),'',
     '这些代理只显示 A/C 下限持平、B 小幅改善，不能证明平台最差阶段分数已提高。A 来源块中可能缺类，按六类等权计算 F1 会低，不能把块内缺失类当作漏识别；原始块样本量和混淆矩阵保留在配对结果。','',
     '完整代码回归 169 项通过，包含中断发布状态回归；只读、断网 Linux 全量预测 25,972 行全部匹配，最大误差在核验 JSON/对应 SwanLab 中。C 主机在第 10 轮读回时缺依赖而中断，保留已确认第 9 轮的模型和 SDK 哈希状态；修复依赖后仅重新执行第 10 轮，最终预测与上一轮 C 完全一致。另记录了 A 初始迁移门槛误拦截、B 首轮主机依赖失败及 C 网络初始化取消。没有把初始化失败当作训练完成，也没有把失败成本填成 0。','',
     '## 固定 Sampler 和资源','',
     f"Sampler：`{config['sampler_checkpoint_path']}`。A/B/C 新工业模型实测使用相同持久化权重、temperature=0、seed=42，共 30 次真实采样；工业模型效果改善不归因于改换选模器。",'',
     table(['任务','完成轮数 / 新采用轮次','训练 CPU 秒','回合墙钟秒','输入 / 输出 Token','结构合规 / 门槛一致'],[
      [t,f"{costs[t]['phase2']['rounds']} / {costs[t]['phase2']['selected_rounds']}",fmt(costs[t]['phase2']['training_cpu_seconds'],3),
       fmt(costs[t]['phase2']['round_wall_seconds'],3),str(costs[t]['phase2']['input_tokens'])+' / '+str(costs[t]['phase2']['output_tokens']),
       str(costs[t]['phase2']['schema_valid'])+'/10 / '+str(costs[t]['phase2']['gate_agreement'])+'/10'] for t in 'ABC']),'',
     table(['任务','上一轮 Token 总数 → 本轮','上一轮回合墙钟秒 → 本轮'],[
      [t,str(costs[t]['phase1']['input_tokens']+costs[t]['phase1']['output_tokens'])+' → '+str(costs[t]['phase2']['input_tokens']+costs[t]['phase2']['output_tokens']),
       fmt(costs[t]['phase1']['round_wall_seconds'],3)+' → '+fmt(costs[t]['phase2']['round_wall_seconds'],3)] for t in 'ABC']),'',
     f'本轮已记录实验 CPU 合计 {observed_cpu:.3f} 秒（包含未采用对照，恢复时复制的旧回合去重）。这只覆盖有记录的进程/SDK 训练 CPU，失败回合未知消耗、Docker/主机、测试与补传开销未完整纳入，不能当作端到端总成本。','',
     '上述资源为实测，包含并行负载与服务响应的影响，墙钟不含分词器/客户端启动及 SwanLab 补传时间，不能当作严格的速度基准；原始逐轮 CPU、墙钟、Token 与采用理由均保留。新增人工标注 0。资源效率计分未启用，因此继续记录而不据此虚构资源得分。','',
     '本轮没有再次微调 Sampler。上一轮已实际执行 PyTRiO 6 步微调，训练权重与采样权重均已持久化，训练/原新 Sampler 留出比较记录见配置和已有链接。上一轮原/新 Sampler 决策与结构合规均为 100%，但留出 NLL 从 0.004174 升到 0.027491；不能声称决策准确率提升。本轮 30 次采样是工业候选决策回放，不是新 SFT。','',
     f"[上一轮实际 PyTRiO 训练]({config['sampler_training_swanlab']}) · [上一轮 Sampler 对照]({config['sampler_comparison_swanlab']})",'',
     '## 改动文件与复现命令','',
     '采用路径主要改动 `src/zhixun/stage_calibration.py`、`src/zhixun/contest_next_runtime.py`；未采用对照保存在 `phase2_models.py`、`c_shadow.py`、`c_model.py`、`c_round_model.py` 和对应测试。脚本涵盖冷启动留出、校准对照、十轮 SDK 回放、失败记录保存、四方配对和独立打包。实际代码版本逐实验登记，最终源码包内 SHA256 清单逐文件校验。','',
     '以下均在开发工程目录用 `.venv\\Scripts\\python.exe` 运行；必要环境为 `PYTHONPATH=src;.research-deps`，CPU 线程固定。完整参数与数据哈希见各 registration.json。','',
     '```powershell',
     '$env:PYTHONPATH="src;.research-deps"',
     '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_phase2_models.py A # B、C 同样分别运行',
     '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_stage_calibration.py B',
     '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_stage_calibration.py A --focus-toluene --parent artifacts\\a-study-stage-calibration-20261126T103549\\A-gain04-tol05\\checkpoint.npz',
     '# 按 configs/enterprise_stage_floor_20261126.json 设置显式开关后：',
     '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_next_sdk.py A --rounds 10 --image-tag driftguard-stage-floor:20261126 # B、C 同理',
     '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_stage_release_panel.py A --config configs\\enterprise_stage_floor_20261126.json # B、C 同理',
     '& .venv\\Scripts\\python.exe -B -X utf8 -m unittest discover -s tests -v',
     '```','',
     '真实 Sampler 的精确十轮命令增加 `--sampler-run artifacts/tri-c-20261125T142607-ed1089/run.json --tokenizer` 与本地 Qwen 分词器目录，不使用 `--image-tag`；Windows 训练轨迹和 Linux 分开报告。恢复命令使用 `--resume artifacts/c-study-sdk-20261126T121715-9184/C-docker-fixture`。镜像重新打包使用 `prepare_takeover_release.py` 的新目录、`--tag` 与 `--config` 参数。','',
     '## SwanLab 完整目录与提交工件','',
     f"本轮 {len(cloud)} 条实际实验记录，已读回核实 {len(cloud)-len(pending)} 条、{checked} 个标量点；待核实 {len(pending)} 条。每条包含代码/数据摘要、参数与种子、指标、资源和采用或退回原因。失败的未完成回合资源若无法恢复则明确标为未知。网络超时时保留原生日志与同一运行 ID；本轮用 DNS 已验证的备用节点补传，保留 TLS 验证。",'',
     table(['实验 / 对照','本地状态','SwanLab 核验与链接'],[
      [x['study']+'/'+x['arm'],x['experiment_status'],
       ('[已核实]('+x['receipt']['cloud_url']+')') if x['receipt'].get('cloud_record_verified') else '待核实（原日志保留）'] for x in cloud]),'',
     link(release/'driftguard-takeover-linux-amd64.tar','独立 Linux 镜像 TAR')+' · '+link(release/'项目源代码_本轮独立版.zip','带逐文件哈希源码 ZIP')+' · '+link(release/'Sampler与模型配置.json','Sampler / 模型配置')+' · '+link(release/'阶段优化完整核验.json','完整机器可读核验'),'',
     '当前包用于下一次平台试运行。平均提升与最差阶段分能否提高，必须由新平台当轮公开验证及后续隐藏/正式评测确认；最差轴承、C 长寿命段与 A 小样本甲苯仍是后续重点。','']
    report='\n'.join(lines)
    (release/'阶段优化报告_20261126.md').write_text(report,encoding='utf-8')
    (ROOT.parent/'DriftGuard_阶段优化结果_20261126.md').write_text(report,encoding='utf-8')
    # Host-only reporting/publication fixes can advance after the image was built.
    # Verify every deployed source byte is still identical to its build context.
    context=release/'构建上下文'
    for path in (context/'src').rglob('*'):
        if path.is_file():assert digest(path)==digest(ROOT/'src'/path.relative_to(context/'src'))
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    sources={name:(ROOT/name).read_bytes() for name in tracked if name and name!='SOURCE_SHA256.json'}
    sources['provenance/EVALUATED_SOURCE_SHA256.json']=(ROOT/'SOURCE_SHA256.json').read_bytes()
    for name in ('harness.py','contest_submission.py','Dockerfile'):sources[name]=(context/name).read_bytes()
    hashes={name:hashlib.sha256(value).hexdigest() for name,value in sources.items()}
    sources['SOURCE_SHA256.json']=(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    source_zip=release/'项目源代码_本轮独立版.zip'
    with zipfile.ZipFile(source_zip,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,payload in sorted(sources.items()):archive.writestr(name,payload)
    with zipfile.ZipFile(source_zip) as archive:
        for name,sha in hashes.items():assert hashlib.sha256(archive.read(name)).hexdigest()==sha
    manifest=read(release/'release_manifest.json')
    manifest.setdefault('image_build_source_commit',manifest['source_commit'])
    manifest.update(source_commit=commit,source_zip_sha256=digest(source_zip),source_files_verified=len(hashes),
                    image_runtime_source_unchanged_after_host_only_fixes=True)
    manifest.update(status=audit['status'],cloud_verified_runs=audit['verified_runs'],cloud_pending_runs=len(pending),
                    checked_scalar_points=checked,prediction_parity_rows=25972,
                    prediction_parity_results={t:{'folder':str(parity/t),'sha256':digest(parity/t/'result.json')} for t in 'ABC'},
                    full_regression_log_sha256=digest(ROOT/'artifacts/phase2-full-regression-final.log'))
    write_json(release/'release_manifest.json',manifest)
    print('REPORT',release/'阶段优化报告_20261126.md',audit['status'],len(cloud),checked,flush=True)

if __name__=='__main__':main()
