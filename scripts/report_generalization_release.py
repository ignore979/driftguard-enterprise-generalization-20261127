"""Build an evidence-only report and source archive for the generalization/PyTRiO release."""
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
from sync_phase3_journals import folders
import numpy as np

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def latest(pattern):return sorted((ROOT/'artifacts').glob(pattern))[-1]
def fmt(x,n=6):return '未知' if x is None else f'{x:.{n}f}'
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
def link(path,label=None):return f'[{label or Path(path).name}]({Path(path).as_posix()})'
def relative(old,new):return 100*(1-new/old)

def trajectory(path):
    d=read(path);rs=d['rounds'];values=[r['after']['rmse'] if r['select']=='candidate' else r['before']['rmse'] for r in rs]
    return {'path':str(path),'mean_rmse':float(np.mean(values)),'worst_rmse':max(values),'selected_rmse':values,
            'cpu_seconds':sum(r.get('resources',{}).get('cpu_seconds',0) for r in rs),
            'round_wall_seconds':sum(r['elapsed_seconds'] for r in rs),'adopted_rounds':d['selected_rounds'],
            'proposal_cache_hits':sum(r['method'].get('complete_generalization_candidate',{}).get('cache_hit',False) for r in rs)}

def main():
    out=ROOT.parent/'新提交材料_泛化与PyTRiO_20261126';config=read(ROOT/'configs/enterprise_generalization_20261126.json')
    panel_paths={t:latest(f'{t.lower()}-study-generalization-panel-*/{t}-final-public-paired/result.json') for t in 'ABC'}
    panels={t:read(p) for t,p in panel_paths.items()};assert all(d['adoption']['pass'] for d in panels.values())
    metrics={t:d['metrics'] for t,d in panels.items()};a,b,c=(metrics[t] for t in 'ABC')
    sft1=read(ROOT/'artifacts/tri-c-20261126T135727-a8fe3f/run.json')
    sft2=read(ROOT/'artifacts/tri-c-20261126T150227-e3ac9f/run.json')
    comparison=read(ROOT/config['sampler_abc_comparison']);assert comparison['adoption']=='trained' and comparison['abc_gate']
    parity_path=latest('c-study-image-20261126T145331-*')
    parity={t:read(parity_path/t/'result.json') for t in 'ABC'};assert all(d['status']=='passed' for d in parity.values())
    assert sum(d['publish_metrics'][0]['metrics']['parity/rows'] for d in parity.values())==25972
    cloud=[]
    for folder in folders():
        receipt=folder/'swanlab_publication.json';r=read(receipt) if receipt.exists() else {}
        if receipt.exists():assert digest(folder/'history.jsonl')==r['history_sha256']
        source=next((folder/n for n in ('result.json','run.json','execution.json') if (folder/n).exists()),None)
        d=read(source) if source else {}
        cloud.append({'folder':str(folder),'name':folder.name,'study':folder.parent.name,
                      'experiment_status':d.get('status'),'receipt':r})
    pending=[r for r in cloud if not r['receipt'].get('cloud_record_verified')]
    scalar_count=sum(r['receipt'].get('checked_scalar_points',0) for r in cloud if r['receipt'].get('cloud_record_verified'))
    before=trajectory(ROOT/'artifacts/c-study-sdk-20261125T142027-ecb2/C-docker-fixture/result.json')
    strict=trajectory(ROOT/'artifacts/c-study-sdk-20261126T143823-27f9/C-docker-fixture/result.json')
    after=trajectory(ROOT/'artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture/result.json')
    confirmation=read(ROOT/'artifacts/c-study-trust-readout-20261126T141140/C-trust-confirmation/result.json')
    selection=read(ROOT/'artifacts/c-study-trust-readout-20261126T141140/C-trust-train-CV/result.json')
    recipe='share-0.5-up-250'
    real={t:read(ROOT/path/'result.json') for t,path in config['verified_real_ABC_runs'].items()}
    old_real={'A':'artifacts/a-study-sdk-20261126T143817-88bd/A-sampler/result.json',
              'B':'artifacts/b-study-sdk-20261126T143817-31b9/B-sampler/result.json',
              'C':'artifacts/c-study-sdk-20261126T144717-5ead/C-sampler/result.json'}
    costs={}
    for t,d in real.items():
        prior=read(ROOT/old_real[t]);assert d['selected_rounds']==prior['selected_rounds']
        assert d['validation']==prior['validation']
        rs=d['rounds'];assert len(rs)==10 and all(r['sampler_call']['status']=='completed' for r in rs)
        costs[t]={'rounds':10,'selected_rounds':d['selected_rounds'],
                  'cpu_seconds':sum(r['resources']['cpu_seconds'] for r in rs),'wall_seconds':sum(r['elapsed_seconds'] for r in rs),
                  'input_tokens':sum(r['sampler_call']['input_tokens'] for r in rs),
                  'output_tokens':sum(r['sampler_call']['output_tokens'] for r in rs)}
    recovery=read(ROOT/config['recovery_record']);interrupted=read(ROOT/config['injected_timeout_record'])
    assert recovery['publish_configuration']['resumed_at_round']==2
    assert interrupted['rounds'][-1]['sampler_call']['status']=='timeout_retained_parent'
    assert recovery['checkpoint_sha256']==interrupted['checkpoint_sha256']
    assert recovery['validation']==interrupted['validation']
    predictions=np.load(panel_paths['C'].parent/'predictions.npz');y=predictions['y'];p=predictions['generalization'];error=p-y
    nasa=np.expm1(np.where(error>0,error/10,-error/13));np.testing.assert_allclose(nasa.sum(),c['generalization']['overall']['nasa_reference_sum'])
    rows=[json.loads(s) for s in (ROOT/'data/C/validation.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    tail={'positive_error_nasa':float(nasa[error>0].sum()),'negative_error_nasa':float(nasa[error<=0].sum()),
          'top20_fraction':float(np.sort(nasa)[-20:].sum()/nasa.sum()),
          'largest':[{'id':rows[i]['id'],'metadata':rows[i]['meta'],'target':float(y[i]),'prediction':float(p[i]),
                      'error':float(error[i]),'nasa':float(nasa[i])} for i in np.argsort(nasa)[-20:][::-1]]}
    log=ROOT/'artifacts/phase3-full-regression-final.log';assert 'Ran 175 tests' in log.read_text(encoding='utf-8') and log.read_text(encoding='utf-8').rstrip().endswith('OK')
    audit={'created_utc':datetime.now(UTC).isoformat(),'status':'verified_ready_for_platform_trial' if not pending else 'cloud_audit_pending',
       'panel_results':{t:{'path':str(path),'sha256':digest(path)} for t,path in panel_paths.items()},
       'metrics':metrics,'cloud_records':cloud,'verified_runs':len(cloud)-len(pending),'pending_runs':len(pending),'checked_scalar_points':scalar_count,
       'C_trajectories':{'phase2':before,'strict_parent_risk_ablation':strict,'selected_control_risk':after},
       'C_saved_prediction_tail':tail,'real_new_sampler_resources':costs,'sampler_comparison':comparison,
       'sampler_training_records':[config['initial_nonadopted_sft_record'],config['sampler_training_record']],
       'recovery_checkpoint_and_validation_identical':True,'parity_rows':25972,'regression_tests':175,
       'new_hidden_or_formal_evaluation':False,'official_objective_score_improvement_claimed':False}
    write_json(out/'本轮完整核验.json',audit)
    lines=['# DriftGuard 泛化与 PyTRiO 优化核验 · 2026-11-26','',
      '本轮真正采用 C 工业模型改进，以及第二组实际 PyTRiO 微调产生的精简回复 Sampler。A/B 的新候选未通过完整门槛，保留上一版已确认模型。C 的预测收益来自 CPU 模型；Sampler 改进的是受控选模回复效率，两种收益分开验证。','',
      '## 同口径结果','',
      '赛事原训练/公开验证划分及文件哈希保持不变。以下是本地固定公开验证上的 Linux CPU 工件：A 1,244 行、B 1,679 行、C 23,049 行。训练侧留出、固定公开、平台当轮公开、隐藏试运行和正式评测分开报告。','',
      table(['对象','A Macro-F1 / 准确率','B RMSE / MAE 分钟','C RMSE / MAE 循环','C NASA 总分'],[
        [label,fmt(a[role]['overall']['macro_f1'])+' / '+fmt(a[role]['overall']['accuracy']*100,4)+'%',
         fmt(b[role]['overall']['rmse'])+' / '+fmt(b[role]['overall']['mae']),
         fmt(c[role]['overall']['rmse'])+' / '+fmt(c[role]['overall']['mae']),fmt(c[role]['overall']['nasa_reference_sum'],2)]
        for role,label in [('official','官方随包起点'),('evaluated_20261124','11 月 24 日企业赛'),('phase2','上一轮阶段优化版'),('generalization','本轮泛化版')]]),'',
      table(['C 指标','上一版 → 本轮','相对降低'],[
        [name,fmt(c['phase2'][part][key])+' → '+fmt(c['generalization'][part][key]),fmt(relative(c['phase2'][part][key],c['generalization'][part][key]),2)+'%']
        for name,part,key in [('总体 RMSE','overall','rmse'),('总体 MAE','overall','mae'),('NASA 总分','overall','nasa_reference_sum'),
                              ('真实 RUL<50 RMSE','near','rmse'),('真实 RUL<50 MAE','near','mae'),('真实 RUL<50 高估 P95','near','overestimate_p95'),
                              ('最差来源子集 RMSE','stage_summary','worst_main')]]),'',
      '用户截图对应 11 月 24 日版，客观分 15.244628/35、平均性能提升 6.203344/15、最差阶段 0.311125/5。资源分尚未计算。本地缺少完整平台计分公式，也没有本轮新平台/隐藏/正式结果，因此不估算新总分。历史隐藏 A F1 0.910995、B RMSE 566.861517、C RMSE 54.135315 和 NASA 约 240.69 亿不能与本表直接作增益计算。','',
      '## 平均表现与最差阶段的可复核代理','',
      'C 新策略在第 1 轮就提出较好的完整模型，末轮再组合已验证的原生搜索、原有有界残差与新读出头。表内十轮使用相同固定公开面板；这不是平台真实漂移阶段，也不代表官方阶段得分。','',
      table(['回合','上一版选中 RMSE','严格父风险消融','采用的新策略 RMSE'],[
        [i+1,fmt(before['selected_rmse'][i]),fmt(strict['selected_rmse'][i]),fmt(after['selected_rmse'][i])] for i in range(10)]),'',
      table(['本地 C 回合代理','上一版','本轮','相对降低'],[
        [key,fmt(before[key]),fmt(after[key]),fmt(relative(before[key],after[key]),2)+'%'] for key in ('mean_rmse','worst_rmse')]),'',
      'C 四个来源子集的最小相对 RMSE 改善为 '+fmt(panels['C']['adoption']['minimum_stage_relative_gain']*100,2)+'%；源子集最差值和输入工况最差值均通过门槛。不能据此宣布平台最差阶段弱点已全部解决，A/B 本轮没有新增改善。','',
      '## 工业模型改动与风险取舍','',
      'C 保留接收父模型的 MLP、归一化器、Adam 状态和特征契约；额外训练一个工况归一化残差读出。仅用训练数据估计工况中心/尺度，LightGBM 240 棵、31 叶、学习率 0.05、最小叶样本 100、L2=20、单线程、种子 42。校正占比 0.5；正向校正不能将低于 250 的父预测推到 250 以上，已高于 250 的父预测仍可保留或向下修正。这不是将所有寿命预测截断为 250。','',
      '先在训练设备上用两个按来源分层的发动机留出折筛选，再冻结候选，用另一组发动机作确认。父模型每折只在拟合设备上从头训练，防止官方全训练父权重泄漏留出标签。候选在筛选、确认及固定公开三处均须满足整体/MAE、NASA、近失效、长寿命和最差分组门槛。','',
      table(['训练侧 C 确认面板（与公开不同）','父模型','新候选'],[
        [key,fmt(confirmation['reference']['overall'][key]),fmt(confirmation['metrics'][recipe]['overall'][key])]
        for key in ('rmse','mae','nasa_reference_sum')]),'',
      '严格要求每轮 NASA 不超过上一已采用模型，会让 Linux 第 1 轮的低 NASA 点锁住末轮较好的 RMSE 候选。该严格版本保留为消融，未当作最终结果。新实验先登记了明确取舍：前期仍保护父风险；末轮 NASA 必须不超过同面板原策略对照与起始模型的较严上限，近失效/长寿命同时保护实际父模型及原策略对照，主误差和最差工况保护实际父模型，并仍需宿主回执与 Sampler 同意。','',
      '因此，本轮 Linux NASA 从第 1 轮约 18.11 亿升到末轮约 23.10 亿，换取更好的最终 RMSE；末轮仍低于上一版 30.04 亿。没有把这一跨回合 NASA 上升描述为单调改善。原策略对照由同一训练后的原生前缀、原有有界残差和训练侧风险校准组成，在同一面板重新度量，新读出不参与对照预测。','',
      table(['真实 RUL 区间','样本数','本轮 RMSE','本轮 MAE','偏差','高估 P95','NASA 总分'],[
        [n,v['rows'],fmt(v['rmse']),fmt(v['mae']),fmt(v['signed_bias']),fmt(v['overestimate_p95']),fmt(v['nasa_reference_sum'],2)]
        for n,v in c['generalization']['lifetime'].items()]),'',
      table(['输入工况','样本数','本轮 RMSE','高估 P95','NASA 总分'],[
        [n,v['rows'],fmt(v['rmse']),fmt(v['overestimate_p95']),fmt(v['nasa_reference_sum'],2)] for n,v in c['generalization']['conditions'].items()]),'',
      '真实 RUL<50 有 5,300 行；高估比例 '+fmt(c['phase2']['near']['overestimate_fraction']*100,2)+'%→'+fmt(c['generalization']['near']['overestimate_fraction']*100,2)+'%，虽然 RMSE、MAE、偏差和高估 P95 降低，轻微高估的发生比例上升，不能说每项风险统计都下降。','',
      f"NASA 正误差贡献 {fmt(tail['positive_error_nasa'],2)}，负误差贡献 {fmt(tail['negative_error_nasa'],2)}；最大的 20 个样本占 {tail['top20_fraction']*100:.2f}%。原先最大的单个异常仍需继续处理，样本明细保存在核验 JSON。",'',
      '## A/B 没有被平均指标掩盖的失败','',
      'A 试过全类别密度、分组动态响应、甲苯单类验证、相对密度和双视图一致性验证。部分公开 F1 达到 0.933138，但固定训练漂移留出不通过，因此未采用。A 仍为 F1 0.892679、准确率 96.6238%，甲苯真阳性 5/5、误报 7，支持度过小，不能证明隐藏少数类已稳定。','',
      table(['气体','公开样本数','精确率','召回率','F1'],[
        [n,a['generalization']['classes'][n]['support'],fmt(a['generalization']['classes'][n]['precision'],4),fmt(a['generalization']['classes'][n]['recall'],4),fmt(a['generalization']['classes'][n]['f1'],4)]
        for n in ('Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene')]),'',
      'B 使用九个分别只由其余轴承训练的父模型做逐轴承留出，尝试更强树读出、设备权重、健康寿命先验、正向信任区间与物理邻域读出。部分公开整体 RMSE 降到约 495.77，或更低，但近失效/部分设备退化，未采用。保留的 B 近失效 RMSE 201.913658、MAE 134.653112、高估 P95 562.369585 分钟；最差未见轴承仍未显著改善。完整候选及失败门槛在对应 result.json 和 SwanLab。','',
      '## 两组实际 PyTRiO 微调及采用依据','',
      'PyTRiO 训练 Harness 决策模型，工业 A/B/C 继续在 CPU 上训练。新一轮真实回放只使用授权 C 训练设备，297 台设备用于训练示范池、199 台用于留出示范池，沿用上轮设备隔离边界。实际得到训练 24 条、留出 16 条，包含采用、拒绝、零更新保留案例，均附真实拟合/留出设备、前后指标与门槛证据。','',
      '两组各从上一轮已确认训练状态独立续训，均为 batch=4、2 epochs、Adam 学习率 0.00002、seed=42、各 12 次优化，总计 24 次优化调用；最终选中的模型仅经过第二组的 12 次更新，不是两组串联 24 步。第二组只将理由措辞压缩，提示、动作、证据和设备划分均保持不变，新增人工标注 0。','',
      table(['实际训练','步骤','同一组目标上的留出 NLL 前 → 后','动作 / 结构','留出输出 Token','结论'],[
        ['第一组原理由',sft1['completed_optimizer_steps'],fmt(sft1['evaluation_loss_before'],9)+' → '+fmt(sft1['evaluation_loss_after'],9),'16/16 → 16/16',str(sft1['previous']['output_tokens'])+' → '+str(sft1['trained']['output_tokens']),'未采用：动作未变且 Token 增加'],
        ['第二组精简理由',sft2['completed_optimizer_steps'],fmt(sft2['evaluation_loss_before'],9)+' → '+fmt(sft2['evaluation_loss_after'],9),'16/16 → 16/16',str(sft2['previous']['output_tokens'])+' → '+str(sft2['trained']['output_tokens']),'采用：随后通过 ABC 对照与实际闭环']]),'',
      '两组的目标答案措辞不同，NLL 数值只能在各自同一组目标的前后比较，不能直接横比判优。留出动作正确是与有验证证据的门槛选择一致，不是预测隐藏最优模型的准确率。','',
      table(['同一批 30 条 A/B/C 决策证据','原 Sampler','新 Sampler'],[
        ['决策一致率','30/30','30/30'],['结构合规率','30/30','30/30'],
        ['输入 Token',comparison['resources']['previous_input_tokens'],comparison['resources']['trained_input_tokens']],
        ['输出 Token',comparison['resources']['previous_output_tokens'],comparison['resources']['trained_output_tokens']],
        ['有效采用结果变化','—',comparison['changed_effective_artifact_decisions']]]),'',
      '输出 Token 减少 '+fmt(relative(comparison['resources']['previous_output_tokens'],comparison['resources']['trained_output_tokens']),2)+'%；计入相同输入后，总 Token 减少 '+fmt(relative(comparison['resources']['previous_input_tokens']+comparison['resources']['previous_output_tokens'],comparison['resources']['trained_input_tokens']+comparison['resources']['trained_output_tokens']),2)+'%。没有宣称决策准确率或工业采用质量因此提高。另用新权重实际完成 A/B/C 各十轮闭环，采用轮次和 Windows 预测指标与固定原 Sampler 完全一致；C 的 Windows 47.728332 与 Linux 47.774415 分别报告。','',
      '采用的持久化权重：`'+config['sampler_checkpoint_path']+'`；训练状态：`'+config['train_checkpoint_path']+'`。','',
      '[实际采用的 PyTRiO 训练]('+config['sampler_training_swanlab']+') · [原/新 ABC 对照]('+config['sampler_comparison_swanlab']+')','',
      '## 资源、状态和完整性','',
      table(['Linux C 十轮实测','上一版','本轮'],[
        ['CPU 秒',fmt(before['cpu_seconds'],3),fmt(after['cpu_seconds'],3)],['累计回合墙钟秒',fmt(before['round_wall_seconds'],3),fmt(after['round_wall_seconds'],3)],
        ['复用未选择提案次数','—',after['proposal_cache_hits']]]),'',
      'C 读出增加计算成本；五次缓存命中避免重复拟合同一原生前缀上的树头，每次仍重新在当轮面板验证并经过宿主/Sampler。CPU 和墙钟实测受并行负载及容器启动影响，不能将不同日期的用时视作严格速度基准。资源得分仍未启用，不据此虚构得分；训练/推理 Token、CPU/墙钟及无法从 SDK 取得的远端 GPU 用时分别记录。','',
      table(['使用新 Sampler 的真实闭环','轮数 / 采用轮次','CPU 秒','累计回合墙钟秒','输入 / 输出 Token'],[
        [t,str(v['rounds'])+' / '+str(v['selected_rounds']),fmt(v['cpu_seconds'],3),fmt(v['wall_seconds'],3),str(v['input_tokens'])+' / '+str(v['output_tokens'])] for t,v in costs.items()]),'',
      '完成 175 项回归；只读、断网 Linux 全量 25,972 条预测一致性检查通过。提案缓存绑定原生检查点、训练数据、面板和源码哈希；缓存损坏会重建，宿主确认的状态被修改时恢复会拒绝。模拟第二轮 Sampler 超时后保留第一轮确认模型，恢复只重跑第二轮，选中检查点哈希及验证指标完全一致。模拟超时不是未发生的线上超时。原 11 月 24 日、上一轮和阶段优化提交镜像均单独保存。','',
      '## 修改与复现','',
      '采用的工业路径：`generalization_readout.py`、`c_generalization_runtime.py`、`c_shadow.py`、`contest_next_runtime.py`；训练、留出与发布入口：`run_generalization_study.py`、`run_c_guarded_readout.py`、`run_generalization_panel.py`、`run_next_sdk.py`、`run_c_pytrio.py`、`compact_policy_corpus.py`。未采用的气体与轴承研究模块、原始实验配置和回归测试一并保留。','',
      '所有运行都在开发工程中使用 `.venv/Scripts/python.exe`，数据仍为原授权 data/A、data/B、data/C。完整可执行入口见 `02_复现命令.ps1`；每次重跑创建独立时间戳目录，不覆盖旧实验。','',
      '```powershell',
      '$env:PYTHONPATH="src;.research-deps"',
      '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_generalization_study.py C',
      '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_c_guarded_readout.py',
      '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_c_pytrio.py artifacts\\c-policy-compact-20261126T145910 artifacts\\tri-c-20261125T142607-ed1089\\run.json <本地Qwen分词器目录> --epochs 2 --learning-rate 0.00002',
      '# 按 configs/enterprise_generalization_20261126.json 设置进程环境后：',
      '& .venv\\Scripts\\python.exe -B -X utf8 scripts\\run_bound_network.py auto scripts\\run_next_sdk.py C --rounds 10 --image-tag driftguard-generalization-control:20261126',
      '& .venv\\Scripts\\python.exe -B -X utf8 -m unittest discover -s tests -v','```','',
      '## SwanLab 与独立提交包','',
      f'本轮实际记录 {len(cloud)} 条，已读回核实 {len(cloud)-len(pending)} 条、{scalar_count} 个标量点，待核实 {len(pending)} 条。包含基线、留出、未采用候选、TypeError 中断及模拟超时/恢复。每条保留原配置、数据/代码摘要、参数/种子、指标、资源与采用理由；补传始终复用原生日志和同一运行 ID。','',
      table(['实验 / 对照','本地状态','云端'],[
        [x['study']+'/'+x['name'],x['experiment_status'],'[已核实]('+x['receipt']['cloud_url']+')' if x['receipt'].get('cloud_record_verified') else '待核实'] for x in cloud]),'',
      link(out/'DriftGuard_企业赛_20261127_linux-amd64.tar','独立镜像 TAR')+' · '+link(out/'项目源代码_本轮独立版.zip','源码 ZIP')+' · '+link(out/'Sampler与模型配置.json','实际采用配置')+' · '+link(out/'本轮完整核验.json','机器可读证据'),'',
      '仍待解决：A 单批次训练和甲苯小样本、B 最差未见轴承、C 仍有少数极端高估和长寿命低估；本轮没有新的平台、隐藏或正式评测。当前改善已经过同口径核实，但不能用本地代理指标替代平台评分。','']
    report='\n'.join(lines);(out/'泛化与PyTRiO优化报告_20261126.md').write_text(report,encoding='utf-8')
    (ROOT.parent/'DriftGuard_泛化与PyTRiO优化结果_20261126.md').write_text(report,encoding='utf-8')
    # Verify the exact deployed source snapshot; extra rejected-research sources may exist only in the project ZIP.
    context=out/'构建上下文';deployed={p.relative_to(context).as_posix():digest(p) for p in (context/'src').rglob('*') if p.is_file()}
    for name,sha in deployed.items():assert digest(ROOT/name)==sha
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=ROOT,check=True)
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    sources={n:(ROOT/n).read_bytes() for n in tracked if n and n!='SOURCE_SHA256.json'}
    sources['provenance/EVALUATED_SOURCE_SHA256.json']=(ROOT/'SOURCE_SHA256.json').read_bytes()
    for n in ('harness.py','contest_submission.py'):sources[n]=(context/n).read_bytes()
    sources['Dockerfile.evaluated']=(context/'Dockerfile').read_bytes()
    hashes={n:hashlib.sha256(v).hexdigest() for n,v in sources.items()}
    sources['SOURCE_SHA256.json']=(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    source_zip=out/'项目源代码_本轮独立版.zip'
    with zipfile.ZipFile(source_zip,'w',zipfile.ZIP_DEFLATED) as z:
        for n,v in sorted(sources.items()):z.writestr(n,v)
    with zipfile.ZipFile(source_zip) as z:
        for n,sha in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha
    manifest=read(out/'release_manifest.json');manifest.setdefault('image_build_source_commit',manifest['source_commit'])
    manifest.update(status=audit['status'],source_commit=commit,source_zip_sha256=digest(source_zip),source_files_verified=len(hashes),
        deployed_source_matches_project=True,extra_project_research_sources=sorted(n for n in sources if n.startswith('src/') and n not in deployed),
        selected_sampler=config['sampler_checkpoint_path'],sampler_training_record=config['sampler_training_record'],
        cloud_verified_runs=audit['verified_runs'],cloud_pending_runs=len(pending),checked_scalar_points=scalar_count,
        regression_tests=175,regression_log_sha256=digest(log),prediction_parity_rows=25972,
        prediction_parity_study=str(parity_path),new_hidden_or_formal_results=False)
    write_json(out/'release_manifest.json',manifest)
    print('REPORT',out,audit['status'],len(cloud),scalar_count,flush=True)

if __name__=='__main__':main()
