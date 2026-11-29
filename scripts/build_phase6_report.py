"""Export verified research evidence without replacing submitted artifacts."""
from pathlib import Path
import json,hashlib,subprocess,re
ROOT=Path.cwd()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    index=read(ROOT/'artifacts/phase6-swanlab-index.json')
    if len(index)<52 or not all(v['verified'] for v in index.values()):raise ValueError('All phase6 experiment readbacks must finish before export')
    tests=(ROOT/'artifacts/phase6-full-regression-isolated.log').read_text(encoding='utf-8')
    if not re.search(r'Ran 215 tests in .*\n\s*\nOK\s*$',tests):raise ValueError('Final isolated source regression did not pass')
    panel=read(ROOT/read(ROOT/'artifacts/phase6-paired-audit-pointer.json')['study']/'paired_results.json')
    sft=read(ROOT/'artifacts/tri-c-20261128T143647-817ac3/run.json');abc=read(ROOT/'artifacts/tri-c-abc-compare-20261128T145712/run.json')
    memory=read(ROOT/'artifacts/a-study-replay-memory-20261129T012058/A-memory-streaming-training-only/result.json')
    records=[]
    for name in sorted(index):
        p=ROOT/name;receipt=read(p/'swanlab_publication.json');identity=next((p/f for f in ('result.json','run.json','execution.json') if (p/f).exists()),None);d=read(identity) if identity else {}
        records.append({'path':name,'name':p.name,'status':d.get('status'),'cloud_url':receipt['cloud_url'],'cloud_record_verified':receipt['cloud_record_verified'],'verified_cloud_state':receipt['verified_cloud_state'],'checked_scalar_points':receipt['checked_scalar_points'],'resources':d.get('resources',{}),'identity_file':str(identity.relative_to(ROOT)) if identity else '', 'identity_sha256':sha(identity) if identity else ''})
    cpu=sum(r['resources'].get('cpu_seconds',r['resources'].get('local_cpu_seconds',0.)) for r in records)
    out=ROOT.parent/'持续优化实验记录_第六轮_20261129';out.mkdir(exist_ok=True)
    result={'status':'research_round_completed_no_production_replacement','date':'2026-11-29','project_source_branch':'phase6-training-20261128','scope':'same_fixed_authorized_public_panel; repeated training-side development holdouts; no new platform evaluation',
      'paired':panel,'industrial_selection':'confirmed_parent_for_A_B_C','sampler_training':sft,'sampler_ABC_same_cases':abc,
      'A_memory_streaming':memory,'source_module_map':read(ROOT/'artifacts/phase6-experimental-module-map.json'),'regression_tests':{'count':215,'pass':True,'log_sha256':sha(ROOT/'artifacts/phase6-full-regression-isolated.log')},
      'swanlab':{'runs':len(records),'all_readback_verified':True,'checked_scalar_points':sum(r['checked_scalar_points'] for r in records),'records':records},
      'resource_scope':{'sum_recorded_local_process_cpu_seconds':cpu,'remote_PyTRiO_compute_seconds':None,'new_annotation_rows':0,'new_platform_runs':0,'new_formal_evaluations':0,'warm_benchmark':'Windows single process, 128-row batch; 7 alternating blocks x128 calls; coarse process-time resolution; not platform total CPU'},
      'remaining':['A single real training batch; source/gain/stream proxies cannot establish future real-batch accuracy','B best interval candidate fails held-bearing and long-life gates and costs about5.8x warm prediction CPU','C deployed-loss/condition-mixture means improve but independent-device NASA and long-life gates fail','Sampler action/schema/token metrics are tied; lower heldout loss does not show industrial improvement','New research candidates have not been integrated into a new tested contest image; existing TARs are retained']}
    (out/'配对指标与核验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['DriftGuard 第六轮：实际训练、PyTRiO 微调与风险核验（2026-11-28—29）','',
      '结论：A/C 在固定公开面板有收益，但目前没有同时通过全部训练留出与风险门槛的新工业候选；A/B/C 继续保留已确认版本。新 Sampler 在动作、合规、Token 上与旧版持平，按预设规则保留旧权重。原提交 TAR、正式平台版本均未替换。',
      '所有下列数值均为同一固定授权公开验证面板；不与平台隐藏试运行或正式成绩混用。A 1244 条、B 1679 条、C 23049 条。训练使用原授权 train；公开验证和隐藏标签未参与拟合。原始划分保留。','']
    for task,item in panel.items():
        lines.append(task+' 配对指标（官方随包起点 / 当前确认模型 / 本轮冻结研究候选）')
        for name,metrics in item['metrics'].items():
            values=metrics['overall'];fields=('accuracy','macro_f1') if task=='A' else (('rmse','mae') if task=='B' else ('rmse','mae','nasa_reference_sum'))
            lines.append('  '+name+': '+', '.join(k+'='+format(values[k],'.10g') for k in fields))
        if task=='A':
            a,b=item['metrics']['confirmed'],item['metrics']['tangent_trial'];lines.append('  每类：名称 | 样本数 | 当前Precision/Recall/F1 → 候选Precision/Recall/F1')
            for c,old in a['classes'].items():
                if not isinstance(old,dict) or 'support' not in old:continue
                new=b['classes'][c];lines.append(f"  {c} | {old['support']} | "+'/'.join(format(old[k],'.6f') for k in ('precision','recall','f1'))+' → '+'/'.join(format(new[k],'.6f') for k in ('precision','recall','f1')))
            lines.append('  甲苯公开样本只有5条；其少数误报变化会明显影响等权 Macro-F1。候选仍在外层扰动最差指标退化，未采用。')
        else:
            for name,metrics in item['metrics'].items():
                if name=='official_start':continue
                near=metrics['near_failure' if task=='B' else 'near'];lines.append('  '+name+' 临失效切片: '+json.dumps(near,ensure_ascii=False))
                lines.append('  '+name+' 最差来源/设备阶段主指标: '+str(metrics['stage_summary']['worst_main']))
            lines.append('  B 临失效定义是真实RUL<100分钟；C是真实RUL<50循环。设备/工况和寿命段详细指标见JSON。')
        lines.append('  128行热预测微基准（同进程、交替顺序；CPU秒/调用）：')
        for name,b in item['warm_prediction'].items():lines.append('    '+name+': '+format(b['median_cpu_seconds_per_call'],'.8f')+'；wall='+format(b['median_wall_seconds_per_call'],'.8f'))
        lines.append('')
    lines+=['关键新实验与采用原因',
      'A：方向一致性正则、非线性核、收缩判别、置信路由、增强正则均实际训练；较好一致性候选准确率97.266881%、Macro-F1 0.92024694，仍未通过全部扰动门槛。',
      'A 跨轮记忆：固定原生Adam轨迹、仅替换是否保留旧训练样本的头；每类8/32/64样本对照。选出32样本/类，在正向最后一轮F1 0.94186530→0.98196881、准确率0.95402299→0.97701149；逆向最终指标不降。完整原训练集首次公开结果与当前模型完全相同，不能称为首次公开指标提升。流式回放是同批次代理，尚无真实新批次验证。',
      'B：寿命区间概率和幅值单调先验实际训练；九轴承逐一留出。较好的区间候选公开RMSE/MAE略降，但长寿命/设备留出不通过，热预测CPU约为当前5.8倍，拒绝。',
      'C：原生128宽度Adam续训2/5/10轮、对称与非对称/设备平衡消融，随后重新拟合全部读出头。平均或尾部改善不能同时通过设备门槛。',
      'C：按实际部署后的0.5倍校正训练损失，MSE零非对称项是必要消融；公开RMSE/MAE/NASA及临失效/最差工况/长寿命门槛全通过，但留出NASA退化。新增失败概率保护收益很小，且额外预测成本。',
      'C：六工况离散混合权重4096种受约束搜索，仅在训练侧OOF学习，冻结后独立引擎fold2确认；两个方案选参折通过，独立确认的NASA/长寿命失败。公开改善不能覆盖此失败。其热预测约为当前2倍CPU。','',
      'PyTRiO 已实际完成：30训练示范/20留出示范、训练引擎297/留出引擎199且互斥、2 epochs、batch4、lr1e-5、seed42、16次优化。示范来自一轮欠训练父模型消融的真实CPU回放，含采用/拒绝/保留；之前两次留出没有采用案例的回放保留为失败并同步。',
      '持久化新Sampler：'+sft['sampler_checkpoint_path'],
      '本轮训练记录：'+sft['tracking']['cloud_url'],
      '留出loss/token：'+str(sft['evaluation_loss_before'])+' → '+str(sft['evaluation_loss_after']),
      '20例留出新旧均20/20动作正确、20/20结构合规，均8191输入+220输出Token；9次有效采用完全相同，无选模收益。',
      '另在同一30例ABC实际SDK决策快照上比较：新旧均30/30正确和合规，均9456输入+330输出Token；有效工件选择变化0。该比较不是重跑平台闭环。',
      'ABC记录：'+abc['tracking']['cloud_url'],
      '实际保留Sampler：'+sft['selected_sampler_checkpoint_path'],
      'SFT本机CPU='+str(sft['resources']['local_cpu_seconds'])+'秒；可见wall='+str(sft['resources']['wall_seconds'])+'秒；服务端计算秒数SDK未提供。训练提示Token估计24800、监督完成Token660；不冒充全量API计费Token。','',
      '代码与运行',
      '工业训练命令均在开发工程，用 .venv\\Scripts\\python.exe -B -X utf8 执行：',
      '  scripts/run_gas_tangent_study.py；scripts/run_gas_kernel_study.py；scripts/run_gas_lda_study.py；scripts/run_gas_router_study.py；scripts/run_gas_tangent_extended.py；scripts/run_gas_memory_study.py',
      '  scripts/run_b_interval_study.py；scripts/run_b_monotone_study.py',
      '  scripts/run_c_native_continuation.py；scripts/run_c_deployed_loss.py；scripts/run_c_deployed_failure_guard.py；scripts/run_c_condition_mix.py',
      '  scripts/phase6_policy_replay.py . --seed 137 --prior-partitions artifacts/c-policy-20261127T140318-c611e2ef/registration.json',
      '  scripts/run_c_pytrio.py artifacts/c-policy-compact-20261128T143338 artifacts/tri-c-20261127T140954-ceb4d8/run.json <本地分词器目录> --epochs 2 --learning-rate 0.00001',
      '  scripts/audit_phase6_panel.py',
      '网络实验通过 scripts/run_bound_network.py auto 包装；PYTHONUTF8=1、PYTHONIOENCODING=utf-8；批量本地训练先保留原日志，完成后按原运行ID补传。源码仓不含赛事数据、参考父检查点、API凭据。完整复现须恢复已有授权data及注册文件注明的artifacts缓存。',
      '新增模型代码均位于 src/zhixun 下，与脚本同名对应；保存原生参数/优化器的头训练，以及C真实Adam续训分开记录。最终215项回归通过。新旧C失败保护模块重名问题已修复：旧模块逐字节恢复，新方案独立为c_deployed_failure_guard.py；历史运行原名和摘要保留在实验映射及源码快照中。',
      '本轮实验不新增传输超时恢复证明；没有启动新平台试运行或正式评测，也未构建/替换正式提交镜像。','',
      f'SwanLab读回：{len(records)}个运行，{sum(r["checked_scalar_points"] for r in records)}个标量点，均核验配置、状态、数值；含2个有效失败记录。',
      '累计本机进程CPU（按记录求和，不含无法观测的服务端计算）='+format(cpu,'.3f')+'秒。此和包含研究、分析与预测微基准，不等于平台总CPU。','']
    for r in records:lines.append(r['name']+' | '+str(r['verified_cloud_state'])+' | '+r['cloud_url'])
    report='\n'.join(lines)+'\n'
    (out/'本轮训练与微调报告.txt').write_text(report,encoding='utf-8');(ROOT/'PHASE6_RESEARCH_REPORT.txt').write_text(report,encoding='utf-8')
    public={'status':result['status'],'official_and_confirmed_and_candidates':{t:{n:v['overall'] for n,v in a['metrics'].items()} for t,a in panel.items()},'industrial_adoption':result['industrial_selection'],'sampler_training_record':sft['tracking']['cloud_url'],'experimental_sampler':sft['sampler_checkpoint_path'],'selected_sampler':sft['selected_sampler_checkpoint_path'],'optimizer_steps':16,'heldout_decision_accuracy_old_new':[1.,1.],'ABC_changed_effective_decisions':0,'regression_tests':215,'SwanLab_runs_verified':len(records),'new_platform_evaluation':False,'new_formal_image':False}
    (ROOT/'configs/research_phase6_20261129.json').write_text(json.dumps(public,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'SwanLab运行核验索引.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REPORT',out,'RUNS',len(records),'CPU',cpu,flush=True)
if __name__=='__main__':main()
