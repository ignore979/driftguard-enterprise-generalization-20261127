"""Archive user-provided platform evidence separately from model training results."""
from pathlib import Path
from datetime import UTC,datetime
import json,sys,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'.research-deps')]
from run_takeover_study import record,scalar_points
from zhixun.data import write_json,digest

def main():
    study=ROOT/'artifacts'/f'abc-study-platform-regression-{datetime.now(UTC):%Y%m%dT%H%M%S}';study.mkdir()
    old=json.loads((ROOT.parent/'赛题与评测/platform_trial.json').read_text(encoding='utf-8'))
    new={'tokens':{'input':24272,'output':1234,'total':25506},'tasks':{
     'A':{'hidden_rows':4886,'final_round':7,'hidden':{'accuracy':.824601,'macro_f1':.813554},'cpu_seconds':977.502467,'wall_seconds':1425.101632},
     'B':{'hidden_rows':200,'final_round':1,'hidden':{'rmse':548.817189,'mae':365.464501},'cpu_seconds':522.40473,'wall_seconds':957.956804},
     'C':{'hidden_rows':9687,'final_round':10,'hidden':{'rmse':53.085755,'mae':37.724868,'nasa':13776914842.633575},'cpu_seconds':3024.761266,'wall_seconds':3022.141773}}}
    screenshots=['5411a17a-5f05-4256-84f7-9e88039c53ef','08f4498a-b353-4685-b381-584235cbcbc6',
      '0c65e91a-d448-4e91-b1dd-93334cc1a2c9','9e06277a-49d0-4748-b635-482ad6750e11']
    sources={}
    for key in screenshots:
        src=Path(r'C:\Users\35062\AppData\Local\Temp')/f'codex-clipboard-{key}.png'
        shutil.copy2(src,study/src.name);sources[src.name]=digest(src)
    config={'scope':'retrospective_platform_trial_screenshot_transcription_not_training','code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'source_sha256':digest(Path(__file__)),'screenshot_sha256':sources,'old_report_sha256':digest(ROOT.parent/'赛题与评测/platform_trial.json'),
      'new_platform_artifact_component':'5238c37ebc3601d5d776a4eef85e6b9d','comparison':'Nov24 enterprise versus new reported trial; same row counts but exact hidden IDs not supplied',
      'new_image_local_sha256':'576ca80b76892bcc80b89ff0f44dd52a07446a18de502a9dc393c512efb139f6',
      'platform_image_binding':'user submission context; no platform upload ID/checkpoint digest receipt provided',
      'seed':'platform not exposed; audit deterministic','data_used_for_fitting':False,'new_annotations':0,
      'adoption':'release regression warning; no automatic model replacement or original artifact mutation',
      'public_rounds_comparable':'changing panel; selected artifact unchanged at rounds7-10; do not subtract them as paired model effects'}
    def op(folder,rec):
        changes={}
        for t in 'ABC':
            changes[t]={}
            for k,v in new['tasks'][t]['hidden'].items():
                before=old['tasks'][t]['hidden'][k]
                changes[t][k]={'old':before,'new':v,'delta':v-before,'relative_change_percent':100*(v/before-1)}
        rec.log(0,scalar_points(old['tasks'],'old_platform'));rec.log(1,scalar_points(new['tasks'],'new_platform'))
        rec.log(2,scalar_points(changes,'changes'));rec.log(3,scalar_points(new['tokens'],'new_tokens'))
        a_later=[{'round':i,'accuracy':a,'macro_f1':f,'selected_round':r} for i,a,f,r in
          [(5,.971098,.952109,4),(6,.971429,.965975,6),(7,.974747,.969279,7),(8,.962093,.947404,7),(9,.953084,.938568,7),(10,.945736,.925379,7)]]
        return {'old':old,'new':new,'changes':changes,'A_rounds_5_to_10':a_later,'source_evidence':config,
                'conclusion':'A hidden regression; B/C numeric hidden errors improve versus Nov24; platform total score and exact hidden-panel identity unavailable; local A selected round1 differs from platform round7'}
    result=record(study,'ABC-platform-evidence-audit',config,op)
    write_json(study/'platform_trial_transcribed.json',result)
    rows=['# 新试运行退化诊断与优化起点（2026-11-27）','',
      '数据来自用户提供截图，已归档原图与 SHA256。11月24日指标来自原结构化报告。两次隐藏样本数量一致，但未取得样本 ID、完整平台工件绑定或新总分，以下为报告数字对比。','',
      '| 任务 / 隐藏指标 | 11月24日 | 新试运行 | 相对变化 |','|---|---:|---:|---:|']
    for t,v in result['changes'].items():
        for k,x in v.items():rows.append(f'| {t} / {k} | {x["old"]:.6f} | {x["new"]:.6f} | {x["relative_change_percent"]:+.2f}% |')
    rows.extend(['','A 明显退化。B/C 的 RMSE、MAE、NASA 数值降低代表改善；尚不能推断总分提升。',
      'A 本地固定回放选第1轮，平台选第7轮，之前“保留A模型”的说法仅覆盖本地固定面板。第7~10轮同一工件的公开分数变化，说明不能把跨轮分数下降全部归因为模型更新。',
      '额外气体校准改变融合权重、训练增强与甲苯偏置，并增加单类门槛；是待消融的干预，不是已证实根因。',
      '训练只有 batch1 的445条，固定公开为 batch2 的1244条。训练侧source_index和合成增益不能被当作真实未见批次泛化证明。',
      '输出Token从1011增到1234，总Token从24723增到25506；本地精简Sampler的Token优势未在这次平台总量上复现。',
      '下一步保留旧镜像与新试运行证据，独立测试A原/新校准和动态面板，C较小树的CPU与尾部风险。所有失败候选保留并同步。',
      f'','本地证据目录：'+str(study)])
    (ROOT/'指导/平台新试运行退化诊断_20261127.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    print('AUDIT',study,flush=True)
if __name__=='__main__':main()
