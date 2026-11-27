"""Optional compact decision messages; never alter full-precision industrial gates."""
import copy,json,math
SYSTEM=(
    'Select an industrial artifact. Return JSON with select (candidate or parent) and a brief nonempty reason. '
    'Choose candidate only if eligible is true and host_vote is not reject; otherwise parent. '
    'Eligibility uses full precision; displayed metrics are rounded. Never claim hidden results.'
)
def compact_payload(payload):
    def rounded(v):
        if isinstance(v,float):
            if not math.isfinite(v):raise ValueError('Nonfinite policy metric')
            return float(format(v,'.8g'))
        if isinstance(v,dict):return {k:rounded(x) for k,x in v.items()}
        if isinstance(v,list):return [rounded(x) for x in v]
        return v
    result=rounded(copy.deepcopy(payload))
    if 'history' in result:result['history']=result['history'][-2:]
    if 'risk_reference' in result:
        ref=result['risk_reference']
        if 'definition' in ref:ref['definition']='same-panel original strategy; new readout excluded'
        if 'tradeoff' in ref:ref['tradeoff']='NASA may rise vs parent only inside control/origin and near/long gates'
    # These fields are the actual full-precision gate result; never recompute
    # eligibility or host votes from the display-rounded numbers.
    assert result['eligible']==payload['eligible'] and result['host_vote']==payload['host_vote']
    return result
def compact_messages(payload):
    return [{'role':'system','content':SYSTEM},
            {'role':'user','content':json.dumps(compact_payload(payload),ensure_ascii=False,allow_nan=False,separators=(',',':'))}]
