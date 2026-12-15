"""Separate mapped 2D endpoint metric with input-declared implicit H exchange.

Never replaces frozen closed-system strict scoring. Sends unchanged raw bytes to
the frozen owner; only the request strict option differs for H-exchange inputs.
All non-conservation warnings are fatal. No Python action replay or output repair.
"""
import hashlib,json
from rdkit import Chem
from semantic_fields import Refusal,_side,InputBindings,provisional_patch,_match_graph
from chemviz3d.compiler_client import CompilerRequestOptions,SamplingOptions,CompilerClientError,CompilerOperationError
from chemviz3d.coordinate_materialization import MaterializationError
from chemviz3d.coordinate_materialization.endpoint_oracle import endpoints_from_frame_pack
from chemviz3d.coordinate_materialization.admission import parse_candidate_text
PROFILE='mapped-2d-implicit-h-exchange-endpoints/1.0.1'

def error(exc):
    cause=exc
    while cause is not None:
        if isinstance(cause,CompilerClientError) and not isinstance(cause,CompilerOperationError):raise exc
        cause=cause.__cause__
    return dict(code=getattr(exc,'code',type(exc).__name__),detail=str(exc))

def bindings(smiles):
    parts=smiles.split('>')
    if len(parts)!=3 or not parts[0] or not parts[2] or smiles!=smiles.strip():raise Refusal('profile.reaction','Exact reaction SMILES required')
    left,right=_side(parts[0]),_side(parts[2])
    if left.atoms!=right.atoms:raise Refusal('profile.atom_identity','Mapped explicit atom identities must match')
    for text in (parts[0],parts[2]):
        p=Chem.SmilesParserParams();p.removeHs=False;p.parseName=False;p.allowCXSMILES=False
        m=Chem.MolFromSmiles(text,p);assert m is not None
        if any(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()) or any(b.GetStereo()!=Chem.BondStereo.STEREONONE for b in m.GetBonds()):raise Refusal('profile.stereo','2D endpoint profile does not validate stereochemistry')
    delta={k:right.inventory[k]-left.inventory[k] for k in set(left.inventory)|set(right.inventory) if left.inventory[k]!=right.inventory[k]}
    if set(delta)-{'H'}:raise Refusal('profile.non_h_exchange','Only implicit hydrogen exchange is supported')
    if sum(left.charges.values())!=sum(right.charges.values()):raise Refusal('profile.charge_exchange','Net charge exchange is not supported')
    return InputBindings(smiles,left,right,parts[1]),delta.get('H',0)

def validate_warnings(warnings,b,h_delta):
    from collections import Counter
    positions=[w.message for w in warnings if w.code=='ATOM_POSITION_DEFAULTED']
    expected_positions=[f'Atom "{identity}" has no position; defaulted to [0, 0, 0].' for identity in b.left.atoms]
    if Counter(positions)!=Counter(expected_positions):raise Refusal('owner.position_defaults','Coordinate-free atom defaults must match every input atom exactly once')
    warnings=[w for w in warnings if w.code!='ATOM_POSITION_DEFAULTED']
    codes=[w.code for w in warnings]
    allowed={'CONSERVATION_ELEMENT_COUNT_MISMATCH','CONSERVATION_MASS_MISMATCH'} if h_delta else set()
    if set(codes)-allowed:raise Refusal('owner.unexpected_warning','Unexpected owner warning: '+','.join(codes))
    if h_delta:
        if set(codes)!=allowed or len(codes)!=2:raise Refusal('owner.h_exchange_warnings','Expected exactly the H-count and mass diagnostics')
        expected=f"reaction does not conserve atom counts: H: {b.left.inventory['H']} -> {b.right.inventory['H']}."
        warning=next(w for w in warnings if w.code=='CONSERVATION_ELEMENT_COUNT_MISMATCH')
        if warning.message!=expected:raise Refusal('owner.wrong_exchange','Owner mismatch does not exactly equal input H exchange')

def score(inp,g,client):
    raw=g.get('raw_output','')
    out=dict(uuid=inp['uuid'],profile=PROFILE,generation_status=g['status'],raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),pass_value=False)
    if g['status']!='GENERATED':
        if g.get('error')!='Neural rejection: unsupported input; count as failure.' or raw:raise RuntimeError('Unrecognized generation failure: do not call infrastructure failures model failures')
        out.update(status='MODEL_REFUSAL',endpoint_execution='NOT_ATTEMPTED_NO_OUTPUT');return out
    try:b,h_delta=bindings(inp['input_smiles'])
    except Refusal as exc:
        out.update(status='GENERATED_INPUT_PROFILE_UNSUPPORTED',pass_value=None,error=error(exc));return out
    out.update(implicit_h_delta=h_delta,owner_request_strict=not bool(h_delta),endpoint_execution='NOT_YET_EXECUTED')
    try:
        doc=parse_candidate_text(raw)
        if doc.get('chemrxn')!=inp['input_smiles']:raise Refusal('candidate.input_identity','Exact chemrxn mismatch')
        if doc.get('compile',{}).get('strict') is not True:raise Refusal('candidate.strict_declaration','Expected original strict=true declaration')
        # Only inspect the returned edits. Never send the proposed patch to owner.
        _,changes=provisional_patch(raw,b)
        if changes:raise Refusal('candidate.bookkeeping','Raw bookkeeping differs from endpoint input: '+json.dumps(changes))
        result=client.compile_sample(raw,options=CompilerRequestOptions(strict=not bool(h_delta)),sampling=SamplingOptions(timestamps_ms=(0.0,),include_keyframes=True),timeout_seconds=30)
        out['endpoint_execution']='OWNER_SAMPLED'
        warnings=list(getattr(result.response.output,'warnings',()) or ())
        out['owner_warnings']=[dict(code=w.code,message=w.message) for w in warnings]
        validate_warnings(warnings,b,h_delta)
        pair=endpoints_from_frame_pack(result.frame_pack)
        _match_graph(pair.reactant,b.left,'reactant');_match_graph(pair.product,b.right,'product')
        out.update(status='MAPPED_2D_ENDPOINT_PASS',pass_value=True)
    except (Refusal,MaterializationError,CompilerClientError,ValueError) as exc:out.update(status='OUTPUT_FAILED',error=error(exc))
    return out

def controls(client):
    import copy
    from types import SimpleNamespace
    smiles='[CH2:1]=[CH2:2]>>[CH3:1][CH3:2]'
    doc={'chemrxn':smiles,'chemxrg':'2.1','compile':{'strict':True},'world':{'molecules':{'reactant_1':{'atoms':[{'id':'C1','symbol':'C'},{'id':'C2','symbol':'C'}],'bonds':[{'between':['C1','C2'],'order':2,'type':'double'}],'formula':'C2H4'}}},'reaction':{'equation':'C2H4 -> C2H6','reactants':['C2H4'],'products':['C2H6'],'timeline':[{'id':'net_change','duration':'1800ms','actions':[{'order':'C1-C2','to':1,'type':'single'},{'as':'product_1','formula':'C2H6','regroup':['C1','C2']}]}]}}
    def run(name,d,expected,sm=smiles):
        got=score(dict(uuid=name,input_smiles=sm),dict(status='GENERATED',raw_output=json.dumps(d)),client)
        assert got['pass_value'] is expected,(name,got)
        return dict(name=name,expected=expected,result=got)
    results=[run('positive_h_exchange',doc,True)]
    variants={}
    d=copy.deepcopy(doc);d['reaction']['timeline'][0]['actions'][0]['to']=3;d['reaction']['timeline'][0]['actions'][0]['type']='triple';variants['wrong_product_bond']=d
    d=copy.deepcopy(doc);d['reaction']['timeline'][0]['actions'].insert(0,{'type':'atom.set_formal_charge','atom':'C1','to':1});variants['wrong_product_charge']=d
    d=copy.deepcopy(doc);d['world']['molecules']['reactant_1']['bonds'][0]['order']=1;variants['wrong_initial_bond']=d
    d=copy.deepcopy(doc);d['reaction']['products']=['C2H8'];variants['wrong_h_formula']=d
    d=copy.deepcopy(doc);d['reaction']['products']=['C3H6'];variants['wrong_element_formula']=d
    d=copy.deepcopy(doc);d['reaction']['timeline'][0]['actions'][-1]['formula']='C2H8';variants['wrong_regroup_formula']=d
    d=copy.deepcopy(doc);d['chemrxn']=smiles+' ';variants['wrong_input_identity']=d
    d=copy.deepcopy(doc);d['world']['molecules']['reactant_1']['atoms'][0]['formalCharge']=1;variants['wrong_initial_charge']=d
    d=copy.deepcopy(doc);d['reaction']['timeline'][0]['actions'][0]['to']=4;variants['invalid_bond_order']=d
    for name,d in variants.items():results.append(run(name,d,False))
    balanced=copy.deepcopy(doc);balanced['chemrxn']='[CH2:1]=[CH2:2]>>[CH2:1]=[CH2:2]';balanced['reaction']['equation']='C2H4 -> C2H4';balanced['reaction']['products']=['C2H4'];balanced['reaction']['timeline'][0]['actions']=[{'as':'product_1','formula':'C2H4','regroup':['C1','C2']}]
    results.append(run('positive_balanced_identity',balanced,True,balanced['chemrxn']))
    # Whitelisting must never allow other owner strict diagnostics or wrong H deltas.
    b,delta=bindings(smiles)
    positions=[SimpleNamespace(code='ATOM_POSITION_DEFAULTED',message=f'Atom "{identity}" has no position; defaulted to [0, 0, 0].') for identity in b.left.atoms]
    conservation=[SimpleNamespace(code='CONSERVATION_ELEMENT_COUNT_MISMATCH',message='reaction does not conserve atom counts: H: 4 -> 6.'),SimpleNamespace(code='CONSERVATION_MASS_MISMATCH',message='x')]
    for name,ws in [('other_warning',positions+conservation+[SimpleNamespace(code='ATOM_IDENTITY_CHANGED',message='invalid')]),('wrong_delta',positions+[SimpleNamespace(code='CONSERVATION_ELEMENT_COUNT_MISMATCH',message='reaction does not conserve atom counts: H: 4 -> 8.'),SimpleNamespace(code='CONSERVATION_MASS_MISMATCH',message='x')]),('missing_position_default',positions[:1]+conservation),('duplicate_position_default',positions+positions[:1]+conservation)]:
        try:validate_warnings(ws,b,delta)
        except Refusal as exc:results.append(dict(name=name,expected=False,error=error(exc)))
        else:raise AssertionError(name)
    return results
