"""Observed-product scoring with full original reactant context and explicit unknown residue.
All actions are executed by the frozen owner. This is not closed-system chemistry.
"""
import collections,hashlib,json,re
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from semantic_fields import Refusal,Side,Molecule,_match_graph
from chemviz3d.coordinate_materialization.admission import admit,parse_candidate_text
from chemviz3d.coordinate_materialization import MaterializationError
from chemviz3d.coordinate_materialization.endpoint_oracle import endpoints_from_frame_pack,restrict_endpoint_graph
from chemviz3d.compiler_client import CompilerRequestOptions,SamplingOptions,CompilerClientError,CompilerOperationError
PROFILE='observed-product-with-unmapped-context/1'
POLICY='retain_internal_bonds_and_charge_break_observed_connections'

def err(exc):
    cause=exc
    while cause is not None:
        if isinstance(cause,CompilerClientError) and not isinstance(cause,CompilerOperationError):raise exc
        cause=cause.__cause__
    return dict(code=getattr(exc,'code',type(exc).__name__),detail=str(exc))
def check(ok,code,detail):
    if not ok:raise Refusal(code,detail)
def side(text,allow_unmapped):
    p=Chem.SmilesParserParams();p.removeHs=False;p.parseName=False;p.allowCXSMILES=False
    m=Chem.MolFromSmiles(text,p);check(m is not None,'input.parse','Endpoint parse failed')
    atoms={};charges={};ids={};maps={};unmapped=[]
    for a in m.GetAtoms():
        k=a.GetAtomMapNum();symbol=a.GetSymbol()
        check(a.GetAtomicNum()>0 and not a.GetIsotope() and not a.GetNumRadicalElectrons(),'input.state','Unsupported element placeholder/isotope/radical')
        check(a.GetChiralTag()==Chem.ChiralType.CHI_UNSPECIFIED,'input.stereo','Stereochemistry is outside this 2D profile')
        if k:
            check(k not in maps,'input.duplicate_map','Duplicate map');maps[k]=symbol;identity=symbol+str(k)
        else:
            check(allow_unmapped,'input.product_mapping','Unmapped product atoms are unsupported');identity='unmapped_'+str(a.GetIdx()+1);unmapped.append(identity)
        ids[a.GetIdx()]=identity;atoms[identity]=symbol;charges[identity]=a.GetFormalCharge()
    check(bool(atoms),'input.empty','Empty endpoint')
    check(all(b.GetStereo()==Chem.BondStereo.STEREONONE for b in m.GetBonds()),'input.stereo','Bond stereo is outside this profile')
    inventory=collections.Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms());groups=[];bonds={}
    frags=Chem.GetMolFrags(m);mols=Chem.GetMolFrags(m,asMols=True,sanitizeFrags=True)
    for indices,component in zip(frags,mols):
        body=re.sub(r'[+-]\d*$','',rdMolDescriptors.CalcMolFormula(component));charge=sum(a.GetFormalCharge() for a in component.GetAtoms())
        groups.append(Molecule(frozenset(ids[i] for i in indices),body,charge))
        kek=Chem.Mol(component);Chem.Kekulize(kek,clearAromaticFlags=True)
        for b in kek.GetBonds():
            order=b.GetBondTypeAsDouble();check(order in (1,2,3),'input.bond','Unsupported bond type')
            bonds[frozenset((ids[indices[b.GetBeginAtomIdx()]],ids[indices[b.GetEndAtomIdx()]]))]=int(order)
    return Side(tuple(groups),atoms,charges,bonds,inventory),maps,unmapped
def bind(smiles):
    parts=smiles.split('>');check(len(parts)==3 and parts[0] and parts[2] and smiles==smiles.strip(),'input.reaction','Exact reaction required')
    left,lmap,unmapped=side(parts[0],True);right,rmap,_=side(parts[2],False)
    check(lmap==rmap and bool(rmap),'input.identity','Observed mapped atoms must match between sides')
    return left,right,unmapped
def declared_metadata(unmapped):return dict(profile=PROFILE,residue_status='unobserved',residue_policy=POLICY,atom_ids=unmapped)

def bookkeeping(raw,smiles,left,right,unmapped):
    doc=parse_candidate_text(raw);a=admit(raw,arm='coordinate_free_h_hidden')
    check(doc.get('chemrxn')==smiles,'candidate.input_identity','Exact chemrxn mismatch')
    check(doc.get('compile',{}).get('strict') is True,'candidate.strict','Original strict=true declaration required')
    check(dict(a.atom_symbols)==left.atoms,'candidate.initial_atoms','Full initial atoms including unmapped context must match')
    check(dict(a.atom_charges)==left.charges,'candidate.initial_charges','Initial charges differ')
    check(dict(a.initial_bonds)==left.bonds,'candidate.initial_bonds','Exact full initial bonds differ')
    actual=doc.get('metadata',{}).get('wsp_unmapped')
    check(actual==declared_metadata(unmapped) if unmapped else actual is None,'candidate.residue_metadata','Unknown residue declaration differs')
    expected_left={m.members:m for m in left.molecules};seen=[]
    for m in doc['world']['molecules'].values():
        members=frozenset(x['id'] for x in m['atoms']);check(members in expected_left,'candidate.initial_groups','Initial groups differ')
        check(m.get('formula')==expected_left[members].display,'candidate.initial_formula','Initial molecule formula differs');seen.append(members)
    check(len(seen)==len(expected_left) and set(seen)==set(expected_left),'candidate.initial_groups','Initial grouping multiplicity differs')
    reaction=doc['reaction'];equation=' + '.join(m.display for m in left.molecules)+' -> '+' + '.join(m.display for m in right.molecules)
    check(reaction.get('equation')==equation and reaction.get('reactants')==[m.term for m in left.molecules] and reaction.get('products')==[m.term for m in right.molecules],'candidate.reaction_fields','Observed reaction formulas/equation differ')
    check(len(reaction['timeline'])==1,'candidate.timeline','One net-change event required')
    expected_right={m.members:m for m in right.molecules};seen=[]
    for action in reaction['timeline'][0].get('actions',[]):
        if 'regroup' not in action:continue
        members=frozenset(action['regroup']);check(members in expected_right,'candidate.product_groups','Regroup must contain exactly observed product atoms, no residues')
        check(action.get('formula')==expected_right[members].display,'candidate.product_formula','Product molecule formula differs');seen.append(members)
    check(len(seen)==len(expected_right) and set(seen)==set(expected_right),'candidate.product_groups','Product group multiplicity differs')
    return doc

def warning_gate(warnings,left,right):
    pos=[w.message for w in warnings if w.code=='ATOM_POSITION_DEFAULTED']
    expected=[f'Atom "{k}" has no position; defaulted to [0, 0, 0].' for k in left.atoms]
    check(collections.Counter(pos)==collections.Counter(expected),'owner.position_defaults','Wrong/missing/duplicate atom defaults')
    rest=[w for w in warnings if w.code!='ATOM_POSITION_DEFAULTED'];by=collections.defaultdict(list)
    for w in rest:by[w.code].append(w.message)
    differences=[f'{k}: {left.inventory[k]} -> {right.inventory[k]}' for k in sorted(set(left.inventory)|set(right.inventory)) if left.inventory[k]!=right.inventory[k]]
    lc,rc=sum(left.charges.values()),sum(right.charges.values());expected_codes=set()
    if differences:
        expected_codes|={'CONSERVATION_ELEMENT_COUNT_MISMATCH','CONSERVATION_MASS_MISMATCH'}
        check(by['CONSERVATION_ELEMENT_COUNT_MISMATCH']==['reaction does not conserve atom counts: '+'; '.join(differences)+'.'],'owner.exchange_counts','Conservation warning must exactly equal input inventory difference')
        messages=by['CONSERVATION_MASS_MISMATCH'];check(len(messages)==1 and re.fullmatch(r'reaction does not conserve formula mass: reactants=\d+\.\d{6}, products=\d+\.\d{6}\.',messages[0]) is not None,'owner.exchange_mass','Unexpected mass diagnostic')
    if lc!=rc:
        expected_codes.add('CONSERVATION_CHARGE_MISMATCH')
        check(by['CONSERVATION_CHARGE_MISMATCH']==[f'reaction does not conserve charge: reactants={lc}, products={rc}.'],'owner.exchange_charge','Wrong charge difference')
    check(set(by)==expected_codes and all(len(v)==1 for v in by.values()),'owner.unexpected_warning','Unexpected or repeated warning')

def score(inp,g,client):
    raw=g.get('raw_output','');out=dict(uuid=inp['uuid'],profile=PROFILE,generation_status=g['status'],pass_value=False,raw_sha256=hashlib.sha256(raw.encode()).hexdigest())
    if g['status']!='GENERATED':
        known={'Neural rejection: unsupported input; count as failure.':'MODEL_REFUSAL','Output limit exceeded; count as failure.':'MODEL_OUTPUT_LIMIT','Recurrent step limit exceeded; count as failure.':'MODEL_STEP_LIMIT','Invalid output byte token':'MODEL_INVALID_TOKEN'}
        check(g.get('error') in known and not raw,'generation.unrecognized_failure','Infrastructure or numerical failure is not a model refusal')
        out.update(status=known[g['error']],generation_error=g['error']);return out
    try:left,right,unmapped=bind(inp['input_smiles'])
    except Refusal as exc:out.update(status='INPUT_PROFILE_UNSUPPORTED',pass_value=None,error=err(exc));return out
    out.update(unmapped_ids=unmapped,inventory_delta={k:right.inventory[k]-left.inventory[k] for k in set(left.inventory)|set(right.inventory) if left.inventory[k]!=right.inventory[k]},charge_delta=sum(right.charges.values())-sum(left.charges.values()))
    try:
        bookkeeping(raw,inp['input_smiles'],left,right,unmapped)
        strict=not out['inventory_delta'] and out['charge_delta']==0;out['owner_request_strict']=strict
        executed=client.compile_sample(raw,options=CompilerRequestOptions(strict=strict),sampling=SamplingOptions(timestamps_ms=(0.0,),include_keyframes=True),timeout_seconds=30)
        warnings=list(getattr(executed.response.output,'warnings',()) or ());out['owner_warnings']=[dict(code=w.code,message=w.message) for w in warnings];warning_gate(warnings,left,right)
        endpoints=endpoints_from_frame_pack(executed.frame_pack);_match_graph(endpoints.reactant,left,'reactant')
        U=frozenset(unmapped);expected_bonds=dict(right.bonds);expected_bonds.update({k:v for k,v in left.bonds.items() if k<=U})
        expected_charges=dict(right.charges);expected_charges.update({k:left.charges[k] for k in U})
        check(dict(endpoints.product.atoms)==left.atoms,'owner.final_atoms','No initial atom may disappear')
        check(dict(endpoints.product.charges)==expected_charges,'owner.final_charges','Mapped product or residual charge differs')
        check(dict(endpoints.product.bonds)==expected_bonds,'owner.final_bonds','Observed product, cut edges, or retained residue bonds differ')
        _match_graph(restrict_endpoint_graph(endpoints.product,frozenset(right.atoms)),right,'observed_product')
        out.update(status='OBSERVED_PRODUCT_CONTEXT_PASS',pass_value=True)
    except (Refusal,MaterializationError,CompilerClientError,ValueError) as exc:out.update(status='OUTPUT_FAILED',error=err(exc))
    return out
