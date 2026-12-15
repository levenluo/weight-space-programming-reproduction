"""Trusted Qwen teacher-forcing backend; no editor access to this process.

Residual layer 0 is embeddings; l>0 is output of decoder l-1 BEFORE final
normalization. MLP activations are down_proj inputs. Probabilities at position
t predict token t+1; observed-token logprobs at position 0 are NaN (undefined).
Right padding uses NaN for floats and -1 for token IDs. No training occurs.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
import torch
from a2_protocol import validate_forward


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def tokenize_request(request, tokenizer):
    if 'texts' in request:
        return [tokenizer.encode(text,add_special_tokens=False) for text in request['texts']]
    return [tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=False,
                enable_thinking=request.get('enable_thinking',False)) for chat in request['chats']]


def teacher_forced(model, token_rows, request, destination, *, enforce_qwen=True, model_profile="qwen"):
    """Model must already have validated base/edited weights; budget is external."""
    lengths=[len(x) for x in token_rows]
    validation=validate_forward(request,set(),token_lengths=lengths,model_profile=model_profile)
    assert request['type']=='teacher_forced'
    cfg=model.config
    if model_profile == "gemma":
        assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads)==(18,640,2048,4)
    elif enforce_qwen:
        assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads)==(24,1024,3584,8)
    assert not model.training
    spec=request.get('return',{})
    if spec.get('attn_layers') and cfg._attn_implementation!='eager':
        raise ValueError('Attention outputs require predeclared eager implementation')
    n,width=len(lengths),max(lengths)
    root=Path(destination)
    arrays={}; layouts={}
    def alloc(name,shape,dtype='float32'):
        layouts[name]=(shape,dtype)
    if spec.get('token_logprobs'): alloc('token_logprobs',(n,width))
    k=spec.get('topk',0)
    if k:
        alloc('topk_logprobs',(n,width,k));alloc('topk_ids',(n,width,k),'int64')
    for layer in spec.get('hidden_states',[]):alloc(f'hidden_{layer}',(n,width,cfg.hidden_size))
    for layer in spec.get('mlp_act',[]):alloc(f'mlp_{layer}',(n,width,cfg.intermediate_size))
    for layer in spec.get('attn_layers',[]):alloc(f'attn_{layer}',(n,cfg.num_attention_heads,width,width))
    actual_bytes=0
    for shape,dtype in layouts.values():
        header=io.BytesIO()
        np.lib.format.write_array_header_2_0(header,{'shape':shape,'fortran_order':False,'descr':np.dtype(dtype).str})
        actual_bytes+=len(header.getvalue())+int(np.prod(shape))*np.dtype(dtype).itemsize
    if actual_bytes>6_000_000_000:
        raise ValueError('Serialized outputs including headers exceed 6 GB')
    root.mkdir(parents=True,exist_ok=False)
    for name,(shape,dtype) in layouts.items():
        array=np.lib.format.open_memmap(root/(name+'.npy'),mode='w+',dtype=dtype,shape=shape,version=(2,0))
        array[:]= -1 if dtype=='int64' else np.nan
        arrays[name]=array
    assert actual_bytes==sum((root/(name+'.npy')).stat().st_size for name in arrays)
    hooks=[]
    current={'row':0,'length':0}
    def record(name,value,attention=False):
        i,t=current['row'],current['length']
        if value is None:raise RuntimeError('Requested activation not returned: '+name)
        value=value.detach().float().cpu().numpy()
        expected=(1,cfg.num_attention_heads,t,t) if attention else (1,t,arrays[name].shape[-1])
        if value.shape!=expected or not np.isfinite(value).all():
            raise RuntimeError('Invalid activation shape/values: '+name+' '+str(value.shape))
        if attention:arrays[name][i,:,:t,:t]=value[0]
        else:arrays[name][i,:t]=value[0]
    for layer in spec.get('hidden_states',[]):
        module=model.model.embed_tokens if layer==0 else model.model.layers[layer-1]
        hooks.append(module.register_forward_hook(lambda mod,args,out,name=f'hidden_{layer}':record(name,out)))
    for layer in spec.get('mlp_act',[]):
        hooks.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
            lambda mod,args,name=f'mlp_{layer}':record(name,args[0])))
    for layer in spec.get('attn_layers',[]):
        # Attention weights require eager attention; refuse a silent backend switch.
        hooks.append(model.model.layers[layer].self_attn.register_forward_hook(
            lambda mod,args,out,name=f'attn_{layer}':record(name,out[1],True)))
    device=next(model.parameters()).device
    try:
        with torch.inference_mode():
            for i,tokens in enumerate(token_rows):
                current.update(row=i,length=len(tokens))
                ids=torch.tensor([tokens],dtype=torch.long,device=device)
                # Avoid creating a 32768 x vocabulary logits tensor. Decode the
                # final hidden states through the exact tied head in small chunks.
                output=model.model(input_ids=ids,use_cache=False,return_dict=True)
                hidden=output.last_hidden_state
                if spec.get('token_logprobs') or k:
                    for begin in range(0,len(tokens),128):
                        end=min(begin+128,len(tokens))
                        logits=model.lm_head(hidden[:,begin:end]).float()[0]
                        lp=torch.log_softmax(logits,dim=-1)
                        if not torch.isfinite(lp).all():raise RuntimeError('Nonfinite log probabilities')
                        if k:
                            values,indices=torch.topk(lp,k,dim=-1)
                            arrays['topk_logprobs'][i,begin:end]=values.cpu().numpy()
                            arrays['topk_ids'][i,begin:end]=indices.cpu().numpy()
                        stop=min(end,len(tokens)-1)
                        if spec.get('token_logprobs') and stop>begin:
                            targets=ids[0,begin+1:stop+1]
                            chosen=lp[:stop-begin].gather(-1,targets[:,None]).squeeze(-1)
                            arrays['token_logprobs'][i,begin+1:stop+1]=chosen.cpu().numpy()
                for array in arrays.values():array.flush()
    finally:
        for hook in hooks:hook.remove()
    files={name:{'file':name+'.npy','shape':list(array.shape),'dtype':str(array.dtype),
                 'sha256':sha(root/(name+'.npy'))} for name,array in arrays.items()}
    metadata={'status':'TEACHER_FORCED_COMPLETE','request':request,'token_lengths':lengths,
              'token_ids_sha256':hashlib.sha256(json.dumps(token_rows,separators=(',',':')).encode()).hexdigest(),
              'validation':validation,'files':files,'serialized_array_bytes':actual_bytes,
              'semantics':{'hidden':'embeddings and post-decoder residual, before final norm',
                  'mlp':'down_proj input','token_logprobs':'observed token t predicted from t-1; t=0 undefined',
                  'topk':'next-token distribution after position t, before sampling penalties',
                  'padding':'NaN float / -1 token ID','execution':'one unpadded sequence at a time; no cache'}}
    with (root/'meta.json').open('x',encoding='utf-8') as f:
        json.dump(metadata,f,indent=2);f.flush();os.fsync(f.fileno())
    return metadata
