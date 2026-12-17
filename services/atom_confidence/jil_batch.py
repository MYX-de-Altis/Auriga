"""One native Qwen3.5 forward per microbatch, retaining each row's final-pass KV."""
from contextlib import ExitStack
from unittest.mock import patch
import sys
import torch
import torch.nn.functional as F
from . import wallx
from .utils import _observation_arrays

class Capture:
    def __init__(self, raws, expert, lengths, mask):
        self.raws=raws
        self.b=len(raws)
        self.mask=mask
        self.lengths=lengths
        self.expert=expert
        self.latent_used=False
        self.passes=0
        self.output=None

    def enter(self,action,times,route):
        if self.latent_used or action.shape!=(self.b,32,26):
            raise ValueError(('latent shape',action.shape,self.b))
        cpu=times.detach().cpu()
        items=[]
        for raw in self.raws:
            a=raw['entering_action']
            if (raw['flow_route']!=route or not torch.equal(cpu,raw['flow_times'])
                    or a.shape!=(1,32,26) or a.dtype!=action.dtype):
                raise ValueError('mismatched solver, time grid or latent')
            items.append(a)
        latent=torch.cat(items)
        if not torch.isfinite(latent).all(): raise ValueError('nonfinite latent')
        self.latent_used=True
        return latent.to(action.device)

    def integrate_flow(self,solver,velocity,action,times,*,cached):
        latent=self.enter(action,times,'cached' if cached else 'uncached')
        return solver(velocity,latent,times[-2:],method='euler')

    def cached_single_step_input(self,action,times):
        return self.enter(action,times,'cached')

    def begin_pass(self,condition,attention_mask,*,rtc=False):
        if rtc or self.output is not None or condition.numel()!=self.b*condition.shape[-1]:
            raise ValueError(('unexpected condition',condition.shape))
        if attention_mask is None or attention_mask.shape!=self.mask.shape:
            raise ValueError('missing full padding mask')
        self.condition=condition.detach().reshape(self.b,-1)
        self.kv={}
        self.passes+=1

    def observe_kv(self,attn,keys,values):
        if (keys.ndim!=4 or keys.shape!=values.shape or keys.shape[0]!=self.b or
            keys.shape[2]!=self.mask.shape[1] or attn.layer_idx in self.kv or
            (attn.q_proj_action is getattr(attn,'q_proj_action_refiner',None))!=self.expert['refiner']):
            raise ValueError(('invalid batched native KV',keys.shape,self.mask.shape,attn.layer_idx))
        self.kv[attn.layer_idx]=(keys.detach(),values.detach())

    def finish_candidate(self,candidate):
        if (self.output is not None or not self.latent_used or list(self.kv)!=self.expert['layer_ids']
                or candidate.shape!=(self.b,32,26) or not torch.isfinite(candidate).all()):
            raise ValueError('invalid final decision')
        self.output=[]
        for r,(raw,length) in enumerate(zip(self.raws,self.lengths)):
            kv=[(k[r,:,-length:,:],v[r,:,-length:,:]) for k,v in self.kv.values()]
            self.output.append(dict(format='atom-l2-decision-v1',policy_id=self.expert['policy_id'],
                layer_ids=self.expert['layer_ids'],refiner=self.expert['refiner'],kv=kv,
                condition=self.condition[r],candidate=candidate.detach()[r],
                **{k:raw[k] for k in ('remaining_steps','episode_id','subtask_id','subtask','index')}))

    def hooks(self):
        # Only the process-local, single-threaded inference section uses these
        # aliases. Restore all native call sites before scalar replay or training.
        names=('begin_pass','observe_kv','integrate_flow','finish_candidate','cached_single_step_input')
        aliases={n:getattr(wallx,n) for n in names}
        targets=[m for name,m in tuple(sys.modules.items()) if m is not None and
                 (name.startswith('wall_x.') or m is wallx)]
        stack=ExitStack()
        for module in targets:
            for name,original in aliases.items():
                if vars(module).get(name) is original:
                    stack.enter_context(patch.object(module,name,getattr(self,name)))
        return stack

@torch.no_grad()
def replay(reader,items):
    """Independent prompt/state conversion, then a single left-padded prefill."""
    raws=[raw for _,raw in items]
    if not 1<=len(raws)<=32:raise ValueError('invalid local batch')
    policy=reader.policy
    wrapper=policy.model
    inputs=[]
    noise=[]
    lengths=[]
    with torch.random.fork_rng(devices=[reader.device]):
        for raw in raws:
            if raw['format']!='atom-l2-request-v2':raise ValueError('latent v2 only')
            obs=_observation_arrays(raw['observation'],store=False)
            with wallx.capture_decision(reader.expert,raw['remaining_steps'],obs,replay_flow=raw):
                torch.set_rng_state(raw['rng_state']['cpu'])
                torch.cuda.set_rng_state(raw['rng_state']['cuda'],reader.device)
                policy.update_obs(obs)
                observation,instruction,_=policy._pending
                policy._pending=None
                pre,post=wrapper._action_prompt(observation,instruction)
                mi=wrapper.construct_model_input([observation],[pre],[post])
                inputs.append(mi)
                lengths.append(mi['input_ids'].shape[1])
                noise.append(torch.randn((1,32,26),dtype=torch.float32,device=reader.device))
        maximum=max(lengths)
        pad=wrapper.model.processor.tokenizer.pad_token_id
        if pad is None:raise ValueError('no pad id')
        for mi,n in zip(inputs,lengths):
            for key,value in [('input_ids',pad),('attention_mask',0),('moe_token_types',False)]:
                mi[key]=F.pad(mi[key],(maximum-n,0),value=value)
        merged=wrapper._merge_model_inputs(inputs)
        ids,mask,actions=[merged[k] for k in ('input_ids','attention_mask','moe_token_types')]
        expected=torch.arange(maximum,device=mask.device)[None,:] >= (maximum-torch.tensor(lengths,device=mask.device)[:,None])
        if (ids.shape!=(len(raws),maximum) or not torch.equal(mask.bool(),expected)
                or not actions[:,-32:].all() or actions[:,:-32].any()):
            raise ValueError('bad action suffix or padding mask')
        cap=Capture(raws,reader.expert,lengths,mask)
        with cap.hooks():
            wrapper._generate_flow_from_model_input(merged,init_noise=torch.cat(noise))
        if not cap.output or len(cap.output)!=len(items):
            raise ValueError('no final capture')
        return cap.output
