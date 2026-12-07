"""Independent formula and whole-engine gates, exclusively on synthetic source fixtures."""
from pathlib import Path
import json,math,tempfile
import numpy as np
import torch
import torch.nn.functional as F
from model import OriginalWater,METHODS,auxiliary
from engine import initialize,seed_all,state_hash,common_state,fit,predict
from corpus import DOMAINS,sha,write_json

def run(root):
    root=Path(root);seed_all(20261117)
    water=OriginalWater().cuda();water.eval();z=torch.randn(5,32,device='cuda',requires_grad=True);R=torch.randn(5,128,device='cuda')
    prepared=water.prepare();wm,w1,w2,s,gamma=prepared
    literal=(R+s*(F.gelu(z@w1.T+water.g1.bias)@w2.T+water.g2.bias))@wm.T+water.mu.bias
    actual=water.step(z,R,prepared)
    assert torch.allclose(actual,literal,atol=1e-6,rtol=1e-6)
    grad_a=torch.autograd.grad(actual.square().sum(),z,retain_graph=True)[0]
    grad_b=torch.autograd.grad(literal.square().sum(),z)[0]
    assert torch.allclose(grad_a,grad_b,atol=1e-6,rtol=1e-5)
    z2=torch.randn_like(z);ratio=float(((water.step(z,R,prepared)-water.step(z2,R,prepared)).norm(dim=-1)/(z-z2).norm(dim=-1)).max().detach())
    assert ratio<=float(gamma)+1e-6 and float(gamma)<1
    jac=torch.autograd.functional.jacobian(lambda t:water.step(t[None],R[:1],water.prepare())[0],z[0].detach())
    jac_norm=float(torch.linalg.matrix_norm(jac,2));assert jac_norm<=float(gamma)+1e-6
    hashes={};method_checks={}
    inputs=torch.randn(12,13,3584,device='cuda',dtype=torch.float16);labels=torch.arange(12,device='cuda')%3
    reference=initialize('original',11,4).eval();baseline_state=reference.state_dict()
    for method in METHODS:
        model=initialize(method,11,4);hashes[method]=state_hash(common_state(model))
        for key,value in model.state_dict().items():
            if method=='no_community' and key=='society.community_mask':continue
            if key in baseline_state and value.shape==baseline_state[key].shape:assert torch.equal(value,baseline_state[key]),key
        model.train();logits,audit=model(inputs,.5);loss=F.cross_entropy(logits,labels)+auxiliary(audit,method,.5)
        if method=='dann_dg':loss=loss+.1*F.cross_entropy(audit['domain_logits'],torch.arange(12,device='cuda')%4)
        loss.backward();assert torch.isfinite(loss)
        assert model.projection[0].weight.grad is not None and torch.isfinite(model.projection[0].weight.grad).all()
        model.eval();before=state_hash(model.state_dict())
        with torch.inference_mode():a=model(inputs,1.)[0];b=model(inputs,1.)[0]
        assert torch.equal(a,b) and state_hash(model.state_dict())==before
        method_checks[method]=dict(finite_backward=True,deterministic_eval=True,eval_state_unchanged=True,parameters=sum(p.numel() for p in model.parameters()))
        del model
    assert len(set(hashes.values()))==1
    # Whole engine gets synthetic files with the same schema, never target examples.
    fixture=root/'integration_fixtures';cache=fixture/'cache';cache.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(11)
    for domain in DOMAINS:
        for split in ['train','dev']:
            prefix=cache/(domain+'_'+split);n=24
            np.save(str(prefix)+'.features.npy',rng.normal(size=(n,13,3584)).astype(np.float16))
            rows=[dict(y=i%3,genre=domain,group=f'{domain}_{split}_{i}',pair=f'{domain}_{split}_{i}',id=str(i),raw_split=split,raw_line=i+1) for i in range(n)]
            write_json(str(prefix)+'.labels.json',rows)
            write_json(prefix.with_suffix('.json'),dict(rows=n,features_sha256=sha(str(prefix)+'.features.npy')))
    integration={}
    for method in ['erm','capacity','dann_dg','coral','groupdro','original']:
        receipt=fit(fixture,method,DOMAINS[1:],.001,11,1,24,fixture/'runs'/method,'final',DOMAINS[0])
        integration[method]=dict(exact_reload=receipt['exact_reload'],exposure_sha256=receipt['exposure_sha256'])
    assert len({r['exposure_sha256'] for r in integration.values()})==1
    result=dict(passed=True,scope='Formula and synthetic integration checks; not an accuracy benchmark',
                literal_formula_matches=True,literal_gradient_matches=True,gamma_upper_bound=float(gamma.detach()),
                observed_pair_contraction=ratio,jacobian_norm=jac_norm,paired_common_initialization=True,
                methods=method_checks,engine=integration)
    write_json(root/'checks.json',result);return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(run(a.root)))
