"""Check full-BERT checkpoint recomputation with preserved dropout RNG."""
import json
from run import load, inputs, ROOT, OLD, FullMINER, torch, np, F

data,ti,tm,cats,cv=load()
model=FullMINER(cats,cv,checkpointing=True).cuda().train()
gg=np.load(OLD/'groups_epoch0.npy')
hi,ci=inputs(gg[:1],data['events']['train'])
torch.manual_seed(4390);torch.cuda.manual_seed_all(4390)
s,r=model(hi,ci,ti,tm);loss=F.cross_entropy(s,torch.zeros(1,dtype=torch.long,device='cuda'))+.8*r.mean()
loss.backward()
reference_loss=float(loss.detach())
reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()}
model.zero_grad(set_to_none=True);model.bert.gradient_checkpointing_disable()
torch.manual_seed(4390);torch.cuda.manual_seed_all(4390)
s,r=model(hi,ci,ti,tm);loss=F.cross_entropy(s,torch.zeros(1,dtype=torch.long,device='cuda'))+.8*r.mean()
loss.backward()
errors={n:float((p.grad.detach().cpu()-reference[n]).abs().max()) for n,p in model.named_parameters()}
ok=all(torch.allclose(p.grad.detach().cpu(),reference[n],rtol=1e-3,atol=1e-5) for n,p in model.named_parameters())
assert ok,errors
result=dict(checkpoint_on_loss=reference_loss,checkpoint_off_loss=float(loss.detach()),
    full_BERT_dropout_RNG_recomputation_gradients_agree=True,atol=1e-5,rtol=1e-3,
    max_absolute_gradient_error=max(errors.values()),per_tensor_errors=errors,
    actual_representative_examples=1,not_a_training_run=True)
(ROOT/'checkpoint_equivalence.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='per_tensor_errors'}),flush=True)
