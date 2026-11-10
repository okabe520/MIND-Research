"""One disposable real-data Adam step: inspect every trainable tensor."""
import json
from run import load, seed, inputs, gradient_record, ROOT, OLD, FullMINER, torch, np, F

seed()
data,ti,tm,cats,cv=load()
model=FullMINER(cats,cv,checkpointing=True).cuda().train()
optimizer=torch.optim.Adam(model.parameters(),lr=2e-5,foreach=False)
groups=np.load(OLD/'groups_epoch0.npy')
selected=[]
for g in groups:
    if len(data['events']['train'][int(g[0])]['h'])==50:
        selected.append(g)
        if len(selected)==2:break
hi,ci=inputs(np.asarray(selected),data['events']['train'])
scores,reg=model(hi,ci,ti,tm)
ce=F.cross_entropy(scores,torch.zeros(len(selected),device='cuda',dtype=torch.long))
loss=ce+.8*reg.mean();loss.backward()
gradients=gradient_record(model)
# CPU snapshots avoid consuming an additional 440MB of device memory.
before={name:p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}
optimizer.step();torch.cuda.synchronize()
updates={name:float((p.detach().cpu()-before[name]).norm()) for name,p in model.named_parameters() if p.requires_grad}
assert all(v>0 for v in updates.values()),{k:v for k,v in updates.items() if v==0}
result=dict(all_trainable_tensors_receive_finite_gradients=True,
    all_trainable_tensors_change_after_Adam=True,trainable_tensor_count=len(updates),
    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    bert_encoder_blocks=12,loss=float(loss.detach()),ce=float(ce.detach()),regularizer=float(reg.mean().detach()),
    gradient_norms=gradients,update_norms=updates,probe_only=True,checkpoint_saved=False,
    interpretation='One real-data correctness step, not five-epoch training or ranking-quality evidence')
(ROOT/'full_parameter_update_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['gradient_norms','update_norms']}),flush=True)
