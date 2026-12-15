"""Step-based training with optional validation-plateau stopping."""
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from arguments import args
from dataloader.dataset import PairedPolarizationDataset
from utils.net import UPDem
from utils.initialization import Init_interp,generate_edge_mask
from utils.losses import SelfSimilarityLoss,polar_loss

def save_atomic(payload,path):
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp)
    for _ in range(120):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(0.5)
    raise RuntimeError(f'Cannot replace checkpoint: {path}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root',action='append',required=True)
    p.add_argument('--val-root',action='append',required=True,help='Independent validation scenes; never the test set')
    p.add_argument('--output-dir',default='outputs/adaptive')
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=24)
    p.add_argument('--learning-rate',type=float,default=1e-4);p.add_argument('--noise',type=float,default=0.04)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--early-stop',action='store_true',help='Use validation plateau LR/stopping instead of fixed LR milestones')
    p.add_argument('--lr-milestones',type=int,nargs='*',default=[50000,75000])
    p.add_argument('--mse-steps',type=int,default=50)
    p.add_argument('--polar-steps',type=int,default=155)
    p.add_argument('--min-steps',type=int,default=1000);p.add_argument('--max-steps',type=int,default=100000)
    p.add_argument('--patience',type=int,default=10,help='Validation checks without >=min-delta improvement')
    p.add_argument('--min-delta',type=float,default=0.02)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--resume',type=Path)
    o=p.parse_args()
    if min(o.batch_size,o.eval_every,o.min_steps,o.max_steps,o.patience)<1 or (o.early_stop and o.min_steps>o.max_steps) or o.min_delta<=0 or o.learning_rate<=0 or o.noise<0:p.error('Invalid budget, patience, learning rate, noise or min-delta')
    if not 0<=o.mse_steps<=o.polar_steps:p.error('Require 0 <= mse-steps <= polar-steps')
    if any(v<=0 for v in o.lr_milestones) or sorted(set(o.lr_milestones))!=o.lr_milestones:p.error('LR milestones must be positive, unique and increasing')
    random.seed(o.seed);np.random.seed(o.seed);torch.manual_seed(o.seed)
    torch.set_num_threads(4);device=torch.device(o.device)
    train=PairedPolarizationDataset(o.train_root,crop_size=128)
    val=PairedPolarizationDataset(o.val_root)
    # Reject shared physical scene paths, including symlink aliases.
    tr={str(files[0].resolve()) for files,_ in train.scenes}
    if tr & {str(files[0].resolve()) for files,_ in val.scenes}:raise ValueError('Train and validation scenes overlap')
    # Fixed center crops preserve CPFA phase and make validation affordable/repeatable.
    probes=[]
    for x in val:
        h,w=x.shape[-2:]
        if min(h,w)<128:raise ValueError('Validation scenes must be at least 128x128')
        y=((h-128)//2)//4*4;z=((w-128)//2)//4*4;probes.append(x[:,y:y+128,z:z+128])
    loader=DataLoader(train,batch_size=o.batch_size,shuffle=True,num_workers=0)
    model=UPDem(img_channels=12,in_channels=128,out_channels=128,kernel_size=3,ista_iters=7,act='prelu').to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=o.learning_rate)
    init=Init_interp(phase='train');sim=SelfSimilarityLoss().to(device)
    out=Path(o.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'latest.pth').exists() and not o.resume:raise ValueError('Output contains a checkpoint; use --resume or a new directory')
    step=0;best=-float('inf');anchor=-float('inf');stale=0;reductions=0;converged=False
    if o.resume:
        ck=torch.load(o.resume,map_location='cpu',weights_only=True)
        for key in ('min_steps','eval_every','patience','min_delta','batch_size','train_root','val_root','noise','learning_rate','seed','early_stop','lr_milestones','mse_steps','polar_steps'):
            if ck['config'][key]!=vars(o)[key]:raise ValueError(f'Resume configuration mismatch: {key}')
        model.load_state_dict(ck['model_state_dict']);optimizer.load_state_dict(ck['optimizer_state_dict'])
        step=ck['step'];best=ck['best'];anchor=ck['anchor'];stale=ck['stale'];reductions=ck['reductions']
        random.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng'])
        if torch.cuda.is_available() and ck['cuda_rng']:torch.cuda.set_rng_state_all(ck['cuda_rng'])
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(o).items()}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'split_manifest.json').write_text(json.dumps({'train':[[str(p.resolve()) for p in files] for files,_ in train.scenes],'validation':[[str(p.resolve()) for p in files] for files,_ in val.scenes]},indent=2))
    print(f'TRAIN scenes={len(train)} validation={len(val)} updates/pass={len(loader)} start_step={step}',flush=True)
    # Checkpoints are at validation boundaries. Resume restarts the shuffled data pass;
    # optimizer, step, LR and random states are restored, not the sampler cursor.
    with (out/'history.csv').open('a',newline='',buffering=1) as f:
        writer=csv.writer(f)
        if f.tell()==0:writer.writerow(['step','loss','validation_cpsnr','lr','reductions','stale'])
        while step<o.max_steps and not converged:
            for batch in loader:
                model.train();batch=batch.to(device);mask,_=generate_edge_mask(batch)
                low,midgt=init(batch);_,grad=generate_edge_mask(midgt)
                mid,pred=model(low+torch.randn_like(low)*o.noise*grad)
                mse=(mid-midgt).square().mean()+(pred-batch).square().mean()
                # Original PIDSR108/24 phase boundaries expressed as updates.
                if step<o.mse_steps:loss=10*mse
                elif step<o.polar_steps:loss=10*mse+polar_loss(mid,midgt)+polar_loss(pred,batch)
                else:loss=100*sim(batch,pred,mask)+polar_loss(mid,midgt)+polar_loss(pred,batch)
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss step={step}')
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();step+=1
                if not o.early_stop and step in o.lr_milestones:
                    for group in optimizer.param_groups:group['lr']*=0.1
                print(f'step={step} loss={loss.item():.6f} lr={optimizer.param_groups[0]["lr"]:.3g}',flush=True)
                if step%o.eval_every and step<o.max_steps:continue
                model.eval();scores=[]
                with torch.inference_mode():
                    for x in probes:
                        x=x.unsqueeze(0).to(device);low,_=init(x);_,pred=model(low)
                        if not torch.isfinite(pred).all():raise RuntimeError('Nonfinite validation output')
                        scores.append((-10*torch.log10((pred.clamp(0,1)-x).square().mean().clamp_min(1e-15))).item())
                score=sum(scores)/len(scores);improved=score>best;best=max(best,score)
                if step<o.min_steps or score>anchor+o.min_delta:anchor=score;stale=0
                else:stale+=1
                if o.early_stop and stale>=o.patience:
                    if reductions>=2:converged=True
                    else:
                        reductions+=1;stale=0;anchor=score
                        for group in optimizer.param_groups:group['lr']*=0.3
                writer.writerow([step,loss.item(),score,optimizer.param_groups[0]['lr'],reductions,stale])
                status=dict(step=step,validation_cpsnr=score,best=best,reductions=reductions,stale=stale,converged=converged,budget_exhausted=step>=o.max_steps and not converged)
                (out/'status.json').write_text(json.dumps(status,indent=2));print('VALIDATION '+json.dumps(status),flush=True)
                ck=dict(model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),step=step,best=best,anchor=anchor,stale=stale,reductions=reductions,config=config,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
                save_atomic(ck,out/'latest.pth')
                if improved:save_atomic(ck,out/'best.pth')
                if step>=o.max_steps or converged:break
    print('VALIDATION_PLATEAU_REACHED' if converged else ('BUDGET_EXHAUSTED_CONVERGENCE_UNCONFIRMED' if o.early_stop else 'FIXED_STEP_BUDGET_COMPLETED_CONVERGENCE_NOT_ASSERTED'),flush=True)
if __name__=='__main__':main()
