from pathlib import Path
import contextlib,copy,json,math,os,random,time
import numpy as np
import torch
from .data import collate,sha
from .diffusion import schedule,forward_noise,loss,sample,decode

class EMA:
    def __init__(self,model,decay):self.decay=decay;self.shadow={k:v.detach().clone() for k,v in model.denoiser.state_dict().items()}
    @torch.no_grad()
    def update(self,model):
        for k,v in model.denoiser.state_dict().items():
            if v.is_floating_point():self.shadow[k].lerp_(v,1-self.decay)
            else:self.shadow[k].copy_(v)
    @contextlib.contextmanager
    def applied(self,model):
        state={k:v.detach().clone() for k,v in model.denoiser.state_dict().items()};model.denoiser.load_state_dict(self.shadow)
        try:yield
        finally:model.denoiser.load_state_dict(state)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
class SampleStream:
    """Shuffled full-dataset passes with a saved permutation and cursor."""
    def __init__(self,n,seed):self.n=n;self.rng=np.random.RandomState(seed);self.order=self.rng.permutation(n);self.cursor=0;self.epochs=0
    def draw(self,count):
        result=[]
        while count:
            take=min(count,self.n-self.cursor);result.extend(self.order[self.cursor:self.cursor+take]);self.cursor+=take;count-=take
            if self.cursor==self.n:self.order=self.rng.permutation(self.n);self.cursor=0;self.epochs+=1
        return result
    def get_state(self):return dict(n=self.n,rng=self.rng.get_state(),order=self.order.copy(),cursor=self.cursor,epochs=self.epochs)
    def set_state(self,state):
        if state['n']!=self.n:raise ValueError('Sampler length changed')
        self.rng.set_state(state['rng']);self.order=state['order'].copy();self.cursor=state['cursor'];self.epochs=state['epochs']
def amp_mode(config,device):
    requested=config.get('amp',False)
    if not requested:return False,torch.float32
    if device.type!='cuda':raise ValueError('AMP override requires CUDA')
    if requested=='bf16' and not torch.cuda.is_bf16_supported():raise ValueError('BF16 unavailable')
    return True,torch.bfloat16 if requested=='bf16' else torch.float16
def make_optimizer(model,config):return torch.optim.AdamW(model.denoiser.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
def update(model,dataset,optimizer,scaler,ema,rng,config,a,device):
    model.train();optimizer.zero_grad(set_to_none=True);batch=config['batch_size'];acc=config['gradient_accumulation_steps'];hist=np.zeros(500,np.int64);total=0.;paths={};enabled,dtype=amp_mode(config,device);valid_points=0
    # Normalize over all valid points of the accumulated effective batch, not
    # over unequal microbatch means. IDs/noise remain recoverable from RNG state.
    groups=[rng.draw(batch) for _ in range(acc)]
    batches=[collate([dataset[i] for i in group]) for group in groups];denominator=sum(int(b['loss_mask'].sum()) for b in batches)
    for b in batches:
        c=b['condition'].to(device);x0=b['x0_sd' if model.kind=='anchor' else 'x0_xy'].to(device);mask=b['loss_mask'].to(device);t=torch.randint(0,500,(len(x0),),device=device);noise=torch.randn_like(x0);hist+=np.bincount(t.cpu().numpy(),minlength=500);xt=forward_noise(x0,t,a,noise)
        with torch.autocast(device_type=device.type,dtype=dtype,enabled=enabled):pred=model(xt,t,c)
        value=loss(model.kind,pred,x0,noise,mask);weight=int(mask.sum())/denominator;weighted=value*weight
        if not torch.isfinite(weighted):raise FloatingPointError('Nonfinite objective')
        scaler.scale(weighted).backward();total+=float(value.detach())*weight;valid_points+=int(mask.sum())
    scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(),config['clip_grad_norm'])
    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite generator gradient')
    for prefix in (['road_projector','blocks.0.cross_attn','blocks.0.route_fusion','coarse_head'] if model.kind=='anchor' else ['unet.attr_embed','unet.input_blocks.0','unet.out']):
        values=[p.grad.detach().float().square().sum() for n,p in model.denoiser.named_parameters() if n.startswith(prefix) and p.grad is not None];paths[prefix]=float(torch.stack(values).sum().sqrt()) if values else 0.
    if any(p.grad is not None for p in model.mae.parameters()) or model.mae.training:raise RuntimeError('Frozen MAE received gradients or changed mode')
    scaler.step(optimizer);scaler.update();ema.update(model)
    return dict(loss=total,gradient_norm_before_clip=float(norm),gradient_paths=paths,reliable_points=valid_points,examples=batch*acc),hist

def checkpoint_payload(model,optimizer,scaler,ema,rng,config,step,hist,dataset):
    return dict(format_version=1,kind=model.kind,denoiser=model.denoiser.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),ema=ema.shadow,ema_decay=ema.decay,data_rng=rng.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,config=config,step=step,timestep_histogram=hist,mae_sha256=model.mae.identity,data_manifest_sha256=sha(dataset.root/'manifest.json'))
def save_checkpoint(path,payload):
    path=Path(path);temp=path.with_suffix('.tmp');torch.save(payload,temp);os.replace(temp,path)
def restore_checkpoint(path,model,optimizer,scaler,ema,rng,config,dataset):
    cp=torch.load(path,map_location='cpu',weights_only=False)
    if cp['kind']!=model.kind or cp['mae_sha256']!=model.mae.identity or cp['data_manifest_sha256']!=sha(dataset.root/'manifest.json'):raise ValueError('Resume identity mismatch')
    for key in ['batch_size','gradient_accumulation_steps','lr','weight_decay','amp','seed','ema_decay']:
        if cp['config'][key]!=config[key]:raise ValueError(f'Resume configuration changed: {key}')
    model.denoiser.load_state_dict(cp['denoiser']);optimizer.load_state_dict(cp['optimizer']);scaler.load_state_dict(cp['scaler']);ema.shadow={k:v.to(next(model.parameters()).device) for k,v in cp['ema'].items()};rng.set_state(cp['data_rng']);random.setstate(cp['python_rng']);np.random.set_state(cp['numpy_rng']);torch.set_rng_state(cp['torch_rng'])
    if cp['cuda_rng'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(cp['cuda_rng'])
    return cp['step'],cp['timestep_histogram']

@torch.no_grad()
def validation(model,dataset,a,device,batch_size=64,limit=512):
    model.eval();generator=torch.Generator(device=device).manual_seed(9042);total=0.;denominator=0
    for start in range(0,min(len(dataset),limit),batch_size):
        b=collate([dataset[i] for i in range(start,min(start+batch_size,len(dataset),limit))]);c=b['condition'].to(device);x=b['x0_sd' if model.kind=='anchor' else 'x0_xy'].to(device);m=b['loss_mask'].to(device);t=torch.randint(0,500,(len(x),),device=device,generator=generator);noise=torch.randn(x.shape,device=device,generator=generator);pred=model(forward_noise(x,t,a,noise),t,c);value=loss(model.kind,pred,x,noise,m);total+=float(value)*int(m.sum());denominator+=int(m.sum())
    return total/denominator
