import torch
import torch.nn.functional as F
from .contracts import require_conditions

def schedule(kind,device='cpu'):
    a=torch.cumprod(1-torch.linspace(.0001,.02 if kind=='anchor' else .05,500,dtype=torch.float64),0)
    if kind=='anchor':
        root=a.sqrt();root=(root-root[-1])*root[0]/(root[0]-root[-1]);a=root.square()
    return a.float().to(device)
def forward_noise(x,t,a,noise):
    at=a[t,None,None];return at.sqrt()*x+(1-at).sqrt()*noise
def loss(kind,pred,x0,noise,mask):
    if mask.dtype!=torch.bool or not mask.any():raise ValueError('Reliable mask required')
    per=F.smooth_l1_loss(pred.float(),x0.float(),reduction='none') if kind=='anchor' else (pred.float()-noise.float()).square()
    return (per*mask[:,None]).sum()/(2*mask.sum())
@torch.no_grad()
def sample(model,c,a,steps=None,seed=42):
    require_conditions(c);c=model.encoded(c);steps=steps or (1 if model.kind=='anchor' else 100)
    if not 1<=steps<=500:raise ValueError('NFE outside1..500')
    device=c.attributes.device;generator=torch.Generator(device=device).manual_seed(seed);x=torch.randn(len(c.sample_ids),2,200,device=device,generator=generator);times=torch.linspace(499,0,steps,device=device).round().long().tolist() if steps>1 else [499]
    for j,t in enumerate(times):
        output=model(x,torch.full((len(x),),t,device=device,dtype=torch.long),c).float()
        if model.kind=='anchor':x0=output;eps=(x-a[t].sqrt()*x0)/(1-a[t]).sqrt().clamp_min(1e-8)
        else:eps=output;x0=(x-(1-a[t]).sqrt()*eps)/a[t].sqrt()
        x=x0 if j==len(times)-1 else a[times[j+1]].sqrt()*x0+(1-a[times[j+1]]).sqrt()*eps
    raw=x
    x=x.clamp(-5,5) if model.kind=='control' else x
    return x,dict(nfe=len(times),timesteps=times,eta=0,seed=seed,prediction_type='x0' if model.kind=='anchor' else 'epsilon',terminal_alpha_bar=float(a[-1]),final_clip_fraction=float((raw!=x).float().mean()))

def decode(kind,z,c,stats,apply_od=True):
    if kind=='control':
        center=z.new_tensor(stats['xy_center_m'],dtype=torch.float64);scale=z.new_tensor(stats['xy_scale_m'],dtype=torch.float64);xy=z.transpose(1,2).double()*scale+center
    else:
        decoded=[];u=(z[:,0].double()+1)/2;d=z[:,1].double()*stats['d_scale_m']+stats['d_center_m']
        for i,route in enumerate(c.routes):
            r=torch.as_tensor(route,device=z.device,dtype=torch.float64);v=r[1:]-r[:-1];length=torch.linalg.vector_norm(v,dim=1)
            if bool((length<=1e-7).any()):raise ValueError('Degenerate route')
            cum=torch.cat([length.new_zeros(1),length.cumsum(0)]);s=u[i].clamp(0,1)*cum[-1];j=(torch.searchsorted(cum,s,right=True)-1).clamp(0,len(length)-1);t=v[j]/length[j,None];normal=torch.stack([-t[:,1],t[:,0]],1);decoded.append(r[j]+(s-cum[j])[:,None]*t+d[i,:,None]*normal)
        xy=torch.stack(decoded)
    if apply_od:xy=torch.cat([c.od_xy[:,:1].double(),xy[:,1:-1],c.od_xy[:,1:].double()],1)
    return xy
