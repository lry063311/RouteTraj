"""Portable single-GPU training. Defaults256x4; seed packs require opt-in."""
from pathlib import Path
import argparse,json,math,time
import torch
import numpy as np
from pipeline.models import ExperimentModel,MAE_SHA256
from pipeline.data import PortoDataset,read,sha
from pipeline.diffusion import schedule
from pipeline.training import seed_all,amp_mode,make_optimizer,EMA,SampleStream,update,validation,checkpoint_payload,save_checkpoint,restore_checkpoint
ROOT=Path(__file__).resolve().parent
def resolve(p):
    p=Path(p);return p if p.is_absolute() else ROOT/p
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--data');p.add_argument('--cache');p.add_argument('--output');p.add_argument('--max-updates',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--accumulation',type=int);p.add_argument('--amp',choices=['off','fp16','bf16']);p.add_argument('--allow-seed-data',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--checkpoint-every',type=int);p.add_argument('--validation-every',type=int);a=p.parse_args();config=read(resolve(a.config))
    for key,value in [('data',a.data),('cache',a.cache),('output',a.output),('batch_size',a.batch_size),('gradient_accumulation_steps',a.accumulation),('checkpoint_every',a.checkpoint_every),('validation_every',a.validation_every)]:
        if value is not None:config[key]=value
    if a.amp is not None:config['amp']=False if a.amp=='off' else a.amp
    config['checkpoint_policy']='latest_only'
    if config['batch_size']<1 or config['gradient_accumulation_steps']<1:raise ValueError('Positive batch/accumulation required')
    config['allow_seed_data']=bool(config.get('allow_seed_data') or a.allow_seed_data);data=resolve(config['data']);cache=resolve(config['cache']) if config.get('cache') else None;output=resolve(config['output'])
    manifest=read(data/'manifest.json')
    if not manifest.get('production_ready') and not config['allow_seed_data']:raise ValueError('Audited seed data cannot be used as formal Porto training; prepare production data or explicitly opt in for validation')
    if not manifest.get('production_ready') and a.max_updates is None:raise ValueError('Seed training requires explicit --max-updates')
    if (output/'result.json').exists():raise FileExistsError('Completed runs are immutable; choose a new output')
    if (output/'checkpoint.pt').exists() and not a.resume:raise FileExistsError('Checkpoint exists; resume explicitly')
    output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);device=torch.device(a.device);seed_all(config['seed']);model=ExperimentModel(config['model']).to(device);train=PortoDataset(data,'train',cache=cache,mae_hash=MAE_SHA256);val=PortoDataset(data,'val','known_route_control',cache=cache,mae_hash=MAE_SHA256);optimizer=make_optimizer(model,config);enabled,dtype=amp_mode(config,device);scaler=torch.amp.GradScaler('cuda',enabled=enabled and dtype==torch.float16);ema=EMA(model,config['ema_decay']);stream=SampleStream(len(train),config['seed']+1000);abar=schedule(model.kind,device);hist=np.zeros(500,np.int64);start=0
    if a.resume:start,hist=restore_checkpoint(output/'checkpoint.pt',model,optimizer,scaler,ema,stream,config,train)
    max_updates=a.max_updates or math.ceil(config['epochs']*len(train)/(config['batch_size']*config['gradient_accumulation_steps']))
    if max_updates<=start:raise ValueError('Requested end is not beyond checkpoint')
    effective=config['batch_size']*config['gradient_accumulation_steps'];runinfo=dict(config=config,effective_batch_size=effective,world_size=1,requested_updates=max_updates,data_manifest_sha256=sha(data/'manifest.json'),data_scope=manifest['scope'],mae_sha256=model.mae.identity,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,trainable_parameters=sum(p.numel() for p in model.denoiser.parameters() if p.requires_grad),shared_mae_frozen=True,test_targets_read=False)
    (output/'run_info.json').write_text(json.dumps(runinfo,indent=2),encoding='utf-8');print(json.dumps(runinfo),flush=True);started=time.perf_counter();last=None;best=float('inf')
    (output/'resolved_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if a.resume and (output/'best_validation.json').exists():best=read(output/'best_validation.json')['loss']
    try:
        with (output/'training.jsonl').open('a',encoding='utf-8') as log:
            for step in range(start+1,max_updates+1):
                milestones=config.get('scheduler',{}).get('milestones_epochs',[]);exposure=(step-1)*effective/len(train);factor=config.get('scheduler',{}).get('gamma',1.)**sum(exposure>=m for m in milestones)
                for group in optimizer.param_groups:group['lr']=config['lr']*factor
                last,h=update(model,train,optimizer,scaler,ema,stream,config,abar,device);hist+=h;record=dict(step=step,epoch=step*effective/len(train),lr=optimizer.param_groups[0]['lr'],**last,elapsed_s=time.perf_counter()-started)
                if step==1 or step%10==0 or step==max_updates:log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
                if step%config['validation_every']==0 or step==max_updates:
                    with ema.applied(model):score=validation(model,val,abar,device,config['validation_batch_size'],config['validation_limit'])
                    print('known-route validation denoising loss',step,score,flush=True)
                    if score<best:
                        best=score;(output/'best_validation.json').write_text(json.dumps(dict(step=step,loss=score,criterion='known-route denoising only; logged statistic, not checkpoint selection',weights_retained=False)),encoding='utf-8')
                if step%config['checkpoint_every']==0 or step==max_updates:save_checkpoint(output/'checkpoint.pt',checkpoint_payload(model,optimizer,scaler,ema,stream,config,step,hist,train))
        result=dict(status='TRAINING_RUN_COMPLETE',updates=max_updates,start_update=start,effective_batch_size=effective,best_known_route_denoise_loss=best,last_update=last,timestep_coverage=int((hist>0).sum()),data_scope=manifest['scope'],production_results=bool(manifest.get('production_ready')),elapsed_s=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,test_targets_read=False);np.save(output/'timestep_histogram.npy',hist);(output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
    except Exception as error:
        (output/'failure.json').write_text(json.dumps(dict(type=type(error).__name__,message=str(error),batch_size=config['batch_size'],gradient_accumulation_steps=config['gradient_accumulation_steps'],automatic_batch_downscaling=False),indent=2),encoding='utf-8');raise
if __name__=='__main__':main()
