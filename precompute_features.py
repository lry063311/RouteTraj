from pathlib import Path
import argparse,json
import torch
import numpy as np
from pipeline.data import PortoDataset,collate,sha
from pipeline.models import FrozenRoadMAE,MAE_SHA256

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/porto_seed_v2');p.add_argument('--out',default='cache/porto_seed_v2');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--batch-size',type=int,default=256);a=p.parse_args();torch.set_num_threads(4);root=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);model=FrozenRoadMAE().to(a.device)
    for name,split,mode in [('train','train','main'),('val_control','val','known_route_control'),('val_main','val','main')]:
        if (out/f'{name}.json').exists():raise FileExistsError('Cache exists; choose a new output directory')
        dataset=PortoDataset(root,split,mode);filename=f'{name}.npy';array=np.lib.format.open_memmap(out/filename,mode='w+',dtype=np.float32,shape=(len(dataset),41,128));ids=[]
        for start in range(0,len(dataset),a.batch_size):
            c=collate([dataset[i] for i in range(start,min(start+a.batch_size,len(dataset)))])['condition'].to(a.device)
            with torch.no_grad():features=model(c.road_segments).cpu().numpy()
            array[start:start+len(features)]=features;ids.extend(c.sample_ids.tolist())
        array.flush();metadata=dict(data_manifest_sha256=sha(root/'manifest.json'),mae_sha256=MAE_SHA256,array_file=filename,array_sha256=sha(out/filename),sample_ids=ids,raw_features='ordered CLS+40 local tokens, float32, no shuffle, frozen eval',split=split,mode=mode)
        (out/f'{name}.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8');print(name,len(dataset),flush=True)
if __name__=='__main__':main()
