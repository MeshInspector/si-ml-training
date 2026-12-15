from __future__ import annotations

import os
import copy
import statistics
import time
import torch

from .config import resolve_path
from .data import ArticulationDataset, collate, collate_raw, load_prepared
from .engine import device_for, loader, prepare_batch, precision_for, selected_records
from .geometry import losses
from .model import ArticulationModel


def _memory_mb(device):
    if device.type == 'cuda': return torch.cuda.max_memory_allocated(device)/1024**2
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss/1024**2
    except ImportError:
        return None


def benchmark(cfg, training_step=False, warmup=5, repeats=30):
    cfg=copy.deepcopy(cfg)
    if not training_step: cfg.train.batch_size=1
    device=device_for(cfg.train.device)
    if device.type=='cpu':
        torch.set_num_threads(2)
        try: torch.set_num_interop_threads(1)
        except RuntimeError: pass
    manifest,split=load_prepared(cfg)
    records=selected_records(manifest,split,'train' if training_step else 'val')
    dataset=ArticulationDataset(records,resolve_path(cfg.data.root),cfg.features,cfg.loss.train_points if training_step else cfg.loss.eval_points,
        training=training_step,seed=cfg.experiment.seed,maps=manifest['fdi_maps'],raw=cfg.train.gpu_preprocessing,
        projection=manifest['projection'],model=cfg.model,augmentation=cfg.augmentation)
    model=ArticulationModel(cfg,pretrained=False,fdi_maps=manifest['fdi_maps']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.train.learning_rate,weight_decay=cfg.train.weight_decay) if training_step else None
    precision,amp_dtype=precision_for(cfg,device)
    scaler=torch.amp.GradScaler('cuda',enabled=training_step and precision=='fp16')
    iterator=iter(loader(dataset,cfg,device)); raw=next(iterator)
    timings=[]
    for iteration in range(warmup+repeats):
        batch=prepare_batch(raw,dataset,device,augment=training_step)
        if device.type=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        if training_step:
            model.train(); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_dtype is not None): prediction=model(batch)
            loss=losses(prediction,batch,cfg.loss)['total']; scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        else:
            model.eval()
            with torch.inference_mode(): model(batch)
        if device.type=='cuda': torch.cuda.synchronize()
        elapsed=(time.perf_counter()-started)*1000
        if iteration>=warmup: timings.append(elapsed)
    values=sorted(timings)
    p95=values[min(len(values)-1,max(0,int(.95*len(values))-1))]
    cuda_memory = None
    if device.type == 'cuda':
        free,total=torch.cuda.mem_get_info(device); cuda_memory={'free_mb':free/1024**2,'total_mb':total/1024**2,'free_fraction':free/total}
    return {'mode':'training_step' if training_step else 'cpu_fp32_batch1','device':str(device),'precision':precision if training_step else 'fp32',
            'batch_size':int(raw['quaternion'].shape[0]),'warmup':warmup,'repeats':repeats,
            'latency_ms':{'median':statistics.median(values),'p95':p95},
            'samples_per_second':1000*int(raw['quaternion'].shape[0])/statistics.median(values),
            'parameters':sum(p.numel() for p in model.parameters()),'memory_mb':_memory_mb(device),'cuda_memory_after':cuda_memory}
