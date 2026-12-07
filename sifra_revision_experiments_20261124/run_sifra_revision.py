"""SIFRA review experiments: freeze -> smoke -> train -> independent verification."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random
import sys
import time

from protocol import (VERSION, TEST_SOURCES, HammingIndex, canonical_hash,
                      digest, make_jobs, validate_config, write_new)

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_config(path):
    sys.path.insert(0, str(HERE.parent))
    from sifra.paths import resolve_config
    return validate_config(resolve_config(read(path)))


def packages(c):
    root = str(Path(c['root']).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import numpy as np
    import torch
    from PIL import Image
    from sifra import datasets
    from sifra.models import zoo
    import sifra_primitives as fp
    return np, torch, Image, datasets, zoo, fp


def seed_all(seed, torch, np):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def require_gpu(torch):
    if not torch.cuda.is_available():
        raise RuntimeError('Run prepare/smoke/train on a GPU allocation, not the login node')
    return torch.device('cuda:0')


def secret(c):
    value = Path(c['secret_file']).read_bytes().strip()
    if len(value) < 16:
        raise ValueError('Secret file needs at least 16 non-whitespace bytes')
    return value


def initialize(args):
    root = args.root.resolve()
    c = dict(version=VERSION, root=str(root), victim_dir=str(args.victim.resolve()),
             raw_transferset=str(args.transferset.resolve()),
             secret_file=str(args.secret_file.resolve()), output=str(args.output.resolve()),
             classes=10, payload_bits=40, bits_per_class=4, candidate_count=1000,
             mix_strength=.20, alpha=.001, minimum_trials=30, minimum_score_gap=.03,
             budget=50000, epochs=30, batch_size=32, lr=.1, momentum=.5,
             lr_step=10, lr_gamma=.5, weight_decay=0., initialization='random',
             dhash_radius=4, selection_seed=20261124, calibration_samples=1000,
             test_samples_per_source=2000)
    validate_config(c)
    write_new(args.config, c)
    print('[INIT] Review paths. No training or dataset access was performed.')


def preflight(c):
    np, torch, _, datasets, zoo, fp = packages(c)
    files = [Path(c['victim_dir'])/'checkpoint.pth.tar',
             Path(c['victim_dir'])/'params.json', Path(c['raw_transferset']),
             Path(c['root'])/'sifra/models/zoo.py', HERE/'sifra_primitives.py',
             HERE/'protocol.py', Path(__file__)]
    for subdir in ('sifra/models','sifra/datasets'):
        files.extend(sorted((Path(c['root'])/subdir).rglob('*.py')))
    files=list(dict.fromkeys(files))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    secret(c)
    victim_params = read(Path(c['victim_dir'])/'params.json')
    declared_arch = victim_params.get('model_arch', victim_params.get('arch'))
    if declared_arch is not None and declared_arch != 'vgg16_bn':
        raise ValueError('This package requires the matched CIFAR10 VGG16-BN victim')
    source = Path(c['root'])/'sifra/victim/sifra_fingerprint_v2.py'
    if not source.is_file() or digest(source) != digest(HERE/'sifra_primitives.py'):
        raise RuntimeError('Server fingerprint source differs from the bundled original. '
                           'Review the difference before running this protocol.')
    report = dict(version=VERSION, config_hash=canonical_hash(c),
                  files={str(p):digest(p) for p in files}, secret_sha256=digest(c['secret_file']),
                  python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__,
                  cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                  dataset_module=str(Path(datasets.__file__).resolve()),
                  dataset_init_sha256=digest(datasets.__file__),
                  model_module=str(Path(zoo.__file__).resolve()),
                  model_factory_sha256=digest(zoo.__file__))
    print('[PREFLIGHT]', json.dumps(report, indent=2))
    return report


def image(raw, np, torch, Image):
    if isinstance(raw, (str, Path)):
        with Image.open(raw) as im:
            return im.convert('RGB').copy()
    if isinstance(raw, Image.Image):
        return raw.convert('RGB')
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().numpy()
    a = np.asarray(raw)
    if a.dtype != np.uint8:
        raise ValueError('Raw uint8 pixels are required; normalized float samples cannot be audited')
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = a.transpose(1,2,0)
    return Image.fromarray(a).convert('RGB')


def pixel_hash(im):
    import hashlib
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()


def tensor_hash(x):
    import hashlib
    a=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()


def state_hash(state):
    return canonical_hash({name:tensor_hash(value) for name,value in sorted(state.items())})


def dhash(im, np):
    a=np.asarray(im.convert('L').resize((9,8)))
    value=0
    for bit in (a[:,1:] > a[:,:-1]).reshape(-1):
        value=(value<<1)|int(bit)
    return value


def net(c, torch, zoo, checkpoint=None):
    model=zoo.get_net('vgg16_bn','cifar',num_classes=10)
    if checkpoint is not None:
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
        state=ckpt.get('state_dict',ckpt)
        if state and all(k.startswith('module.') for k in state):
            state={k[7:]:v for k,v in state.items()}
        model.load_state_dict(state,strict=True)
    return model


def predict(model, inputs, torch, device, batch=128):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x.to(device)).softmax(1).cpu() for x in inputs.split(batch)])


def prepare(c):
    report=preflight(c)
    np,torch,Image,datasets,zoo,_=packages(c)
    device=require_gpu(torch)
    out=Path(c['output'])/'frozen'
    out.mkdir(parents=True,exist_ok=False)
    # A failure leaves an incomplete directory for audit, never a silently resampled test set.
    seed_all(c['selection_seed'],torch,np)
    samples=torch.load(c['raw_transferset'],map_location='cpu',weights_only=False)
    if not isinstance(samples,(list,tuple)) or len(samples)!=c['budget']:
        raise ValueError('Expected exactly 50,000 raw transfer samples')
    transform=datasets.modelfamily_to_transforms['tinyimagenet']['test']
    pixels,tensors,near=set(),set(),HammingIndex()
    inputs=[]
    for i,(raw,_) in enumerate(samples):
        im=image(raw,np,torch,Image)
        x=transform(im).float()
        if i==0 and not torch.equal(x,transform(im).float()):
            raise ValueError('The configured test transform is stochastic')
        inputs.append(x)
        pixels.add(pixel_hash(im)); tensors.add(tensor_hash(x)); near.add(dhash(im,np))
        if i%10000==0: print('[AUDIT_TRANSFER]',i,flush=True)
    inputs=torch.stack(inputs)
    victim=net(c,torch,zoo,Path(c['victim_dir'])/'checkpoint.pth.tar').to(device).eval()
    raw_probs=predict(victim,inputs,torch,device)
    del samples
    for train in (True,False):
        ds=datasets.CIFAR10(train=train,transform=None)
        for raw,_ in ds:
            im=image(raw,np,torch,Image)
            pixels.add(pixel_hash(im)); tensors.add(tensor_hash(transform(im).float()))
            near.add(dhash(im,np))
        print('[AUDIT_CIFAR]',train,flush=True)
    prior=Path(c['root'])/'results/sifra_formal/group_J/holdout/manifest.json'
    prior_report=None
    if prior.is_file():
        prior_report=dict(path=str(prior),sha256=digest(prior),scope='exact hashes of prior held-out sets')
        for entry in read(prior)['sources'].values():
            p=Path(entry['path'])
            if digest(p)!=entry['sha256']: raise ValueError('Old J holdout changed')
            old=torch.load(p,map_location='cpu',weights_only=False)
            pixels.update(old.get('pixel_sha256',[])); tensors.update(old.get('tensor_sha256',[]))
    torch.save(dict(inputs=inputs,raw_probs=raw_probs),out/'transfer.pt')
    files={'transfer.pt':digest(out/'transfer.pt')}
    holdouts={}
    used_indices={True:set(),False:set()}
    choices=[('calibration',True,c['calibration_samples']),
             ('unused_train_test',True,c['test_samples_per_source']),
             ('unused_val_test',False,c['test_samples_per_source'])]
    for source,train,count in choices:
        ds=datasets.TinyImageNet200(train=train,transform=None)
        rng=np.random.default_rng(c['selection_seed']+(1 if train else 2))
        selected,indices,hashes=[],[],[]
        excluded=Counter()
        for index in rng.permutation(len(ds)):
            index=int(index)
            if index in used_indices[train]: continue
            im=image(ds[index][0],np,torch,Image)
            x=transform(im).float(); ph=pixel_hash(im); th=tensor_hash(x); dh=dhash(im,np)
            if ph in pixels or th in tensors:
                excluded['exact']+=1; continue
            if near.near(dh,c['dhash_radius']):
                excluded['dhash']+=1; continue
            selected.append(x);indices.append(index);hashes.append(dict(pixel=ph,tensor=th,dhash=dh))
            used_indices[train].add(index)
            pixels.add(ph);tensors.add(th);near.add(dh)
            if len(selected)==count: break
        if len(selected)!=count: raise RuntimeError('Insufficient screened inputs; do not relax screening after results')
        x=torch.stack(selected)
        reference=predict(victim,x,torch,device)
        torch.save(dict(inputs=x,raw_reference=reference),out/(source+'.pt'))
        files[source+'.pt']=digest(out/(source+'.pt'))
        holdouts[source]=dict(dataset='TinyImageNet200',train=train,indices=indices,
                             hashes=hashes,excluded=dict(excluded),count=count,
                             reference_class_counts=reference.argmax(1).bincount(minlength=10).tolist())
        print('[FROZEN_HOLDOUT]',source,count,dict(excluded),flush=True)
    manifest=dict(version=VERSION,config=c,config_hash=canonical_hash(c),
                  preparation=report,files=files,holdouts=holdouts,prior_holdout=prior_report,
                  jobs=make_jobs(),
                  scope='Exact and declared dHash screening, not proof of semantic independence. '
                        'Random substitute initialization; one fixed victim and fixed query set. '
                        'No rare-FAR guarantee from this diagnostic cohort.')
    write_new(out/'manifest.json',manifest)
    print('[PREPARED]',out/'manifest.json',flush=True)


def frozen(c,check_files=True):
    folder=Path(c['output'])/'frozen'
    m=read(folder/'manifest.json')
    if m['config_hash']!=canonical_hash(c) or m['jobs']!=make_jobs():
        raise ValueError('Frozen protocol/configuration changed')
    for filename,expected in m['preparation']['files'].items():
        if digest(filename)!=expected: raise ValueError('Source or victim changed: '+filename)
    if digest(c['secret_file'])!=m['preparation']['secret_sha256']:
        raise ValueError('Secret changed after preparation')
    np,torch,_,datasets,zoo,_=packages(c)
    if torch.__version__!=m['preparation']['torch'] or np.__version__!=m['preparation']['numpy']:
        raise ValueError('Runtime differs from preparation')
    if digest(datasets.__file__)!=m['preparation']['dataset_init_sha256'] \
            or digest(zoo.__file__)!=m['preparation']['model_factory_sha256']:
        raise ValueError('Server model factory or dataset package changed')
    if check_files:
        for name,expected in m['files'].items():
            if digest(folder/name)!=expected: raise ValueError('Frozen input changed: '+name)
    return folder,m


def transform_targets(y,method,torch):
    if method=='identity': return y.clone()
    if method=='round2':
        z=torch.round(y*100)/100
        empty=z.sum(1)<=0
        z[empty]=torch.nn.functional.one_hot(y[empty].argmax(1),y.shape[1]).to(y.dtype)
        return z/z.sum(1,keepdim=True)
    if method=='topk3':
        values,indices=y.topk(3,dim=1)
        z=torch.zeros_like(y).scatter_(1,indices,values)
        return z/z.sum(1,keepdim=True)
    if method=='temperature2':
        z=y.sqrt()
        return z/z.sum(1,keepdim=True)
    raise ValueError(method)


def encode_targets(c,raw,user,fp,torch):
    book=fp.FingerprintCodebook(secret(c),c['payload_bits'])
    slots,pairs=fp.class_conditional_layout(raw,c['payload_bits'],secret(c),
                                           bits_per_class=c['bits_per_class'])
    encoder=fp.PosteriorFingerprintEncoder(c['mix_strength'],top1_margin=1e-6)
    encoded=encoder.encode(raw,book.codeword(user),slots,carrier_pair_indices=pairs,
                           risk=torch.ones(len(raw)))
    if not torch.equal(encoded.argmax(1),raw.argmax(1)):
        raise RuntimeError('Encoder changed top-1')
    rows=torch.arange(len(raw))[:,None]
    a,b=pairs[...,0],pairs[...,1]
    mu=raw[rows,a]+raw[rows,b]
    strict_cap=raw.max(1).values[:,None]-1e-6
    lower=torch.maximum(-mu,mu-2*strict_cap)
    upper=torch.minimum(mu,2*strict_cap-mu)
    sign=book.codeword(user)[slots]
    delta=encoded[rows,a]-encoded[rows,b]
    desired=c['mix_strength']*mu
    unchanged=(delta-(raw[rows,a]-raw[rows,b])).abs()<1e-8
    by_class={}
    for cls in range(10):
        mask=raw.argmax(1)==cls
        by_class[str(cls)]=dict(queries=int(mask.sum()),pairs=int(mask.sum())*c['bits_per_class'],
            strict_interval_empty=int((lower[mask]>upper[mask]).sum()),
            achieved_direction=int((sign[mask]*delta[mask]>0).sum()),
            requested_margin_met=int((sign[mask]*delta[mask]+1e-8>=desired[mask]).sum()))
    return encoded,dict(pairs_total=mu.numel(),strict_interval_empty=int((lower>upper).sum()),
                        achieved_direction=int((sign*delta>0).sum()),
                        requested_margin_met=int((sign*delta+1e-8>=desired).sum()),
                        unchanged_pairs=int(unchanged.sum()),
                        unchanged_note='Includes already-satisfied symbols, not a skip-rate estimate.',
                        encoder_policy='Unmodified bundled v2; relaxed-cap behaviour recorded, not silently patched.',
                        by_class=by_class,
                        mean_l1=float((encoded-raw).abs().sum(1).mean()))


def slot_observations(c,responses,reference,fp,torch):
    slots,pairs=fp.class_conditional_layout(reference,c['payload_bits'],secret(c),
                                           bits_per_class=c['bits_per_class'])
    rows=torch.arange(len(responses))[:,None]
    a,b=pairs[...,0],pairs[...,1]
    values=(responses[rows,a]-responses[rows,b])/(responses[rows,a]+responses[rows,b]+1e-12)
    sums=torch.zeros(c['payload_bits'],dtype=torch.float64)
    counts=torch.zeros(c['payload_bits'],dtype=torch.float64)
    sums.scatter_add_(0,slots.reshape(-1),values.double().reshape(-1))
    counts.scatter_add_(0,slots.reshape(-1),torch.ones(values.numel(),dtype=torch.float64))
    means=sums/counts.clamp_min(1)
    return means.tolist(),counts.tolist()


def verification(c,responses,reference,job,fp,torch):
    means,counts=slot_observations(c,responses,reference,fp,torch)
    book=fp.FingerprintCodebook(secret(c),c['payload_bits'])
    users=[f'user-{i:04d}' for i in range(c['candidate_count'])]
    slots,pairs=fp.class_conditional_layout(reference,c['payload_bits'],secret(c),
                                           bits_per_class=c['bits_per_class'])
    original=fp.FingerprintVerifier(book,alpha=c['alpha'],minimum_trials=c['minimum_trials'],
                                    minimum_score_gap=c['minimum_score_gap']).attribute(
                                        responses,slots,users,carrier_pair_indices=pairs)
    ranked=sorted(original.evidence,key=lambda u:original.evidence[u].score,reverse=True)
    best=original.evidence[ranked[0]]
    result=dict(accepted=original.accepted,user=original.user_id,trials=best.trials,
                score=best.score,score_gap=original.score_gap,p_value=best.p_value,
                agreement=best.agreement,rank_order=ranked,
                top_candidates=[dict(user=u,**asdict(original.evidence[u])) for u in ranked[:5]])
    in_pool=job['user'] in users if job['user'] else False
    expected_rank=result['rank_order'].index(job['user'])+1 if in_pool else None
    result.pop('rank_order')
    result.update(expected_user=job['user'],expected_rank=expected_rank,
                  strict_correct=in_pool and result['accepted'] and result['user']==job['user'],
                  wrong_attribution=in_pool and result['accepted'] and result['user']!=job['user'],
                  false_accept=(not in_pool) and result['accepted'],
                  slot_means=means,slot_counts=counts,
                  reference_class_counts=reference.argmax(1).bincount(minlength=10).tolist(),
                  null_model='Nominal binomial sign model, not validated by construction')
    return result


def train(c,index):
    np,torch,_,datasets,zoo,fp=packages(c)
    device=require_gpu(torch)
    folder,m=frozen(c)
    smoke_report=read(Path(c['output'])/'smoke.json')
    if not smoke_report.get('passed') or smoke_report.get('config_hash')!=m['config_hash']:
        raise RuntimeError('A matching successful smoke test is required before formal training')
    if not 0<=index<len(m['jobs']): raise ValueError('Array index outside frozen plan')
    job=m['jobs'][index]
    directory=Path(c['output'])/'runs'/job['id']
    if directory.exists():
        marker=read(directory/'completed.json')
        old=read(directory/'report.json')
        if marker['report_sha256']!=digest(directory/'report.json') or old['job']!=job \
                or old['config_hash']!=m['config_hash'] \
                or old['frozen_manifest_sha256']!=digest(folder/'manifest.json') \
                or old['final_sha256']!=digest(directory/'final.pt'):
            raise RuntimeError('Existing endpoint changed; refuse to overwrite it')
        print('[ALREADY_COMPLETED]',job['id'],flush=True)
        return
    directory.mkdir(parents=True,exist_ok=False)
    seed_all(job['seed'],torch,np)
    source=torch.load(folder/'transfer.pt',map_location='cpu',weights_only=True)
    telemetry=None
    if job['family']=='clean_supervised':
        ds=datasets.CIFAR10(train=True,transform=datasets.modelfamily_to_transforms['cifar']['test'])
    else:
        targets=source['raw_probs']
        if job['user'] is not None:
            targets,telemetry=encode_targets(c,targets,job['user'],fp,torch)
        targets=transform_targets(targets,job['response'],torch)
        ds=torch.utils.data.TensorDataset(source['inputs'],targets)
    model=net(c,torch,zoo).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_weights=state_hash(initial)
    torch.save(dict(state_dict=initial),directory/'initial_state.pt')
    del initial
    optimizer=torch.optim.SGD(model.parameters(),lr=c['lr'],momentum=c['momentum'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,c['lr_step'],gamma=c['lr_gamma'])
    generator=torch.Generator().manual_seed(job['seed'])
    loader=torch.utils.data.DataLoader(ds,batch_size=c['batch_size'],shuffle=True,
                                      generator=generator,num_workers=0)
    epochs=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for epoch in range(c['epochs']):
        model.train();total_loss=0.;seen=0
        for x,y in loader:
            x=x.to(device);y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits,y) if y.ndim==1 else \
                -(y*logits.log_softmax(1)).sum(1).mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward();optimizer.step()
            seen+=len(x);total_loss+=float(loss.detach())*len(x)
        scheduler.step()
        epochs.append(dict(epoch=epoch+1,training_loss=total_loss/seen,samples=seen))
        print('[TRAIN]',job['id'],epoch+1,epochs[-1],flush=True)
    torch.cuda.synchronize()
    resources=dict(training_seconds=time.perf_counter()-start,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   gpu=torch.cuda.get_device_name(0),scope='Training loop only, not energy or end-to-end runtime')
    torch.save(dict(state_dict=model.state_dict(),epoch=c['epochs'],job=job),directory/'final.pt')
    # Checkpoints are frozen before independent verification and never selected by attribution.
    report=dict(version=VERSION,job=job,config_hash=m['config_hash'],
                frozen_manifest_sha256=digest(folder/'manifest.json'),
                initial_sha256=digest(directory/'initial_state.pt'),final_sha256=digest(directory/'final.pt'),
                initial_weights_sha256=initial_weights,training_dataset_samples=len(ds),
                epochs=epochs,resources=resources,encoding=telemetry,verification={})
    model.eval()
    sources=('calibration',) if job['role']=='calibration' else TEST_SOURCES
    for name in sources:
        hold=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
        y=predict(model,hold['inputs'],torch,device)
        report['verification'][name]=verification(c,y,hold['raw_reference'],job,fp,torch)
        torch.save(dict(responses=y),directory/(name+'_responses.pt'))
    test=datasets.CIFAR10(train=False,transform=datasets.modelfamily_to_transforms['cifar']['test'])
    correct=total=0
    with torch.no_grad():
        for x,y in torch.utils.data.DataLoader(test,batch_size=128,shuffle=False,num_workers=0):
            pred=model(x.to(device)).argmax(1).cpu()
            correct+=int((pred==y).sum());total+=len(y)
    report['task_accuracy']=correct/total
    write_new(directory/'report.json',report)
    write_new(directory/'completed.json',dict(report_sha256=digest(directory/'report.json')))
    print('[COMPLETED]',job['id'],flush=True)


def smoke(c):
    np,torch,_,_,zoo,fp=packages(c)
    device=require_gpu(torch)
    folder,m=frozen(c)
    seed_all(999,torch,np)
    data=torch.load(folder/'transfer.pt',map_location='cpu',weights_only=True)
    base=data['raw_probs'][:32]
    encoded,telemetry=encode_targets(c,base,'user-0017',fp,torch)
    target=transform_targets(encoded,'round2',torch)
    model=net(c,torch,zoo).to(device).train()
    opt=torch.optim.SGD(model.parameters(),lr=.001)
    before=next(model.parameters()).detach().clone()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        z=model(data['inputs'][:32].to(device))
        loss=-(target.to(device)*z.log_softmax(1)).sum(1).mean()
        loss.backward();opt.step()
    if torch.equal(before,next(model.parameters()).detach()):
        raise RuntimeError('Smoke did not update model weights')
    write_new(Path(c['output'])/'smoke.json',dict(config_hash=m['config_hash'],passed=True,
              training_batches=2,encoding=telemetry,
              final_test_attribution_evaluated=False,formal_endpoint=False))
    print('[SMOKE_OK] Two training batches; no final-test attribution evaluated.')


def summary(c):
    folder,m=frozen(c)
    reports=[]
    missing=[]
    for job in m['jobs']:
        path=Path(c['output'])/'runs'/job['id']/'report.json'
        if not path.is_file(): missing.append(job['id']);continue
        report=read(path)
        if read(path.parent/'completed.json')['report_sha256']!=digest(path):
            raise ValueError('Report hash mismatch')
        if report['job']!=job or report['config_hash']!=m['config_hash'] \
                or report['frozen_manifest_sha256']!=digest(folder/'manifest.json'):
            raise ValueError('Mixed/stale report: '+str(path))
        if digest(path.parent/'final.pt')!=report['final_sha256']:
            raise ValueError('Final checkpoint changed')
        reports.append(report)
    if missing: raise RuntimeError('Incomplete endpoints: '+', '.join(missing))
    for seed in (7,42,123):
        paired=[r for r in reports if r['job']['seed']==seed]
        if len({r['initial_weights_sha256'] for r in paired})!=1:
            raise ValueError('Paired conditions did not start from identical model weights')
    groups={}
    for report in reports:
        job=report['job']
        for source,result in report['verification'].items():
            key='|'.join((job['family'],job['role'],job['response'],source))
            g=groups.setdefault(key,dict(models=0,accepted=0,strict_correct=0,false_accepts=0,
                                        rank1_correct=0,wrong_attributions=0,accuracies=[]))
            g['models']+=1;g['accuracies'].append(report['task_accuracy'])
            for dest,field in [('accepted','accepted'),('strict_correct','strict_correct'),
                               ('false_accepts','false_accept'),('wrong_attributions','wrong_attribution')]:
                g[dest]+=int(result[field])
            g['rank1_correct']+=int(result['expected_rank']==1)
    endpoints=[dict(job=r['job'],task_accuracy=r['task_accuracy'],
                    results={s:{k:v for k,v in result.items() if k not in ('slot_means','slot_counts')}
                             for s,result in r['verification'].items()}) for r in reports]
    result=dict(version=VERSION,config_hash=m['config_hash'],endpoints=len(reports),groups=groups,
                endpoint_results=endpoints,
                calibration=dict(negative_models=sum(r['job']['role']=='calibration' for r in reports),
                  status='Calibration audit of the preregistered nominal rule; thresholds were NOT fitted to final tests'),
                limitations=['Nine calibration and nine final-test negative models; not a precision 0.1% FAR study.',
                  'Two final sources reuse the same trained models and cannot be counted as independent models.',
                  'One fixed victim, query set and key; substitute-training variation only.',
                  'dHash screening excludes declared near-duplicates, not all semantic similarity.',
                  'Response-processing attacks retrain from encoded targets, but do not cover every adaptive query strategy.',
                  'Results may be negative; no success-conditioned exclusion or threshold changes.'])
    write_new(Path(c['output'])/'summary.json',result)
    print('[SUMMARY]',json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('init','plan','preflight','prepare','smoke','run','summary'))
    p.add_argument('--config',type=Path,default=Path('revision_config.json'))
    p.add_argument('--root',type=Path);p.add_argument('--victim',type=Path)
    p.add_argument('--transferset',type=Path);p.add_argument('--secret-file',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--index',type=int)
    a=p.parse_args()
    if a.action=='plan': print(json.dumps(make_jobs(),indent=2));return
    if a.action=='init':
        if any(getattr(a,k) is None for k in ('root','victim','transferset','secret_file','output')):
            p.error('init requires --root --victim --transferset --secret-file --output')
        initialize(a);return
    c=load_config(a.config)
    if a.action=='run':
        if a.index is None: p.error('run requires --index')
        train(c,a.index)
    else:
        globals()[a.action](c)


if __name__=='__main__':
    main()
