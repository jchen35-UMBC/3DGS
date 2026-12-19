import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARAMETERS = ('geometry', 'color', 'opacity', 'sh')
SIGNATURES = ('camera_sampled', 'camera_full', 'pixel_full')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    # keep the previous result if a write gets interrupted
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def show_results():
    with (ROOT/'results/metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    print('Garden PUP80: 565,948 gaussians; 24 held-out views; no retraining')
    print('recorded experiment results, not a new GPU evaluation\n')
    print('removed      PUP deletion        full-pixel merging')
    print('             PSNR    SSIM         PSNR    SSIM')
    for rate in (1,5,10,25,30,35):
        p = next(r for r in rows if float(r['percent'])==rate and r['method']=='pup_delete')
        m = next(r for r in rows if float(r['percent'])==rate and r['method']=='pixel_full_merge')
        print(f"{rate:>3}%        {float(p['psnr']):.4f}  {float(p['ssim']):.4f}       {float(m['psnr']):.4f}  {float(m['ssim']):.4f}")
    print('\nall seven measures, both actions and controls: results/metrics.csv')


def imported_evidence(path, model_hash):
    # just read the old numeric files, no framework code
    import numpy as np
    from signatures import cosine
    state = json.loads((path/'search.json').read_text())
    if not state['complete'] or state['binding']['model_file_sha256'] != model_hash:
        raise ValueError('Evidence is incomplete or belongs to another model')
    for name, digest in state['artifact_hashes'].items():
        if sha(path/name) != digest:
            raise ValueError(f'Evidence changed: {name}')
    pairs = np.load(path/'candidate_pairs.npy')
    with np.load(path/'accumulation.npz') as arrays:
        scores = {'camera_sampled':np.load(path/'camera_sampled_cosine.npy'),
            'camera_full':cosine(arrays['camera_dot'], arrays['camera_norm'], pairs),
            'pixel_full':cosine(arrays['pixel_dot'], arrays['pixel_norm'], pairs)}
        total = arrays['total'].copy()
    for short, name in zip(PARAMETERS, ('bhattacharyya_geometry','bhattacharyya_color','bhattacharyya_color_opacity','bhattacharyya_color_opacity_sh')):
        with np.load(path/f'{name}_scores.npz') as data:
            scores[short] = data['pair_difference']
    return state, pairs, scores, total


def experiment(args):
    import tomllib
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    import numpy as np
    import torch
    from gaussians import load_model, parameter_scores, select_pairs, pup_selection, delete, merge
    from rendering import Renderer
    from signatures import collect
    torch.set_num_threads(4)
    cfg = tomllib.loads(args.settings.read_text())
    # relative paths start from the settings file
    for key in ('model','scene','pup_source','gsplat_examples'):
        cfg[key] = str((args.settings.parent/cfg[key]).resolve())
    output = (args.output or ROOT/('output/smoke' if args.smoke else 'output/full')).resolve()
    if output == ROOT or ROOT/'results' == output or (ROOT/'results') in output.parents:
        raise ValueError('Use a separate output directory, not the recorded results')
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        cfg.update(min_views=1, neighbors=4, sample_pixels=500)
    rates = args.percents or ([1] if args.smoke else cfg['percents'])
    if any(not np.isfinite(r) or r<=0 or r>50 for r in rates):
        raise ValueError('Removal percentages must be in (0,50]')
    model_hash = sha(cfg['model'])
    binding = dict(model_sha256=model_hash, settings=cfg, smoke=args.smoke,
                   evidence=str(args.evidence.resolve()) if args.evidence else None)
    # avoid reusing a folder with scores from another setup
    marker = output/'settings.json'
    if marker.exists() and json.loads(marker.read_text()) != binding:
        raise ValueError('Output has different inputs; choose another --output')
    save(marker, binding)
    model = load_model(cfg['model']); n = len(model['means'])
    # saved PUP importance scores belong to this exact starting model
    score_meta = json.loads((ROOT/'results/pup_scores.json').read_text())
    if model_hash != score_meta['model_sha256'] or sha(ROOT/'results/pup_scores.npy') != score_meta['scores_sha256']:
        raise ValueError('Bundled PUP control scores belong to the supplied Garden PUP80 model only')
    pup_scores = np.load(ROOT/'results/pup_scores.npy')
    if pup_scores.shape != (n,):
        raise ValueError('PUP score count differs from the model')
    if args.evidence:
        state, pairs, scores, total = imported_evidence(args.evidence.resolve(), model_hash)
        if state['binding']['neighbors'] != cfg['neighbors'] or state['binding']['min_view_support'] != cfg['min_views']:
            raise ValueError('Evidence uses different eligibility/neighbors; do not combine it with --smoke')
    elif (output/'scores.npz').exists():
        # reuse the slow contribution collection from an earlier run
        pairs = np.load(output/'pairs.npy')
        with np.load(output/'scores.npz') as data:
            scores = {name:data[name] for name in (*PARAMETERS, *SIGNATURES)}; total = data['total']
    else:
        pairs, scores, total = collect(cfg, model, output, train_limit=2 if args.smoke else 0)
        scores.update(parameter_scores(model, pairs))
        with (output/'scores.tmp').open('wb') as stream:
            np.savez_compressed(stream, total=total, **scores)
        (output/'scores.tmp').replace(output/'scores.npz')
    print(f'{n:,} gaussians, {len(pairs):,} candidate pairs', flush=True)
    if args.prepare_only:
        return
    renderer = Renderer(cfg, model); limit = 1 if args.smoke else 0
    # unchanged PUP80 is the reference for every variant
    baseline = renderer.evaluate(model, limit)
    path = output/'measurements.json'
    result = json.loads(path.read_text()) if path.exists() else dict(baseline=baseline, variants={}, unavailable={})
    if result['baseline'] != baseline:
        raise ValueError('Baseline rendering changed')
    # each rate starts from PUP80 again, not the previous compressed result
    for rate in rates:
        count = int(np.floor(n*rate/100+.5)); prefix = f'{rate:g}pct'
        if count < 1:
            raise ValueError('Removal count rounds to zero')
        variants = []
        for name in (*PARAMETERS, *SIGNATURES):
            index = select_pairs(pairs, scores[name], count, n, similarity=name in SIGNATURES)
            if len(index) != count:
                result['unavailable'][f'{prefix}/{name}'] = dict(requested=count, available=len(index))
                continue
            chosen = pairs[index]
            # remove the member with less total pixel contribution
            weak = np.where(total[chosen[:,0]] >= total[chosen[:,1]], chosen[:,1], chosen[:,0])
            variants.extend([(name+'_delete', weak, False), (name+'_merge', chosen, True)])
        # controls can select from the whole model, not just the pair pool
        variants.append(('pup_delete', pup_selection(pup_scores, count), False))
        variants.extend((f'random_{seed}', np.random.default_rng(seed).choice(n,count,replace=False), False) for seed in range(3))
        for name, ids, merging in variants:
            key = f'{prefix}/{name}'
            # finished variants can be skipped after an interruption
            if key in result['variants']:
                continue
            print(f'{key}: remove {count:,}', flush=True)
            candidate = merge(model, ids) if merging else delete(model, ids)
            if len(candidate['means']) != n-count:
                raise ValueError('Output count differs from requested removal')
            metrics = renderer.evaluate(candidate, limit, output/'images'/f'{prefix}_{name}.png')
            # deltas are compressed minus baseline, so a quality drop is negative
            metrics.update(percent=rate, method=name, num_removed=count, num_gaussians=n-count,
                delta_psnr=metrics['psnr']-baseline['psnr'], delta_ssim=metrics['ssim']-baseline['ssim'])
            result['variants'][key] = metrics
            np.save(output/f'{prefix}_{name}_ids.npy', ids)
            save(path, result); del candidate
    save(path, result)
    fields = ('percent','method','num_removed','num_gaussians','psnr','delta_psnr','ssim','delta_ssim')
    with (output/'metrics.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerows({k:row[k] for k in fields} for row in result['variants'].values())
    print(f'results: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Garden compression experiment')
    parser.add_argument('--run', action='store_true', help='run the full GPU experiment; default prints saved results')
    parser.add_argument('--smoke', action='store_true', help='small GPU check, not the paper protocol')
    parser.add_argument('--settings', type=Path, default=ROOT/'settings.toml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--percents', type=float, nargs='+')
    parser.add_argument('--evidence', type=Path, help='optional completed numeric search cache, not framework code')
    parser.add_argument('--prepare-only', action='store_true', help='collect scores without evaluating compressed models')
    args = parser.parse_args()
    if args.run or args.smoke or args.prepare_only:
        experiment(args)
    else:
        show_results()
