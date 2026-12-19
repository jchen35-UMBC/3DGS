from pathlib import Path
import numpy as np
import torch
from scipy.sparse import coo_matrix, load_npz, save_npz
from scipy.spatial import cKDTree


def candidate_pairs(means, support, minimum=5, neighbors=18):
    # support counts distinct sampled training views
    active = np.flatnonzero(support >= minimum)
    if len(active) < 2:
        raise ValueError('Fewer than two eligible Gaussians')
    points = means[active].astype(np.float64)
    # search only among eligible centers
    tree = cKDTree(points); k = min(neighbors, len(active)-1); chunks = []
    for start in range(0, len(active), 100000):
        stop = min(start+100000, len(active))
        _, ids = tree.query(points[start:stop], k=k+1, workers=-1)
        src = np.repeat(active[start:stop], k); dst = active[ids[:, 1:].reshape(-1)]
        lo, hi = np.minimum(src, dst), np.maximum(src, dst)
        chunks.append(lo[lo != hi]*len(means)+hi[lo != hi])
    # one entry per unordered pair, sorted by original gaussian ids
    keys = np.unique(np.concatenate(chunks))
    return np.column_stack([keys//len(means), keys % len(means)]).astype(np.int32)


def sampled_totals(ids, weights, n, sampled_pixels, cutoff):
    # ids and weights are [sampled pixels, contributor slots], -1 is padding
    present = (ids >= 0) & (weights >= cutoff) & (weights > 0)
    names = ids[present].cpu().numpy().astype(np.int64)
    values = weights[present].cpu().numpy().astype(np.float64)
    order = np.argsort(names, kind='stable'); names, values = names[order], values[order]
    starts = np.r_[0, np.flatnonzero(names[1:] != names[:-1])+1] if len(names) else np.empty(0, int)
    total = np.zeros(n, np.float32)
    # scale sampled sums by image pixels / sampled pixels
    total[names[starts]] = (np.add.reduceat(values, starts)*sampled_pixels).astype(np.float32)
    return total


def view_cosine(matrix, pairs, chunk=25000):
    active = np.unique(pairs)
    # rows are gaussians, columns are training views
    values = matrix[active].toarray().astype(np.float32)
    norms = np.linalg.norm(values, axis=1).astype(np.float64)
    local = np.searchsorted(active, pairs); scores = np.empty(len(pairs), np.float32)
    for start in range(0, len(pairs), chunk):
        stop = min(start+chunk, len(pairs)); a, b = local[start:stop].T
        # keep the float32 dot product to match the original score calculation
        dot = np.einsum('ij,ij->i', values[a], values[b], optimize=True).astype(np.float64)
        denominator = norms[a]*norms[b]
        scores[start:stop] = np.clip(np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator>0), 0, 1)
    return scores


def cosine(dot, norm, pairs):
    # norm stores sums of squared weights, hence the square root below
    denominator = np.sqrt(norm[pairs[:, 0]]*norm[pairs[:, 1]])
    return np.clip(np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator>0), 0, 1)


def pixel_chunk(ids, weights, n, keys, cutoff):
    valid = (ids >= 0) & (weights >= cutoff) & (weights > 0)
    names = ids[valid].astype(np.int64); values = weights[valid].astype(np.float64)
    # norms include all retained pixels, even ones not shared with a candidate
    norm = np.bincount(names, weights=values**2, minlength=n)
    total = np.bincount(names, weights=values, minlength=n)
    event_keys = []; products = []
    # compare contributors within each pixel, then retain only candidate pairs
    for x in range(ids.shape[1]):
        for y in range(x+1, ids.shape[1]):
            mask = valid[:, x] & valid[:, y] & (ids[:, x] != ids[:, y])
            if not mask.any():
                continue
            a, b = ids[mask, x], ids[mask, y]
            key = np.minimum(a, b).astype(np.int64)*n+np.maximum(a, b)
            event_keys.append(key)
            products.append(weights[mask, x].astype(np.float64)*weights[mask, y].astype(np.float64))
    if not event_keys:
        return norm, total, np.empty(0, np.int64), np.empty(0, float)
    observed = np.concatenate(event_keys); product = np.concatenate(products)
    order = np.argsort(observed, kind='stable'); observed, product = observed[order], product[order]
    starts = np.r_[0, np.flatnonzero(np.diff(observed))+1]
    observed, product = observed[starts], np.add.reduceat(product, starts)
    # only keep dot products for the fixed spatial candidate list
    position = np.searchsorted(keys, observed); keep = position < len(keys)
    keep[keep] &= keys[position[keep]] == observed[keep]
    return norm, total, position[keep], product[keep]


def collect(cfg, model, output, train_limit=0):
    from rendering import Contributions
    query = Contributions(cfg, model)
    views = min(train_limit, len(query.dataset)) if train_limit else len(query.dataset)
    n = len(model['means']); output = Path(output)
    sample_path = output/'sampled.npz'
    if sample_path.exists():
        matrix = load_npz(sample_path).tocsr()
        if matrix.shape != (n, views):
            raise ValueError('Sampled cache shape changed')
    else:
        rows = []; columns = []; masses = []
        for view in range(views):
            ids, weights = query.image(view); pixels = len(ids)
            count = min(cfg['sample_pixels'], pixels)
            # same seed per view makes the pixel sample repeatable
            generator = torch.Generator(device=ids.device).manual_seed(cfg['sample_seed']+view)
            chosen = torch.randperm(pixels, generator=generator, device=ids.device)[:count]
            total = sampled_totals(ids[chosen], weights[chosen], n, pixels/count, cfg['min_weight'])
            active = np.flatnonzero(total > 0)
            rows.append(active); columns.append(np.full(len(active), view)); masses.append(total[active])
            print(f'sampled view {view+1}/{views}', flush=True)
            del ids, weights
        matrix = coo_matrix((np.concatenate(masses), (np.concatenate(rows), np.concatenate(columns))), shape=(n, views)).tocsr()
        save_npz(sample_path, matrix)
    # one nonzero camera column means support in that view
    pairs = candidate_pairs(model['means'].numpy(), np.diff(matrix.indptr), cfg['min_views'], cfg['neighbors'])
    np.save(output/'pairs.npy', pairs)
    print(f'{len(np.unique(pairs)):,} eligible gaussians, {len(pairs):,} pairs', flush=True)
    sampled = view_cosine(matrix, pairs); del matrix
    keys = pairs[:, 0].astype(np.int64)*n+pairs[:, 1]
    # save accumulated statistics instead of storing the full pixel signatures
    checkpoint = output/'contributions.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            completed = int(data['completed'])
            arrays = {k: data[k].copy() for k in ('pixel_norm','pixel_dot','camera_norm','camera_dot','total')}
    else:
        completed = 0
        arrays = {k: np.zeros(len(pairs) if k.endswith('dot') else n) for k in ('pixel_norm','pixel_dot','camera_norm','camera_dot','total')}
    a, b = pairs.T
    for view in range(completed, views):
        ids, weights = query.image(view); total = np.zeros(n)
        for start in range(0, len(ids), cfg['pixel_chunk']):
            stop = start+cfg['pixel_chunk']
            norm, mass, index, dot = pixel_chunk(ids[start:stop].cpu().numpy(), weights[start:stop].cpu().numpy(), n, keys, cfg['min_weight'])
            arrays['pixel_norm'] += norm; total += mass
            arrays['pixel_dot'][index] += dot
        # camera totals discard pixel locations, pixel_dot above keeps them
        arrays['total'] += total; arrays['camera_norm'] += total**2
        arrays['camera_dot'] += total[a]*total[b]
        temp = checkpoint.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream, completed=view+1, **arrays)
        temp.replace(checkpoint)
        print(f'all-pixel view {view+1}/{views}', flush=True)
        del ids, weights
    return pairs, {'camera_sampled':sampled, 'camera_full':cosine(arrays['camera_dot'], arrays['camera_norm'], pairs),
                   'pixel_full':cosine(arrays['pixel_dot'], arrays['pixel_norm'], pairs)}, arrays['total']
