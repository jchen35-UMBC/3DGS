import numpy as np
import torch
from plyfile import PlyData


def load_model(path):
    vertex = PlyData.read(path)['vertex'].data
    names = vertex.dtype.names
    def columns(prefix):
        fields = sorted((n for n in names if n.startswith(prefix)), key=lambda n: int(n.rsplit('_', 1)[1]))
        return np.column_stack([vertex[n] for n in fields]).astype(np.float32)
    n = len(vertex)
    rest = columns('f_rest_') if any(k.startswith('f_rest_') for k in names) else np.empty((n, 0), np.float32)
    # every tensor uses the same gaussian row order
    model = {
        'means': np.column_stack([vertex[k] for k in ('x', 'y', 'z')]).astype(np.float32),
        'log_scales': columns('scale_'), 'quats': columns('rot_'),  # log sizes and wxyz rotations
        'opacity_logits': np.asarray(vertex['opacity'], np.float32).reshape(n, 1),  # raw logits, not alpha
        'sh0': columns('f_dc_').reshape(n, 1, 3),
        # ply stores the higher sh coefficients channel first
        'shN': rest.reshape(n, 3, -1).transpose(0, 2, 1).copy(),
    }
    if not n or any(not np.isfinite(v).all() for v in model.values()):
        raise ValueError('Empty model or nonfinite parameters')
    return {k: torch.from_numpy(v.copy()) for k, v in model.items()}


def parameter_scores(model, pairs, chunk=50000):
    distance = pair_bhattacharyya(model['means'], model['log_scales'], model['quats'], pairs, chunk)
    # map the unbounded geometry distance into [0,1]
    geometry = -np.expm1(-distance.astype(np.float64))
    color = np.empty(len(pairs)); opacity = np.empty(len(pairs)); sh = np.empty(len(pairs))
    base = model['sh0'].numpy()[:, 0]
    alpha = model['opacity_logits'].sigmoid().numpy().reshape(-1).astype(np.float64)
    higher = model['shN'].numpy().reshape(len(alpha), -1)
    for start in range(0, len(pairs), chunk):
        stop = min(start + chunk, len(pairs)); a, b = pairs[start:stop].T
        # dc sh to base rgb
        ca = np.clip(.5 + .28209479177387814 * base[a].astype(np.float64), 0, 1)
        cb = np.clip(.5 + .28209479177387814 * base[b].astype(np.float64), 0, 1)
        # average the three squared channel differences to keep this in [0,1]
        color[start:stop] = np.sum((ca-cb)**2, axis=1) / 3
        opacity[start:stop] = (alpha[a]-alpha[b])**2
        ha, hb = higher[a].astype(np.float64), higher[b].astype(np.float64)
        numerator = np.sum((ha-hb)**2, axis=1)
        denominator = 2*(np.sum(ha**2, axis=1)+np.sum(hb**2, axis=1))
        # dc already counted above, both-zero higher sh gives zero
        sh[start:stop] = np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator>0), 0, 1)
    return {'geometry': geometry, 'color': geometry+color,
            'opacity': geometry+color+opacity, 'sh': geometry+color+opacity+sh}


def select_pairs(pairs, scores, count, n, similarity=False):
    if scores.shape != (len(pairs),) or count < 1 or 2*count > n:
        raise ValueError('Invalid scores or removal count')
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Scores must be finite and nonnegative')
    # smaller parameter differences win, larger signature cosines win
    used = np.zeros(n, bool); chosen = []
    for index in np.argsort(-scores if similarity else scores, kind='stable'):
        a, b = pairs[index]
        # never reuse a gaussian in another selected pair
        if used[a] or used[b] or (similarity and scores[index] <= 0):
            continue
        chosen.append(index); used[a] = used[b] = True
        if len(chosen) == count:
            break
    return np.asarray(chosen, np.int64)


def pup_selection(scores, count):
    if scores.ndim != 1 or np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError('Invalid PUP scores')
    # fixed random order breaks equal-score ties the same way each time
    order = np.random.default_rng(0).permutation(len(scores))
    order = order[np.argsort(scores[order], kind='stable')]
    return np.sort(order[:count])


def delete(model, ids):
    keep = torch.ones(len(model['means']), dtype=torch.bool)
    keep[torch.as_tensor(ids, dtype=torch.long)] = False
    # keep all parameter rows aligned after removing ids
    return {k: v[keep] for k, v in model.items()}


def merge(model, pairs, chunk=2048):
    flat = pairs.reshape(-1)
    if len(np.unique(flat)) != len(flat):
        raise ValueError('Merge pairs must be disjoint')
    keep = torch.ones(len(model['means']), dtype=torch.bool); keep[flat] = False
    rows = {k: [] for k in model}
    for start in range(0, len(pairs), chunk):
        ids = torch.as_tensor(pairs[start:start+chunk], dtype=torch.long)
        alpha = model['opacity_logits'].sigmoid()[ids].double().reshape(-1, 2)
        # opacity decides each member's share of the replacement
        weights = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-300)
        weights[alpha.sum(dim=1) <= 0] = .5
        means = model['means'][ids].double()
        cov, _ = covariance_from_log_scales_quats(model['log_scales'][ids].double(), model['quats'][ids].double())
        mu = (weights[..., None]*means).sum(dim=1)
        gap = means-mu[:, None]
        # include the gap between centers, not just the input shapes
        cov = (weights[..., None, None]*(cov+gap[..., :, None]*gap[..., None, :])).sum(dim=1)
        scales, quats = covariance_to_log_scales_quat(cov)
        rows['means'].append(mu.float()); rows['quats'].append(quats.float())
        rows['log_scales'].append(scales.float())
        # union opacity from their remaining transparency
        combined = (1-(1-alpha).prod(dim=1)).clamp(1e-6, 1-1e-6)
        rows['opacity_logits'].append((torch.log(combined)-torch.log1p(-combined)).float().reshape(-1, 1))
        # same weights for base color and view-dependent appearance
        for key in ('sh0', 'shN'):
            rows[key].append((weights[..., None, None]*model[key][ids].double()).sum(dim=1).float())
    # untouched rows first, then one new row per merged pair
    return {k: torch.cat([v[keep], *rows[k]], dim=0) for k, v in model.items()}


def normalize_quaternions(quats: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return quats / torch.linalg.vector_norm(
        quats, dim=-1, keepdim=True
    ).clamp_min(eps)

def quaternion_to_matrix_wxyz(quats: torch.Tensor) -> torch.Tensor:
    # convert gsplat-style quaternions [w,x,y,z] to rotation matrices
    q = normalize_quaternions(quats)
    w, x, y, z = q.unbind(-1)

    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    row0 = torch.stack([ww + xx - yy - zz, 2*(xy - wz), 2*(xz + wy)], dim=-1)
    row1 = torch.stack([2*(xy + wz), ww - xx + yy - zz, 2*(yz - wx)], dim=-1)
    row2 = torch.stack([2*(xz - wy), 2*(yz + wx), ww - xx - yy + zz], dim=-1)

    return torch.stack([row0, row1, row2], dim=-2)

def covariance_from_log_scales_quats(
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    min_scale: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    # convert log standard deviations [...,3] and wxyz quaternions [...,4]
    scales = torch.exp(log_scales).clamp_min(min_scale)
    R = quaternion_to_matrix_wxyz(quats)

    var = scales.square()
    inv_var = var.reciprocal()

    cov = R @ torch.diag_embed(var) @ R.transpose(-1, -2)
    inv_cov = R @ torch.diag_embed(inv_var) @ R.transpose(-1, -2)
    return cov, inv_cov

def matrix_to_quaternion_wxyz(R: torch.Tensor) -> torch.Tensor:
    # rotation matrix back to wxyz, branch choice avoids tiny divisors
    if R.ndim == 2:
        R = R.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    out = []
    for M in R:
        m00, m01, m02 = M[0]
        m10, m11, m12 = M[1]
        m20, m21, m22 = M[2]
        tr = m00 + m11 + m22

        if tr > 0:
            s = torch.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (m21 - m12) / s
            y = (m02 - m20) / s
            z = (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = torch.sqrt(1.0 + m00 - m11 - m22) * 2.0
            w = (m21 - m12) / s
            x = 0.25 * s
            y = (m01 + m10) / s
            z = (m02 + m20) / s
        elif m11 > m22:
            s = torch.sqrt(1.0 + m11 - m00 - m22) * 2.0
            w = (m02 - m20) / s
            x = (m01 + m10) / s
            y = 0.25 * s
            z = (m12 + m21) / s
        else:
            s = torch.sqrt(1.0 + m22 - m00 - m11) * 2.0
            w = (m10 - m01) / s
            x = (m02 + m20) / s
            y = (m12 + m21) / s
            z = 0.25 * s

        q = torch.stack([w, x, y, z])
        q = q / torch.linalg.vector_norm(q).clamp_min(1e-12)
        out.append(q)

    Q = torch.stack(out, dim=0)
    return Q[0] if squeeze else Q

def covariance_to_log_scales_quat(
    cov: torch.Tensor,
    min_eigenvalue: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    # decompose symmetric covariance [3,3] or [B,3,3] into log-scales and wxyz quats
    if cov.ndim == 2:
        cov = cov.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(min_eigenvalue)

    # flip mirrored eigenvector bases before converting back to a rotation
    det = torch.linalg.det(evecs)
    flip = det < 0
    if torch.any(flip):
        evecs = evecs.clone()
        evecs[flip, :, 0] *= -1

    scales = torch.sqrt(evals)
    log_scales = torch.log(scales)
    quats = matrix_to_quaternion_wxyz(evecs)

    if squeeze:
        return log_scales[0], quats[0]
    return log_scales, quats

def pair_bhattacharyya(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    edge_index: np.ndarray,
    chunk_size: int = 100_000,
) -> np.ndarray:
    # compute Bhattacharyya distance between normalized 3D Gaussians
    cov, _ = covariance_from_log_scales_quats(
        log_scales.double(), quats.double()
    )
    means = means.double()

    # det(cov) = product(scale^2), so logdet is cheap/stable
    logdet = 2.0 * log_scales.double().sum(dim=1)

    out = np.empty(len(edge_index), dtype=np.float32)

    for start in range(0, len(edge_index), chunk_size):
        end = min(start + chunk_size, len(edge_index))
        ids = torch.as_tensor(edge_index[start:end], dtype=torch.long)
        a, b = ids[:, 0], ids[:, 1]

        Si, Sj = cov[a], cov[b]
        S = 0.5 * (Si + Sj)
        d = (means[b] - means[a]).unsqueeze(-1)

        # separation measured using the average shape, no explicit matrix inverse
        sol = torch.linalg.solve(S, d)
        quad = torch.matmul(d.transpose(-1, -2), sol).flatten()

        sign, logdetS = torch.linalg.slogdet(S)
        if torch.any(sign <= 0):
            raise RuntimeError("Non-positive covariance encountered in Bhattacharyya distance")

        val = (
            0.125 * quad
            + 0.5 * (logdetS - 0.5 * (logdet[a] + logdet[b]))
        )
        out[start:end] = val.clamp_min(0).float().cpu().numpy()

    return out
