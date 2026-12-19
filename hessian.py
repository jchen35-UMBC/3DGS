import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib
import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parent
# two gaussian ids packed into key, followed by their accumulated 6x6 block
RECORD = np.dtype([('key','<u8'), ('block','<f4',(6,6))])
MAGIC = b'PUPRUN02'
FOOTER = struct.Struct('<Q8s')
FRAME = struct.Struct('<III')
THRESHOLDS = np.array([.1, .3, .5, .8])


def read_index(path):
    with path.open('rb') as stream:
        if stream.read(8) != MAGIC:
            raise ValueError('Invalid cross-block bundle')
        # the small index at the end tells where each partition starts
        stream.seek(-FOOTER.size, 2)
        length, magic = FOOTER.unpack(stream.read(FOOTER.size))
        if magic != MAGIC or length > 16*1024**2:
            raise ValueError('Invalid bundle index')
        stream.seek(-FOOTER.size-length, 2)
        return json.loads(stream.read(length))


def records(path, index, partition):
    entry = index['partitions'][partition]
    previous = -1
    with path.open('rb') as stream:
        stream.seek(entry['offset']); remaining = entry['records']
        while remaining:
            rows, size, crc = FRAME.unpack(stream.read(FRAME.size))
            if rows<=0 or rows>index['frame_records'] or rows>remaining or size>rows*RECORD.itemsize+65536:
                raise ValueError('Invalid frame size')
            encoded = stream.read(size)
            # decompress only this frame, not the whole capture
            raw = zlib.decompress(encoded) if index['codec']=='zlib' else encoded
            if len(raw)!=rows*RECORD.itemsize or zlib.crc32(raw)!=crc:
                raise ValueError('Cross-block checksum mismatch')
            data = np.frombuffer(raw, dtype=RECORD)
            if int(data['key'][0])<=previous or np.any(np.diff(data['key'].astype(np.int64))<=0):
                raise ValueError('Pair keys are not strictly sorted')
            if not np.isfinite(data['block']).all():
                raise ValueError('Nonfinite cross blocks')
            previous = int(data['key'][-1]); remaining -= rows
            yield data


def pair_metrics(data, diagonal_norm, means, spread2):
    # unpack the original gaussian ids from the two halves of the key
    a = (data['key'] >> np.uint64(32)).astype(np.uint32)
    b = (data['key'] & np.uint64(0xffffffff)).astype(np.uint32)
    if np.any(a>=b) or np.any(b>=len(means)):
        raise ValueError('Invalid pair ids')
    norm2 = np.einsum('nij,nij->n', data['block'], data['block'], dtype=np.float64)
    # scale the interaction by the two individual block norms
    denominator = np.sqrt(diagonal_norm[a]*diagonal_norm[b])
    # -1 means undefined, not a measured zero interaction
    strength = np.full(len(data), -1.)
    np.divide(np.sqrt(norm2), denominator, out=strength, where=denominator>0)
    if np.any((denominator==0)&(norm2>0)) or np.any(strength>1.0001):
        raise ValueError('Blocks violate the Gram bound')
    delta = means[a]-means[b]
    distance = np.sqrt(np.einsum('ij,ij->i', delta, delta))
    # center distance relative to their combined spatial spread
    scaled = distance/np.sqrt(spread2[a]+spread2[b])
    return norm2, strength, distance, scaled


def scan(run, model, output, max_partitions=0):
    manifest_path = run/'manifest.json'
    original_manifest = manifest_path.read_bytes(); manifest = json.loads(original_manifest)
    if manifest['status']!='complete' or manifest['protocol']!='native-PUP-stream-v2' or len(manifest['runs'])!=1:
        raise ValueError('Need a completed, consolidated native PUP capture')
    if set(manifest['progress']['completed_views'])!=set(manifest['plan']['view_indices']):
        raise ValueError('Incomplete camera coverage')
    with model.open('rb') as stream:
        model_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if model_hash != manifest['plan']['model_sha256']:
        raise ValueError('Model differs from capture')
    if output.resolve().is_relative_to(run.resolve()) or output.resolve().is_relative_to((ROOT/'results').resolve()):
        raise ValueError('Write outside the input capture and recorded results')
    output.mkdir(parents=True, exist_ok=False)
    packed = np.load(run/manifest['diagonals']['global'], mmap_mode='r')
    # diagonals store only 21 upper-triangle entries of each symmetric block
    row, col = np.triu_indices(6)
    # off-diagonal entries count twice in the full squared norm
    own = np.sqrt(np.einsum('ij,ij,j->i', packed, packed, np.where(row==col,1.,2.), dtype=np.float64))
    vertex = PlyData.read(model)['vertex'].data
    means = np.column_stack([vertex[k] for k in ('x','y','z')]).astype(np.float64)
    # covariance trace is the sum of squared spatial scales
    spread2 = np.sum(np.exp(2*np.column_stack([vertex[f'scale_{i}'] for i in range(3)]).astype(np.float64)),axis=1)
    if len(means)!=len(own) or not np.isfinite(spread2).all() or np.any(spread2<=0):
        raise ValueError('Invalid model geometry')
    bundle = run/manifest['runs'][0]['file']; index = read_index(bundle)
    extent = float(np.linalg.norm(np.ptp(means,axis=0)))
    edges = np.linspace(0,1,1001); log_edges = np.geomspace(1e-12,1,145)
    histogram = np.zeros(1000,np.uint64); floor_histogram = histogram.copy()
    distance_edges = {'world':np.geomspace(max(extent*1e-10,1e-12),max(extent*(1+1e-10),1e-11),121),
        'scaled':np.geomspace(1e-10,max(extent/np.sqrt(2*spread2.min())*(1+1e-10),1.),145)}
    arrays = {}
    for name, bins in distance_edges.items():
        arrays[name+'_edges'] = bins
        arrays[name+'_count'] = np.zeros(len(bins)+1,np.uint64)
        arrays[name+'_valid'] = np.zeros(len(bins)+1,np.uint64)
        arrays[name+'_sum'] = np.zeros(len(bins)+1)
        arrays[name+'_above'] = np.zeros((4,len(bins)+1),np.uint64)
        arrays[name+'_density'] = np.zeros((len(bins)+1,145),np.uint64)
    total = defined = zeros = undefined = 0; maximum = 0.; above = np.zeros(4,np.uint64)
    # second histogram leaves out near-zero diagonals as a stability check
    diagonal_floor = own.max()*1e-12
    partitions = min(max_partitions,len(index['partitions'])) if max_partitions else len(index['partitions'])
    # all stored pairs, streamed one compressed frame at a time
    for part in range(partitions):
        for data in records(bundle,index,part):
            norm2, strength, distance, scaled = pair_metrics(data,own,means,spread2)
            # undefined ratios stay out of the normalized distributions
            valid = strength>=0; clipped = np.minimum(strength[valid],1)
            total += len(data); defined += int(valid.sum()); zeros += int((norm2==0).sum()); undefined += int((~valid).sum())
            maximum = max(maximum,float(strength.max(initial=0)))
            histogram += np.histogram(clipped,edges)[0].astype(np.uint64)
            a=(data['key']>>np.uint64(32)).astype(np.uint32); b=(data['key']&np.uint64(0xffffffff)).astype(np.uint32)
            nonweak=valid&(own[a]>diagonal_floor)&(own[b]>diagonal_floor)
            floor_histogram += np.histogram(np.minimum(strength[nonweak],1),edges)[0].astype(np.uint64)
            for j,t in enumerate(THRESHOLDS):above[j] += np.uint64(np.count_nonzero(valid&(strength>=t)))
            for name, distances in (('world',distance),('scaled',scaled)):
                bins = len(arrays[name+'_count']); ids=np.searchsorted(distance_edges[name],distances,side='right'); iv=ids[valid]
                arrays[name+'_count'] += np.bincount(ids,minlength=bins).astype(np.uint64)
                arrays[name+'_valid'] += np.bincount(iv,minlength=bins).astype(np.uint64)
                arrays[name+'_sum'] += np.bincount(iv,weights=strength[valid],minlength=bins)
                # distance bins crossed with strength bins for the saved heatmap data
                rb=np.clip(np.searchsorted(log_edges,strength[valid],side='right'),0,144)
                arrays[name+'_density'] += np.bincount(iv*145+rb,minlength=bins*145).reshape(bins,145).astype(np.uint64)
                for j,t in enumerate(THRESHOLDS):
                    arrays[name+'_above'][j] += np.bincount(ids[valid&(strength>=t)],minlength=bins).astype(np.uint64)
        print(f'partition {part+1}/{partitions}: {total:,} pairs',flush=True)
    complete = partitions==len(index['partitions'])
    if complete and total!=manifest['runs'][0]['records']:
        raise ValueError('Pair count differs from capture')
    if manifest_path.read_bytes()!=original_manifest:
        raise ValueError('Capture manifest changed during analysis')
    summary=dict(completed=complete,processed_pairs=total,defined_normalized_strengths=defined,
        exact_zero_cross_blocks=zeros,undefined_zero_diagonal_pairs=undefined,maximum_normalized_strength=maximum,
        thresholds={str(t):dict(pairs=int(v),fraction_of_defined=float(v/max(defined,1))) for t,v in zip(THRESHOLDS,above)},
        parameters='native PUP XYZ/log-scale derivative Gram blocks, not the exact loss Hessian',
        population='all stored pairs, not all possible pairs',model_sha256=model_hash,
        source_manifest_sha256=hashlib.sha256(original_manifest).hexdigest())
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(output/'histograms.npz',relative_edges=edges,relative_hist=histogram,
        relative_floor_hist=floor_histogram,relative_log_edges=log_edges,**arrays)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Analyze saved native PUP cross blocks')
    parser.add_argument('--run',type=Path,help='completed native-PUP-stream-v2 capture directory')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'output/hessian')
    parser.add_argument('--max-partitions',type=int,default=0,help='0 means all; positive values are partial checks')
    args=parser.parse_args()
    if args.max_partitions<0:parser.error('max-partitions must be nonnegative')
    if args.run:
        if not args.model:parser.error('--model is required with --run')
        result=scan(args.run.resolve(),args.model.resolve(),args.output.resolve(),args.max_partitions)
    else:
        saved=json.loads((ROOT/'results/hessian_summary.json').read_text())
        result={k:saved[k] for k in ('processed_pairs','defined_normalized_strengths','exact_zero_cross_blocks','maximum_normalized_strength','thresholds')}
    print(json.dumps(result,indent=2))
