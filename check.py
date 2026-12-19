import ast
from pathlib import Path
import tempfile
import json
import struct
import zlib
import numpy as np
import torch
from gaussians import parameter_scores, merge, delete, select_pairs, covariance_from_log_scales_quats
from signatures import candidate_pairs, pixel_chunk, cosine, view_cosine
from scipy.sparse import csr_matrix
from hessian import pair_metrics, records, read_index, RECORD, FRAME, FOOTER, MAGIC


def main():
    torch.set_num_threads(2)
    # tiny made-up scene so the checks dont need garden or a gpu
    model = dict(means=torch.tensor([[0.,0.,0.],[2.,0.,0.],[8.,0.,0.]]),
        log_scales=torch.zeros(3,3), quats=torch.tensor([[1.,0.,0.,0.]]*3),
        opacity_logits=torch.zeros(3,1), sh0=torch.zeros(3,1,3), shN=torch.zeros(3,15,3))
    model['sh0'][1] = 2
    pairs = np.array([[0,1],[0,2],[1,2]])
    scores = parameter_scores(model,pairs)
    assert scores['geometry'][0] < scores['geometry'][1]
    assert all(np.isfinite(v).all() for v in scores.values())
    assert np.all(scores['color'] >= scores['geometry'])
    assert np.all(scores['opacity'] >= scores['color'])
    assert np.all(scores['sh'] >= scores['opacity'])
    # merging centers 0 and 2 should give center 1 and extra spread on x
    merged = merge(model,pairs[:1]); assert len(merged['means'])==2
    torch.testing.assert_close(merged['means'][-1],torch.tensor([1.,0.,0.]))
    cov,_ = covariance_from_log_scales_quats(merged['log_scales'][-1],merged['quats'][-1])
    torch.testing.assert_close(cov,torch.diag(torch.tensor([2.,1.,1.])))
    torch.testing.assert_close(merged['opacity_logits'][-1].sigmoid(),torch.tensor([.75]))
    torch.testing.assert_close(merged['sh0'][-1],torch.ones(1,3))
    assert len(delete(model,[0])['means'])==2
    torch.testing.assert_close(model['means'][0],torch.zeros(3))
    assert len(select_pairs(pairs,np.array([0.,.1,.2]),1,3))==1
    graph = candidate_pairs(model['means'].numpy(),np.array([5,5,0]),5,18)
    np.testing.assert_array_equal(graph,[[0,1]])
    ids=np.array([[0,1,-1],[0,2,-1],[1,2,-1]],np.int32)
    weights=np.array([[.5,.25,0],[.5,.1,0],[.3,.2,0]],np.float32)
    norm,total,index,dot=pixel_chunk(ids,weights,3,np.array([1,2,5]),.005)
    # explicit small signatures to check the streamed dot products
    dense=np.array([[.5,.5,0],[.25,0,.3],[0,.1,.2]],float)
    np.testing.assert_allclose(norm,(dense**2).sum(axis=1),rtol=1e-7)
    np.testing.assert_allclose(total,dense.sum(axis=1),rtol=1e-7)
    all_dot=np.zeros(3);all_dot[index]=dot
    expected=np.sum(dense[pairs[:,0]]*dense[pairs[:,1]],axis=1)
    np.testing.assert_allclose(all_dot,expected,rtol=1e-7)
    np.testing.assert_allclose(cosine(all_dot,norm,pairs),view_cosine(csr_matrix(dense.astype(np.float32)),pairs),rtol=2e-7)
    # small dense jacobian reference, no native renderer needed
    rng=np.random.default_rng(0);jac=rng.normal(size=(3,12,6))
    own=np.array([np.linalg.norm(g.T@g) for g in jac])
    blocks=np.empty(3,RECORD);blocks['key']=(pairs[:,0].astype(np.uint64)<<np.uint64(32))|pairs[:,1].astype(np.uint64)
    blocks['block']=[jac[a].T@jac[b] for a,b in pairs]
    raw,strength,distance,scaled=pair_metrics(blocks,own,model['means'].numpy(),np.ones(3))
    expected=np.array([np.linalg.norm(jac[a].T@jac[b])/np.sqrt(own[a]*own[b]) for a,b in pairs])
    np.testing.assert_allclose(strength,expected,rtol=1e-7)
    np.testing.assert_allclose(scaled,distance/np.sqrt(2))
    # exercise the on-disk reader, including its checksum failure
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'pairs.bin';raw=blocks.tobytes();encoded=zlib.compress(raw)
        index=dict(codec='zlib',frame_records=3,partitions=[dict(offset=8,records=3)])
        tail=json.dumps(index).encode()
        path.write_bytes(MAGIC+FRAME.pack(3,len(encoded),zlib.crc32(raw))+encoded+tail+FOOTER.pack(len(tail),MAGIC))
        np.testing.assert_array_equal(next(records(path,read_index(path),0)),blocks)
        changed=bytearray(path.read_bytes());changed[8+8] ^= 1;path.write_bytes(changed)
        try:
            list(records(path,index,0))
            raise AssertionError('Corruption was accepted')
        except ValueError:
            pass
    for path in Path(__file__).parent.glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,(ast.Module,ast.FunctionDef,ast.ClassDef)):
                assert ast.get_docstring(node) is None
    print('passed: scores, selection, merge moments, contribution cosines, cross blocks and bundle checksums')


if __name__=='__main__':
    main()
