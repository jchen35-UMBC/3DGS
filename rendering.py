from pathlib import Path
from types import SimpleNamespace
import copy
import sys
import numpy as np
import torch


class Renderer:
    def __init__(self, cfg, model):
        sys.path.insert(0, cfg['pup_source'])
        # gsplat examples use utils.py, pup needs its utils package instead
        utils = sys.modules.get('utils')
        if utils and getattr(utils, '__file__', None) and Path(utils.__file__).resolve().parent == Path(cfg['gsplat_examples']).resolve():
            del sys.modules['utils']
        from scene import GaussianModel
        from scene.dataset_readers import readColmapSceneInfo
        from utils.camera_utils import cameraList_from_camInfos
        from gaussian_renderer import render
        from utils.loss_utils import ssim
        degree = int(np.sqrt(model['sh0'].shape[1]+model['shN'].shape[1]))-1
        args = SimpleNamespace(resolution=-1, data_device='cuda')
        # same held-out split as the original PUP evaluation
        info = readColmapSceneInfo(cfg['scene'], cfg['images'], True, cfg['test_every'])
        self.views = cameraList_from_camInfos(info.test_cameras, 1.0, args)
        self.base = GaussianModel(degree)
        self.base.active_sh_degree = degree
        self.render, self.ssim = render, ssim
        self.pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
        self.background = torch.full((3,), float(cfg['white_background']), device='cuda')

    @torch.no_grad()
    def evaluate(self, model, limit=0, image_path=None):
        # native field names differ from the small model dict
        native = copy.copy(self.base)
        for target, source in {'_xyz':'means', '_rotation':'quats', '_scaling':'log_scales',
                '_opacity':'opacity_logits', '_features_dc':'sh0', '_features_rest':'shN'}.items():
            setattr(native, target, torch.nn.Parameter(model[source].to('cuda'), requires_grad=False))
        rows = []
        views = self.views[:limit] if limit else self.views
        for i, view in enumerate(views):
            image = self.render(view, native, self.pipe, self.background)['render'].clamp(0, 1)
            truth = view.original_image[:3].to('cuda')
            # metrics use the float render, not the saved 8-bit png
            mse = float((image.double()-truth.double()).square().mean())
            rows.append(dict(image=view.image_name, mse=mse, psnr=float(-10*np.log10(mse)), ssim=float(self.ssim(image, truth))))
            if i == 0 and image_path:
                from PIL import Image
                path = Path(image_path); path.parent.mkdir(parents=True, exist_ok=True)
                pixels = np.round(image.permute(1, 2, 0).cpu().numpy()*255).astype(np.uint8)
                Image.fromarray(pixels).save(path)
        # average per-image scores, not one error pooled across all pixels
        return dict(psnr=float(np.mean([r['psnr'] for r in rows])),
                    ssim=float(np.mean([r['ssim'] for r in rows])), per_view=rows)


class Contributions:
    def __init__(self, cfg, model):
        sys.path.insert(0, cfg['gsplat_examples'])
        from datasets.colmap import Parser, Dataset
        parser = Parser(cfg['scene'], factor=cfg['factor'], normalize=False, test_every=cfg['test_every'])
        self.dataset = Dataset(parser, split='train')
        self.means = model['means'].to('cuda'); self.quats = model['quats'].to('cuda')
        # gsplat takes activated scales and opacity
        self.scales = model['log_scales'].to('cuda').exp()
        self.opacity = model['opacity_logits'].to('cuda').reshape(-1).sigmoid()
        self.colors = torch.cat([model['sh0'], model['shN']], dim=1).to('cuda')
        self.degree = int(np.sqrt(self.colors.shape[1]))-1
        self.top_k = cfg['top_k']

    @torch.inference_mode()
    def image(self, index):
        from gsplat.rendering import rasterization
        from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids
        data = self.dataset[index]; h, w = data['image'].shape[:2]
        _, _, info = rasterization(means=self.means, quats=self.quats, scales=self.scales,
            opacities=self.opacity, colors=self.colors, sh_degree=self.degree,
            viewmats=torch.linalg.inv(data['camtoworld'].to('cuda'))[None], Ks=data['K'].to('cuda')[None],
            width=w, height=h, near_plane=.01, far_plane=1e10, packed=False, rasterize_mode='classic')
        ids, weights = rasterize_top_contributing_gaussian_ids(info['means2d'], info['conics'],
            info['opacities'], info['isect_offsets'], info['flatten_ids'], w, h, info['tile_size'], self.top_k)
        # one row per pixel, weights are alpha times transmittance, not rgb
        return ids[0].reshape(-1, self.top_k), weights[0].reshape(-1, self.top_k)
