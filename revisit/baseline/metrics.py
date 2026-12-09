"""One evaluation protocol for every model.

FID and KID on Inception-v3 pool features (2048-d, the standard torch-fidelity
weights, i.e. the TF-FID network), with images at the training resolution
resized to 299 inside the extractor. Generated set: N samples (default 5,000);
reference set: all 2,100 training images. Features are extracted once and
both metrics are computed from them. KID is reported alongside FID because it
is unbiased at small sample sizes.
"""
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_kid import kid_features_to_metric


def to_u8_rgb(x):
    """[-1,1] float [N,1,H,W] -> uint8 [N,3,H,W]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).expand(-1, 3, -1, -1)


class Evaluator:
    def __init__(self, real_u8, device, n_fake, batch=250):
        self.device, self.batch = device, batch
        self.net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device).eval()
        self.real = torch.cat([self._feats(real_u8[i:i + batch].expand(-1, 3, -1, -1))
                               for i in range(0, len(real_u8), batch)])
        self.real_stats = fid_features_to_statistics(self.real)
        self.kid_size = min(1000, n_fake, len(self.real))

    @torch.no_grad()
    def _feats(self, u8):
        return self.net(u8.to(self.device))[0].double().cpu()

    @torch.no_grad()
    def __call__(self, sample_fn, n):
        """sample_fn(k) -> k images in [-1,1]."""
        feats, done = [], 0
        while done < n:
            k = min(self.batch, n - done)
            feats.append(self._feats(to_u8_rgb(sample_fn(k))))
            done += k
        fake = torch.cat(feats)
        fid = fid_statistics_to_metric(self.real_stats, fid_features_to_statistics(fake), verbose=False)
        kid = kid_features_to_metric(self.real, fake, kid_subsets=50, kid_subset_size=self.kid_size,
                                     verbose=False, rng_seed=0)
        return {"fid": fid["frechet_inception_distance"],
                "kid": kid["kernel_inception_distance_mean"],
                "kid_std": kid["kernel_inception_distance_std"]}
