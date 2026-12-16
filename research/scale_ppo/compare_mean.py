import json
from pathlib import Path
import numpy as np
from summarize_scale import SEEDS, intervals, digest


def compare(root, split):
    feedback = []
    means = []
    hashes = {}
    for seed in SEEDS:
        file = root / str(seed) / (split + '-mean.npz')
        hashes[str(seed)] = digest(file)
        with np.load(file) as ctrl, np.load(root / str(seed) / (split + '.npz')) as trial:
            np.testing.assert_array_equal(ctrl['ids'], trial['ids'])
            np.testing.assert_array_equal(ctrl['labels'], trial['labels'])
            y = trial['labels']
            assert ctrl['pred'].shape == y.shape and ctrl['pred'].min() >= 0 and ctrl['pred'].max() < 1000
            if feedback:
                np.testing.assert_array_equal(ids, trial['ids'])
            ids = trial['ids']
            feedback.append(np.column_stack([ctrl['pred'] == y,
                trial['top5'][:,2,-1,0] == y, trial['top5'][:,1,-1,0] == y]))
            means.append(ctrl['train_mean'].tolist())
    scores = np.stack(feedback, 1).astype(float)*100
    diff = np.stack([scores[:,:,1]-scores[:,:,0], scores[:,:,0]-scores[:,:,2]], 2)
    pair = diff.mean(1)
    ci = intervals(y, pair)
    output = dict(n=len(y), hashes=hashes, mean_sizes_by_seed=means,
                  top1=float(scores[:,:,0].mean()), top1_by_seed=scores[:,:,0].mean(0).tolist())
    for i, key in enumerate(['joint_minus_average', 'average_minus_fixed']):
        output[key] = dict(pp=float(pair[:,i].mean()), ci95=ci[i].tolist(),
                           pp_by_seed=diff[:,:,i].mean(0).tolist())
    return output


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'full'
    for split in ['v2', 'imagenet']:
        report = compare(root, split)
        print(split, report)
        (root / (split + '-mean-summary.json')).write_text(json.dumps(report, indent=2, allow_nan=False))
