from pathlib import Path
import argparse
import json
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ['original', 'fixed', 'joint', 'forced112']
SEEDS = [73, 107, 191]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def intervals(y, delta):
    grouped = delta[np.argsort(y)].reshape(1000, -1, delta.shape[-1]).mean(1)
    rng = np.random.default_rng(820)
    draws = np.vstack([grouped[rng.integers(1000, size=(100,1000))].mean(1) for _ in range(100)])
    return np.percentile(draws, [2.5, 97.5], axis=0).T


def stats(root, split):
    records, hashes = [], {}
    for seed in SEEDS:
        folder = root / str(seed)
        conf = json.loads((folder / 'config.json').read_text())
        assert conf['seed'] == seed and not conf['smoke'] and conf['order'] == ORDER
        assert conf['experiment'] == digest(HERE / 'scale_ppo.py')
        assert conf['sha'] == digest(HERE.parent / 'ppo/continue_ppo.py')
        assert conf['scores'] == digest(HERE.parent / 'ppo_boundary/logprob.py')
        for name in ['fixed', 'joint']:
            train = json.loads((folder / name / 'train.json').read_text())
            assert train['frozen_verified'] and len(train['history']) == 20
            assert all(len(rec['steps']) == 5 for rec in train['history'])
            if name == 'joint':
                assert train['history'][-1]['weight_norm'] > 0
            if (folder / name / 'policy.pt').exists():
                assert digest(folder / name / 'policy.pt') == train['sha']
        path = folder / (split + '.npz')
        hashes[str(seed)] = digest(path)
        with np.load(path) as data:
            records.append(dict(data))
    n = 50000 if split == 'imagenet' else 2000
    y, ids = records[0]['labels'], records[0]['ids']
    assert len(np.unique(ids)) == len(y) == n
    np.testing.assert_array_equal(np.bincount(y), np.full(1000, n // 1000))
    for rec in records:
        np.testing.assert_array_equal(rec['ids'], ids)
        np.testing.assert_array_equal(rec['labels'], y)
    def stack(k):
        return np.stack([d[k] for d in records], axis=1)
    p, ce, side, yx = map(stack, ['top5', 'ce', 'side', 'yx'])
    assert p.shape == (n,3,4,5,5) and side.shape == (n,3,4,4) and yx.shape == (n,3,4,4,2)
    assert np.isfinite(ce).all() and p.min() >= 0 and p.max() < 1000
    assert (np.diff(np.sort(p, axis=-1), axis=-1) > 0).all()
    assert (p[:,:,:,0] == p[:,:1,:1,0]).all() and (ce[:,:,:,0] == ce[:,:1,:1,0]).all()
    assert (p[:,:,0] == p[:,:1,0]).all()
    assert yx.min() >= 0 and yx.max() <= 1
    assert side.min() >= 64 and side.max() <= 160 and (side[:,:,[0,1,3]] == 112).all()
    hits = p == y[:,None,None,None,None]
    top1 = hits[..., 0].astype(float) * 100
    top5 = hits.any(-1).astype(float) * 100
    score = top1[..., -1]
    report = dict(n=n, hashes=hashes, policies={}, paired={})
    for j, name in enumerate(ORDER):
        report['policies'][name] = dict(top1_by_step=top1[:,:,j].mean((0,1)).tolist(),
            top1_by_seed=score[:,:,j].mean(0).tolist(), top5=float(top5[:,:,j,-1].mean()),
            ce=float(ce[:,:,j,-1].astype(float).mean()))
    diffs = []
    for j in [1,0,3]:
        diffs.append(np.stack([score[:,:,2] - score[:,:,j],
                               top5[:,:,2,-1] - top5[:,:,j,-1],
                               ce[:,:,2,-1] - ce[:,:,j,-1]], axis=-1).mean(1))
    bounds = intervals(y, np.hstack(diffs))
    for i, j in enumerate([1,0,3]):
        change = score[:,:,2] - score[:,:,j]
        report['paired']['joint_minus_' + ORDER[j]] = dict(
            top1_pp_by_seed=change.mean(0).tolist(),
            improvements=(change>0).sum(0).tolist(), regressions=(change<0).sum(0).tolist(),
            **{metric: dict(delta=float(diffs[i][:,k].mean()), ci95=bounds[3*i+k].tolist())
               for k, metric in enumerate(['top1_pp','top5_pp','ce'])})
    s = side[:,:,2].astype(float)
    report['side_px'] = dict(mean_by_step=s.mean((0,1)).tolist(),
        mean_by_seed_step=s.mean(0).tolist(), sd_by_seed_step=s.std(0).tolist(),
        p05_p50_p95=np.percentile(s, [5,50,95], axis=(0,1)).tolist(),
        frac_over_4px=float((np.abs(s-112)>4).mean()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--splits', nargs='+', default=['v2','imagenet'], choices=['v2','imagenet'])
    args = parser.parse_args()
    for split in args.splits:
        data = stats(args.root, split)
        (args.root / (split + '-summary.json')).write_text(json.dumps(data, indent=2, allow_nan=False))
        print(split)
        for label, values in data['policies'].items():
            print(label, values['top1_by_step'][-1], values['top1_by_seed'])
        for label, values in data['paired'].items():
            print(label, values['top1_pp'])
        print('side px', data['side_px']['mean_by_step'])
