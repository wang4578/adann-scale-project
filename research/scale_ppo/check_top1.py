from pathlib import Path
import json
import sys
import numpy as np
from summarize_scale import SEEDS, intervals

root = Path(__file__).resolve().parent / 'full'
for split in ('imagenet', 'v2'):
    path = root / (split + '-top1.npz')
    if '--pack' in sys.argv:
        masks = []
        for seed in SEEDS:
            with np.load(root / str(seed) / (split+'.npz')) as trial, np.load(root / str(seed) / (split+'-mean.npz')) as ctrl:
                if masks:
                    np.testing.assert_array_equal(trial['ids'], ids)
                    np.testing.assert_array_equal(trial['labels'], y)
                ids, y = trial['ids'], trial['labels']
                np.testing.assert_array_equal(ctrl['ids'], ids)
                np.testing.assert_array_equal(ctrl['labels'], y)
                masks.append(np.column_stack([trial['top5'][:,:,-1,0], ctrl['pred']]) == y[:,None])
        np.savez_compressed(path, hits=np.stack(masks, 1), labels=y.astype(np.int16))
    with np.load(path) as data:
        y = data['labels']
        hits = data['hits'].astype(float) * 100
    n = 50000 if split == 'imagenet' else 2000
    assert hits.shape == (n, 3, 5)
    np.testing.assert_array_equal(np.bincount(y), np.full(1000, n//1000))
    main = json.loads((root / (split+'-summary.json')).read_text())
    control = json.loads((root / (split+'-mean-summary.json')).read_text())
    for i, name in enumerate(['original','fixed','joint','forced112','average']):
        stats = control if i==4 else main['policies'][name]
        np.testing.assert_allclose(hits[:,:,i].mean(0), stats['top1_by_seed'])
    paired = hits[:,:,2,None] - hits[:,:,[1,0,3,4]]
    paired = paired.mean(1)
    ci = intervals(y, paired)
    for i, name in enumerate(['fixed','original','forced112','average']):
        key = 'joint_minus_' + name
        stats = control[key] if i==3 else main['paired'][key]['top1_pp']
        np.testing.assert_allclose(ci[i], stats['ci95'], atol=1e-8)
        np.testing.assert_allclose(paired[:,i].mean(), stats['pp' if i==3 else 'delta'], atol=1e-8)
    print(split, 'verified', hits.mean((0,1)), 'paired CI', ci)
