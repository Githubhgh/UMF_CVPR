"""Generate multi-person motion and save joints [n, frames, 22, 3]. See README, section 5."""
import argparse
import os
import random
import sys

import numpy as np
import torch

os.environ['UMF'] = ''
os.environ['umf_current_epoch'] = str(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--text', help='group prompt shared by all persons')
    ap.add_argument('--texts_file', help='one prompt per line, one line per person (overrides --n)')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--length', type=int, default=240, help='frames at 30 fps (max 299)')
    ap.add_argument('--auto_rewrite', action='store_true', help="rewrite '<n> people <action>' into two-person prompts")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args, rest = ap.parse_known_args()
    if (args.text is None) == (args.texts_file is None): ap.error('give exactly one of --text / --texts_file')
    texts = [l.strip() for l in open(args.texts_file) if l.strip()] if args.texts_file else None
    if texts is not None: args.n = len(texts)
    sys.argv = [sys.argv[0]] + rest  # remaining args go to the UMF config parser

    from umf.config import parse_args
    from umf.data.get_data import get_datasets
    from umf.models.get_model import get_model
    from umf.utils.logger import create_logger

    cfg = parse_args(phase='test'); cfg.FOLDER = cfg.TEST.FOLDER
    logger = create_logger(cfg, phase='test')
    model = get_model(cfg, get_datasets(cfg, logger=logger, phase='test')[0])
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(sd, strict=True); del sd
    model = model.cuda().eval(); model._update_react_training_flag()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    zs = model.sample_group(args.text, args.n, args.length, auto_rewrite=args.auto_rewrite, texts=texts)
    L = args.length; joints = []
    with torch.no_grad():
        for z in zs:
            f = model.vae.decode(z, [L + 1])
            f = model.normalizer_ih.backward(torch.stack([f, f], 2)).reshape(-1, 300, 2, 262)[0, :L, 0]
            joints.append(f[:, :66].reshape(L, 22, 3).float().cpu().numpy())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, np.stack(joints)); print('saved', args.out, np.stack(joints).shape)


if __name__ == '__main__':
    main()
