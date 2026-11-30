"""Evaluate every subset-selection config against one shared test dataloader."""

import argparse
import glob
import logging
import os
import re
import sys
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(script_dir, '..', '..')))

from src.data.load_datasets import load_dataset
from src.core.utils import setup_logging, setup_seeds
from src.evaluation.zeroshot_test_eval_subset import main, setup_test_dataloader

OT_DEFAULTS = {'ot_method': 'sinkhorn_log', 'ot_reg': '0.01', 'ot_iter': '1000',
               'ot_metric': 'cosine', 'ot_norm': 'max_per_domain'}
OT_SUFFIX = "_{ot_method}_{ot_reg}_{ot_iter}_{ot_metric}_{ot_norm}".format(**OT_DEFAULTS)
RUN_DIR_RE = re.compile(r'1_pretrain_subset(\d+)_K(\d+)_(ot|random)')
OT_METHOD_RE = re.compile(rf'OT_(.+?){re.escape(OT_SUFFIX)}(?:_lambda(.+))?')


def build_configs(a):
    configs = []
    for k in a.k_values:
        for budget in a.budget_values:
            base = {'subset_size': budget, 'val_subset_size': budget // 2,
                    'num_domains': k, 'tgt_domain': a.tgt_domain}
            configs.append({**base, 'domain_selection_method': 'random'})
            for emb in a.ot_embedding_types:
                configs.append({**base, 'domain_selection_method': 'ot',
                                 'ot_embedding_type': emb, **OT_DEFAULTS})
            for emb in a.combined_embeddings:
                configs.append({**base, 'domain_selection_method': 'ot',
                                 'ot_embedding_type': f"{emb}+bert", 'ot_lambda': a.combined_lambda,
                                 **OT_DEFAULTS})
    return configs


def training_completed(log_dir, cfg_stem, seed):
    """True if any `{cfg_stem}_seed{seed}_{timestamp}.log` contains the training-completed marker."""
    for log_path in glob.glob(os.path.join(glob.escape(log_dir), f"{glob.escape(cfg_stem)}_seed{seed}_*.log")):
        with open(log_path) as f:
            if "Training completed in" in f.read():
                return True
    return False


def discover_configs(checkpoint_root, log_root, model_name, domain_type, tgt_domain):
    """Scan disk for every config with a checkpoint for tgt_domain, since the training grid has
    changed across experiments/07_subset_selection.sh revisions. Returns (subset_params, seeds)
    per config, keeping only seeds whose training log confirms completion."""
    ckpt_re = re.compile(rf'(pretrain_{re.escape(domain_type)}_{re.escape(model_name)}_subset(\d+)_K(\d+)_(.+)_V(\d+)'
                         rf'_tgt{tgt_domain})_seed(\d+)_best\.pth')
    found = {}  # config key -> (subset_params, run_dir, cfg_stem, seeds)
    ckpt_paths = glob.glob(os.path.join(glob.escape(checkpoint_root), '*', glob.escape(model_name), '*', '*_best.pth'))
    for ckpt_path in sorted(ckpt_paths):
        run_dir = ckpt_path.split(os.sep)[-4]
        run_match = RUN_DIR_RE.fullmatch(run_dir)
        ckpt_match = ckpt_re.fullmatch(os.path.basename(ckpt_path))
        if not run_match or not ckpt_match:
            continue
        cfg_stem, budget, k, method_part, val_size, seed = ckpt_match.groups()
        if (int(budget), int(k)) != (int(run_match[1]), int(run_match[2])):
            continue

        subset_params = {'subset_size': int(budget), 'val_subset_size': int(val_size),
                         'num_domains': int(k), 'tgt_domain': tgt_domain}
        ot_match = OT_METHOD_RE.fullmatch(method_part)
        if run_match[3] == 'random' and method_part == 'random':
            subset_params['domain_selection_method'] = 'random'
        elif run_match[3] == 'ot' and ot_match:
            subset_params.update(domain_selection_method='ot', ot_embedding_type=ot_match[1],
                                 ot_lambda=ot_match[2], **OT_DEFAULTS)
        else:
            continue  # legacy naming

        key = tuple(sorted(subset_params.items()))
        found.setdefault(key, (subset_params, run_dir, cfg_stem, set()))[3].add(int(seed))

    results = []
    for subset_params, run_dir, cfg_stem, seeds in found.values():
        log_dir = os.path.join(log_root, run_dir, model_name)
        completed = sorted(s for s in seeds if training_completed(log_dir, cfg_stem, s))
        if completed:
            results.append((subset_params, completed))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='geoyfcc_text')
    p.add_argument('--domain_type', default='countries')
    p.add_argument('--data_dir', default='./data')
    p.add_argument('--checkpoint_root', default='./results/subset/checkpoints')
    p.add_argument('--log_root', default='./results/subset/logs')
    p.add_argument('--results_root', default='./results/subset/test_results')
    p.add_argument('--model', default='bert_singlelabel')
    p.add_argument('--eval_batch_size', type=int, default=2048)
    p.add_argument('--summary_csv', type=str,
                   help="Summary CSV (one row per config+seed eval); evals already in it are skipped. Defaults to "
                        "<results_root>/2_zeroshot_eval_subset/<model>/summary/zeroshot_eval_<domain_type>_<model>_summary.csv.")
    p.add_argument('--test_subset_size', type=int, help='Subsample the test set to this many examples (default: full test split).')
    p.add_argument('--seeds', type=int, nargs="+", default=[6651033, 9272605, 1206448, 2180968, 114325])
    p.add_argument('--tgt_domain', type=str, default='all')
    p.add_argument('--k_values', type=int, nargs="+", default=[1, 2, 5])
    p.add_argument('--budget_values', type=int, nargs="+", default=[2000, 5000, 10000])
    p.add_argument('--ot_embedding_types', type=str, nargs="+", default=['bert', 'geoclip', 'satclip', 'geodesic'])
    p.add_argument('--combined_embeddings', type=str, nargs="+", default=['geoclip', 'satclip', 'geodesic'])
    p.add_argument('--combined_lambda', type=str, default='0.5')
    p.add_argument('--discover_checkpoints', action='store_true',
                   help="Instead of building the grid from --k_values/--budget_values/--*_embeddings, evaluate every "
                        "completed checkpoint for --tgt_domain found under --checkpoint_root/--log_root.")
    args = p.parse_args()

    # The domain column is an int (country_id), so anything other than "all" must be cast to match.
    if args.tgt_domain != "all":
        args.tgt_domain = int(args.tgt_domain)

    log_dir = os.path.join(args.log_root, "2_zeroshot_eval_subset", args.model)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"zeroshot_eval_subset_grid_{args.domain_type}_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    setup_logging(log_path)
    logger = logging.getLogger(__name__)
    print(f"Log stored at {log_path}")

    print("Loading Dataset...")
    dataset = load_dataset(args.dataset, root_dir=args.data_dir)

    print(f"Loading Test Dataloader for target domain {args.tgt_domain} (test_subset_size={args.test_subset_size})...")
    g = setup_seeds(args.seeds[0])
    shared_dataloaders = {
        (args.tgt_domain, args.test_subset_size): setup_test_dataloader(
            args.dataset, dataset, args.tgt_domain, args.eval_batch_size, g, args.seeds[0],
            test_subset_size=args.test_subset_size)
    }

    if args.discover_checkpoints:
        runs = discover_configs(args.checkpoint_root, args.log_root, args.model, args.domain_type, args.tgt_domain)
        print(f"Discovered {len(runs)} completed training configs for target domain {args.tgt_domain}")
    else:
        runs = [(subset_params, args.seeds) for subset_params in build_configs(args)]

    for i, (subset_params, seeds) in enumerate(runs):
        print(f"[{i + 1}/{len(runs)}] {subset_params} seeds={seeds}")
        main(argparse.Namespace(**{**vars(args), 'seeds': seeds}), [args.tgt_domain], subset_params,
             summary_csv_override=args.summary_csv,
             dataset=dataset, shared_dataloaders=shared_dataloaders, logger=logger)
