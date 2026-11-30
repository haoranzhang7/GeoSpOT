"""Camera-ready (one-column) side-by-side comparison of subset-selection methods
across target domains.

Text results: US/China come from results/subset_selection_chart_estimates_from_image.csv
(values traced off an existing results chart, since the local checkpoints/eval outputs for
these two targets no longer exist and wandb only has validation, not test, accuracy).
Other domains come from a zeroshot-eval summary CSV: either every summary/*.csv under
--results_root/2_zeroshot_eval_subset/--model (default), or a single --summary_csv.

Image results: pass a per-seed CSV via --all_seeds_csv instead.

Usage:
  python plot/plot_subset_selection_target_comparison.py
  python plot/plot_subset_selection_target_comparison.py --summary_csv path/to/summary.csv \
      --no_chart_estimates --include_combos --out_dir plot/plots/subset_selection/geoyfcc_text
  python plot/plot_subset_selection_target_comparison.py \
      --all_seeds_csv results/subset/constrained_selection_all_seeds.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from build_subset_selection_csv import load_summary
from plot_method_vs_baselines import K_ORDER, K_MARKERS
from trend_common import EMBEDDING_COLORS

# Wider than plot_method_vs_baselines.K_DODGE so the 3 K points per method don't overlap.
K_DODGE = {'1': -0.28, '2': 0.0, '5': 0.28}

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 12, 'axes.titlesize': 12, 'axes.labelsize': 12,
    'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10, 'axes.linewidth': 0.6,
    'axes.edgecolor': '#555555',
})

METRICS = {'acc': 'Test Accuracy', 'top3_acc': 'Test Top-3 Accuracy', 'top5_acc': 'Top-5 Test Accuracy'}
GLOBAL_COLOR = 'grey'
COUNTRY_NAMES = {'57': 'US', '12': 'China'}  # country_id codes used as target domains

TEXT_DOMAINS = ['US', 'China', 'all']
TEXT_METHODS = ['random', 'geodesic', 'geoclip', 'satclip', 'bert']
TEXT_METHOD_ORDER = ['random', 'bert', 'geoclip', 'satclip', 'geodesic', 'geoclip+bert', 'satclip+bert', 'geodesic+bert']
TEXT_LABELS = {
    'random': 'Random', 'bert': 'BERT', 'geoclip': 'GeoCLIP', 'satclip': 'SatCLIP', 'geodesic': 'Geodesic',
    'geoclip+bert': 'GeoCLIP+BERT', 'satclip+bert': 'SatCLIP+BERT', 'geodesic+bert': 'Geodesic+BERT',
}
TEXT_COLORS = {'random': 'black', **EMBEDDING_COLORS}

# Image analog of the text setup: resnet50 plays bert's role, so it reuses bert's colors.
IMAGE_DOMAINS = ['12', '34', '57', 'global']
IMAGE_METHODS = ['random', 'geodesic', 'geoclip', 'satclip_L40', 'resnet50']
IMAGE_METHOD_ORDER = ['random', 'resnet50', 'geoclip', 'satclip_L40', 'geodesic',
                      'resnet50+geoclip', 'resnet50+satclip', 'resnet50+geodesic']
IMAGE_LABELS = {
    'random': 'Random', 'resnet50': 'ResNet50', 'geoclip': 'GeoCLIP', 'satclip_L40': 'SatCLIP', 'geodesic': 'Geodesic',
    'resnet50+geoclip': 'GeoCLIP+ResNet50', 'resnet50+satclip': 'SatCLIP+ResNet50', 'resnet50+geodesic': 'Geodesic+ResNet50',
}
IMAGE_COLORS = {
    'random': 'black', 'resnet50': EMBEDDING_COLORS['bert'], 'geoclip': EMBEDDING_COLORS['geoclip'],
    'satclip_L40': EMBEDDING_COLORS['satclip'], 'geodesic': EMBEDDING_COLORS['geodesic'],
    'resnet50+geoclip': EMBEDDING_COLORS['geoclip+bert'], 'resnet50+satclip': EMBEDDING_COLORS['satclip+bert'],
    'resnet50+geodesic': EMBEDDING_COLORS['geodesic+bert'],
}


def chart_estimate_df(csv_path):
    df = pd.read_csv(csv_path)
    df['method'] = df['method'].str.lower()
    return df[df['domain'].isin(['US', 'China']) & ~df['method'].str.contains(r'\+')]


def aggregate_seeds(df, metric_col, include_combos):
    """Mean/std of metric_col over seeds per (domain, budget, K, method)."""
    if not include_combos:
        df = df[~df['method'].str.contains(r'\+')]
    stats = df.groupby(['domain', 'budget', 'K', 'method']).agg(
        value_est=(metric_col, 'mean'), std_est=(metric_col, 'std'), n_seeds=('model_seed', 'nunique')).reset_index()
    stats['std_est'] = stats['std_est'].fillna(0.0)
    return stats


def summary_domain_df(summary_csv, results_root, model, include_combos, metric):
    df = pd.read_csv(summary_csv) if summary_csv else load_summary(results_root, model)
    df['domain'] = df['tgt_country'].str.replace('^Domain ', '', regex=True)
    df['method'] = df['select_by'].where(df['select_by'] != 'ot', df['ot_embedding_type'])
    df['budget'] = df['budget'].astype(int)
    df['K'] = df['num_select'].astype(int).astype(str)
    return aggregate_seeds(df, metric, include_combos)


def all_seeds_domain_df(csv_path, include_combos, metric):
    df = pd.read_csv(csv_path).rename(columns={'target_domain': 'domain', 'embedding': 'method'})
    df['domain'] = df['domain'].astype(str)
    df['budget'] = df['budget'].astype(int)
    df['K'] = df['K'].astype(str)
    return aggregate_seeds(df, f'test_{metric}', include_combos)


def plot(df, domains, methods, out_path, ylabel, colors, labels):
    fig, axes = plt.subplots(1, len(domains), figsize=(2.0 * len(domains), 2.6), sharey=True, squeeze=False)
    axes = axes[0]
    x = np.arange(len(methods))
    for ax, domain in zip(axes, domains):
        ddf = df[df['domain'] == domain]
        for mi, method in enumerate(methods):
            for k in K_ORDER:
                matches = ddf[(ddf['method'] == method) & (ddf['K'] == k)]
                if matches.empty:
                    continue
                r = matches.iloc[0]
                ax.errorbar(x[mi] + K_DODGE[k], r['value_est'], yerr=r['std_est'], fmt=K_MARKERS[k],
                             color=colors[method], ecolor=colors[method], elinewidth=1.0,
                             capsize=2.5, capthick=1.0, markersize=4.5, markeredgecolor='white', markeredgewidth=0.4, zorder=3)

        global_rows = ddf[ddf['method'] == 'global']
        if len(global_rows):
            g = global_rows.iloc[0]
            ax.axhspan(g['value_est'] - g['std_est'], g['value_est'] + g['std_est'], color=GLOBAL_COLOR, alpha=0.15, zorder=1)
            ax.axhline(g['value_est'], color=GLOBAL_COLOR, linestyle='--', linewidth=1, zorder=2)

        ax.set_xticks(x)
        ax.set_xticklabels([labels[m].replace('+', ' + ') for m in methods], rotation=40, ha='right')
        ax.set_xlim(-0.6, len(methods) - 0.4)
        title = 'Global' if domain in ('all', 'global') else COUNTRY_NAMES.get(domain, domain)
        ax.set_title(f'Target: {title}', pad=3, fontsize=12)
        ax.grid(axis='y', alpha=0.3, linewidth=0.4, zorder=0)
        ax.tick_params(width=0.6, length=2, pad=2)

    axes[0].set_ylabel(ylabel, fontsize=12)
    axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    handles = [plt.Line2D([0], [0], marker=K_MARKERS[k], linestyle='None', markersize=6, label=f'$K={k}$',
                          markerfacecolor='none', markeredgecolor='dimgray', markeredgewidth=1.0) for k in K_ORDER]
    if (df['method'] == 'global').any():
        handles.append(plt.Line2D([0], [0], color=GLOBAL_COLOR, linestyle='--', linewidth=1, label='Global'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles),
               bbox_to_anchor=(0.5, 0.98), frameon=False, handletextpad=0.3, columnspacing=1.2)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    # Pin the axes' vertical extent so the larger camera-ready fonts don't shrink the plot area.
    fig.subplots_adjust(wspace=0.1, top=0.8074358974358973, bottom=0.20751586518158627)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {out_path}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--all_seeds_csv', default=None,
                   help='Per-seed image CSV (budget, K, embedding, target_domain, model_seed, test_<metric>). '
                        'Overrides all text-result options below.')
    p.add_argument('--summary_csv', default=None, help='Single summary CSV to load, instead of globbing --results_root/--model.')
    p.add_argument('--results_root', default='results/subset/test_results')
    p.add_argument('--model', default='bert_singlelabel')
    p.add_argument('--chart_estimates_csv', default='results/subset_selection_chart_estimates_from_image.csv')
    p.add_argument('--no_chart_estimates', action='store_true', help='Skip the US/China chart-estimate rows.')
    p.add_argument('--metric', default='acc', choices=list(METRICS), help='Metric to plot (chart estimates only cover acc).')
    p.add_argument('--include_combos', action='store_true', help="Include '+' combo methods.")
    p.add_argument('--domains', nargs='+', default=None, help='Domains to plot, in order (default: preset list plus any extra found).')
    p.add_argument('--methods', nargs='+', default=None, help='Methods to plot, in order, kept even if missing from the data.')
    p.add_argument('--out_dir', default='plot/plots')
    p.add_argument('--out_prefix', default='subset_selection_target_comparison')
    return p.parse_args()


def main():
    args = parse_args()
    if args.all_seeds_csv:
        df = all_seeds_domain_df(args.all_seeds_csv, args.include_combos, args.metric)
        default_domains, colors, labels = IMAGE_DOMAINS, IMAGE_COLORS, IMAGE_LABELS
        default_methods = IMAGE_METHOD_ORDER if args.include_combos else IMAGE_METHODS
    else:
        parts = [summary_domain_df(args.summary_csv, args.results_root, args.model, args.include_combos, args.metric)]
        if not args.no_chart_estimates and args.metric == 'acc':
            parts.insert(0, chart_estimate_df(args.chart_estimates_csv))
        df = pd.concat(parts, ignore_index=True)
        default_domains, colors, labels = TEXT_DOMAINS, TEXT_COLORS, TEXT_LABELS
        default_methods = TEXT_METHOD_ORDER if args.include_combos else TEXT_METHODS

    found_domains = df['domain'].unique()
    methods = args.methods or [m for m in default_methods if m in df['method'].unique()]
    domains = args.domains or default_domains + sorted(set(found_domains) - set(default_domains))
    domains = [d for d in domains if d in found_domains]

    n_seeds = sorted(df['n_seeds'].dropna().unique().astype(int)) if 'n_seeds' in df else []
    print(f'{len(methods)} methods: {methods}')
    print(f'Seed counts per (domain, budget, K, method) cell: {n_seeds}')

    for budget in sorted(df['budget'].unique()):
        bdf = df[df['budget'] == budget]
        bdomains = [d for d in domains if d in bdf['domain'].unique()]
        out_path = f'{args.out_dir}/{args.out_prefix}_{"-".join(methods)}_{args.metric}_N{budget}.png'
        plot(bdf, bdomains, methods, out_path, METRICS[args.metric], colors, labels)


if __name__ == '__main__':
    main()
