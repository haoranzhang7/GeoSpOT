"""Plot constrained-selection embeddings vs. target domain, split by K.

Reads constrained_selection_mean_by_config.csv; domains 12/34/57 share one
3-panel figure, 'global' gets its own single-panel figure. One figure per
(metric, budget).
"""

import os, argparse
import pandas as pd, numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams.update({
    'font.size': 32, 'axes.titlesize': 34, 'axes.labelsize': 34,
    'xtick.labelsize': 32, 'ytick.labelsize': 32, 'legend.fontsize': 30,
    'axes.linewidth': 2.2, 'xtick.major.width': 2.2, 'ytick.major.width': 2.2,
    'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round', 'lines.dash_capstyle': 'round',
})

METHOD_ORDER = ['resnet50', 'geoclip', 'satclip_L40', 'geodesic', 'resnet50+geoclip', 'resnet50+satclip', 'resnet50+geodesic']
METHOD_LABELS = {
    'resnet50': 'ResNet50', 'geoclip': 'GeoCLIP', 'satclip_L40': 'SatCLIP', 'geodesic': 'Geodesic',
    'resnet50+geoclip': 'ResNet50+GeoCLIP', 'resnet50+satclip': 'ResNet50+SatCLIP', 'resnet50+geodesic': 'ResNet50+Geodesic',
}
METHOD_COLORS = dict(zip(METHOD_ORDER, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7']))
SINGLE_METHODS = [m for m in METHOD_ORDER if '+' not in m]

K_ORDER = ['1', '2', '5']
K_MARKERS = {'1': 'o', '2': 's', '5': '^'}
K_DODGE = {'1': -0.22, '2': 0.0, '5': 0.22}

METRIC_YLABELS = {
    'test_acc': 'Test Accuracy on Target Domain',
    'test_top3_acc': 'Test Top-3 Accuracy on Target Domain',
    'test_top5_acc': 'Test Top-5 Accuracy on Target Domain',
}


def load_data(csv_path):
    """Long format: one row per (domain, budget, K, method, metric) with value_est/std_est."""
    raw = pd.read_csv(csv_path).rename(columns={'target_domain': 'domain', 'embedding': 'method'})
    raw['domain'] = raw['domain'].astype(str)
    raw['K'] = raw['K'].astype(str)
    raw['budget'] = raw['budget'].astype(int)
    keys = raw[['domain', 'budget', 'K', 'method']]
    return pd.concat([keys.assign(metric=metric, value_est=raw[f'{metric}_mean'], std_est=raw[f'{metric}_std'])
                      for metric in METRIC_YLABELS], ignore_index=True)


def plot(df, domains, metric, out_path, methods=METHOD_ORDER):
    panel_width = max(9, 1.9 * len(methods))
    fig, axes = plt.subplots(1, len(domains), figsize=(panel_width * len(domains), 9.5), sharey=True, squeeze=False)
    axes = axes[0]
    x = np.arange(len(methods))

    for ax, domain in zip(axes, domains):
        domain_df = df[df['domain'] == domain]
        for i, method in enumerate(methods):
            for k in K_ORDER:
                matches = domain_df[(domain_df['method'] == method) & (domain_df['K'] == k)]
                if matches.empty:
                    continue
                row = matches.iloc[0]
                _, _, (barlinecol,) = ax.errorbar(
                    x[i] + K_DODGE[k], row['value_est'], yerr=row['std_est'],
                    fmt=K_MARKERS[k], color=METHOD_COLORS[method], ecolor=METHOD_COLORS[method],
                    elinewidth=3.5, capsize=8, capthick=3.5, markersize=22,
                    markeredgecolor='white', markeredgewidth=2, zorder=3)
                barlinecol.set_capstyle('round')

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=40, ha='right')
        ax.set_xlim(-0.6, len(methods) - 0.4)
        ax.set_title(f'Target Domain: {domain.capitalize()}', pad=16)
        ax.grid(axis='y', alpha=0.3, zorder=0)
        ax.tick_params(axis='both', which='major', pad=8)
        ax.spines[['top', 'right']].set_visible(False)

    axes[0].set_ylabel(METRIC_YLABELS.get(metric, metric))
    k_handles = [plt.Line2D([0], [0], marker=K_MARKERS[k], linestyle='None', markersize=22, label=rf'$K={k}$',
                             markerfacecolor='none', markeredgecolor='dimgray', markeredgewidth=3.5) for k in K_ORDER]
    fig.legend(handles=k_handles, loc='upper center', ncol=len(k_handles), bbox_to_anchor=(0.5, 1.08), frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.9])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f'Saved: {out_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', default='results/subset/constrained_selection_mean_by_config.csv')
    parser.add_argument('--out', default='plot/plots/constrained_selection_method_vs_baselines.png')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--metrics', nargs='+', default=None)
    parser.add_argument('--embeddings', choices=['all', 'single', 'both'], default='both',
                         help='all = include "+" combined embeddings, single = exclude them, both = save both versions')
    args = parser.parse_args()

    df = load_data(args.csv)
    all_domains = list(df['domain'].unique())
    domains = args.domains or sorted(d for d in all_domains if d != 'global')
    metrics = args.metrics or list(METRIC_YLABELS)
    method_variants = {'all': [('', METHOD_ORDER)], 'single': [('_single', SINGLE_METHODS)],
                        'both': [('', METHOD_ORDER), ('_single', SINGLE_METHODS)]}[args.embeddings]

    root, ext = os.path.splitext(args.out)
    for metric in metrics:
        metric_df = df[df['metric'] == metric]
        for budget in sorted(metric_df['budget'].unique()):
            budget_df = metric_df[metric_df['budget'] == budget]
            for suffix, methods in method_variants:
                plot(budget_df, domains, metric, f'{root}_N{budget}_{metric}{suffix}{ext}', methods)
                if 'global' in all_domains:
                    plot(budget_df, ['global'], metric, f'{root}_N{budget}_{metric}_global{suffix}{ext}', methods)


if __name__ == '__main__':
    main()
