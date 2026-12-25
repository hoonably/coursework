# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4", "numpy>=1.26,<3"]
# ///
"""Draw the two report figures from a Colab analysis ZIP or run directory."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(root, name):
    return list(csv.DictReader(StringIO((root / name).read_text(encoding='utf-8'))))


def read_partition(root, num_clients):
    rows = read_csv(root, 'partition_counts.csv')
    names = {int(row['class_id']): row['class_name'] for row in rows}
    class_ids = sorted(names)
    expected = {(client, class_id) for client in range(num_clients) for class_id in class_ids}
    keys = {(int(row['client_id']), int(row['class_id'])) for row in rows}
    if not class_ids or keys != expected or len(rows) != len(expected):
        raise ValueError('Partition CSV must have one row per client and class.')
    train = np.zeros((num_clients, len(class_ids)), dtype=int)
    heldout = np.zeros_like(train)
    class_columns = {class_id: index for index, class_id in enumerate(class_ids)}
    for row in rows:
        client = int(row['client_id'])
        column = class_columns[int(row['class_id'])]
        train[client, column] = int(row['train_count'])
        heldout[client, column] = int(row['heldout_count'])
    if np.any(train < 0) or np.any(heldout < 0) or np.any(train.sum(axis=1) == 0):
        raise ValueError('Partition CSV has invalid client sample counts.')
    return [names[class_id] for class_id in class_ids], train, heldout.sum(axis=1)


def read_client_curves(root, config, heldout_sizes):
    client_ids = config['eval_client_ids']
    steps = range(config['personalization_steps'] + 1)
    curves = {}
    for method, folder in config['methods'].items():
        rows = read_csv(root, f'{folder}/client_metrics.csv')
        accuracies = {}
        for row in rows:
            client = int(row['client_id'])
            step = int(row['step'])
            correct = int(row['correct'])
            total = int(row['total'])
            if (
                row['method'] != method or client not in client_ids or step not in steps
                or (client, step) in accuracies or total != heldout_sizes[client]
                or total <= 0 or not 0 <= correct <= total
            ):
                raise ValueError(f'Invalid record in {folder}/client_metrics.csv: {row}')
            accuracies[client, step] = 100 * correct / total
        if len(accuracies) != len(client_ids) * len(steps):
            raise ValueError(f'Missing client-step records for {method}.')
        curves[method] = np.array([[accuracies[client, step] for step in steps] for client in client_ids])
    return curves


def save_figure(figure, output, stem):
    for suffix in ('pdf', 'png'):
        figure.savefig(output / f'{stem}.{suffix}', dpi=250, bbox_inches='tight', pad_inches=0.10)
    plt.close(figure)


def plot_partition(classes, train, output):
    train_sizes = train.sum(axis=1)
    clients = np.arange(len(train))
    figure = plt.figure(figsize=(8.2, 5.0), layout='constrained')
    grid = figure.add_gridspec(1, 3, width_ratios=(6.0, 0.27, 2.3))
    heatmap = figure.add_subplot(grid[0])
    scale = figure.add_subplot(grid[1])
    sizes = figure.add_subplot(grid[2], sharey=heatmap)
    image = heatmap.imshow(train / train_sizes[:, None], aspect='auto', cmap='Blues', vmin=0, vmax=1)
    heatmap.set_xticks(np.arange(len(classes)), classes, rotation=38, ha='right')
    heatmap.set_yticks(clients, clients)
    heatmap.set_ylabel('Client ID')
    heatmap.set_title('Training class proportions')
    figure.colorbar(image, cax=scale, ticks=[0, 0.25, 0.50, 0.75, 1.00])
    sizes.barh(clients, train_sizes, height=.76, color='#245D91')
    sizes.tick_params(axis='y', left=False, labelleft=False)
    sizes.set_title('Training samples')
    sizes.grid(axis='x', alpha=.25)
    sizes.set_axisbelow(True)
    save_figure(figure, output, 'partition_heatmap')


def plot_personalization(curves, output):
    figure, axis = plt.subplots(figsize=(6.4, 3.7), layout='constrained')
    palette = ('#245D91', '#CF7620', '#27805B')
    markers = ('o', 's', '^')
    for index, (method, values) in enumerate(curves.items()):
        steps = np.arange(values.shape[1])
        axis.plot(steps, values.mean(axis=0), label=method, color=palette[index],
                  marker=markers[index], markersize=4.5, linewidth=1.6)
        gains = values[:, -1] - values[:, 0]
        print(
            f'{method}: mean {values[:, 0].mean():.2f}% -> {values[:, -1].mean():.2f}%; '
            f'improved {np.count_nonzero(gains > 0)}/{len(gains)}; '
            f'median gain {np.median(gains):+.2f} pp'
        )
    axis.set_xticks(steps)
    axis.set_xlabel('Local SGD steps')
    axis.set_ylabel('Mean held-out client accuracy (%)')
    axis.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)
    axis.grid(alpha=.25)
    axis.spines[['right', 'top']].set_visible(False)
    save_figure(figure, output, 'personalization_curve')


def read_inputs(root, heatmap_only):
    config = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    classes, train, heldout = read_partition(root, config['num_clients'])
    curves = None if heatmap_only else read_client_curves(root, config, heldout)
    return classes, train, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Downloaded analysis ZIP or extracted run folder.')
    parser.add_argument('--out', type=Path, help='Output folder (default: figures/ beside the ZIP).')
    parser.add_argument('--heatmap-only', action='store_true', help='Draw the partition without method CSVs.')
    args = parser.parse_args()

    if args.run.is_dir():
        classes, train, curves = read_inputs(args.run, args.heatmap_only)
    else:
        with ZipFile(args.run) as archive:
            classes, train, curves = read_inputs(ZipPath(archive), args.heatmap_only)
    output = args.out or args.run.parent / 'figures'
    output.mkdir(parents=True, exist_ok=True)

    plot_partition(classes, train, output)
    if curves is not None:
        plot_personalization(curves, output)
    print(f'Figures: {output.resolve()}')


if __name__ == '__main__':
    main()
