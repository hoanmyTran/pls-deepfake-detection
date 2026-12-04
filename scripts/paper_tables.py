"""Prepare YAML configs for the table submission scripts."""
import os
from pathlib import Path
import sys

import yaml


def experiments(table, spec):
    if table in spec['backbones']:
        for supervision in ('standard', 'aligned'):
            yield table, supervision, 1, 0.05, '19la'
        return
    for row in spec['tables'][table]:
        if isinstance(row, int):
            yield from experiments(row, spec)
        else:
            yield 24, *row


def main(table, stage):
    spec = yaml.safe_load(Path('scripts/paper_tables.yaml').read_text())
    base = Path('config.yaml').read_text()
    datasets = ' '.join(spec['eval_datasets'].get(table, []))
    for backbone, supervision, rho, decay, corpus in experiments(table, spec):
        name, model = spec['backbones'][backbone]
        tag = f'paper-{name}-{supervision}-rho{rho}-k{decay}-{corpus}'
        directory = Path('results') / tag
        config = directory / 'config.yaml'
        best = directory / 'best_checkpoint.txt'
        if stage == 'train':
            if model.startswith('PAPER_OMNI_'):
                if not os.environ.get(model):
                    print(f'{name}: set {model} to a Transformers-compatible encoder.', file=sys.stderr)
                    continue
                model = os.environ[model]
            cfg = yaml.safe_load(base)
            cfg['model'].update(name=tag, pretrained_model=model, supervision=supervision,
                                max_power=rho, k_power=decay)
            cfg['training']['num_epochs'] = 15
            cfg['rawboost']['algo'] = 4
            cfg['dataset']['train']['protocol_path'] = f'protocols/{corpus}_train.csv'
            cfg['dataset']['val']['protocol_path'] = f'protocols/{corpus}_dev.csv'
            contents = yaml.safe_dump(cfg, sort_keys=False)
            directory.mkdir(parents=True, exist_ok=True)
            if config.exists() and config.read_text() != contents:
                sys.exit(f'{config} differs from the requested experiment.')
            if not config.exists():
                config.write_text(contents)
            if best.is_file() and Path(best.read_text().strip()).is_file():
                continue
        elif not config.is_file() or not best.is_file() or not Path(best.read_text().strip()).is_file():
            print(f'{tag}: train before submitting inference.', file=sys.stderr)
            continue
        print(tag, datasets)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
