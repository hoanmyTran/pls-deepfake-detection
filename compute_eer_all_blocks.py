"""Compute per-dataset EER, macro-average EER, and pooled EER for each layer.

Expected root/dataset/score_fp.csv, score_b0.csv, ...; all datasets contain
ID,Score,Label, where Score='[fake_logit, real_logit]'.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from evaluation.eer import parse_file, compute_metrics


def get_stage(path):
    m = re.fullmatch(r"score_(fp|b\d+)\.csv", path.name)
    return m.group(1) if m else None


def sort_stage(stage):
    return -1 if stage == "fp" else int(stage[1:])


def summarize(score_dir, datasets=None, output_csv=None):
    root = Path(score_dir)
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if datasets:
        folders = [p for p in folders if p.name in datasets]
    if not folders:
        raise ValueError(f"No dataset folders under {root}; expected root/dataset/score_fp.csv")
    stages = sorted({get_stage(p) for folder in folders for p in folder.glob('score_*.csv') if get_stage(p)}, key=sort_stage)
    summary = []
    for stage in stages:
        rows = []
        all_y, all_logits = [], []
        for folder in folders:
            path = folder / f"score_{stage}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing stage {stage} in {folder}; pooled analysis requires the same datasets at each stage")
            group = parse_file(path)["Pooled"]
            y = np.asarray(group['y_true'], dtype=int)
            logits = np.asarray(group['logits'], dtype=float)
            if len(np.unique(y)) != 2:
                raise ValueError(f"{path} does not contain both classes")
            result = compute_metrics(y, logits)
            rows.append({'dataset': folder.name, **result})
            all_y.append(y)
            all_logits.append(logits)
        mean_eer = float(np.mean([r['eer'] for r in rows]))
        pooled = compute_metrics(np.concatenate(all_y), np.concatenate(all_logits))
        summary.append({'layer': stage.upper(), 'average_eer': mean_eer, 'pooled_eer': pooled['eer'], 'pooled_threshold': pooled['eer_threshold'], 'num_datasets': len(rows), 'num_trials': sum(len(y) for y in all_y)})
        print(f"\n{'='*75}\n STAGE: {stage.upper()}\n{'='*75}")
        print(pd.DataFrame(rows).set_index('dataset').rename(columns={'eer':'EER (%)','eer_threshold':'Threshold'}).to_string())
        print(f"Average EER: {mean_eer:.4f}%  |  Pooled EER: {pooled['eer']:.4f}%  |  Pooled threshold: {pooled['eer_threshold']:.4f}")
    result = pd.DataFrame(summary)
    if output_csv:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out, index=False)
    print('\n===== LAYER SUMMARY =====')
    print(result.to_string(index=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score_dir', required=True)
    parser.add_argument('--datasets', nargs='*', help='Optional exact dataset folder names')
    parser.add_argument('--output_csv', default=None)
    args = parser.parse_args()
    summarize(args.score_dir, args.datasets, args.output_csv)
