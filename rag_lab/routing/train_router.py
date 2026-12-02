"""Train from fingerprint-matched judgments and measured inference costs."""
import argparse
import json
from collections import defaultdict, Counter
from pathlib import Path

from .query_features import features, FEATURE_NAMES
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.utility import score_index, linked_score, utility
from rag_lab.core.outcomes import answered, status


def prepare_rows(generations, scores, *, lambda_calls=0.025, lambda_seconds=0.0,
                 quality_key='answer_correctness', backend='dense'):
    index = score_index(scores)
    grouped = defaultdict(list)
    seen = set()
    portfolio = {r['strategy'] for r in generations if r.get('backend') == backend}
    selected=[r for r in generations if r.get('backend')==backend]
    if len({r.get('model') for r in selected})>1:
        raise ValueError('Training generation models must match')
    for row in generations:
        if row.get('backend') != backend:
            continue
        key = (row['id'], row['strategy'])
        if key in seen:
            raise ValueError(f'Duplicate training generation: {key}')
        seen.add(key)
        score = linked_score(row, index)
        if answered(row):
            if not score or quality_key not in score:
                continue  # stale, unversioned and unmatched scores never become labels
            quality = score[quality_key]
        elif status(row) == 'abstained':
            quality = 0.0
        else:
            continue
        if 'gpt_requests' not in (row.get('trace') or {}):
            continue  # no guessed inference costs for historical rows
        value = utility(row, quality, lambda_calls=lambda_calls, lambda_seconds=lambda_seconds)
        grouped[row['id']].append((value, row['strategy'], row['question']))
    labeled = []
    for qid, options in grouped.items():
        if len(portfolio) < 2 or {name for _, name, _ in options} != portfolio:
            continue  # require the same complete candidate portfolio for every label
        if len({question for _, _, question in options}) != 1:
            raise ValueError(f'Conflicting question text: {qid}')
        best = max(options, key=lambda x: (x[0], x[1]))
        labeled.append((qid, best[2], best[1], best[0]))
    return sorted(labeled)


def train(generations, scores, output, seed=42, backend='dense',
          lambda_calls=0.025, lambda_seconds=0.0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    import joblib
    examples = prepare_rows(generations, scores, backend=backend,
                            lambda_calls=lambda_calls, lambda_seconds=lambda_seconds)
    if len(examples) < 25:
        raise ValueError('Need at least 25 distinct questions with a complete scored strategy portfolio and measured costs')
    labels = [label for _, _, label, _ in examples]
    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError('Need at least two winning strategies with two examples each')
    x = [features(q) for _, q, _, _ in examples]
    train_i, test_i = train_test_split(list(range(len(examples))), test_size=0.25,
                                     random_state=seed, stratify=labels)
    model = RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=2,
                                   random_state=seed, class_weight='balanced')
    model.fit([x[i] for i in train_i], [labels[i] for i in train_i])
    predictions = model.predict([x[i] for i in test_i])
    accuracy = sum(p == labels[i] for p, i in zip(predictions, test_i)) / len(test_i)
    index=score_index(scores)
    values={}
    for row in generations:
        if row.get('backend')!=backend or row['id'] not in {e[0] for e in examples}:
            continue
        quality=linked_score(row,index)['answer_correctness'] if answered(row) else 0.0
        values[row['id'],row['strategy']]=utility(row,quality,lambda_calls=lambda_calls,
                                                lambda_seconds=lambda_seconds)
    portfolio=sorted({name for _,name in values})
    fixed=max(portfolio,key=lambda name:sum(values[examples[i][0],name] for i in train_i))
    default='naive' if 'naive' in portfolio else portfolio[0]
    probabilities=model.predict_proba([x[i] for i in test_i])
    choices=[prediction if max(probs)>=.4 else default
             for prediction,probs in zip(predictions,probabilities)]
    achieved=[values[examples[i][0],choice] for i,choice in zip(test_i,choices)]
    fixed_values=[values[examples[i][0],fixed] for i in test_i]
    oracle=[max(values[examples[i][0],name] for name in portfolio) for i in test_i]
    artifact = {'schema': 'strategy-router-v2', 'features': FEATURE_NAMES, 'model': model,
                'backend': backend, 'strategies': sorted({r['strategy'] for r in generations if r.get('backend') == backend}),
                'objective': {'lambda_calls': lambda_calls, 'lambda_seconds': lambda_seconds},
                'holdout_accuracy': accuracy, 'train_questions': len(train_i), 'test_questions': len(test_i),
                'train_ids': [examples[i][0] for i in train_i],
                'test_ids': [examples[i][0] for i in test_i],
                'default':default,'confidence_threshold':.4,
                'utility_holdout':{'router':sum(achieved)/len(test_i),
                                   'fixed_selected_on_train':fixed,
                                   'fixed':sum(fixed_values)/len(test_i),
                                   'mean_regret':sum(o-a for o,a in zip(oracle,achieved))/len(test_i)},
                'seed': seed, 'evaluation_scope': 'question_random_split_not_paper_disjoint'}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Choose a new router artifact: {output}')
    joblib.dump(artifact, output)
    return {key: value for key, value in artifact.items() if key not in ('model', 'features')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--generations', required=True)
    p.add_argument('--scores', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--backend', default='dense')
    p.add_argument('--lambda-calls', type=float, default=0.025)
    p.add_argument('--lambda-seconds', type=float, default=0.0)
    a = p.parse_args()
    print(json.dumps(train(read_jsonl(a.generations), read_jsonl(a.scores), a.output,
                           backend=a.backend, lambda_calls=a.lambda_calls,
                           lambda_seconds=a.lambda_seconds), indent=2))


if __name__ == '__main__':
    main()
