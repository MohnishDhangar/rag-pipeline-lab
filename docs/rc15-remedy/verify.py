"""Reproduce the non-network checks from the exact handoff without modifying it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

KIT = Path(__file__).resolve().parent


def check_output(expected, data):
    path = KIT/'evidence'/expected
    if data!=path.read_bytes():
        raise RuntimeError(f'Reproduction mismatch for {expected}')
    print('Matched',expected,flush=True)


def verify(root, work, synthetic):
    for entry in (KIT/'inputs.sha256').read_text().splitlines():
        digest,name = entry.split('  ',1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Different input '+name)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', ANONYMIZED_TELEMETRY='False',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')

    def run(*args,capture=False):
        result = subprocess.run([sys.executable,'-B',*args],cwd=work,env=env,check=True,
                                stdout=subprocess.PIPE if capture else None)
        return result.stdout

    shutil.copytree(root/'source',work/'source')
    (work/'evaluation/study').mkdir(parents=True)
    shutil.copyfile(root/'evaluation/study/second.py',work/'evaluation/study/second.py')
    shutil.copyfile(KIT/'test_transport.py',work/'test_transport.py')
    env['PYTHONPATH'] = str(work/'source')
    check_output('baseline.json',run(KIT/'recount.py',root,capture=True))
    for version in ('before','after'):
        if version=='after':
            for option in (['--check'],[]):
                subprocess.run(['git','apply',*option,KIT/'reader.patch',KIT/'transport.patch'],
                               cwd=work,check=True)
            run('-m','pytest','-p','no:cacheprovider','-q','source/tests/test_study_fields.py','test_transport.py')
        csv_path = work/f'questions-{version}.csv'
        options = ['--baseline'] if version=='before' else []
        check_output('parser-'+version+'.json',run(KIT/'replay.py',root,csv_path,*options,capture=True))
        if version=='after':
            check_output('question-diff.csv',csv_path.read_bytes())
        if synthetic:
            result = work/f'fixtures-{version}.csv'
            run(KIT/'fixtures.py',result)
            check_output(result.name,result.read_bytes())
            if version=='after':
                import csv
                with result.open() as stream:
                    tests = list(csv.DictReader(stream))
                if len(tests)!=96 or any(row['passed']!='1' for row in tests):
                    raise RuntimeError('Synthetic regression')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handoff_root',type=Path)
    parser.add_argument('--synthetic',action='store_true',help='also exercise the API on generated PDFs')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(args.handoff_root.resolve(), Path(tmp), args.synthetic)
