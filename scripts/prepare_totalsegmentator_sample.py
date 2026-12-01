"""Create a synthetic TotalSegmentator-format sample; never overwrite patient data.

Run: .venv/bin/python scripts/prepare_totalsegmentator_sample.py --out data/raw_patient/s0001
The synthetic alternative is deliberately used instead of an unpinned Zenodo download.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.extract_patient_anchors import DEFAULT_SAMPLE, generate_synthetic_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory() as directory:
            sample = generate_synthetic_case(Path(directory) / 'sample')
            assert (sample / 'ct.nii.gz').exists()
            assert len(list((sample / 'segmentations').glob('*.nii.gz'))) == 9
            print('Synthetic sample self-test: passed (9 masks)')
    else:
        generate_synthetic_case(args.out)


if __name__ == '__main__':
    main()
