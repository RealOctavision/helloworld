"""Capture the observed remote initialization failure and preserve five fits.

This helper performs hash/metadata checks and writes amendment.json only. It
cannot train, extend the original deadline, or change the experiment protocol.
"""
import argparse
import json
from campaign import create_amendment_record

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-deadline', type=float, required=True)
    args = parser.parse_args()
    record = create_amendment_record(args.expected_deadline)
    print(json.dumps(dict(amendment='amendment.json', preserved_fits=record['preserved_fits'],
                          planned_fits=record['planned_fits'],
                          original_deadline_unix=record['original_deadline_unix'])), flush=True)
