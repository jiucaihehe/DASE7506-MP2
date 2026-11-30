# DASE7506 MP3 submission

Run on Linux with Python 3.12 and the official MP3 student package. Extract this submission and run the following from its root. Set COURSE to the absolute path of the separately extracted official package (the directory containing mp3_sql). The official starter ZIP used in this evaluation has SHA-256 406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61.

```bash
export COURSE=/absolute/path/to/MP3_SQL_student_package
python3.12 -m venv /tmp/mp3-env
source /tmp/mp3-env/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$COURSE"
python -m mp3_sql.check_data
mkdir -p outputs
ulimit -v 2097152
python -m mp3_sql.predict --workers 4 --split test --method submission/submission.py --output outputs/test.json
python -m mp3_sql.score --workers 4 --split test --predictions outputs/test.json --output outputs/test-score.json
```

For validation, replace `test` with `validation` in both commands and filenames. To reproduce each ablation, add `--checkpoint submission/no-hints.json` or `--checkpoint submission/no-edits.json` to the validation predictor, using a distinct pair of output paths. The scorer replays the tool traces and runs each final query on three instances. Timing fields vary by machine and change the serialized predictions hash. Provision Python and the pinned SQLGlot dependency before offline execution.

See [the report](report.md) for the method, ablations, measurements, failure cases and attribution.
