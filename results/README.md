# results/: engine outputs

The engine creates everything here, and it is all git-ignored. Layout:

```
results/<broker>/run_index.csv          one row per distinct run ever made
results/<broker>/latest_run.json        strategy -> most recent run folder
results/<broker>/<strategy>_<account>_<runid>/   one folder per distinct test (see docs/DATA_ENGINEERING.md, section 8)
```
