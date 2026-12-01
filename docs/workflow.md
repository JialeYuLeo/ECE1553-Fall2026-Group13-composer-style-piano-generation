# Team workflow

## Shared baseline

- Dataset: MAESTRO v3 MIDI.
- Data splits, preprocessing, and experiment settings must be agreed
  upon before comparing models.
- Record the code commit, configuration, random seed, and data version
  for each run.

## Model ownership

| Model | Description | Owner | Status |
| --- | --- | --- | --- |
| A | LSTM with composer label | TBD | Planned |
| B | Transformer with composer label | TBD | Planned |
| C | Transformer with style encoder | TBD | Planned |
| D | Transformer with reference prompt | TBD | Planned |
| J | Style encoder / composer classifier | TBD | Planned |
| S | Independent evaluation classifier | TBD | Planned |

## Experiment artifacts

Keep large datasets, caches, and model checkpoints outside ordinary Git.
Record where checkpoints can be obtained and which configuration and
code version produced them.

## Comparison

Evaluate models using the same test data, metrics, and scorer version.
Save selected tables and figures with enough information to identify
the corresponding runs.

## Branches

`main` contains shared, reviewed code and documentation. Model-specific
branches are created when the shared training baseline is ready.