# Composer-conditioned piano generation

1. Download the official [MAESTRO v3.0.0 MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) and extract it into `data/`. The CSV should be at `data/maestro-v3.0.0/maestro-v3.0.0.csv`, alongside the year folders containing the MIDI files.
2. From the project root, install the dependencies and open the notebook:

   ```sh
   python -m pip install -r requirements.txt
   jupyter notebook main.ipynb
   ```

Run both sections in [main.ipynb](./main.ipynb) to load the official splits and view the dataset overview. Git does not track the dataset or the empty model directories.
