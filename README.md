# Composer-conditioned piano generation

1. From the project root, install the dependencies and open the notebook:

   ```sh
   python -m pip install -r requirements.txt
   jupyter notebook main.ipynb
   ```

2. Run [main.ipynb](./main.ipynb) from top to bottom. Its first code cell downloads and extracts the official [MAESTRO v3.0.0 MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) if the metadata CSV is missing. The remaining cells load the official splits and display the dataset overview.

Git does not track the dataset or the empty model directories.
