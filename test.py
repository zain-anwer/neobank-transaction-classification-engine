import pandas as pd
import sys; sys.path.insert(0, "src")
from enrich_pipeline import EnrichmentPipeline
from pathlib import Path

CURR_DIR = Path(__file__).resolve().parent

df = pd.read_csv(CURR_DIR/'data/moneyvis_augmented_unmerged.csv')

pipe = EnrichmentPipeline("artefacts")          # loads all 4 frozen modules
out = pipe.run(df)                              # df: Transaction Date, Transaction Type, Transaction Description, Debit Amount, Credit Amount
out.to_csv(CURR_DIR/'trial_run_output.csv')