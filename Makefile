# Harvest on the PC of the outputs copied to the Drive by the Colab notebooks
# (drive_data.sync_outputs, PeriodicSync): summaries, logs, tables and figures, without
# weights or checkpoints. `make harvest-all` also takes the checkpoints.
RUNS_REMOTE ?= gdrive:OncoImaging/runs/experiments
harvest:
	rclone copy $(RUNS_REMOTE) experiments --include '*.json' --include '*.csv' \
		--include '*.md' --include '*.png' --include '*.txt' \
		--include '*.yaml' --include 'mlflow.db'

harvest-all:
	rclone copy $(RUNS_REMOTE) experiments --progress

.PHONY: harvest harvest-all
