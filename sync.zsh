rsync -av --exclude ".venv/" --exclude "*.zip" --exclude "data/" --exclude "lightning_logs/" ./ torch:flow_map_matching/
