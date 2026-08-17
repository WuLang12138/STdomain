# Locked GCN checkpoint/inference regression

The innovation branch loaded the frozen checkpoints/embeddings read-only and reran the locked clustering inference.

dataset|sample|mode|expected_ARI|observed_ARI|absolute_delta|passed
DLPFC|151507|checkpoint_embedding_inference|0.6845314157723702|0.6845314157723702|0.0|True
DLPFC|151508|checkpoint_embedding_inference|0.5766690306200443|0.5766690306200443|0.0|True
STARmap|STARmap|checkpoint_embedding_inference|0.5965382853551853|0.5965382853551853|0.0|True

All three required smoke cases passed exactly.
