flowchart TD
	node1["augment"]
	node2["data/raw/casting_512x512.dvc"]
	node3["preprocess"]
	node4["train_model"]
	node1-->node4
	node2-->node3
	node3-->node1
