# pipeline.py


import argparse
import json
import os
import pathlib
from pathlib import Path
import shutil
from typing import Dict

import onnxruntime as ort
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoModel, AutoTokenizer


def download_models(model_configs: Dict) -> None:
	for model_config in model_configs:
		model_id = model_config["model_id"]
		storage_dir = model_config["storage_dir"]
		cache_dir = model_config["cache_dir"]

		if os.path.exists(storage_dir) and len(os.listdir(storage_dir)) != 0:
			continue

		print(f"Downloading model {model_id}")
		tokenizer = AutoTokenizer.from_pretrained(
			model_id, cache_dir=cache_dir
		)
		model = AutoModel.from_pretrained(
			model_id, cache_dir=cache_dir, 
		)

		# Save the tokenizer and model to the save path.
		tokenizer.save_pretrained(storage_dir)
		model.save_pretrained(storage_dir)

		# Delete the cache.
		shutil.rmtree(cache_dir)

	print("Finished downloading models.")

def convert_to_onnx(model_id: str, output_dir: Path, opset: int) -> Path:
	"""
	Export the model to ONNX using Hugging Face Optimum.

	Optimum is used over raw torch.onnx.export because it:
	- Correctly handles sentence-transformer pooling layers
	- Sets dynamic axes (batch size, sequence length) automatically
	- Validates the exported graph
	- Saves the tokenizer alongside the model

	Returns the directory containing model.onnx and tokenizer files.
	"""
	print(f"Exporting '{model_id}' to ONNX (opset={opset}) ...")

	# ORTModelForFeatureExtraction covers BERT, RoBERTa, DistilBERT,
	# sentence-transformers, and most embedding-style models.
	model = ORTModelForFeatureExtraction.from_pretrained(
		model_id,
		export=True,
		opset=opset,
	)
	tokenizer = AutoTokenizer.from_pretrained(model_id)

	output_dir.mkdir(parents=True, exist_ok=True)
	model.save_pretrained(str(output_dir))
	tokenizer.save_pretrained(str(output_dir))

	onnx_path = output_dir / "model.onnx"
	if not onnx_path.exists():
		# Optimum sometimes names it differently; find it.
		candidates = list(output_dir.glob("*.onnx"))
		if not candidates:
			raise FileNotFoundError(
				f"ONNX export completed but no .onnx file found in {output_dir}"
			)
		onnx_path = candidates[0]
		print(f"Note: ONNX file saved as '{onnx_path.name}'")

	print(f"ONNX model saved to: {onnx_path}")
	print(f"Tokenizer saved to:  {output_dir}")
	return output_dir


def main():
	# Initialize argument parser.
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--opset",
		type=int,
		default=17,
		help="ONNX opset version (default: 17)",
	)
	parser.add_argument(
		"--skip-validation",
		action="store_true",
		help="Skip the post-export smoke test",
	)

	# Parse args.
	args = parser.parse_args()

	###################################################################
	# Model Configuration Loading & Setup
	###################################################################

	# Open the config.json file to identify all models for this 
	# pipeline.
	with open("config.json", "r") as f:
		models = json.load(f)["models"]

	# Get the model keys and use that to isolate the model 
	# configurations.
	skip_prefixes = ["hkunlp"] # , "bert", "mobilebert", "distilbert"]
	model_keys = sorted([
		key for key in list(models.keys())
		if not any(key.startswith(prefix) for prefix in skip_prefixes)
	])
	model_configs = [
		models[key] for key in model_keys
	]

	# Important paths.
	MODELS_DIR = pathlib.Path("/models") if os.path.exists("/models") else pathlib.Path("./models")

	###################################################################
	# Model Download.
	###################################################################
	download_models(model_configs)

	###################################################################
	# Model Conversion & Validation
	###################################################################
	for name, model_config in zip(model_keys, model_configs):
		print(f"\n{'='*50}\nProcessing: {name}\n{'='*50}")

		# Convert the model.
		convert_to_onnx(
			model_config["model_id"],
			os.path.join(MODELS_DIR, model_config["storage_dir"]),
			args.opset,
		)

		# Perform validation.



	# Exit the program.
	exit(0)


if __name__ == "__main__":
	main()