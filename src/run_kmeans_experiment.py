import argparse
import copy
import json
import logging
import os
import platform
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, ConcatDataset

from DataLoader import load_data, IoTDataset, IoTDataProccessor
from Evaluator.kmeans_evaluator import KMeansEvaluator
from Model import Shrink_Autoencoder
from Trainer import ClientTrainer, GlobalAggregator

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s - %(levelname)s - %(message)s",
)


def set_seeds(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def has_csv_files(folder_path):
  if not os.path.isdir(folder_path):
    return False
  return any(".csv" in f for f in os.listdir(folder_path))


def load_clients(config, data_path_override, network_size, batch_size,
                 new_device=True, data_seed=1234):
  random.seed(data_seed)
  np.random.seed(data_seed)

  data_root = data_path_override if data_path_override else config["data_path"]
  devices_list = random.sample(config["devices_list"], network_size)
  client_info = []

  for device in devices_list:
    normal_path = os.path.join(data_root, device["normal_data_path"])
    abnormal_path = os.path.join(data_root, device["abnormal_data_path"])
    test_normal_path = os.path.join(data_root, device["test_normal_data_path"])

    normal_data = load_data(normal_path).sample(frac=1).reset_index(drop=True)
    abnormal_data = load_data(abnormal_path).sample(frac=1).reset_index(drop=True)

    use_new_normal = new_device and has_csv_files(test_normal_path)
    new_normal_data = load_data(test_normal_path) if use_new_normal else None

    # Exact 40 / 10 / 40 / 10 split from original main.py
    n_total = len(normal_data)
    train_size = int(0.4 * n_total)
    valid_size = int(0.1 * n_total)
    dev_size = int(0.4 * n_total)

    train_df = normal_data[:train_size]
    valid_df = normal_data[train_size:train_size + valid_size]
    dev_df = normal_data[train_size + valid_size:train_size + valid_size + dev_size]
    test_df = normal_data[train_size + valid_size + dev_size:]

    processor = IoTDataProccessor(scaler="standard")
    x_train, y_train = processor.fit_transform(train_df)
    x_valid, y_valid = processor.transform(valid_df)
    x_test, y_test = processor.transform(test_df)
    x_abn, y_abn = processor.transform(abnormal_data, type="abnormal")

    if use_new_normal:
      x_new, y_new = processor.transform(new_normal_data)
      x_test_all = np.concatenate([x_test, x_new], axis=0)
      y_test_all = np.concatenate([y_test, y_new], axis=0)
      test_norm_ds = IoTDataset(x_test_all, y_test_all)
    else:
      test_norm_ds = IoTDataset(x_test, y_test)

    train_ds = IoTDataset(x_train, y_train)
    valid_ds = IoTDataset(x_valid, y_valid)
    abn_ds = IoTDataset(x_abn, y_abn)
    test_ds = ConcatDataset([test_norm_ds, abn_ds])

    client_info.append({
      "device": device["name"],
      "train_loader": DataLoader(train_ds, batch_size=batch_size, pin_memory=True),
      "valid_loader": DataLoader(valid_ds, batch_size=batch_size, pin_memory=True),
      "test_loader": DataLoader(test_ds, batch_size=batch_size, pin_memory=True),
      "dev_normal_dataset": dev_df,
    })

  return client_info, data_root


def build_arg_parser():
  parser = argparse.ArgumentParser(description="FedMSE K-Means Multi-Centroid Experiment")
  parser.add_argument("--config", type=str, required=True,
                      help="Path to config JSON (e.g., Configuration/scen2-nba-iot-10clients.json)")
  parser.add_argument("--data_path", type=str, default=None,
                      help="Optional override for dataset root path")
  parser.add_argument("--network_size", type=int, default=None,
                      help="Number of clients (defaults to config length)")
  parser.add_argument("--num_participants", type=float, default=0.5)
  parser.add_argument("--epochs", type=int, default=100)
  parser.add_argument("--num_rounds", type=int, default=20)
  parser.add_argument("--lr_rate", type=float, default=1e-5)
  parser.add_argument("--shrink_lambda", type=float, default=10.0)
  parser.add_argument("--batch_size", type=int, default=12)
  parser.add_argument("--num_runs", type=int, default=5)
  parser.add_argument("--update_type", type=str, default="mse_avg",
                      choices=["mse_avg", "avg", "fedprox"])
  parser.add_argument("--k_list", type=int, nargs="+", default=[1, 2, 3, 4, 5, 7])
  parser.add_argument("--data_seed", type=int, default=1234)
  parser.add_argument("--kmeans_seed", type=int, default=42)
  parser.add_argument("--exp_name", type=str, required=True)
  parser.add_argument("--output_dir", type=str, default="../results")
  parser.add_argument("--save_latents", action="store_true",
                      help="Save final-round train/test latents as .npz for PCA visualization")
  parser.add_argument("--latent_run", type=int, default=0,
                      help="Run index to save latents (-1 saves all runs)")
  return parser


def main():
  args = build_arg_parser().parse_args()
  with open(args.config, "r", encoding="utf-8") as f:
    config = json.load(f)

  network_size = args.network_size if args.network_size else len(config["devices_list"])
  client_info, data_root = load_clients(
    config=config,
    data_path_override=args.data_path,
    network_size=network_size,
    batch_size=args.batch_size,
    new_device=True,
    data_seed=args.data_seed,
  )

  exp_dir = os.path.join(args.output_dir, args.exp_name)
  os.makedirs(exp_dir, exist_ok=True)
  if args.save_latents:
    os.makedirs(os.path.join(exp_dir, "latents"), exist_ok=True)

  # Save exact experiment configuration & hardware metadata
  meta = {
    "timestamp": datetime.now().isoformat(),
    "args": vars(args),
    "resolved_data_root": data_root,
    "resolved_network_size": network_size,
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
  }
  with open(os.path.join(exp_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

  client_rows = []
  round_rows = []
  dim_features = 115
  global_patience = 1

  for run in range(args.num_runs):
    set_seeds(run * 10000)  # Exact seed schedule from original main.py
    logging.info(f"=== [{args.exp_name}] Run {run + 1}/{args.num_runs} ===")

    global_model = Shrink_Autoencoder(
      input_dim=dim_features,
      output_dim=dim_features,
      shrink_lambda=args.shrink_lambda,
      latent_dim=11,
      hidden_neus=50,
    )
    global_aggregator = GlobalAggregator(global_model, update_type=args.update_type)

    min_len = min(len(c["dev_normal_dataset"]) for c in client_info)
    dev_samples = [c["dev_normal_dataset"].sample(n=min_len) for c in client_info]
    dev_dataset = np.concatenate(dev_samples, axis=0)
    global_aggregator.create_dev_dataset({"dataset": dev_dataset})

    min_val_loss = float("inf")
    global_worse = 0

    for rnd in range(args.num_rounds):
      num_sel = max(1, int(args.num_participants * len(client_info)))
      selected_idx = random.sample(range(len(client_info)), num_sel)
      selected_clients = [client_info[i] for i in selected_idx]
      total_samples = sum(len(c["train_loader"].dataset) for c in selected_clients)

      client_weights = []
      for c in selected_clients:
        save_dir = os.path.join(
          "Checkpoint", "KMeansExp", args.exp_name, f"Run_{run}", c["device"]
        )
        trainer = ClientTrainer(
          model=global_aggregator.model,  # Preserves original main.py behavior
          save_dir=save_dir,
          epoch=args.epochs,
          lr_rate=args.lr_rate,
          update_type=args.update_type,
        )
        trainer.run(c["train_loader"], c["valid_loader"])
        client_weights.append((
          copy.deepcopy(trainer.model.state_dict()),
          total_samples,
          len(c["train_loader"].dataset),
        ))

      global_aggregator.update(local_models=client_weights)
      val_loss = float(global_aggregator.val_loss)
      logging.info(f"Run {run} | Round {rnd + 1}/{args.num_rounds} | Global loss: {val_loss:.6f}")

      # Exact early-stopping rule from original main.py
      if val_loss < min_val_loss:
        min_val_loss = val_loss
        global_worse = 0
      early_stopped = False
      if val_loss >= min_val_loss:
        global_worse += 1
        if global_worse > global_patience:
          early_stopped = True
          logging.info(f"Run {run} | Early stopping at round {rnd + 1}")

      is_final_round = early_stopped or (rnd == args.num_rounds - 1)

      evaluator = KMeansEvaluator(
        model=global_aggregator.model,
        k_list=args.k_list,
        random_state=args.kmeans_seed,
      )

      round_k_aucs = {k: [] for k in args.k_list}
      for c in client_info:
        k_res, tr_lat, te_lat, te_lbl = evaluator.evaluate_all_k(
          c["train_loader"], c["test_loader"]
        )
        for k, m in k_res.items():
          round_k_aucs[k].append(m["roc_auc"])
          client_rows.append({
            "exp_name": args.exp_name,
            "run": run,
            "round": rnd + 1,
            "is_final_round": is_final_round,
            "client": c["device"],
            "k": k,
            **m,
          })

        if args.save_latents and is_final_round and (args.latent_run in (-1, run)):
          npz_path = os.path.join(exp_dir, "latents", f"run{run}_{c['device']}.npz")
          np.savez_compressed(
            npz_path,
            train_latent=tr_lat,
            test_latent=te_lat,
            test_label=te_lbl,
          )

      summary_row = {
        "exp_name": args.exp_name,
        "run": run,
        "round": rnd + 1,
        "is_final_round": is_final_round,
        "global_loss": val_loss,
        "join_clients": ",".join(map(str, selected_idx)),
      }
      for k in args.k_list:
        summary_row[f"mean_auc_k{k}"] = float(np.nanmean(round_k_aucs[k]))
        summary_row[f"std_auc_k{k}"] = float(np.nanstd(round_k_aucs[k]))
      round_rows.append(summary_row)

      # Flush CSVs every round so partial progress is safe
      pd.DataFrame(client_rows).to_csv(
        os.path.join(exp_dir, "client_k_metrics.csv"), index=False
      )
      pd.DataFrame(round_rows).to_csv(
        os.path.join(exp_dir, "round_summary.csv"), index=False
      )

      if early_stopped:
        break

  logging.info(f"Experiment completed. Results saved to: {exp_dir}")


if __name__ == "__main__":
  main()