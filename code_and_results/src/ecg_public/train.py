




from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from .common import digest_json, read_json, sha256_file, source_identity, runtime_identity, write_json, \
    append_jsonl, training_source_identity
from .model import OMINet, parameter_count
from .sampling import (PairContext, TrainingPool, common_support, n_steps, select_pairs,
                       shuffle_assignment, supervised_batch)

TAU = 0.1




def bce(logits, y):
    return F.binary_cross_entropy_with_logits(logits, y)


def weighted_bce(logits, y, pos_weight):
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device))


def focal(logits, y, gamma):
    log_pt = -F.softplus(torch.where(y > 0.5, -logits, logits))
    return (-(1 - log_pt.exp()).pow(gamma) * log_pt).mean()


def info_nce(z_anchor, z_pos, z_neg, mask, tau=TAU):

    if z_anchor.shape[0] == 0:
        return z_anchor.sum() * 0.0
    s_pos = (z_anchor * z_pos).sum(-1) / tau
    s_neg = torch.einsum("nd,nkd->nk", z_anchor, z_neg) / tau
    s_neg = s_neg.masked_fill(~mask, float("-inf"))
    return (-s_pos + torch.logsumexp(torch.cat([s_pos[:, None], s_neg], 1), 1)).mean()




def _atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    torch.load(tmp, map_location="cpu", weights_only=False)
    os.replace(tmp, path)
    return sha256_file(path)


def _record_hash_int(records):
    return np.asarray([int(hashlib.sha256(r.encode()).hexdigest()[:15], 16) for r in records], dtype=np.int64)


def load_training_data(root, budget=None, preflight=False):
    data = Path(root) / "data"
    control = pd.read_parquet(data / "training_control.parquet")
    if set(control["partition"]) - {"train", "val"}:
        raise AssertionError("training control contains non-development rows")
    train = control[control["partition"] == "train"]
    if preflight:

        hold = train["patient_id"].map(lambda p: int(hashlib.sha256(f"preflight|{p}".encode()).hexdigest(), 16) % 100 < 15)
        val = train[hold & train["is_representative"]].sort_values("record_id")
        return train[~hold].reset_index(drop=True), val.reset_index(drop=True)
    if budget is not None:
        split = pd.read_parquet(data / "patient_split.parquet")
        keep = set(split.loc[split[f"in_budget_{int(round(budget * 100))}"], "patient_id"])
        train = train[train["patient_id"].isin(keep)]
    val = control[(control["partition"] == "val") & control["is_representative"]].sort_values("record_id")
    if set(train["patient_id"]) & set(val["patient_id"]):
        raise AssertionError("patient overlap between training and validation")
    return train.reset_index(drop=True), val.reset_index(drop=True)


def selection_better(ap, loss, best):
    if best is None:
        return True
    if ap > best["val_ap"] + 1e-8:
        return True
    return abs(ap - best["val_ap"]) <= 1e-8 and loss < best["val_bce"] - 1e-8


class Waves:
    def __init__(self, path):
        self.array = np.load(path, mmap_mode="r")

    def batch(self, cache_index, device):
        idx = np.asarray(cache_index)
        order = np.argsort(idx)
        block = np.empty((len(idx),) + self.array.shape[1:], dtype=np.float32)
        block[order] = self.array[idx[order]]
        if not np.isfinite(block).all():
            raise FloatingPointError("nonfinite waveform reached the model")
        return torch.from_numpy(block).to(device)


def validation_scores(model, waves, val, device, chunk=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(val), chunk):
            out.append(model(waves.batch(val["cache_index"].to_numpy()[i:i + chunk], device)).float().cpu())
    model.train()
    logits = torch.cat(out).double()
    y = torch.as_tensor(val["omi"].to_numpy(), dtype=torch.float64)
    return logits.numpy(), float(average_precision_score(y.numpy(), logits.numpy())), \
        float(F.binary_cross_entropy_with_logits(logits, y))




def fit_cell(spec: dict, root, out_dir, device="mps", log=print, stop_after_epochs=None):

    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recipe_cfg = read_json(Path(__file__).resolve().parents[2] / "configs" / "public_omi_recipe.json")
    data_manifest = Path(root) / "data" / "dataset_manifest.json"
    split_summary = Path(root) / "data" / "split_summary.json"
    contract = recipe_cfg["input_contracts"][spec.get("input_contract", "primary")]
    identity = {"spec": spec, "recipe_config_sha256": digest_json(recipe_cfg),
                "dataset_manifest_sha256": sha256_file(data_manifest),
                "split_summary_sha256": sha256_file(split_summary),
                "training_source_sha256": training_source_identity()["training_source_sha256"],
                "device": device, "torch": torch.__version__}
    recipe_hash = digest_json(identity)
    full_source = source_identity()
    last_path, selected_path = out / "last.pt", out / "selected.pt"
    saved = None
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["recipe_hash"] != recipe_hash:
            changed = [k for k in identity if digest_json(identity[k]) != digest_json(saved["identity"].get(k))]
            raise ValueError(f"resume identity mismatch in fields {changed}; use a new run directory")
        if saved.get("completed"):
            return read_json(out / "result.json")
    write_json(out / "recipe.json", {**identity, "recipe_hash": recipe_hash, "full_source_identity": full_source,
                                     "training_source_files": training_source_identity()["files"],
                                     "runtime": runtime_identity(device)})
    train, val = load_training_data(root, spec.get("budget"), preflight=bool(spec.get("preflight")))
    pool = TrainingPool(train["patient_id"], train["record_id"], train["cache_index"], train["omi"], train["stemi"])
    waves = Waves(Path(root) / "data" / contract["cache"])
    if waves.array.shape[-1] != contract["samples"]:
        raise ValueError("input contract does not match cache")
    patient_codes = np.unique(pool.patient, return_inverse=True)[1]
    record_hash = _record_hash_int(pool.record)
    batch = recipe_cfg["batch_size"]
    steps = n_steps(pool.n_patients, batch)
    horizon = recipe_cfg["max_epochs"] * steps
    hp = spec["hyperparameters"]
    method = spec["method_cfg"]
    pair_rule = method.get("pair")
    model = OMINet(spec["seed"], projector=pair_rule is not None, aux_head=bool(method.get("aux"))).to(device)
    lr = hp["learning_rate"]
    wd = hp.get("weight_decay", recipe_cfg["optimizer"]["default_weight_decay"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, horizon) / horizon)))
    pos_weight = None
    if method["loss"] == "weighted":
        pos_weight = hp["positive_multiplier"] * pool.balanced_neg / pool.balanced_pos
    fixed_updates = spec.get("fixed_updates")
    state = {"epoch": 0, "updates": 0, "history": [], "best": None, "stale": 0, "elapsed": 0.0}
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        log(f"resumed at epoch {state['epoch']} update {state['updates']}")
    torch.manual_seed(spec["seed"])
    t0 = time.perf_counter()
    stop_reason = None
    events = out / "events.jsonl"
    append_jsonl(events, {"event": "start" if saved is None else "resume", "time": time.time(),
                          "epoch": state["epoch"], "pid": os.getpid()})
    while True:
        epoch = state["epoch"]
        if fixed_updates is None and (epoch >= recipe_cfg["max_epochs"] or state["stale"] >= recipe_cfg["patience"]):
            stop_reason = "max_epochs" if epoch >= recipe_cfg["max_epochs"] else "early_stopping_patience"
            break
        if fixed_updates is not None and state["updates"] >= fixed_updates:
            stop_reason = "fixed_update_budget_reached"
            break
        if spec.get("preflight") and epoch >= spec["preflight_epochs"]:
            stop_reason = "preflight_epoch_cap"
            break
        if stop_after_epochs is not None and epoch >= stop_after_epochs:
            stop_reason = "interrupted_for_test"
            break
        rows = pool.epoch(spec["seed"], epoch)
        omi = pool.omi[rows]
        real_stemi = pool.stemi[rows]
        codes = patient_codes[rows]
        rec_keys = pool.record[rows]
        assign_ctx, assign_diag = [], {}
        arm_stream = spec.get("assignment_stream")
        if spec.get("mode") == "assignment":
            for stream in (None, 2031, 2032):
                s, diag = (real_stemi, {"unchanged_fraction": 1.0}) if stream is None else \
                    shuffle_assignment(omi, real_stemi, rec_keys, stream, epoch)
                assign_ctx.append(PairContext(omi, s, codes, spec["seed"], epoch, assign_id=0 if stream is None else stream))
                if stream is not None:
                    assign_diag[str(stream)] = {**diag, "mapping_sha256": hashlib.sha256(s.tobytes()).hexdigest()}
            ctx = assign_ctx[[None, 2031, 2032].index(arm_stream)]
        else:
            ctx = PairContext(omi, real_stemi, codes, spec["seed"], epoch) if pair_rule else None
        sums = dict(bce=0.0, aux=0.0, pair=0.0, anchors=0, pair_anchors=0, gathered=0, hard_encoded=0,
                    fallback=0, missing_pos=0, missing_neg=0, grad_norm_sum=0.0, grad_norm_max=0.0, steps=0)
        neg_counts = np.zeros(5, dtype=np.int64)
        sup_counts = np.zeros(len(rows), dtype=np.int64)
        sampler_diag = {"requested_replacements": 0, "backfills": 0, "matched": 0,
                        "achieved_cell_counts": [0, 0, 0, 0], "joint_cells": [0, 0, 0, 0]}
        for step in range(steps):
            if fixed_updates is not None and state["updates"] >= fixed_updates:
                break
            anchors, sdiag = supervised_batch(method["sampler"], len(rows), step, batch, omi, real_stemi,
                                              hp.get("replacement_fraction", 0.0), spec["seed"], epoch)
            for k, v in sdiag.items():
                if isinstance(v, list):
                    sampler_diag[k] = [a + b for a, b in zip(sampler_diag[k], v)]
                else:
                    sampler_diag[k] = sampler_diag.get(k, 0) + v
            np.add.at(sup_counts, anchors, 1)
            pairs = None
            if pair_rule:
                k_override = valid = None
                mode = "core"
                if spec.get("mode") == "factorial":
                    valid, k_override = common_support([ctx], anchors, step)
                    mode = "fixed"
                elif spec.get("mode") == "assignment":
                    valid, k_override = common_support(assign_ctx, anchors, step)
                    mode = "fixed"
                pairs = select_pairs(ctx, anchors, step, pair_rule["positive"], pair_rule["negative"],
                                     mode=mode, k_override=k_override, valid_override=valid)
                st = pairs["stats"]
                sums["fallback"] += st["positive_fallback"]
                sums["missing_pos"] += st["missing_positive"]
                sums["missing_neg"] += st["missing_negative"]
                neg_counts += np.asarray(st["negative_counts"])
                if pairs["hard_candidates"]:
                    cand_union = np.unique(np.concatenate([c for _, c, _ in pairs["hard_candidates"]] + [pairs["anchor"]]))
                    sums["hard_encoded"] += len(cand_union)
                    with torch.no_grad():
                        zc = model.project(model.features(waves.batch(pool.cache_index[rows[cand_union]], device)))
                    zc = zc.float().cpu().numpy().astype(np.float64)
                    where = {int(p): i for i, p in enumerate(cand_union)}
                    for slot, cands, k in pairs["hard_candidates"]:
                        za = zc[where[int(pairs["anchor"][slot])]]
                        sims = zc[[where[int(c)] for c in cands]] @ za
                        order = np.lexsort((record_hash[rows[cands]], -sims))
                        pairs["negative"][slot, :k] = cands[order[:k]]

            members = [anchors]
            if pairs is not None and len(pairs["anchor"]):
                members += [pairs["anchor"], pairs["positive"], pairs["negative"][pairs["negative"] >= 0]]
            unique, inverse = np.unique(np.concatenate(members), return_inverse=True)
            sums["gathered"] += len(unique)
            x = waves.batch(pool.cache_index[rows[unique]], device)
            h = model.features(x)
            ai = torch.as_tensor(inverse[:len(anchors)], device=device)
            y = torch.as_tensor(omi[anchors], dtype=torch.float32, device=device)
            logits = model.logit(h[ai])
            if method["loss"] == "bce":
                sup = bce(logits, y)
            elif method["loss"] == "weighted":
                sup = weighted_bce(logits, y, pos_weight)
            elif method["loss"] == "focal":
                sup = focal(logits, y, hp["gamma"])
            else:
                raise ValueError(method["loss"])
            loss = sup
            if method.get("aux"):
                s_target = torch.as_tensor(real_stemi[anchors], dtype=torch.float32, device=device)
                aux = bce(model.aux(h[ai]).squeeze(-1), s_target)
                loss = loss + hp["aux_weight"] * aux
                sums["aux"] += float(aux.detach()) * len(anchors)
            pair_loss = None
            if pairs is not None:
                n = len(pairs["anchor"])
                if n:
                    lookup = {int(u): i for i, u in enumerate(unique)}
                    za = model.project(h[torch.as_tensor([lookup[int(a)] for a in pairs["anchor"]], device=device)])
                    zp = model.project(h[torch.as_tensor([lookup[int(p)] for p in pairs["positive"]], device=device)])
                    neg = pairs["negative"]
                    mask = neg >= 0
                    neg_idx = np.where(mask, np.vectorize(lambda v: lookup.get(int(v), 0))(neg), 0)
                    zn = model.project(h[torch.as_tensor(neg_idx.reshape(-1), device=device)]).reshape(n, neg.shape[1], -1)
                    pair_loss = info_nce(za, zp, zn, torch.as_tensor(mask, device=device))
                else:
                    pair_loss = h.sum() * 0.0
                loss = loss + hp["pair_weight"] * pair_loss
                sums["pair"] += float(pair_loss.detach()) * n
                sums["pair_anchors"] += n
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe_cfg["optimizer"]["grad_clip_norm"]))
            optimizer.step()
            scheduler.step()
            state["updates"] += 1
            sums["bce"] += float(sup.detach()) * len(anchors)
            sums["anchors"] += len(anchors)
            sums["grad_norm_sum"] += norm
            sums["grad_norm_max"] = max(sums["grad_norm_max"], norm)
            sums["steps"] += 1
        val_logits, val_ap, val_bce = validation_scores(model, waves, val, device)
        state["epoch"] = epoch + 1
        record = {"epoch": epoch + 1, "updates": state["updates"], "lr": scheduler.get_last_lr()[0],
                  "train_supervised_loss": sums["bce"] / max(1, sums["anchors"]),
                  "train_aux_loss": sums["aux"] / max(1, sums["anchors"]) if method.get("aux") else None,
                  "train_pair_loss": sums["pair"] / sums["pair_anchors"] if sums["pair_anchors"] else None,
                  "val_ap": val_ap, "val_bce": val_bce, "supervised_slots": sums["anchors"],
                  "processed_patients": int(np.count_nonzero(sup_counts)),
                  "supervised_inclusion": {"unique": int(np.count_nonzero(sup_counts)),
                                           "max": int(sup_counts.max()),
                                           "repeated": int((sup_counts > 1).sum())},
                  "pair_anchors": sums["pair_anchors"], "positive_fallback": sums["fallback"],
                  "missing_positive": sums["missing_pos"], "missing_negative": sums["missing_neg"],
                  "negative_count_distribution": neg_counts.tolist(), "gathered_unique_records": sums["gathered"],
                  "hard_candidates_encoded": sums["hard_encoded"], "steps": sums["steps"],
                  "grad_norm_mean_preclip": sums["grad_norm_sum"] / max(1, sums["steps"]),
                  "grad_norm_max_preclip": sums["grad_norm_max"],
                  "draw_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
                  "sampler": sampler_diag if method["sampler"] != "uniform" else None,
                  "assignment": assign_diag or None,
                  "seconds": time.perf_counter() - t0}
        if fixed_updates is None and selection_better(val_ap, val_bce, state["best"]):
            state["best"] = {"epoch": epoch + 1, "updates": state["updates"], "val_ap": val_ap, "val_bce": val_bce}
            state["stale"] = 0
            sel_hash = _atomic_save({"model": model.state_dict(), "epoch": epoch + 1, "updates": state["updates"],
                                     "recipe_hash": recipe_hash, "policy": "best_validation_checkpoint"},
                                    selected_path)
            state["best"]["checkpoint_sha256"] = sel_hash
            pd.DataFrame({"record_id": val["record_id"], "logit": val_logits}).to_parquet(out / "val_logits_selected.parquet")
        elif fixed_updates is None:
            state["stale"] += 1
        record["best_epoch"] = state["best"]["epoch"] if state["best"] else None
        state["history"].append(record)
        state["elapsed"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "state": state, "recipe_hash": recipe_hash,
                      "identity": identity, "completed": False, "policy": "resumable_last"}, last_path)
        log(f"epoch {epoch + 1} updates {state['updates']} val_ap {val_ap:.4f} val_bce {val_bce:.4f} "
            f"pairs {sums['pair_anchors']} gathered {sums['gathered']} {record['seconds']:.0f}s")
    if stop_reason == "interrupted_for_test":
        return {"status": "interrupted", "epoch": state["epoch"]}
    if fixed_updates is not None:
        final_hash = _atomic_save({"model": model.state_dict(), "epoch": state["epoch"], "updates": state["updates"],
                                   "recipe_hash": recipe_hash, "policy": "fixed_update_final_checkpoint"},
                                  out / "final.pt")
        val_logits, val_ap, val_bce = validation_scores(model, waves, val, device)
        pd.DataFrame({"record_id": val["record_id"], "logit": val_logits}).to_parquet(out / "val_logits_selected.parquet")
        inference = {"policy": "fixed_update_final_checkpoint", "checkpoint": "final.pt", "checkpoint_sha256": final_hash,
                     "updates": state["updates"], "final_val_ap": val_ap, "final_val_bce": val_bce}
    else:
        inference = {"policy": "best_validation_checkpoint", "checkpoint": "selected.pt", **state["best"]}
    memory = None
    if device == "mps":
        memory = int(torch.mps.driver_allocated_memory())
    result = {"status": "completed", "cell_id": spec["cell_id"], "recipe_hash": recipe_hash, "stop_reason": stop_reason,
              "epochs": state["epoch"], "updates": state["updates"], "inference_checkpoint": inference,
              "history": state["history"], "parameter_count": parameter_count(model), "device": device,
              "driver_allocated_bytes": memory, "wall_seconds": state["elapsed"],
              "training_patients": pool.n_patients, "training_records": int(len(pool.record)),
              "validation_representatives": int(len(val)), "positive_weight": pos_weight,
              "steps_per_epoch": steps, "cosine_horizon_updates": horizon}
    _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "scheduler": scheduler.state_dict(), "state": state, "recipe_hash": recipe_hash,
                  "identity": identity, "completed": True, "policy": "resumable_last"}, last_path)
    write_json(out / "result.json", result)
    append_jsonl(events, {"event": "completed", "time": time.time(), "stop_reason": stop_reason})
    return result
