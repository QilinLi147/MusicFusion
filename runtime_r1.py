"""Frozen song-level protocol, safe checkpoint I/O and prediction export."""
import csv,hashlib,json,os,signal,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,brier_score_loss,confusion_matrix

STOP_REQUESTED=False
def on_signal(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True
def install_signals():
    signal.signal(signal.SIGUSR1,on_signal);signal.signal(signal.SIGTERM,on_signal)
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_save(payload,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def load_split(args, dataset):
    path = Path(args.manifest)
    audit_path = path.with_suffix(".audit.json")
    reference = Path(__file__).resolve().parent / "protocol" / "content_v5" / args.dataset
    if file_hash(audit_path) != file_hash(reference / (args.dataset + ".audit.json")):
        raise ValueError("Audit does not match the published content_v5 record")
    audit = json.loads(audit_path.read_text())
    if file_hash(path) != audit["manifest_sha256"]:
        raise ValueError("Split manifest hash mismatch")
    evidence = path.with_suffix(".content_identity.json")
    if file_hash(evidence) != audit["content_identity_sha256"]:
        raise ValueError("Content identity hash mismatch")
    membership = json.loads(evidence.read_text())["content_groups"]
    group_owner = {song: group for group, songs in membership.items() for song in songs}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(dataset):
        raise ValueError("Manifest and feature dataset lengths differ")
    parts = {s: [] for s in ("train", "validation", "test")}
    assignments = {}
    for i, row in enumerate(rows):
        if (int(row["feature_row"]) != i or row["dataset"] != args.dataset
                or group_owner[row["song_id"]] != row["content_group_id"]
                or row["provenance_status"] not in ("authoritative", "reconstructed")):
            raise ValueError(f"Input identity mismatch at feature row {i}")
        split = row["split"]
        group = row["content_group_id"]
        if assignments.setdefault(group, split) != split:
            raise ValueError(f"Content group {group} is present in multiple partitions")
        parts[split].append(i)
    for record in audit["files"].values():
        if (Path(args.data_root) / record["relative_path"]).stat().st_size != record["size_bytes"]:
            raise ValueError("Source array size differs from the prepared archive")
    target = "arousal" if args.label_mode == "a" else "valence"
    raw = np.asarray([float(row[target]) for row in rows])
    threshold = .5 if args.dataset == "pmemo" else 0.
    if not np.array_equal(raw > threshold, dataset.labels.numpy().reshape(-1)):
        raise ValueError("Manifest labels do not match the supplied input arrays")
    dataset.clean_labels = dataset.labels.clone()
    if args.boundary_radius:
        radius = args.boundary_radius * (1. if args.dataset == "pmemo" else 2.)
        parts["train"] = [i for i in parts["train"] if abs(raw[i] - threshold) > radius]
    noise = []
    if args.noise_rate:
        rng = np.random.default_rng(args.seed + 113700)
        count = round(len(parts["train"]) * args.noise_rate)
        noise = sorted(rng.choice(parts["train"], count, replace=False).tolist())
        dataset.labels[noise] = 1 - dataset.labels[noise]
    if len(parts["train"]) % args.batch_size == 1:
        raise ValueError("A one-example final batch is incompatible with BatchNorm")
    dataset.temporal_control = args.temporal_control
    dataset.time_order = torch.tensor(np.random.default_rng(1137).permutation(dataset.feat_dim))
    return parts, rows, audit, noise


def metric_set(y,p):
    y=np.asarray(y);p=np.asarray(p);pred=(p>=.5).astype(int)
    ece=0.
    for k in range(10):
        mask=(p>=k/10)&((p<(k+1)/10) if k<9 else (p<=1))
        if mask.any():ece+=mask.mean()*abs(p[mask].mean()-y[mask].mean())
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),
            'positive_f1':float(f1_score(y,pred,zero_division=0)),'auroc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            'brier':float(brier_score_loss(y,p)),'ece_10_equal_width':float(ece),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'n':len(y)}

@torch.no_grad()
def predict_export(model,loader,device,rows,run_dir,split,metadata):
    model.eval(); indices=[];prob=[];true=[]
    for batch in loader:
        out=model(batch['mel'].to(device),batch['coch'].to(device))
        prob.extend(F.softmax(out['fusion_logits'].float(),dim=1)[:,1].cpu().tolist())
        true.extend(batch['label'].tolist());indices.extend(batch['index'].tolist())
    path=Path(run_dir)/f'{split}_predictions.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['feature_row','song_id','content_group_id','clip_id','segment_start','segment_end','y_true','p_positive'])
        for i,y,p in zip(indices,true,prob):
            r=rows[i];w.writerow([i,r['song_id'],r['content_group_id'],r['clip_id'],r['segment_start'],r['segment_end'],y,p])
    metrics=metric_set(true,prob)
    metrics['aggregation']='one row per dynamic annotation unit; no constant song-level truth available'
    Path(run_dir,f'{split}_prediction_metadata.json').write_text(json.dumps({**metadata,'csv_sha256':file_hash(path),'metrics':metrics},indent=2)+'\n')
    return metrics
