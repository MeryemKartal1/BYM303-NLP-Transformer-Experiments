import argparse, gc, glob, os, random, threading, time, datetime
import numpy as np, pandas as pd, psutil, torch
from datasets import load_dataset, Dataset, DatasetDict
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score)
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception as e:
    pynvml = None
    NVML = None
    print("NVML yok:", e)

try:
    from codecarbon import OfflineEmissionsTracker
except Exception:
    OfflineEmissionsTracker = None

MODELS = {"distilbert": "distilbert-base-uncased",
          "bert": "bert-base-uncased",
          "roberta": "roberta-base"}
NAN = float("nan")


# ------------------------------------------------------------------
# Veri yukleme (Stanford aclImdb klasoru VEYA Hugging Face)
# ------------------------------------------------------------------
def load_aclimdb(root):
    def read(split):
        texts, labels = [], []
        for lab, name in ((1, "pos"), (0, "neg")):
            for f in sorted(glob.glob(os.path.join(root, split, name, "*.txt"))):
                with open(f, encoding="utf-8") as fh:
                    texts.append(fh.read())
                    labels.append(lab)
        return Dataset.from_dict({"text": texts, "label": labels})
    return DatasetDict(train=read("train"), test=read("test"))


# ------------------------------------------------------------------
# Olcum siniflari
# ------------------------------------------------------------------
def nvml_try(fn, default=NAN):
    try:
        return fn()
    except Exception:
        return default


class Monitor:
    """Arka plan thread'i: Peak RAM, CPU kullanimi ve GPU (guc, enerji,
    kullanim %, sicaklik, saat hizi, VRAM) olcumu. Istenirse zaman serisi CSV'ye yazilir."""
    def __init__(self, interval=0.25, log_path=None):
        self.interval = interval
        self.log_path = log_path
        self.proc = psutil.Process(os.getpid())

    def __enter__(self):
        self.stop_evt = threading.Event()
        self.peak_rss = 0
        self.energy_j = 0.0            # guc orneklerinin integrali
        self.energy_counter_j = NAN    # NVML donanim enerji sayaci
        self.samples = []
        self.e_start = None
        if NVML:
            v = nvml_try(lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(NVML))
            self.e_start = v if v == v else None
        psutil.cpu_percent(None)
        self.t_start = time.perf_counter()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def _loop(self):
        last = time.perf_counter()
        while not self.stop_evt.is_set():
            now = time.perf_counter()
            rss = self.proc.memory_info().rss
            self.peak_rss = max(self.peak_rss, rss)
            cpu = psutil.cpu_percent(None)
            s = dict(t_s=now - self.t_start, rss_MB=rss / 1024**2, cpu_pct=cpu,
                     power_W=NAN, gpu_util_pct=NAN, vram_used_MB=NAN,
                     temp_C=NAN, sm_clock_MHz=NAN)
            if NVML:
                s["power_W"] = nvml_try(lambda: pynvml.nvmlDeviceGetPowerUsage(NVML) / 1000.0)
                s["gpu_util_pct"] = nvml_try(lambda: pynvml.nvmlDeviceGetUtilizationRates(NVML).gpu)
                s["vram_used_MB"] = nvml_try(lambda: pynvml.nvmlDeviceGetMemoryInfo(NVML).used / 1024**2)
                s["temp_C"] = nvml_try(lambda: pynvml.nvmlDeviceGetTemperature(NVML, pynvml.NVML_TEMPERATURE_GPU))
                s["sm_clock_MHz"] = nvml_try(lambda: pynvml.nvmlDeviceGetClockInfo(NVML, pynvml.NVML_CLOCK_SM))
                if s["power_W"] == s["power_W"]:
                    self.energy_j += s["power_W"] * (now - last)
            self.samples.append(s)
            last = now
            time.sleep(self.interval)

    def __exit__(self, *a):
        self.stop_evt.set()
        self.th.join()
        if NVML and self.e_start is not None:
            v = nvml_try(lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(NVML))
            if v == v:
                self.energy_counter_j = (v - self.e_start) / 1000.0  # mJ -> J
        df = pd.DataFrame(self.samples)
        def m(c, f):
            return float(f(df[c])) if len(df) and c in df and df[c].notna().any() else NAN
        self.avg_w = m("power_W", np.nanmean)
        self.peak_w = m("power_W", np.nanmax)
        self.avg_util = m("gpu_util_pct", np.nanmean)
        self.peak_temp = m("temp_C", np.nanmax)
        self.avg_clock = m("sm_clock_MHz", np.nanmean)
        self.peak_vram_nvml = m("vram_used_MB", np.nanmax)
        self.avg_cpu = m("cpu_pct", np.nanmean)
        if self.log_path and len(df):
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            df.to_csv(self.log_path, index=False)


class CC:
    """CodeCarbon (offline, ulke: TUR)."""
    def __enter__(self):
        self.t = None
        if OfflineEmissionsTracker:
            try:
                self.t = OfflineEmissionsTracker(
                    country_iso_code="TUR", measure_power_secs=1,
                    save_to_file=False, log_level="error", tracking_mode="machine")
                self.t.start()
            except Exception as e:
                print("CodeCarbon baslatilamadi:", e)
                self.t = None
        return self

    def __exit__(self, *a):
        self.wh = self.cpu = self.gpu = self.ram = self.co2 = NAN
        if self.t:
            try:
                self.co2 = self.t.stop()
                d = self.t.final_emissions_data
                self.wh = d.energy_consumed * 1000
                self.cpu = d.cpu_energy * 1000
                self.gpu = d.gpu_energy * 1000
                self.ram = d.ram_energy * 1000
            except Exception as e:
                print("CodeCarbon okunamadi:", e)


# ------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def subset_idx(labels, frac, seed):
    rng = np.random.RandomState(seed)
    idx = []
    for c in (0, 1):
        ci = np.where(labels == c)[0]
        k = int(round(len(ci) * frac))
        idx.extend(rng.choice(ci, k, replace=False))
    idx = np.array(idx)
    rng.shuffle(idx)
    return idx.tolist()


def prepare(args):
    use_local = (args.source == "local") or (args.source == "auto" and os.path.isdir(args.data_dir))
    if use_local:
        print(f"[veri] Stanford aclImdb klasoru kullaniliyor: {args.data_dir}")
        ds = load_aclimdb(args.data_dir)
    else:
        print("[veri] Hugging Face 'imdb' kullaniliyor")
        ds = load_dataset("imdb")
    train, test = ds["train"], ds["test"]
    print(f"[veri] train={len(train)} test={len(test)}")
    if args.test_n:
        test = test.shuffle(seed=0).select(range(args.test_n))
    cache = {}
    for name in args.models:
        tk = AutoTokenizer.from_pretrained(MODELS[name])
        f = lambda b: tk(b["text"], truncation=True, max_length=args.max_len)
        tr = train.map(f, batched=True, remove_columns=["text"]).rename_column("label", "labels")
        te = test.map(f, batched=True, remove_columns=["text"]).rename_column("label", "labels")
        cache[name] = (tr, te, tk)
        print(f"[tokenize] {name} tamam")
    return cache


def warmup(dev):
    m = AutoModelForSequenceClassification.from_pretrained(MODELS["distilbert"], num_labels=2).to(dev)
    x = torch.randint(1000, 5000, (16, 128), device=dev)
    for _ in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(input_ids=x, labels=torch.zeros(16, dtype=torch.long, device=dev)).loss.backward()
    del m; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()


def measure_idle(seconds=15, out="baseline_idle.txt"):
    """Deney oncesi bos (idle) GPU gucu ve sicakligi."""
    if not NVML:
        return
    print(f"[idle] {seconds} sn bos GPU olcumu...")
    with Monitor(interval=0.5) as m:
        time.sleep(seconds)
    txt = (f"idle_gpu_avg_W={m.avg_w:.2f}\nidle_gpu_temp_C={m.peak_temp}\n"
           f"idle_cpu_pct={m.avg_cpu:.1f}\n"
           f"gpu_power_limit_W={nvml_try(lambda: pynvml.nvmlDeviceGetPowerManagementLimit(NVML)/1000.0)}\n")
    open(out, "w").write(txt)
    print(txt)


def run_one(mname, frac, rep, args, cache, dev):
    seed = args.seed + rep
    tr, te, tk = cache[mname]
    coll = DataCollatorWithPadding(tk)
    idx = subset_idx(np.array(tr["labels"]), frac, seed * 1000 + int(frac * 100))
    sub = tr.select(idx)
    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(sub, batch_size=args.bs, shuffle=True, collate_fn=coll, generator=g)
    tel = DataLoader(te, batch_size=args.eval_bs, shuffle=False, collate_fn=coll)

    set_seed(seed)
    ram_base_mb = psutil.Process(os.getpid()).memory_info().rss / 1024**2
    model = AutoModelForSequenceClassification.from_pretrained(MODELS[mname], num_labels=2).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    params_m = n_params / 1e6
    size_mb = n_params * 4 / 1024**2  # fp32 agirlik boyutu
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(tl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    amp = dict(device_type="cuda", dtype=torch.bfloat16)
    tag = f"{mname}_f{int(frac*100)}_r{rep}"
    lp = (lambda ph: os.path.join(args.gpu_log_dir, f"{tag}_{ph}.csv")) if args.gpu_log else (lambda ph: None)

    # ---------- TRAINING ----------
    model.train()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with CC() as cc_tr, Monitor(log_path=lp("train")) as mon_tr:
        t0 = time.perf_counter()
        for _ in range(args.epochs):
            for batch in tl:
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.autocast(**amp):
                    loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        train_t = time.perf_counter() - t0
    vram_tr = torch.cuda.max_memory_allocated() / 1024**2
    vram_tr_res = torch.cuda.max_memory_reserved() / 1024**2

    # ---------- INFERENCE ----------
    model.eval()
    preds, probs = [], []
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with CC() as cc_in, Monitor(log_path=lp("infer")) as mon_in, torch.inference_mode():
        t0 = time.perf_counter()
        for batch in tel:
            batch = {k: v.to(dev) for k, v in batch.items() if k != "labels"}
            with torch.autocast(**amp):
                logits = model(**batch).logits
            preds.append(logits.argmax(-1).cpu())
            probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
        torch.cuda.synchronize()
        inf_t = time.perf_counter() - t0
    vram_in = torch.cuda.max_memory_allocated() / 1024**2
    vram_in_res = torch.cuda.max_memory_reserved() / 1024**2

    y = np.array(te["labels"]); p = torch.cat(preds).numpy(); pr = torch.cat(probs).numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary")
    try:
        auc = roc_auc_score(y, pr)
    except Exception:
        auc = NAN

    row = dict(
        timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
        model=mname, fraction=frac, n_train=len(idx), n_test=len(y), rep=rep, seed=seed,
        epochs=args.epochs, batch_size=args.bs, max_len=args.max_len,
        params_M=round(params_m, 2), model_size_fp32_MB=round(size_mb, 1),
        # --- Zaman ---
        train_time_s=train_t, infer_time_s=inf_t, infer_ms_per_sample=inf_t / len(y) * 1000,
        train_samples_per_s=len(idx) * args.epochs / train_t, infer_samples_per_s=len(y) / inf_t,
        # --- Enerji (CodeCarbon) ---
        train_energy_cc_Wh=cc_tr.wh, infer_energy_cc_Wh=cc_in.wh,
        train_cpu_Wh=cc_tr.cpu, train_gpu_Wh_cc=cc_tr.gpu, train_ram_Wh=cc_tr.ram,
        infer_cpu_Wh=cc_in.cpu, infer_gpu_Wh_cc=cc_in.gpu, infer_ram_Wh=cc_in.ram,
        train_co2_kg=cc_tr.co2, infer_co2_kg=cc_in.co2,
        # --- Enerji (NVML) ---
        train_gpu_J_nvml=mon_tr.energy_j, infer_gpu_J_nvml=mon_in.energy_j,
        train_gpu_J_counter=mon_tr.energy_counter_j, infer_gpu_J_counter=mon_in.energy_counter_j,
        train_gpu_avgW=mon_tr.avg_w, infer_gpu_avgW=mon_in.avg_w,
        train_gpu_peakW=mon_tr.peak_w, infer_gpu_peakW=mon_in.peak_w,
        # --- GPU kullanimi / sicaklik / saat ---
        train_gpu_util_pct=mon_tr.avg_util, infer_gpu_util_pct=mon_in.avg_util,
        train_gpu_peak_temp_C=mon_tr.peak_temp, infer_gpu_peak_temp_C=mon_in.peak_temp,
        train_gpu_avg_clock_MHz=mon_tr.avg_clock, infer_gpu_avg_clock_MHz=mon_in.avg_clock,
        train_cpu_util_pct=mon_tr.avg_cpu, infer_cpu_util_pct=mon_in.avg_cpu,
        # --- Bellek ---
        peak_ram_train_MB=mon_tr.peak_rss / 1024**2, peak_ram_infer_MB=mon_in.peak_rss / 1024**2,
        ram_baseline_MB=ram_base_mb,
        peak_vram_train_MB=vram_tr, peak_vram_infer_MB=vram_in,
        reserved_vram_train_MB=vram_tr_res, reserved_vram_infer_MB=vram_in_res,
        nvml_vram_train_MB=mon_tr.peak_vram_nvml, nvml_vram_infer_MB=mon_in.peak_vram_nvml,
        # --- Performans ---
        accuracy=accuracy_score(y, p), precision=prec, recall=rec, f1=f1, roc_auc=auc)

    del model, opt, sch, tl, tel
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["distilbert", "bert", "roberta"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.2, 0.5, 1.0])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_n", type=int, default=0, help="0=tum 25k test")
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--source", default="auto", choices=["auto", "local", "hf"],
                    help="auto: aclImdb klasoru varsa onu, yoksa HuggingFace")
    ap.add_argument("--data_dir", default="aclImdb")
    ap.add_argument("--gpu_log", type=int, default=1, help="1=GPU zaman serisi CSV'leri yaz")
    ap.add_argument("--gpu_log_dir", default="gpu_logs")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA yok!"
    dev = torch.device("cuda")
    done = set()
    if os.path.exists(args.out):
        d = pd.read_csv(args.out)
        done = set(zip(d.model, d.fraction, d.rep))
        print(f"{len(done)} kosu zaten var, atlanacak.")

    cache = prepare(args)
    warmup(dev)
    if not os.path.exists("baseline_idle.txt"):
        measure_idle()
    total = args.reps * len(args.fractions) * len(args.models)
    n = 0
    for rep in range(args.reps):
        for frac in args.fractions:
            for m in args.models:
                n += 1
                if (m, frac, rep) in done:
                    continue
                t = time.time()
                row = run_one(m, frac, rep, args, cache, dev)
                pd.DataFrame([row]).to_csv(args.out, mode="a",
                                           header=not os.path.exists(args.out), index=False)
                print(f"[{n}/{total}] {m} frac={frac} rep={rep} | "
                      f"F1={row['f1']:.4f} train={row['train_time_s']:.0f}s "
                      f"inf={row['infer_time_s']:.0f}s VRAM={row['peak_vram_train_MB']:.0f}MB "
                      f"avgW={row['train_gpu_avgW']:.0f} util={row['train_gpu_util_pct']:.0f}% "
                      f"T={row['train_gpu_peak_temp_C']:.0f}C | {time.time()-t:.0f}s", flush=True)
                time.sleep(args.cooldown)  # termal soguma


if __name__ == "__main__":
    main()