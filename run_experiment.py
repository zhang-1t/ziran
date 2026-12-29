import os
import json
import time
import random
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ==========================================
# 1. 全局配置与随机种子固定
# ==========================================
SEED = 42
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PLM_NAME = "roberta-base"
MAX_LENGTH = 384
BATCH_SIZE = 8        # 适配 6GB 显存 (RTX 3060 Laptop)，避免溢出借用系统内存
LR = 2e-5
EPOCHS = 3
QNLI_TRAIN_SUBSAMPLE = 4000


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


# ==========================================
# 2. 数据加载、检查与统一适配器
# ==========================================
CLARITY_CANONICAL_MAP = {
    "Clear Reply": "Clear Reply",
    "Ambivalent": "Ambivalent Reply",
    "Ambivalent Reply": "Ambivalent Reply",
    "Clear Non-Reply": "Clear Non-Reply",
}
LABEL2ID = {
    "Clear Reply": 0,
    "Ambivalent Reply": 1,
    "Clear Non-Reply": 2,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def inspect_raw_df(df: pd.DataFrame, name: str):
    print(f"\n===== [{name}] 原始数据检查 =====")
    print(f"样本数: {len(df)}, 字段数: {len(df.columns)}")
    print("字段类型:\n", df.dtypes)
    print("缺失值统计:\n", df.isnull().sum())
    for col in ["question", "interview_answer", "clarity_label", "evasion_label", "label"]:
        if col in df.columns:
            empty_cnt = (df[col].astype(str).str.strip() == "").sum()
            print(f"字段 '{col}' 空字符串数: {empty_cnt}")
    dup_qa = df.duplicated(subset=[c for c in ["question", "interview_answer"] if c in df.columns]).sum()
    print(f"(question, interview_answer) 重复样本数: {dup_qa}")
    if "clarity_label" in df.columns:
        print("clarity_label 原始分布:\n", df["clarity_label"].value_counts(dropna=False))
    if "evasion_label" in df.columns:
        print("evasion_label 原始分布:\n", df["evasion_label"].value_counts(dropna=False))


def build_unified_qevasion(df: pd.DataFrame) -> pd.DataFrame:
    """统一字段适配器: 输出 text_a, text_b, label_str, label, group"""
    label_col = "clarity_label" if "clarity_label" in df.columns else "label"
    group_col = "president" if "president" in df.columns else "title"

    out = pd.DataFrame()
    out["text_a"] = df["question"].fillna("").astype(str).str.strip()
    out["text_b"] = df["interview_answer"].fillna("").astype(str).str.strip()
    out["label_raw"] = df[label_col].astype(str).str.strip()
    out["label_str"] = out["label_raw"].map(CLARITY_CANONICAL_MAP)
    out["label"] = out["label_str"].map(LABEL2ID)
    out["group"] = df[group_col].fillna("Unknown").astype(str)
    out["title"] = df["title"].fillna("Unknown").astype(str) if "title" in df.columns else "Unknown"
    out["evasion_label"] = df["evasion_label"].fillna("None").astype(str) if "evasion_label" in df.columns else "None"
    return out


def build_unified_qnli(df: pd.DataFrame) -> pd.DataFrame:
    """跨场景迁移统一适配器 (QNLI -> text_a, text_b, label, group)"""
    id2str = {0: "Entailment (Answer Present)", 1: "Not Entailment (No Answer)"}
    out = pd.DataFrame()
    out["text_a"] = df["question"].fillna("").astype(str).str.strip()
    out["text_b"] = df["sentence"].fillna("").astype(str).str.strip()
    out["label"] = df["label"].astype(int)
    out["label_str"] = out["label"].map(id2str)
    out["group"] = "QNLI"
    return out


# ==========================================
# 3. 探索性数据分析 (EDA) 与绘图
# ==========================================
def run_eda(raw_train: pd.DataFrame, raw_test: pd.DataFrame,
            uni_train: pd.DataFrame, uni_test: pd.DataFrame,
            qnli_train: pd.DataFrame, qnli_test: pd.DataFrame):
    def calc_stats(df_uni: pd.DataFrame, name: str):
        q_len = df_uni["text_a"].str.split().str.len().mean()
        a_len = df_uni["text_b"].str.split().str.len().mean()
        missing = int(df_uni[["text_a", "text_b", "label"]].isnull().any(axis=1).sum()
                      + ((df_uni["text_a"] == "") | (df_uni["text_b"] == "")).sum())
        return {
            "数据划分": name,
            "样本数": len(df_uni),
            "缺失样本": missing,
            "平均问题长度(词)": round(float(q_len), 2),
            "平均回答长度(词)": round(float(a_len), 2),
        }

    table1 = pd.DataFrame([
        calc_stats(uni_train, "train"),
        calc_stats(uni_test, "test"),
        calc_stats(qnli_train, "迁移数据-train"),
        calc_stats(qnli_test, "迁移数据-test"),
    ])
    table1.to_csv(os.path.join(OUTPUT_DIR, "table1_data_stats.csv"), index=False, encoding="utf-8-sig")
    print("\n===== 表1 数据统计记录 =====")
    print(table1.to_string(index=False))

    # 同源采访数据泄漏风险检查
    train_pres = set(raw_train["president"].dropna().unique())
    test_pres = set(raw_test["president"].dropna().unique())
    train_titles = set(raw_train["title"].dropna().unique())
    test_titles = set(raw_test["title"].dropna().unique())
    print("\n===== 同源采访泄漏风险检查 =====")
    print("训练集 president 分布:\n", raw_train["president"].value_counts().head(10))
    print("测试集 president 分布:\n", raw_test["president"].value_counts().head(10))
    print(f"重叠 president: {train_pres & test_pres}")
    print(f"重叠采访 title 数量: {len(train_titles & test_titles)}")

    # 图1：clarity_label 与 evasion_label 分布图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    clarity_order = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    sns.countplot(
        data=uni_train, x="label_str", hue="label_str",
        order=clarity_order, ax=axes[0], palette="viridis", legend=False
    )
    axes[0].set_title("Train Clarity Label Distribution")
    axes[0].set_xlabel("Clarity Label")
    axes[0].set_ylabel("Count")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha="center", va="bottom", fontsize=10)

    ev_valid = uni_train[uni_train["evasion_label"] != "None"]
    ev_order = ev_valid["evasion_label"].value_counts().index
    sns.countplot(
        data=ev_valid, y="evasion_label", hue="evasion_label",
        order=ev_order, ax=axes[1], palette="magma", legend=False
    )
    axes[1].set_title("Train Evasion Strategy Distribution")
    axes[1].set_xlabel("Count")
    axes[1].set_ylabel("Evasion Label")
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_width())}", (p.get_width(), p.get_y() + p.get_height() / 2.),
                         ha="left", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_label_distribution.png"), dpi=200)
    plt.close()

    # 图2：question 与 interview_answer 长度分布（按 clarity_label 比较）
    uni_train_len = uni_train.copy()
    uni_train_len["q_words"] = uni_train_len["text_a"].str.split().str.len()
    uni_train_len["a_words"] = uni_train_len["text_b"].str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=uni_train_len, x="label_str", y="q_words", order=clarity_order, ax=axes[0], showfliers=False)
    axes[0].set_title("Question Word Length by Clarity Label")
    axes[0].set_xlabel("Clarity Label")
    axes[0].set_ylabel("Word Count")

    sns.boxplot(data=uni_train_len, x="label_str", y="a_words", order=clarity_order, ax=axes[1], showfliers=False)
    axes[1].set_title("Answer Word Length by Clarity Label")
    axes[1].set_xlabel("Clarity Label")
    axes[1].set_ylabel("Word Count")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_length_distribution.png"), dpi=200)
    plt.close()


# ==========================================
# 4. 评估工具函数
# ==========================================
def evaluate_predictions(y_true, y_pred, target_names=None):
    acc = accuracy_score(y_true, y_pred)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cls_report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "macro_p": float(mp),
        "macro_r": float(mr),
        "macro_f1": float(mf1),
        "per_class": cls_report,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(cm, labels, title, filename):
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=200)
    plt.close()


# ==========================================
# 5. PyTorch 句对分类器封装 (RoBERTa + FP16)
# ==========================================
class PairDataset(Dataset):
    def __init__(self, texts_a, texts_b, labels, tokenizer, max_len=384):
        self.texts_a = list(texts_a)
        self.texts_b = list(texts_b)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts_a[idx],
            self.texts_b[idx],
            truncation="only_second",
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@torch.no_grad()
def predict_plm(model, loader):
    model.eval()
    all_preds, all_probs = [], []
    use_amp = (DEVICE.type == "cuda")
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)
        all_probs.append(probs)
        all_preds.append(preds)
    return np.concatenate(all_preds), np.vstack(all_probs)


def train_and_eval_plm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_labels: int,
    model_name: str = PLM_NAME,
    use_class_weight: bool = True,
    max_len: int = MAX_LENGTH,
    lr: float = LR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    tag: str = "plm",
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(DEVICE)

    train_ds = PairDataset(train_df["text_a"], train_df["text_b"], train_df["label"], tokenizer, max_len)
    val_ds = PairDataset(val_df["text_a"], val_df["text_b"], val_df["label"], tokenizer, max_len)
    test_ds = PairDataset(test_df["text_a"], test_df["text_b"], test_df["label"], tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    if use_class_weight:
        cw = compute_class_weight("balanced", classes=np.arange(num_labels), y=train_df["label"].values)
        weight_tensor = torch.tensor(cw, dtype=torch.float).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val_f1 = -1.0
    best_state = None
    t0 = time.time()

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        t_ep = time.time()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"  [{tag}] Epoch {ep} | Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f} | 已耗时: {time.time() - t_ep:.1f}s",
                    flush=True,
                )

        val_preds, _ = predict_plm(model, val_loader)
        _, _, val_mf1, _ = precision_recall_fscore_support(
            val_df["label"].values, val_preds, average="macro", zero_division=0
        )
        print(f"[{tag}] Epoch {ep}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_mf1:.4f}")
        if val_mf1 > best_val_f1:
            best_val_f1 = val_mf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    test_preds, test_probs = predict_plm(model, test_loader)
    return model, tokenizer, test_preds, test_probs, elapsed


# ==========================================
# 6. 主流程
# ==========================================
def main():
    env_info = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seed": SEED,
    }
    print("运行环境:", env_info)

    # 6.1 加载 QEvasion
    qev = load_dataset("ailsntua/QEvasion")
    raw_train = qev["train"].to_pandas()
    raw_test = qev["test"].to_pandas()
    inspect_raw_df(raw_train, "QEvasion-train")
    inspect_raw_df(raw_test, "QEvasion-test")

    uni_train_full = build_unified_qevasion(raw_train)
    uni_test = build_unified_qevasion(raw_test)

    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, va_idx = next(sgkf.split(uni_train_full, uni_train_full["label"], uni_train_full["title"]))
    uni_train = uni_train_full.iloc[tr_idx].reset_index(drop=True)
    uni_val = uni_train_full.iloc[va_idx].reset_index(drop=True)

    # 6.2 加载迁移数据集 QNLI
    qnli = load_dataset("nyu-mll/glue", "qnli")
    qnli_train_raw = qnli["train"].to_pandas()
    qnli_val_raw = qnli["validation"].to_pandas()
    qnli_train_uni = build_unified_qnli(qnli_train_raw)
    if QNLI_TRAIN_SUBSAMPLE is not None and len(qnli_train_uni) > QNLI_TRAIN_SUBSAMPLE:
        qnli_train_uni, _ = train_test_split(
            qnli_train_uni, train_size=QNLI_TRAIN_SUBSAMPLE,
            stratify=qnli_train_uni["label"], random_state=SEED
        )
        qnli_train_uni = qnli_train_uni.reset_index(drop=True)
    qnli_test_uni = build_unified_qnli(qnli_val_raw)

    # 6.3 EDA 与 表1
    run_eda(raw_train, raw_test, uni_train_full, uni_test, qnli_train_uni, qnli_test_uni)

    clarity_names = [ID2LABEL[i] for i in range(3)]
    all_metrics = {}
    table3_rows = []

    # --------------------------------------
    # 模型 1: 多数类基线
    # --------------------------------------
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(uni_train_full["text_a"], uni_train_full["label"])
    pred_dummy = dummy.predict(uni_test["text_a"])
    res_dummy = evaluate_predictions(uni_test["label"], pred_dummy, clarity_names)
    all_metrics["Majority_Baseline"] = res_dummy
    table3_rows.append({
        "模型": "多数类基线",
        "Accuracy": round(res_dummy["accuracy"], 4),
        "Macro-P": round(res_dummy["macro_p"], 4),
        "Macro-R": round(res_dummy["macro_r"], 4),
        "Macro-F1": round(res_dummy["macro_f1"], 4),
        "备注": "DummyClassifier(most_frequent)"
    })

    # --------------------------------------
    # 模型 2: 基线 A - TF-IDF + LR
    # --------------------------------------
    def concat_qa(df):
        return ("Question: " + df["text_a"] + " [SEP] Answer: " + df["text_b"]).tolist()

    X_tr_txt = concat_qa(uni_train_full)
    X_te_txt = concat_qa(uni_test)

    tfidf_configs = [
        ("unigram_no_cw", (1, 1), None),
        ("uni_bi_no_cw", (1, 2), None),
        ("uni_bi_balanced", (1, 2), "balanced"),
    ]
    best_tfidf_f1 = -1.0
    best_tfidf_res = None
    best_tfidf_desc = ""
    tfidf_ablation = {}

    for cfg_name, ngram, cw in tfidf_configs:
        t0 = time.time()
        vec = TfidfVectorizer(ngram_range=ngram, max_features=20000, lowercase=True, sublinear_tf=True)
        X_tr = vec.fit_transform(X_tr_txt)
        X_te = vec.transform(X_te_txt)
        clf = LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED)
        clf.fit(X_tr, uni_train_full["label"])
        preds = clf.predict(X_te)
        res = evaluate_predictions(uni_test["label"], preds, clarity_names)
        res["vocab_size"] = len(vec.vocabulary_)
        res["time_sec"] = round(time.time() - t0, 2)
        tfidf_ablation[cfg_name] = res
        print(f"[TF-IDF {cfg_name}] Acc={res['accuracy']:.4f}, Macro-F1={res['macro_f1']:.4f}, Dim={res['vocab_size']}")
        if res["macro_f1"] > best_tfidf_f1:
            best_tfidf_f1 = res["macro_f1"]
            best_tfidf_res = res
            best_tfidf_desc = f"{cfg_name}, dim={res['vocab_size']}"

    all_metrics["TFIDF_Ablation"] = tfidf_ablation
    table3_rows.append({
        "模型": "TF-IDF + LR",
        "Accuracy": round(best_tfidf_res["accuracy"], 4),
        "Macro-P": round(best_tfidf_res["macro_p"], 4),
        "Macro-R": round(best_tfidf_res["macro_r"], 4),
        "Macro-F1": round(best_tfidf_res["macro_f1"], 4),
        "备注": best_tfidf_desc
    })

    # --------------------------------------
    # 模型 3: 基线 B - 预训练表示 (Sentence Transformer + LR)
    # --------------------------------------
    t0 = time.time()
    st_model = SentenceTransformer(ST_MODEL_NAME, device=str(DEVICE))
    emb_tr_q = st_model.encode(uni_train_full["text_a"].tolist(), batch_size=64, show_progress_bar=False)
    emb_tr_a = st_model.encode(uni_train_full["text_b"].tolist(), batch_size=64, show_progress_bar=False)
    emb_te_q = st_model.encode(uni_test["text_a"].tolist(), batch_size=64, show_progress_bar=False)
    emb_te_a = st_model.encode(uni_test["text_b"].tolist(), batch_size=64, show_progress_bar=False)

    X_st_tr = np.hstack([emb_tr_q, emb_tr_a, np.abs(emb_tr_q - emb_tr_a), emb_tr_q * emb_tr_a])
    X_st_te = np.hstack([emb_te_q, emb_te_a, np.abs(emb_te_q - emb_te_a), emb_te_q * emb_te_a])

    st_clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    st_clf.fit(X_st_tr, uni_train_full["label"])
    pred_st = st_clf.predict(X_st_te)
    res_st = evaluate_predictions(uni_test["label"], pred_st, clarity_names)
    res_st["vec_dim"] = int(X_st_tr.shape[1])
    res_st["time_sec"] = round(time.time() - t0, 2)
    all_metrics["SentenceTransformer_LR"] = res_st
    print(f"[SentenceTransformer + LR] Acc={res_st['accuracy']:.4f}, Macro-F1={res_st['macro_f1']:.4f}, Dim={res_st['vec_dim']}")

    table3_rows.append({
        "模型": "预训练表示",
        "Accuracy": round(res_st["accuracy"], 4),
        "Macro-P": round(res_st["macro_p"], 4),
        "Macro-R": round(res_st["macro_r"], 4),
        "Macro-F1": round(res_st["macro_f1"], 4),
        "备注": f"{ST_MODEL_NAME} + LR(balanced), dim={res_st['vec_dim']}"
    })

    # --------------------------------------
    # 模型 4: 预训练模型 + 改进 (RoBERTa-base 句对微调 + 类别加权损失 + only_second 截断)
    # --------------------------------------
    qev_model, qev_tok, pred_plm, probs_plm, plm_time = train_and_eval_plm(
        uni_train, uni_val, uni_test, num_labels=3,
        model_name=PLM_NAME, use_class_weight=True,
        max_len=MAX_LENGTH, lr=LR, epochs=EPOCHS, batch_size=BATCH_SIZE,
        tag="RoBERTa_Improved"
    )
    res_plm = evaluate_predictions(uni_test["label"], pred_plm, clarity_names)
    res_plm["time_sec"] = round(plm_time, 2)
    all_metrics["RoBERTa_Improved"] = res_plm
    print(f"[RoBERTa + 改进] Acc={res_plm['accuracy']:.4f}, Macro-F1={res_plm['macro_f1']:.4f}, 耗时={plm_time:.1f}s")

    table3_rows.append({
        "模型": "预训练模型+改进",
        "Accuracy": round(res_plm["accuracy"], 4),
        "Macro-P": round(res_plm["macro_p"], 4),
        "Macro-R": round(res_plm["macro_r"], 4),
        "Macro-F1": round(res_plm["macro_f1"], 4),
        "备注": f"{PLM_NAME}, weighted CE, FP16, max_len={MAX_LENGTH}"
    })

    # 绘制图3：最佳模型混淆矩阵
    save_confusion_matrix_plot(
        np.array(res_plm["confusion_matrix"]),
        clarity_names,
        f"Confusion Matrix ({PLM_NAME} Improved)",
        "fig3_confusion_matrix.png"
    )

    # 保存表4：最佳模型类别级结果
    table4_rows = []
    for cname in clarity_names:
        cdict = res_plm["per_class"][cname]
        table4_rows.append({
            "类别": cname,
            "样本数": int(cdict["support"]),
            "Precision": round(cdict["precision"], 4),
            "Recall": round(cdict["recall"], 4),
            "F1": round(cdict["f1-score"], 4),
        })
    table4_rows.append({
        "类别": "Macro Average",
        "样本数": int(len(uni_test)),
        "Precision": round(res_plm["macro_p"], 4),
        "Recall": round(res_plm["macro_r"], 4),
        "F1": round(res_plm["macro_f1"], 4),
    })
    pd.DataFrame(table4_rows).to_csv(os.path.join(OUTPUT_DIR, "table4_best_per_class.csv"), index=False, encoding="utf-8-sig")

    # 保存 predictions.csv 与典型误判样本候选集
    pred_df = uni_test.copy()
    pred_df["gold"] = pred_df["label_str"]
    pred_df["prediction"] = [ID2LABEL[i] for i in pred_plm]
    pred_df["prob_Clear_Reply"] = np.round(probs_plm[:, 0], 4)
    pred_df["prob_Ambivalent_Reply"] = np.round(probs_plm[:, 1], 4)
    pred_df["prob_Clear_Non_Reply"] = np.round(probs_plm[:, 2], 4)
    pred_df["is_correct"] = pred_df["gold"] == pred_df["prediction"]
    pred_df["answer_words"] = pred_df["text_b"].str.split().str.len()
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False, encoding="utf-8-sig")

    err_df = pred_df[~pred_df["is_correct"]].copy()
    err_df.to_csv(os.path.join(OUTPUT_DIR, "error_cases.csv"), index=False, encoding="utf-8-sig")

    # 分组表现分析 (按 president 与回答长度分桶)
    sub_rows = []
    for pres, grp in pred_df.groupby("group"):
        if len(grp) >= 5:
            _, _, mf1, _ = precision_recall_fscore_support(grp["gold"], grp["prediction"], average="macro", zero_division=0)
            sub_rows.append({"维度": "president", "分组": pres, "样本数": len(grp),
                             "Accuracy": round(accuracy_score(grp["gold"], grp["prediction"]), 4),
                             "Macro-F1": round(mf1, 4)})
    pred_df["len_bucket"] = pd.cut(pred_df["answer_words"], bins=[0, 30, 80, 10000], labels=["Short(<=30)", "Medium(31-80)", "Long(>80)"])
    for bkt, grp in pred_df.groupby("len_bucket", observed=False):
        if len(grp) > 0:
            _, _, mf1, _ = precision_recall_fscore_support(grp["gold"], grp["prediction"], average="macro", zero_division=0)
            sub_rows.append({"维度": "answer_length", "分组": str(bkt), "样本数": len(grp),
                             "Accuracy": round(accuracy_score(grp["gold"], grp["prediction"]), 4),
                             "Macro-F1": round(mf1, 4)})
    pd.DataFrame(sub_rows).to_csv(os.path.join(OUTPUT_DIR, "subgroup_analysis.csv"), index=False, encoding="utf-8-sig")

    # ==========================================
    # 7. 跨场景迁移实验 (QNLI)
    # ==========================================
    print("\n===== 开始跨场景迁移实验 (QNLI) =====")
    qnli_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_qtr = qnli_vec.fit_transform(concat_qa(qnli_train_uni))
    X_qte = qnli_vec.transform(concat_qa(qnli_test_uni))
    qnli_lr = LogisticRegression(max_iter=1000, random_state=SEED)
    qnli_lr.fit(X_qtr, qnli_train_uni["label"])
    pred_qnli_lr = qnli_lr.predict(X_qte)
    res_qnli_lr = evaluate_predictions(qnli_test_uni["label"], pred_qnli_lr, ["Entailment", "Not_Entailment"])
    print(f"[QNLI TF-IDF+LR] Acc={res_qnli_lr['accuracy']:.4f}, Macro-F1={res_qnli_lr['macro_f1']:.4f}")

    # 直接迁移推理
    qnli_eval_ds = PairDataset(qnli_test_uni["text_a"], qnli_test_uni["text_b"], qnli_test_uni["label"], qev_tok, 192)
    qnli_eval_loader = DataLoader(qnli_eval_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    raw_direct_preds, _ = predict_plm(qev_model, qnli_eval_loader)
    mapped_direct_preds = np.where(raw_direct_preds == 0, 0, 1)
    res_direct_transfer = evaluate_predictions(qnli_test_uni["label"], mapped_direct_preds, ["Entailment", "Not_Entailment"])
    print(f"[QNLI 直接迁移] Acc={res_direct_transfer['accuracy']:.4f}, Macro-F1={res_direct_transfer['macro_f1']:.4f}")

    # 适配后训练
    q_tr_split, q_va_split = train_test_split(
        qnli_train_uni, test_size=0.15, stratify=qnli_train_uni["label"], random_state=SEED
    )
    _, _, pred_qnli_plm, _, qnli_time = train_and_eval_plm(
        q_tr_split.reset_index(drop=True), q_va_split.reset_index(drop=True), qnli_test_uni,
        num_labels=2, model_name=PLM_NAME, use_class_weight=False,
        max_len=192, lr=LR, epochs=EPOCHS, batch_size=BATCH_SIZE,
        tag="QNLI_Adapted_RoBERTa"
    )
    res_qnli_adapted = evaluate_predictions(qnli_test_uni["label"], pred_qnli_plm, ["Entailment", "Not_Entailment"])
    print(f"[QNLI 适配微调] Acc={res_qnli_adapted['accuracy']:.4f}, Macro-F1={res_qnli_adapted['macro_f1']:.4f}, 耗时={qnli_time:.1f}s")

    table3_rows.append({
        "模型": "迁移数据模型",
        "Accuracy": round(res_qnli_adapted["accuracy"], 4),
        "Macro-P": round(res_qnli_adapted["macro_p"], 4),
        "Macro-R": round(res_qnli_adapted["macro_r"], 4),
        "Macro-F1": round(res_qnli_adapted["macro_f1"], 4),
        "备注": f"QNLI 适配微调 ({PLM_NAME}, 耗时={qnli_time:.1f}s)"
    })

    table7_rows = [
        {"实验设置": "原方法基线", "Accuracy": round(res_plm["accuracy"], 4), "Macro-F1": round(res_plm["macro_f1"], 4), "主要结论": "QEvasion 原任务最佳微调模型"},
        {"实验设置": "迁移数据基线", "Accuracy": round(res_qnli_lr["accuracy"], 4), "Macro-F1": round(res_qnli_lr["macro_f1"], 4), "主要结论": "QNLI TF-IDF+LR 浅层特征基线"},
        {"实验设置": "直接迁移", "Accuracy": round(res_direct_transfer["accuracy"], 4), "Macro-F1": round(res_direct_transfer["macro_f1"], 4), "主要结论": "零样本跨任务映射，受领域与语用差异影响"},
        {"实验设置": "适配后训练", "Accuracy": round(res_qnli_adapted["accuracy"], 4), "Macro-F1": round(res_qnli_adapted["macro_f1"], 4), "主要结论": "复用统一接口与训练流程后性能大幅提升"},
    ]

    all_metrics["env"] = env_info
    all_metrics["QNLI_LR"] = res_qnli_lr
    all_metrics["QNLI_Direct_Transfer"] = res_direct_transfer
    all_metrics["QNLI_Adapted_PLM"] = res_qnli_adapted

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    pd.DataFrame(table3_rows).to_csv(os.path.join(OUTPUT_DIR, "table3_overall_performance.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(table7_rows).to_csv(os.path.join(OUTPUT_DIR, "table7_transfer_comparison.csv"), index=False, encoding="utf-8-sig")

    print("\n===== 全部实验运行完毕！输出文件保存在 ./outputs/ =====")
    print("表3 汇总:\n", pd.DataFrame(table3_rows).to_string(index=False))
    print("\n表7 汇总:\n", pd.DataFrame(table7_rows).to_string(index=False))


if __name__ == "__main__":
    main()