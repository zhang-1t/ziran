import os
import json
import time
import random
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ==========================================
# 1. 全局配置与随机种子固定 (与主实验完全一致)
# ==========================================
SEED = 42
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PLM_NAME = "roberta-base"
MAX_LENGTH = 384
BATCH_SIZE = 8
LR = 2e-5
EPOCHS = 3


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
# 2. 粗粒度-细粒度层级标签体系定义
# ==========================================
CLARITY_CANONICAL_MAP = {
    "Clear Reply": "Clear Reply",
    "Ambivalent": "Ambivalent Reply",
    "Ambivalent Reply": "Ambivalent Reply",
    "Clear Non-Reply": "Clear Non-Reply",
}
COARSE2ID = {
    "Clear Reply": 0,
    "Ambivalent Reply": 1,
    "Clear Non-Reply": 2,
}
ID2COARSE = {v: k for k, v in COARSE2ID.items()}

EVASION_LABELS = [
    "Explicit",             # 0 -> Clear Reply (0)
    "Implicit",             # 1 -> Ambivalent Reply (1)
    "Dodging",              # 2 -> Ambivalent Reply (1)
    "General",              # 3 -> Ambivalent Reply (1)
    "Deflection",           # 4 -> Ambivalent Reply (1)
    "Partial/half-answer",  # 5 -> Ambivalent Reply (1)
    "Declining to answer",  # 6 -> Clear Non-Reply (2)
    "Claims ignorance",     # 7 -> Clear Non-Reply (2)
    "Clarification",        # 8 -> Clear Non-Reply (2)
]
FINE2ID = {k: i for i, k in enumerate(EVASION_LABELS)}
ID2FINE = {i: k for i, k in enumerate(EVASION_LABELS)}

# 严格树状映射: 细粒度标签 -> 粗粒度标签
FINE_TO_COARSE_NAME = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent Reply",
    "Dodging": "Ambivalent Reply",
    "General": "Ambivalent Reply",
    "Deflection": "Ambivalent Reply",
    "Partial/half-answer": "Ambivalent Reply",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
FINE_ID_TO_COARSE_ID = {FINE2ID[k]: COARSE2ID[v] for k, v in FINE_TO_COARSE_NAME.items()}

# 构造 3x9 分类体系映射矩阵 M (M[c, f] = 1 当且仅当细粒度 f 属于粗粒度 c)
TAXONOMY_MATRIX_NP = np.zeros((3, 9), dtype=np.float32)
for f_id, c_id in FINE_ID_TO_COARSE_ID.items():
    TAXONOMY_MATRIX_NP[c_id, f_id] = 1.0


def normalize_evasion_str(s: str) -> str:
    if s is None or pd.isna(s):
        return ""
    s = str(s).strip()
    if s == "" or s.lower() == "nan":
        return ""
    # 兼容可能的大小写或编号前缀差异
    for label in EVASION_LABELS:
        if s.lower() == label.lower() or s.lower().endswith(label.lower()):
            return label
    return s


def build_unified_qevasion_hier(df: pd.DataFrame) -> pd.DataFrame:
    label_col = "clarity_label" if "clarity_label" in df.columns else "label"
    group_col = "president" if "president" in df.columns else "title"

    out = pd.DataFrame()
    out["text_a"] = df["question"].fillna("").astype(str).str.strip()
    out["text_b"] = df["interview_answer"].fillna("").astype(str).str.strip()
    out["label_str"] = df[label_col].astype(str).str.strip().map(CLARITY_CANONICAL_MAP)
    out["label"] = out["label_str"].map(COARSE2ID)
    out["title"] = df["title"].fillna("Unknown").astype(str) if "title" in df.columns else "Unknown"
    out["group"] = df[group_col].fillna("Unknown").astype(str)

    if "evasion_label" in df.columns:
        out["evasion_label"] = df["evasion_label"].apply(normalize_evasion_str)
    else:
        out["evasion_label"] = ""
    out["fine_label"] = out["evasion_label"].map(FINE2ID).fillna(-1).astype(int)

    # 提取测试集多标注员字段用于细粒度一致性参考
    for col in ["annotator1", "annotator2", "annotator3"]:
        out[col] = df[col].apply(normalize_evasion_str) if col in df.columns else ""
    return out


# ==========================================
# 3. 数据集封装与模型定义
# ==========================================
class HierPairDataset(Dataset):
    def __init__(self, texts_a, texts_b, coarse_labels, fine_labels, tokenizer, max_len=384):
        self.texts_a = list(texts_a)
        self.texts_b = list(texts_b)
        self.coarse_labels = list(coarse_labels)
        self.fine_labels = list(fine_labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.coarse_labels)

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
        item["coarse_labels"] = torch.tensor(self.coarse_labels[idx], dtype=torch.long)
        item["fine_labels"] = torch.tensor(self.fine_labels[idx], dtype=torch.long)
        return item


class HierMultiTaskRoBERTa(nn.Module):
    """共享 RoBERTa 编码器 + 粗粒度(3类)/细粒度(9类)双分类头"""

    def __init__(self, model_name: str, num_coarse: int = 3, num_fine: int = 9, dropout_prob: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout_prob)
        self.coarse_head = nn.Linear(hidden_size, num_coarse)
        self.fine_head = nn.Linear(hidden_size, num_fine)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        logits_coarse = self.coarse_head(cls_repr)
        logits_fine = self.fine_head(cls_repr)
        return logits_coarse, logits_fine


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


def make_class_weights_tensor(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    present = np.unique(labels)
    cw_present = compute_class_weight("balanced", classes=present, y=labels)
    full_cw = np.ones(num_classes, dtype=np.float32)
    for cls_id, w in zip(present, cw_present):
        full_cw[int(cls_id)] = float(w)
    return torch.tensor(full_cw, dtype=torch.float32, device=DEVICE)


# ==========================================
# 4. 扩展模型 1: Fine2Coarse (纯 9 分类 -> 映射 3 分类)
# ==========================================
@torch.no_grad()
def predict_fine_model(model, loader):
    model.eval()
    all_probs = []
    use_amp = (DEVICE.type == "cuda")
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    probs_fine = np.vstack(all_probs)
    preds_fine = np.argmax(probs_fine, axis=-1)
    probs_coarse = probs_fine @ TAXONOMY_MATRIX_NP.T
    preds_coarse = np.argmax(probs_coarse, axis=-1)
    return preds_fine, probs_fine, preds_coarse, probs_coarse


def run_fine2coarse(train_df, val_df, test_df, tokenizer):
    print("\n===== 开始训练扩展模型 1: RoBERTa_Fine2Coarse (9分类 -> 3分类映射) =====")
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(PLM_NAME, num_labels=9).to(DEVICE)

    train_ds = HierPairDataset(train_df["text_a"], train_df["text_b"], train_df["label"], train_df["fine_label"], tokenizer, MAX_LENGTH)
    val_ds = HierPairDataset(val_df["text_a"], val_df["text_b"], val_df["label"], val_df["fine_label"], tokenizer, MAX_LENGTH)
    test_ds = HierPairDataset(test_df["text_a"], test_df["text_b"], test_df["label"], test_df["fine_label"], tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)

    weight_fine = make_class_weights_tensor(train_df["fine_label"].values, 9)
    criterion = nn.CrossEntropyLoss(weight=weight_fine)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            fine_y = batch["fine_labels"].to(DEVICE)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, fine_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_pf, _, val_pc, _ = predict_fine_model(model, val_loader)
        _, _, val_fine_f1, _ = precision_recall_fscore_support(val_df["fine_label"].values, val_pf, average="macro", zero_division=0)
        _, _, val_coarse_f1, _ = precision_recall_fscore_support(val_df["label"].values, val_pc, average="macro", zero_division=0)
        print(f"[Fine2Coarse] Epoch {ep}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Val Fine-F1: {val_fine_f1:.4f} | Val Mapped-Coarse-F1: {val_coarse_f1:.4f}")
        if val_fine_f1 > best_score:
            best_score = val_fine_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    val_pf, _, val_pc, _ = predict_fine_model(model, val_loader)
    test_pf, test_probs_f, test_pc, test_probs_c = predict_fine_model(model, test_loader)
    return val_pf, val_pc, test_pf, test_probs_f, test_pc, test_probs_c, elapsed


# ==========================================
# 5. 扩展模型 2: HierMultiTask (3+9双头联合 + KL 一致性损失)
# ==========================================
@torch.no_grad()
def predict_hier_model(model, loader):
    model.eval()
    all_pc, all_pf = [], []
    use_amp = (DEVICE.type == "cuda")
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp):
            lc, lf = model(input_ids=input_ids, attention_mask=attention_mask)
        pc = torch.softmax(lc.float(), dim=-1).cpu().numpy()
        pf = torch.softmax(lf.float(), dim=-1).cpu().numpy()
        all_pc.append(pc)
        all_pf.append(pf)
    probs_coarse = np.vstack(all_pc)
    probs_fine = np.vstack(all_pf)
    preds_coarse = np.argmax(probs_coarse, axis=-1)
    preds_fine = np.argmax(probs_fine, axis=-1)
    # 细粒度概率投影后的粗粒度概率与融合预测
    probs_proj_coarse = probs_fine @ TAXONOMY_MATRIX_NP.T
    probs_fused = 0.5 * probs_coarse + 0.5 * probs_proj_coarse
    preds_fused = np.argmax(probs_fused, axis=-1)
    return preds_coarse, probs_coarse, preds_fine, probs_fine, preds_fused, probs_fused


def run_hier_multitask(train_df, val_df, test_df, tokenizer, alpha_fine=0.5, beta_cons=0.2):
    print("\n===== 开始训练扩展模型 2: RoBERTa_HierMultiTask (粗细双头联合 + 层级一致性正则) =====")
    set_seed(SEED)
    model = HierMultiTaskRoBERTa(PLM_NAME, num_coarse=3, num_fine=9).to(DEVICE)

    train_ds = HierPairDataset(train_df["text_a"], train_df["text_b"], train_df["label"], train_df["fine_label"], tokenizer, MAX_LENGTH)
    val_ds = HierPairDataset(val_df["text_a"], val_df["text_b"], val_df["label"], val_df["fine_label"], tokenizer, MAX_LENGTH)
    test_ds = HierPairDataset(test_df["text_a"], test_df["text_b"], test_df["label"], test_df["fine_label"], tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)

    weight_c = make_class_weights_tensor(train_df["label"].values, 3)
    weight_f = make_class_weights_tensor(train_df["fine_label"].values, 9)
    crit_c = nn.CrossEntropyLoss(weight=weight_c)
    crit_f = nn.CrossEntropyLoss(weight=weight_f)
    M_tensor = torch.tensor(TAXONOMY_MATRIX_NP, dtype=torch.float32, device=DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            coarse_y = batch["coarse_labels"].to(DEVICE)
            fine_y = batch["fine_labels"].to(DEVICE)

            with torch.amp.autocast("cuda", enabled=use_amp):
                lc, lf = model(input_ids=input_ids, attention_mask=attention_mask)
                loss_c = crit_c(lc, coarse_y)
                loss_f = crit_f(lf, fine_y)
                # 层级一致性约束: 粗粒度预测分布应与细粒度概率按树状结构聚合的结果一致
                p_fine = torch.softmax(lf.float(), dim=-1)
                p_proj = torch.matmul(p_fine, M_tensor.t()).clamp(min=1e-7)
                loss_cons = F.kl_div(F.log_softmax(lc.float(), dim=-1), p_proj, reduction="batchmean")
                loss = loss_c + alpha_fine * loss_f + beta_cons * loss_cons

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_pc, _, val_pf, _, _, _ = predict_hier_model(model, val_loader)
        _, _, val_coarse_f1, _ = precision_recall_fscore_support(val_df["label"].values, val_pc, average="macro", zero_division=0)
        _, _, val_fine_f1, _ = precision_recall_fscore_support(val_df["fine_label"].values, val_pf, average="macro", zero_division=0)
        print(f"[HierMultiTask] Epoch {ep}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Val Coarse-F1: {val_coarse_f1:.4f} | Val Fine-F1: {val_fine_f1:.4f}")
        if val_coarse_f1 > best_score:
            best_score = val_coarse_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    val_out = predict_hier_model(model, val_loader)
    test_out = predict_hier_model(model, test_loader)
    return val_out, test_out, elapsed


# ==========================================
# 6. 主流程与一致性分析
# ==========================================
def main():
    qev = load_dataset("ailsntua/QEvasion")
    raw_train = qev["train"].to_pandas()
    raw_test = qev["test"].to_pandas()

    uni_train_full = build_unified_qevasion_hier(raw_train)
    uni_test = build_unified_qevasion_hier(raw_test)

    # 严格复现主实验的 StratifiedGroupKFold 划分
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, va_idx = next(sgkf.split(uni_train_full, uni_train_full["label"], uni_train_full["title"]))
    uni_train = uni_train_full.iloc[tr_idx].reset_index(drop=True)
    uni_val = uni_train_full.iloc[va_idx].reset_index(drop=True)

    print(f"训练集: {len(uni_train)}, 验证集: {len(uni_val)}, 测试集: {len(uni_test)}")

    tokenizer = AutoTokenizer.from_pretrained(PLM_NAME)
    coarse_names = [ID2COARSE[i] for i in range(3)]
    fine_names = EVASION_LABELS

    # 运行扩展模型 1 & 2
    val_f2c_pf, val_f2c_pc, test_f2c_pf, test_f2c_probs_f, test_f2c_pc, test_f2c_probs_c, time_f2c = run_fine2coarse(
        uni_train, uni_val, uni_test, tokenizer
    )
    val_hier_out, test_hier_out, time_hier = run_hier_multitask(
        uni_train, uni_val, uni_test, tokenizer, alpha_fine=0.5, beta_cons=0.2
    )
    val_h_pc, _, val_h_pf, _, val_h_pfused, _ = val_hier_out
    test_h_pc, test_h_probs_c, test_h_pf, test_h_probs_f, test_h_pfused, test_h_probs_fused = test_hier_out

    # 评估指标汇总
    res_f2c_test = evaluate_predictions(uni_test["label"].values, test_f2c_pc, coarse_names)
    res_hier_test = evaluate_predictions(uni_test["label"].values, test_h_pc, coarse_names)
    res_hier_fused_test = evaluate_predictions(uni_test["label"].values, test_h_pfused, coarse_names)

    res_f2c_val_fine = evaluate_predictions(uni_val["fine_label"].values, val_f2c_pf, fine_names)
    res_hier_val_fine = evaluate_predictions(uni_val["fine_label"].values, val_h_pf, fine_names)

    # 读取主实验 RoBERTa_Improved 作为单任务基线对比
    single_task_metrics = None
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            base_json = json.load(f)
            single_task_metrics = base_json.get("RoBERTa_Improved")

    # 表 A: 单任务 vs 细粒度映射 vs 粗细粒度联合对比表 (308 测试集)
    comp_rows = []
    if single_task_metrics is not None:
        comp_rows.append({
            "模型": "RoBERTa_SingleTask (原主实验)",
            "Accuracy": round(single_task_metrics["accuracy"], 4),
            "Macro-P": round(single_task_metrics["macro_p"], 4),
            "Macro-R": round(single_task_metrics["macro_r"], 4),
            "Macro-F1": round(single_task_metrics["macro_f1"], 4),
            "F1_Clear_Reply": round(single_task_metrics["per_class"]["Clear Reply"]["f1-score"], 4),
            "F1_Ambivalent": round(single_task_metrics["per_class"]["Ambivalent Reply"]["f1-score"], 4),
            "F1_Clear_NonReply": round(single_task_metrics["per_class"]["Clear Non-Reply"]["f1-score"], 4),
            "耗时(s)": single_task_metrics.get("time_sec", "-"),
        })
    for m_name, m_res, t_sec in [
        ("RoBERTa_Fine2Coarse (9->3映射)", res_f2c_test, round(time_f2c, 2)),
        ("RoBERTa_HierMultiTask (双头粗粒度头)", res_hier_test, round(time_hier, 2)),
        ("RoBERTa_HierMultiTask (双头概率融合)", res_hier_fused_test, round(time_hier, 2)),
    ]:
        comp_rows.append({
            "模型": m_name,
            "Accuracy": round(m_res["accuracy"], 4),
            "Macro-P": round(m_res["macro_p"], 4),
            "Macro-R": round(m_res["macro_r"], 4),
            "Macro-F1": round(m_res["macro_f1"], 4),
            "F1_Clear_Reply": round(m_res["per_class"]["Clear Reply"]["f1-score"], 4),
            "F1_Ambivalent": round(m_res["per_class"]["Ambivalent Reply"]["f1-score"], 4),
            "F1_Clear_NonReply": round(m_res["per_class"]["Clear Non-Reply"]["f1-score"], 4),
            "耗时(s)": t_sec,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "ext_table_comparison.csv"), index=False, encoding="utf-8-sig")

    # 粗粒度-细粒度一致性分析 (在 HierMultiTask 上)
    mapped_from_fine_test = np.array([FINE_ID_TO_COARSE_ID[int(fid)] for fid in test_h_pf])
    is_consistent_test = (test_h_pc == mapped_from_fine_test)

    mapped_from_fine_val = np.array([FINE_ID_TO_COARSE_ID[int(fid)] for fid in val_h_pf])
    is_consistent_val = (val_h_pc == mapped_from_fine_val)

    # 检查测试集 annotator1/2/3 是否包含有效细粒度标签
    test_ann_stats = {}
    valid_ann_rows = []
    for idx, row in uni_test.iterrows():
        anns = [row["annotator1"], row["annotator2"], row["annotator3"]]
        anns_valid = [a for a in anns if a in FINE2ID]
        if anns_valid:
            maj_label = Counter(anns_valid).most_common(1)[0][0]
            valid_ann_rows.append((idx, FINE2ID[maj_label], [FINE2ID[a] for a in anns_valid]))

    if len(valid_ann_rows) > 0:
        idxs = [x[0] for x in valid_ann_rows]
        maj_y = np.array([x[1] for x in valid_ann_rows])
        f2c_any_match = np.mean([int(test_f2c_pf[i]) in x[2] for i, x in zip(idxs, valid_ann_rows)])
        hier_any_match = np.mean([int(test_h_pf[i]) in x[2] for i, x in zip(idxs, valid_ann_rows)])
        res_f2c_test_fine = evaluate_predictions(maj_y, test_f2c_pf[idxs], fine_names)
        res_hier_test_fine = evaluate_predictions(maj_y, test_h_pf[idxs], fine_names)
        test_ann_stats = {
            "n_valid_test_annotator_rows": len(valid_ann_rows),
            "Fine2Coarse_test_fine_macro_f1_majority": res_f2c_test_fine["macro_f1"],
            "Fine2Coarse_test_fine_any_annotator_acc": float(f2c_any_match),
            "HierMultiTask_test_fine_macro_f1_majority": res_hier_test_fine["macro_f1"],
            "HierMultiTask_test_fine_any_annotator_acc": float(hier_any_match),
            "Fine2Coarse_test_fine_per_class": res_f2c_test_fine["per_class"],
            "HierMultiTask_test_fine_per_class": res_hier_test_fine["per_class"],
        }

    # 表 B: 一致性子集表现对比
    gold_test = uni_test["label"].values
    cons_rows = []
    for subset_name, mask in [
        ("测试集全体 (All)", np.ones(len(gold_test), dtype=bool)),
        ("粗细粒度一致 (Consistent)", is_consistent_test),
        ("粗细粒度冲突 (Inconsistent)", ~is_consistent_test),
    ]:
        cnt = int(mask.sum())
        if cnt > 0:
            acc_c = accuracy_score(gold_test[mask], test_h_pc[mask])
            _, _, mf1_c, _ = precision_recall_fscore_support(gold_test[mask], test_h_pc[mask], average="macro", zero_division=0)
            cons_rows.append({
                "子集": subset_name,
                "样本数": cnt,
                "占比(%)": round(cnt / len(gold_test) * 100, 2),
                "粗粒度准确率(Acc)": round(float(acc_c), 4),
                "粗粒度Macro-F1": round(float(mf1_c), 4),
            })
    for cid, cname in ID2COARSE.items():
        cmask = (gold_test == cid)
        cons_rate = float(is_consistent_test[cmask].mean())
        acc_sub = float(accuracy_score(gold_test[cmask], test_h_pc[cmask]))
        cons_rows.append({
            "子集": f"按真实类别: {cname}",
            "样本数": int(cmask.sum()),
            "占比(%)": round(float(is_consistent_test[cmask].mean()) * 100, 2),  # 此处记录该类内一致率(%)
            "粗粒度准确率(Acc)": round(acc_sub, 4),
            "粗粒度Macro-F1": round(cons_rate, 4),  # 方便对照一致率
        })
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(os.path.join(OUTPUT_DIR, "ext_table_consistency.csv"), index=False, encoding="utf-8-sig")

    # 保存扩展预测详情 (供与原 5 个误判样本逐条对照)
    pred_ext_df = uni_test.copy()
    pred_ext_df["gold_coarse"] = pred_ext_df["label_str"]
    pred_ext_df["f2c_pred_fine"] = [ID2FINE[i] for i in test_f2c_pf]
    pred_ext_df["f2c_pred_coarse"] = [ID2COARSE[i] for i in test_f2c_pc]
    pred_ext_df["hier_pred_coarse"] = [ID2COARSE[i] for i in test_h_pc]
    pred_ext_df["hier_pred_fine"] = [ID2FINE[i] for i in test_h_pf]
    pred_ext_df["hier_mapped_coarse"] = [ID2COARSE[i] for i in mapped_from_fine_test]
    pred_ext_df["hier_fused_coarse"] = [ID2COARSE[i] for i in test_h_pfused]
    pred_ext_df["is_consistent"] = is_consistent_test
    pred_ext_df["is_correct_hier"] = (pred_ext_df["gold_coarse"] == pred_ext_df["hier_pred_coarse"])
    pred_ext_df["prob_Explicit"] = np.round(test_h_probs_f[:, FINE2ID["Explicit"]], 4)
    pred_ext_df["prob_Implicit"] = np.round(test_h_probs_f[:, FINE2ID["Implicit"]], 4)
    pred_ext_df["prob_Dodging"] = np.round(test_h_probs_f[:, FINE2ID["Dodging"]], 4)
    pred_ext_df.to_csv(os.path.join(OUTPUT_DIR, "ext_predictions.csv"), index=False, encoding="utf-8-sig")

    # 绘制扩展图表: 左图(测试集各真实清晰度类别下的预测细粒度策略分布热图) + 右图(HierMultiTask 混淆矩阵)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    ctab = pd.crosstab(pred_ext_df["gold_coarse"], pred_ext_df["hier_pred_fine"])
    ctab = ctab.reindex(index=coarse_names, columns=EVASION_LABELS, fill_value=0)
    sns.heatmap(ctab, annot=True, fmt="d", cmap="YlGnBu", ax=axes[0])
    axes[0].set_title("Predicted Evasion Strategies vs. Gold Clarity (Test)")
    axes[0].set_xlabel("Predicted Evasion Label (9-class)")
    axes[0].set_ylabel("Gold Clarity Label")
    axes[0].tick_params(axis="x", rotation=35)

    cm_hier = np.array(res_hier_test["confusion_matrix"])
    sns.heatmap(cm_hier, annot=True, fmt="d", cmap="Blues", xticklabels=coarse_names, yticklabels=coarse_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (RoBERTa HierMultiTask)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_ext_hierarchy_analysis.png"), dpi=200)
    plt.close()

    # 保存完整 JSON
    ext_metrics = {
        "Fine2Coarse_test_coarse": res_f2c_test,
        "HierMultiTask_test_coarse": res_hier_test,
        "HierMultiTask_fused_test_coarse": res_hier_fused_test,
        "Fine2Coarse_val_fine": res_f2c_val_fine,
        "HierMultiTask_val_fine": res_hier_val_fine,
        "consistency_summary": {
            "val_consistency_rate": float(is_consistent_val.mean()),
            "test_consistency_rate": float(is_consistent_test.mean()),
            "test_consistent_count": int(is_consistent_test.sum()),
            "test_inconsistent_count": int((~is_consistent_test).sum()),
            "test_consistent_acc": float(accuracy_score(gold_test[is_consistent_test], test_h_pc[is_consistent_test])) if is_consistent_test.sum() > 0 else None,
            "test_inconsistent_acc": float(accuracy_score(gold_test[~is_consistent_test], test_h_pc[~is_consistent_test])) if (~is_consistent_test).sum() > 0 else None,
        },
        "test_annotator_eval": test_ann_stats,
        "timing": {"Fine2Coarse_sec": round(time_f2c, 2), "HierMultiTask_sec": round(time_hier, 2)},
    }
    with open(os.path.join(OUTPUT_DIR, "ext_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ext_metrics, f, ensure_ascii=False, indent=2)

    print("\n===== 扩展实验运行完毕！=====")
    print("\n【模型对比表 ext_table_comparison.csv】")
    print(comp_df.to_string(index=False))
    print("\n【粗细粒度一致性表 ext_table_consistency.csv】")
    print(cons_df.to_string(index=False))
    if test_ann_stats:
        print(f"\n测试集多标注员细粒度评估 (n={test_ann_stats['n_valid_test_annotator_rows']}):")
        print(f"  Fine2Coarse  Majority Macro-F1={test_ann_stats['Fine2Coarse_test_fine_macro_f1_majority']:.4f}, Any-Annotator Acc={test_ann_stats['Fine2Coarse_test_fine_any_annotator_acc']:.4f}")
        print(f"  HierMultiTask Majority Macro-F1={test_ann_stats['HierMultiTask_test_fine_macro_f1_majority']:.4f}, Any-Annotator Acc={test_ann_stats['HierMultiTask_test_fine_any_annotator_acc']:.4f}")


if __name__ == "__main__":
    main()