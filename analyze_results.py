"""
IMDB Transformer Deney Analizi (duzeltilmis surum)
Kullanim:
    python analyze_results.py
veya:
    python analyze_results.py --input results.csv --output analysis_results

Bu script mevcut results.csv dosyasini okur; deneyleri yeniden calistirmaz.
Ciktilar:
    - validation_report.txt
    - summary_mean_std.csv
    - deney_sonuclari_ve_olcumler.xlsx
    - deney_analiz_raporu.pdf
    - 6 grafik PNG (Space grafigi RAM ve VRAM olarak ayri)

Not: Peak RAM metriklerinde rep 0 (aykiri) hesaplara dahil edilmez; n = 4.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, Image as RLImage)


EXPECTED_MODELS = ["distilbert", "bert", "roberta"]
EXPECTED_FRACTIONS = [0.2, 0.5, 1.0]
EXPECTED_REPEATS = 5

# Peak RAM metriklerinde rep 0 aykiri oldugu icin hesaplardan haric tutulur.
RAM_COLS = ["peak_ram_train_MB", "peak_ram_infer_MB", "ram_baseline_MB"]

# run_experiments.py dosyasinda kaydedilen temel sayisal metrikler
METRICS = [
    "train_time_s", "infer_time_s", "infer_ms_per_sample",
    "train_samples_per_s", "infer_samples_per_s",
    "train_energy_cc_Wh", "infer_energy_cc_Wh",
    "train_cpu_Wh", "train_gpu_Wh_cc", "train_ram_Wh",
    "infer_cpu_Wh", "infer_gpu_Wh_cc", "infer_ram_Wh",
    "train_co2_kg", "infer_co2_kg",
    "train_gpu_J_nvml", "infer_gpu_J_nvml",
    "train_gpu_J_counter", "infer_gpu_J_counter",
    "train_gpu_avgW", "infer_gpu_avgW",
    "train_gpu_peakW", "infer_gpu_peakW",
    "train_gpu_util_pct", "infer_gpu_util_pct",
    "train_gpu_peak_temp_C", "infer_gpu_peak_temp_C",
    "train_gpu_avg_clock_MHz", "infer_gpu_avg_clock_MHz",
    "train_cpu_util_pct", "infer_cpu_util_pct",
    "peak_ram_train_MB", "peak_ram_infer_MB", "ram_baseline_MB",
    "peak_vram_train_MB", "peak_vram_infer_MB",
    "reserved_vram_train_MB", "reserved_vram_infer_MB",
    "nvml_vram_train_MB", "nvml_vram_infer_MB",
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "params_M", "model_size_fp32_MB",
]


def clean_fraction(value):
    """0.2, 20 veya '20%' girdilerini 0.2 bicimine getirir."""
    try:
        x = float(value)
        if x > 1:
            x = x / 100.0
        return round(x, 4)
    except (TypeError, ValueError):
        return np.nan


def write_report(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def validate_data(df):
    lines = []
    errors = []
    warnings_list = []

    required = ["model", "fraction", "rep", "f1", "train_time_s", "infer_time_s"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append("Zorunlu sutunlar eksik: " + ", ".join(missing))
        return lines, errors, warnings_list

    df["model"] = df["model"].astype(str).str.lower().str.strip()
    df["fraction"] = df["fraction"].apply(clean_fraction)
    df["rep"] = pd.to_numeric(df["rep"], errors="coerce")

    lines.append(f"CSV satir sayisi: {len(df)}")
    lines.append(f"Bulunan modeller: {sorted(df['model'].dropna().unique().tolist())}")
    lines.append(f"Bulunan veri oranlari: {sorted(df['fraction'].dropna().unique().tolist())}")

    if len(df) != 45:
        warnings_list.append(f"Beklenen 45 deney satiri vardi; CSV'de {len(df)} satir var.")

    unexpected_models = sorted(set(df["model"].dropna()) - set(EXPECTED_MODELS))
    missing_models = sorted(set(EXPECTED_MODELS) - set(df["model"].dropna()))
    if unexpected_models:
        warnings_list.append("Beklenmeyen model isimleri: " + ", ".join(unexpected_models))
    if missing_models:
        warnings_list.append("CSV'de bulunamayan modeller: " + ", ".join(missing_models))

    for model in EXPECTED_MODELS:
        for frac in EXPECTED_FRACTIONS:
            part = df[(df["model"] == model) & (df["fraction"] == frac)]
            n = len(part)
            lines.append(f"{model:10s} %{int(frac*100):3d}: {n} kayit")
            if n != EXPECTED_REPEATS:
                warnings_list.append(
                    f"{model} %{int(frac*100)} icin {EXPECTED_REPEATS} tekrar bekleniyordu; {n} bulundu."
                )
            if "rep" in part and part["rep"].duplicated().any():
                warnings_list.append(
                    f"{model} %{int(frac*100)} grubunda tekrar numarasi tekrarlaniyor."
                )

    # Gerekli performans ve kaynak metriklerindeki bos degerleri say.
    for col in [
        "f1", "train_time_s", "infer_time_s",
        "peak_ram_train_MB", "peak_vram_train_MB",
        "train_energy_cc_Wh", "infer_energy_cc_Wh"
    ]:
        if col in df.columns:
            n_missing = int(pd.to_numeric(df[col], errors="coerce").isna().sum())
            if n_missing:
                warnings_list.append(f"{col}: {n_missing} bos/NaN deger.")

    if "f1" in df:
        f1 = pd.to_numeric(df["f1"], errors="coerce")
        if ((f1.dropna() < 0) | (f1.dropna() > 1)).any():
            warnings_list.append("F1 sutununda 0-1 araligi disinda deger var.")

    # RAM aykirisi: rep 0 degeri, diger tekrarlarin medyaninin 2 kati ustundeyse uyar.
    if "peak_ram_train_MB" in df.columns:
        tmp = df.copy()
        tmp["_ram"] = pd.to_numeric(tmp["peak_ram_train_MB"], errors="coerce")
        for (m, f), part in tmp.groupby(["model", "fraction"]):
            r0 = part.loc[part["rep"] == 0, "_ram"].dropna()
            others = part.loc[part["rep"] > 0, "_ram"].dropna()
            if len(r0) and len(others) and r0.iloc[0] > 2 * others.median():
                warnings_list.append(
                    f"{m} %{int(f*100)}: rep 0 Peak RAM ({r0.iloc[0]:.0f} MB), diger "
                    f"tekrarlarin medyaninin ({others.median():.0f} MB) 2 kati ustunde."
                )
        lines.append("NOT: Peak RAM Mean/Std degerleri rep 0 haric (n=4) hesaplanir.")

    return lines, errors, warnings_list


def calculate_summary(df):
    available = [c for c in METRICS if c in df.columns]
    for col in available:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    records = []
    for (model, fraction), subset in df.groupby(["model", "fraction"], dropna=False):
        ram_subset = subset[subset["rep"] > 0]
        row = {
            "model": model,
            "fraction": fraction,
            "n_runs": len(subset),
            "n_runs_ram": len(ram_subset),
        }
        for metric in available:
            # RAM metriklerinde rep 0 (aykiri) disarida tutulur
            s = ram_subset[metric] if metric in RAM_COLS else subset[metric]
            row[f"{metric}_mean"] = s.mean()
            row[f"{metric}_std"] = s.std(ddof=1)
        records.append(row)
    return pd.DataFrame(records), available


def choose_energy_columns(df):
    """
    Ayni enerji kaynagini training ve inference icin birlikte secer.
    Tum secenekler Wh birimine donusturulur.
    """
    candidates = [
        ("CodeCarbon", "train_energy_cc_Wh", "infer_energy_cc_Wh", 1.0),
        ("NVML donanim sayaci", "train_gpu_J_counter", "infer_gpu_J_counter", 1.0 / 3600.0),
        ("NVML ornekleme integrali", "train_gpu_J_nvml", "infer_gpu_J_nvml", 1.0 / 3600.0),
    ]
    best = None
    best_count = -1
    for label, train_col, infer_col, factor in candidates:
        if train_col not in df.columns or infer_col not in df.columns:
            continue
        a = pd.to_numeric(df[train_col], errors="coerce")
        b = pd.to_numeric(df[infer_col], errors="coerce")
        count = int((a.notna() & (a > 0)).sum() + (b.notna() & (b > 0)).sum())
        if count > best_count:
            best = (label, train_col, infer_col, factor)
            best_count = count
    if best is None or best_count == 0:
        return None
    return best


def grouped_mean_std(df, column):
    temp = df.copy()
    if column in RAM_COLS:
        temp = temp[temp["rep"] > 0]          # rep 0 (aykiri) haric
    temp[column] = pd.to_numeric(temp[column], errors="coerce")
    return temp.groupby(["model", "fraction"])[column].agg(["mean", "std"]).reset_index()


def plot_metric(df, columns, title, ylabel, filename, output_dir, energy_factor=1.0):
    available = [c for c in columns if c in df.columns]
    if not available:
        print(f"UYARI: {title} grafigi icin sutun bulunamadi.")
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    model_labels = {
        "distilbert": "DistilBERT",
        "bert": "BERT-base",
        "roberta": "RoBERTa-base",
    }
    markers = ["o", "s", "^", "D"]
    plotted = 0

    for model in EXPECTED_MODELS:
        part = df[df["model"] == model]
        if part.empty:
            continue
        for j, col in enumerate(available):
            stats = grouped_mean_std(part, col)
            stats = stats.sort_values("fraction")
            x = stats["fraction"].to_numpy() * 100
            y = stats["mean"].to_numpy() * energy_factor
            err = stats["std"].fillna(0).to_numpy() * energy_factor
            valid = np.isfinite(y)
            if valid.any():
                label = f"{model_labels.get(model, model)} - {col.replace('_', ' ')}"
                ax.errorbar(
                    x[valid], y[valid], yerr=err[valid],
                    marker=markers[j % len(markers)], capsize=4,
                    linewidth=1.8, markersize=6, label=label
                )
                plotted += 1

    if plotted == 0:
        plt.close(fig)
        print(f"UYARI: {title} grafiginde cizilecek sayisal veri yok.")
        return False

    ax.set_title(title)
    ax.set_xlabel("Eğitim verisi oranı (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([20, 50, 100])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Olusturuldu:", filename)
    return True


def plot_tradeoff(df, train_energy_col, infer_energy_col, factor, source, output_dir):
    temp = df.copy()
    temp["f1"] = pd.to_numeric(temp["f1"], errors="coerce")
    temp[train_energy_col] = pd.to_numeric(temp[train_energy_col], errors="coerce")
    temp[infer_energy_col] = pd.to_numeric(temp[infer_energy_col], errors="coerce")
    temp["total_energy_Wh"] = (
        temp[train_energy_col] + temp[infer_energy_col]
    ) * factor

    stats = temp.groupby(["model", "fraction"]).agg(
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        energy_mean=("total_energy_Wh", "mean"),
        energy_std=("total_energy_Wh", "std"),
        n=("f1", "count"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(9, 6))
    labels = {"distilbert": "DistilBERT", "bert": "BERT-base", "roberta": "RoBERTa-base"}
    markers = {0.2: "o", 0.5: "s", 1.0: "^"}
    plotted = 0

    for _, row in stats.iterrows():
        if not np.isfinite(row["f1_mean"]) or not np.isfinite(row["energy_mean"]):
            continue
        ax.errorbar(
            row["energy_mean"], row["f1_mean"],
            xerr=0 if pd.isna(row["energy_std"]) else row["energy_std"],
            yerr=0 if pd.isna(row["f1_std"]) else row["f1_std"],
            marker=markers.get(round(float(row["fraction"]), 1), "o"),
            linestyle="none", capsize=3, markersize=7,
            label=f"{labels.get(row['model'], row['model'])} - %{int(round(row['fraction']*100))}"
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("UYARI: Trade-off grafigi icin gecerli F1 ve enerji verisi yok.")
        return False

    ax.set_title("Enerji Tüketimi - F1 Score Trade-off")
    ax.set_xlabel(f"Toplam enerji (Wh) - {source}")
    ax.set_ylabel("F1 Score")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "05_energy_f1_tradeoff.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Olusturuldu: 05_energy_f1_tradeoff.png")
    return True


def create_excel_report(df, summary, report_lines, output_dir):
    """Ham olcumleri, Mean/Std ozetini ve kontrol raporunu Excel'e yazar."""
    from openpyxl.styles import Font, PatternFill

    xlsx_path = os.path.join(output_dir, "deney_sonuclari_ve_olcumler.xlsx")
    validation_df = pd.DataFrame({"Kontrol_Raporu": report_lines})

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Ham_Olcumler_45_Deney", index=False)
        summary.to_excel(writer, sheet_name="Mean_Std_Ozet", index=False)
        validation_df.to_excel(writer, sheet_name="Veri_Kontrolu", index=False)

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(fill_type="solid", fgColor="244062")
            for col_cells in ws.columns:
                letter = col_cells[0].column_letter
                max_len = max(
                    (len(str(c.value)) for c in col_cells if c.value is not None),
                    default=10
                )
                ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 28)

    return xlsx_path


def create_pdf_report(df, summary, report_lines, output_dir, energy_source=None):
    """Ozet istatistikleri, tum metriklerin Mean/Std degerlerini ve grafikleri PDF'e koyar.
    PDF yazi tipi (Helvetica) Turkce karakter desteklemedigi icin PDF metinleri ASCII tutulur."""
    pdf_path = os.path.join(output_dir, "deney_analiz_raporu.pdf")
    doc = SimpleDocTemplate(
        pdf_path, pagesize=landscape(A4),
        rightMargin=1.25*cm, leftMargin=1.25*cm,
        topMargin=1.2*cm, bottomMargin=1.2*cm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallText", parent=styles["BodyText"], fontSize=7,
        leading=9, spaceAfter=2
    ))
    story = []

    story.append(Paragraph("IMDB TRANSFORMER DENEY ANALIZ RAPORU", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"Kaynak dosya: results CSV | Toplam kayit: {len(df)} | "
        f"Modeller: {', '.join(sorted(df['model'].dropna().unique()))}",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "Bu rapor mevcut deney CSV dosyasindaki olcumleri analiz eder; yeni deney calistirmaz.",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "Peak RAM metrikleri (peak ram train/infer, ram baseline) rep 0 haric, n=4 uzerinden "
        "hesaplanmistir; diger tum metrikler n=5 uzerindendir.",
        styles["BodyText"]
    ))
    if energy_source:
        story.append(Paragraph(f"Enerji grafiginde kullanilan kaynak: {energy_source}", styles["BodyText"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Veri kontrolu", styles["Heading1"]))
    for line in report_lines:
        story.append(Paragraph(str(line).replace("&", "&amp;"), styles["SmallText"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("2. Deney bazinda ham olcumler", styles["Heading1"]))
    story.append(Paragraph(
        "Her deneyin tum kaydedilmis metrikleri Excel dosyasindaki "
        "'Ham_Olcumler_45_Deney' sayfasinda bulunur. PDF'de okunabilirlik icin "
        "ham verilerin tam sutun tablosu yerine asagida ozet istatistikler verilmistir.",
        styles["BodyText"]
    ))
    story.append(PageBreak())

    story.append(Paragraph("3. Mean ve Standard Deviation sonuclari", styles["Heading1"]))
    story.append(Paragraph(
        "Her model ve veri orani icin tekrarlarin aritmetik ortalamasi (Mean) "
        "ve ornek standart sapmasi (Std, ddof=1) hesaplanmistir.",
        styles["BodyText"]
    ))

    metric_cols = [c for c in METRICS if c in df.columns]
    for metric in metric_cols:
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        if mean_col not in summary.columns:
            continue
        is_ram = metric in RAM_COLS
        title = metric.replace("_", " ") + (" (rep 0 haric, n=4)" if is_ram else "")
        n_col = "n_runs_ram" if is_ram else "n_runs"
        story.append(Paragraph(title, styles["Heading2"]))
        data = [["Model", "Veri orani", "n", "Mean", "Std"]]
        for _, row in summary.iterrows():
            mean_val = row.get(mean_col, np.nan)
            std_val = row.get(std_col, np.nan)
            data.append([
                str(row.get("model", "")),
                f"%{float(row.get('fraction', 0))*100:g}",
                str(int(row.get(n_col, 0))),
                "-" if pd.isna(mean_val) else f"{float(mean_val):.6g}",
                "-" if pd.isna(std_val) else f"{float(std_val):.6g}",
            ])
        table = Table(data, repeatRows=1, colWidths=[4*cm, 3*cm, 2*cm, 4*cm, 4*cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#244062")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F8")]),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        story.append(Spacer(1, 8))

    story.append(PageBreak())
    story.append(Paragraph("4. Grafikler", styles["Heading1"]))
    graph_files = [
        ("01_time_comparison.png", "Sekil 1. Training ve inference sureleri"),
        ("02a_ram.png", "Sekil 2a. Peak RAM (rep 0 haric, n=4)"),
        ("02b_vram.png", "Sekil 2b. Peak VRAM"),
        ("03_energy_comparison.png", "Sekil 3. Training ve inference enerji tuketimi"),
        ("04_performance_f1.png", "Sekil 4. F1 Score karsilastirmasi"),
        ("05_energy_f1_tradeoff.png", "Sekil 5. Enerji - F1 Score trade-off"),
    ]
    for filename, caption in graph_files:
        image_path = os.path.join(output_dir, filename)
        if os.path.isfile(image_path):
            story.append(Paragraph(caption, styles["Heading2"]))
            img = RLImage(image_path)
            max_w, max_h = 23*cm, 13*cm
            scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            story.append(img)
            story.append(Spacer(1, 8))

    doc.build(story)
    return pdf_path


def main():
    parser = argparse.ArgumentParser(description="IMDB Transformer deney sonuclarini analiz eder.")
    parser.add_argument("--input", default="results.csv", help="Ham deney CSV dosyasi")
    parser.add_argument("--output", default="analysis_results", help="Cikti klasoru")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"HATA: '{args.input}' bulunamadi.")
        print("analyze_results.py dosyasini results.csv ile ayni klasore koy veya --input kullan.")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    df = pd.read_csv(args.input)

    report_lines, errors, warning_list = validate_data(df)
    report_lines.insert(0, "IMDB TRANSFORMER DENEY KONTROL RAPORU")
    report_lines.append("")
    report_lines.append("UYARILAR:")
    report_lines.extend(warning_list if warning_list else ["Uyari bulunmadi."])
    report_lines.append("")
    report_lines.append("HATALAR:")
    report_lines.extend(errors if errors else ["Zorunlu sutun hatasi bulunmadi."])

    report_path = os.path.join(args.output, "validation_report.txt")
    write_report(report_path, report_lines)

    print("\n".join(report_lines))
    print("\nKontrol raporu:", report_path)

    if errors:
        print("\nZorunlu sutunlar eksik oldugu icin analiz durduruldu.")
        sys.exit(2)

    summary, used_metrics = calculate_summary(df)
    summary_path = os.path.join(args.output, "summary_mean_std.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("Mean/Std CSV:", summary_path)

    # 1. Time
    plot_metric(
        df, ["train_time_s", "infer_time_s"],
        "Time: Training ve Inference Süreleri",
        "Süre (saniye)", "01_time_comparison.png", args.output
    )

    # 2. Space (RAM ve VRAM ayri grafikler)
    plot_metric(df, ["peak_ram_train_MB"], "Space: Peak RAM (rep 0 hariç, n=4)",
                "RAM (MB)", "02a_ram.png", args.output)
    plot_metric(df, ["peak_vram_train_MB"], "Space: Peak VRAM",
                "VRAM (MB)", "02b_vram.png", args.output)

    # 3. Energy - secilen tek enerji kaynagi ile
    energy = choose_energy_columns(df)
    if energy:
        source, train_col, infer_col, factor = energy
        plot_metric(
            df, [train_col, infer_col],
            f"Energy: Training ve Inference ({source})",
            "Enerji (Wh)", "03_energy_comparison.png", args.output,
            energy_factor=factor
        )
        plot_tradeoff(df, train_col, infer_col, factor, source, args.output)
    else:
        print("UYARI: Gecerli enerji sutunlari bulunamadi; enerji ve trade-off grafigi olusturulamadi.")

    # 4. Performance
    plot_metric(
        df, ["f1"],
        "Performance: F1 Score Karşılaştırması",
        "F1 Score", "04_performance_f1.png", args.output
    )

    try:
        xlsx_path = create_excel_report(df, summary, report_lines, args.output)
        print("Excel olcum raporu:", xlsx_path)
    except Exception as exc:
        print("EXCEL HATASI:", exc)
        print("Eksik paketleri kur: python -m pip install openpyxl")

    try:
        pdf_path = create_pdf_report(
            df, summary, report_lines, args.output,
            energy_source=energy[0] if energy else None
        )
        print("PDF analiz raporu:", pdf_path)
    except Exception as exc:
        print("PDF HATASI:", exc)
        print("Eksik paketleri kur: python -m pip install reportlab")

    print("\nAnaliz tamamlandi.")
    print("Cikti klasoru:", os.path.abspath(args.output))
    print("Not: Grafiklerde hata cubuklari standart sapmayi (Std) gosterir.")
    print("Not: Peak RAM metrikleri rep 0 haric (n=4) hesaplanmistir.")
    print("Not: Enerji kaynagi validation raporunda ve grafik basliginda belirtilir.")


if __name__ == "__main__":
    main()
