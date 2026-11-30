"""
Analise de erros do benchmark OCR.

Uso:
    .venv/bin/python scripts/analyze_errors.py [--input FILE]

Le o benchmark_results.csv e gera relatorio categorizado de falhas.
"""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

project_root = Path(__file__).parent.parent


def load_results(filepath: str) -> list[dict]:
    with open(filepath, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def categorize_error(row: dict) -> str:
    """Categorize a failed row into error type."""
    method = row.get("method", "")
    qr_success = row.get("qr_success", "") == "True"
    ocr_success = row.get("ocr_success", "") == "True"
    checksum_valid = row.get("checksum_valid", "") == "True"
    has_gt = row.get("has_ground_truth", "") == "True"
    extracted = row.get("extracted_key", "")
    ground_truth = row.get("ground_truth", "")
    review_reason = row.get("review_reason", "")
    image_quality = float(row.get("image_quality", "0") or "0")
    blur_score = float(row.get("blur_score", "0") or "0")
    error = row.get("error", "")

    if error:
        return "ERRO_PROCESSAMENTO"

    if method == "none":
        if image_quality < 0.15:
            return "IMAGEM_ILEGIVEL"
        if image_quality < 0.3:
            return "IMAGEM_BAIXA_QUALIDADE"
        return "NENHUMA_CHAVE_ENCONTRADA"

    if has_gt and extracted and extracted != ground_truth:
        # Count differing digits
        if len(extracted) == 44 and len(ground_truth) == 44:
            diff_count = sum(1 for a, b in zip(extracted, ground_truth) if a != b)
            if diff_count <= 3:
                return f"CHAVE_QUASE_CERTA_{diff_count}_DIGITOS"
            return "CHAVE_COMPLETAMENTE_ERRADA"
        return "CHAVE_FORMATO_ERRADO"

    if not checksum_valid and extracted:
        return "CHECKSUM_INVALIDO"

    if "Baixa confiança" in review_reason:
        return "BAIXA_CONFIANCA"

    if "QR" in review_reason and "OCR" in review_reason:
        return "QR_OCR_DIVERGENTES"

    return "OUTRO"


def analyze(results: list[dict]):
    total = len(results)
    print("=" * 70)
    print("ANALISE DE ERROS — Benchmark OCR")
    print("=" * 70)

    # Split by ground truth
    with_gt = [r for r in results if r.get("has_ground_truth", "") == "True"]
    without_gt = [r for r in results if r.get("has_ground_truth", "") != "True"]

    print(f"\n  Total imagens:            {total}")
    print(f"  Com ground truth:         {len(with_gt)}")
    print(f"  Sem ground truth:         {len(without_gt)}")

    # ===== BENCHMARK (com GT) =====
    if with_gt:
        print(f"\n{'='*70}")
        print("BENCHMARK — Imagens com ground truth")
        print(f"{'='*70}")

        correct = [r for r in with_gt if r.get("match", "") == "True"]
        failed = [r for r in with_gt if r.get("match", "") != "True"]

        print(f"\n  Acerto: {len(correct)}/{len(with_gt)} ({len(correct)/len(with_gt)*100:.1f}%)")
        print(f"  Falha:  {len(failed)}/{len(with_gt)} ({len(failed)/len(with_gt)*100:.1f}%)")

        if failed:
            # Categorize failures
            categories = Counter()
            examples = defaultdict(list)
            for r in failed:
                cat = categorize_error(r)
                categories[cat] += 1
                if len(examples[cat]) < 3:
                    examples[cat].append(r)

            print(f"\n  Categorias de falha:")
            for cat, count in categories.most_common():
                pct = count / len(with_gt) * 100
                print(f"    {cat:40s}: {count:4d} ({pct:.1f}%)")
                for ex in examples[cat][:2]:
                    gt = ex.get("ground_truth", "")[:20]
                    ext = ex.get("extracted_key", "")[:20] or "(vazio)"
                    method = ex.get("method", "")
                    conf = ex.get("confidence", "")
                    print(f"      ex: id={ex['invoice_id']} gt={gt}... ext={ext}... method={method} conf={conf}")

        # Method breakdown for correct
        if correct:
            methods = Counter(r.get("method", "") for r in correct)
            print(f"\n  Metodo dos acertos:")
            for m, c in methods.most_common():
                print(f"    {m:20s}: {c:4d} ({c/len(correct)*100:.1f}%)")

    # ===== DISCOVERY (sem GT) =====
    if without_gt:
        print(f"\n{'='*70}")
        print("DESCOBERTA — Imagens sem ground truth")
        print(f"{'='*70}")

        discovered = [r for r in without_gt
                      if r.get("extracted_key", "") and r.get("checksum_valid", "") == "True"]
        not_found = [r for r in without_gt
                     if not r.get("extracted_key", "") or r.get("checksum_valid", "") != "True"]

        print(f"\n  Chave valida encontrada: {len(discovered)}/{len(without_gt)} ({len(discovered)/len(without_gt)*100:.1f}%)")
        print(f"  Nao encontrada:          {len(not_found)}/{len(without_gt)} ({len(not_found)/len(without_gt)*100:.1f}%)")

        # Method breakdown for discovered
        if discovered:
            methods = Counter(r.get("method", "") for r in discovered)
            print(f"\n  Metodo das descobertas:")
            for m, c in methods.most_common():
                print(f"    {m:20s}: {c:4d} ({c/len(discovered)*100:.1f}%)")

        # Categorize not-found
        if not_found:
            categories = Counter()
            for r in not_found:
                cat = categorize_error(r)
                categories[cat] += 1

            print(f"\n  Categorias de falha (descoberta):")
            for cat, count in categories.most_common():
                pct = count / len(without_gt) * 100
                print(f"    {cat:40s}: {count:4d} ({pct:.1f}%)")

    # ===== QUALITY METRICS =====
    print(f"\n{'='*70}")
    print("METRICAS DE QUALIDADE DE IMAGEM")
    print(f"{'='*70}")

    qualities = [float(r.get("image_quality", "0") or "0") for r in results]
    blurs = [float(r.get("blur_score", "0") or "0") for r in results]
    contrasts = [float(r.get("contrast_score", "0") or "0") for r in results]

    if qualities:
        print(f"\n  Image quality:  min={min(qualities):.3f}  avg={sum(qualities)/len(qualities):.3f}  max={max(qualities):.3f}")
        print(f"  Blur score:     min={min(blurs):.3f}  avg={sum(blurs)/len(blurs):.3f}  max={max(blurs):.3f}")
        print(f"  Contrast score: min={min(contrasts):.3f}  avg={sum(contrasts)/len(contrasts):.3f}  max={max(contrasts):.3f}")

        # Distribution
        bins = [(0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]
        print(f"\n  Distribuicao de qualidade:")
        for lo, hi in bins:
            count = sum(1 for q in qualities if lo <= q < hi)
            bar = "#" * (count * 40 // len(qualities))
            print(f"    [{lo:.2f}-{hi:.2f}): {count:4d} ({count/len(qualities)*100:.1f}%) {bar}")

    # ===== TIMING =====
    print(f"\n{'='*70}")
    print("TIMING")
    print(f"{'='*70}")

    times = [int(r.get("processing_time_ms", "0") or "0") for r in results]
    if times:
        qr_times = [int(r.get("processing_time_ms", "0") or "0") for r in results if r.get("method", "") == "qr_code"]
        ocr_times = [int(r.get("processing_time_ms", "0") or "0") for r in results if r.get("method", "") == "ocr"]
        none_times = [int(r.get("processing_time_ms", "0") or "0") for r in results if r.get("method", "") == "none"]

        print(f"\n  Geral:     avg={sum(times)//len(times)}ms  median={sorted(times)[len(times)//2]}ms  max={max(times)}ms")
        if qr_times:
            print(f"  QR code:   avg={sum(qr_times)//len(qr_times)}ms  median={sorted(qr_times)[len(qr_times)//2]}ms  n={len(qr_times)}")
        if ocr_times:
            print(f"  OCR:       avg={sum(ocr_times)//len(ocr_times)}ms  median={sorted(ocr_times)[len(ocr_times)//2]}ms  n={len(ocr_times)}")
        if none_times:
            print(f"  Nenhum:    avg={sum(none_times)//len(none_times)}ms  median={sorted(none_times)[len(none_times)//2]}ms  n={len(none_times)}")

    # ===== REVIEW =====
    print(f"\n{'='*70}")
    print("REVIEW FLAGS")
    print(f"{'='*70}")

    review_needed = [r for r in results if r.get("requires_review", "") == "True"]
    print(f"\n  Requer revisao: {len(review_needed)}/{total} ({len(review_needed)/total*100:.1f}%)")
    if review_needed:
        reasons = Counter(r.get("review_reason", "(sem motivo)") for r in review_needed)
        print(f"\n  Motivos:")
        for reason, count in reasons.most_common(10):
            print(f"    {reason:50s}: {count:4d}")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analise de erros do benchmark OCR")
    parser.add_argument("--input", default="benchmark_results.csv", help="CSV de resultados")
    args = parser.parse_args()

    filepath = os.path.join(project_root, args.input)
    if not os.path.exists(filepath):
        print(f"Arquivo nao encontrado: {filepath}")
        print("Rode primeiro: .venv/bin/python scripts/benchmark.py")
        sys.exit(1)

    results = load_results(filepath)
    analyze(results)
