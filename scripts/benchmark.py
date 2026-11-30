"""
Benchmark: mede a acuracia do pipeline OCR contra o dataset real.

Uso:
    .venv/bin/python scripts/benchmark.py [--limit N] [--output FILE]

Para cada imagem em csv/chunk_*/notas/:
  1. Carrega imagem
  2. Roda HybridExtractor.process()
  3. Compara resultado com access_key_44 do CSV (ground truth)
  4. Salva resultado detalhado em CSV
"""

import argparse
import csv
import glob
import os
import random
import signal
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


class _ImageTimeout(BaseException):
    """Raised by SIGALRM handler when a single image exceeds the per-image cap."""
    pass


def _alarm_handler(signum, frame):
    raise _ImageTimeout()

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.hybrid_extractor import HybridExtractor  # noqa: E402
from src.core.qr_reader import check_pyzbar_available  # noqa: E402


def create_ocr_function(lang: str = "por"):
    """Create the OCR function expected by HybridExtractor (image, psm) -> str."""
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        missing = set(lang.split("+")) - set(pytesseract.get_languages(config=""))
        if missing:
            raise RuntimeError(f"Missing Tesseract languages: {sorted(missing)}")

        def ocr_fn(image: np.ndarray, psm: int) -> str:
            config = f"--psm {psm} --oem 3"
            return pytesseract.image_to_string(image, lang=lang, config=config)

        return ocr_fn, True
    except Exception as e:
        print(f"[WARN] Tesseract nao disponivel: {e}")
        raise RuntimeError("Cannot run a comparable OCR benchmark") from e


def load_ground_truth(csv_dir: str) -> dict[str, dict]:
    """Load all invoice data from CSV files. Returns {invoice_id: row_dict}."""
    ground_truth = {}
    csv_files = sorted(glob.glob(os.path.join(csv_dir, "chunk_*/invoices_*.csv")))

    for csv_file in csv_files:
        with open(csv_file, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                invoice_id = row.get("invoice_id", "")
                if not invoice_id:
                    continue
                access_key = row.get("access_key_44", "")
                has_gt = bool(access_key and len(access_key) == 44 and access_key.isdigit())
                ground_truth[invoice_id] = {
                    "access_key_44": access_key if has_gt else "",
                    "has_ground_truth": has_gt,
                    "invoice_status": row.get("invoice_status", ""),
                    "establishment_name": row.get("establishment_name", ""),
                    "establishment_doc": row.get("establishment_doc", ""),
                }

    return ground_truth


def find_images(csv_dir: str) -> list[tuple[str, str]]:
    """Find all images and their invoice_ids. Returns [(path, invoice_id)]."""
    images = []
    for img_path in sorted(glob.glob(os.path.join(csv_dir, "chunk_*/notas/*.jpg"))):
        invoice_id = os.path.splitext(os.path.basename(img_path))[0]
        images.append((img_path, invoice_id))
    return images


def _save_private_csv(path: Path, rows: list[dict]) -> None:
    """Write with restrictive permissions from creation, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=".invoice-ocr-", suffix=".partial", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run_benchmark(csv_dir: str, limit: int = 0, output_file: str = "benchmark_results.csv",
                  cnpj_validation: bool = False, tesseract_lang: str = "por",
                  sample: int = 0, seed: int | None = None,
                  invoice_ids_file: str | None = None,
                  per_image_timeout: int = 600,
                  cross_engine_threshold: float | None = None,
                  use_qr: bool = True,
                  use_paddle: bool = False):
    print("=" * 70)
    print("BENCHMARK: Invoice OCR Pipeline")
    print("=" * 70)

    # Setup
    ocr_fn, tesseract_available = create_ocr_function(lang=tesseract_lang)
    pyzbar_available = check_pyzbar_available()

    print(f"  Tesseract: {'OK' if tesseract_available else 'INDISPONIVEL'} (lang={tesseract_lang})")
    print(f"  pyzbar:    {'OK' if pyzbar_available else 'INDISPONIVEL'}")
    print(f"  QR:        {'ON' if use_qr else 'OFF'}")
    print(f"  Paddle:    {'ON' if use_paddle else 'OFF'}")
    print(f"  CNPJ val:  {'ON' if cnpj_validation else 'OFF'}")
    if cross_engine_threshold is not None:
        print(f"  X-engine:  ON gate T={cross_engine_threshold} (B8)")
    else:
        print("  X-engine:  OFF (B8)")

    extractor = HybridExtractor(
        ocr_function=ocr_fn,
        use_qr=use_qr,
        use_paddle=use_paddle,
        validate_with_ocr=False,
        cross_engine_threshold=cross_engine_threshold,
    )

    # Benchmark never sends invoice images to cloud services.
    os.environ["ALLOW_CLOUD_VISION"] = "false"
    from src.config import get_settings
    get_settings.cache_clear()

    output_path = Path(os.path.join(project_root, output_file)).resolve()
    partial_path = output_path.with_name(output_path.name + ".partial")

    # Load data
    print("\nCarregando ground truth...")
    ground_truth = load_ground_truth(csv_dir)
    print(f"  {len(ground_truth)} registros com chave de acesso valida")

    print("Buscando imagens...")
    images = find_images(csv_dir)
    print(f"  {len(images)} imagens encontradas")

    if invoice_ids_file:
        with open(invoice_ids_file, encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
        images = [(p, iid) for p, iid in images if iid in wanted]
        print(f"  Filtrado por {invoice_ids_file}: {len(images)}/{len(wanted)} imagens encontradas")
    elif sample > 0:
        rng = random.Random(seed)
        if sample < len(images):
            images = rng.sample(images, sample)
            images.sort()
        print(f"  Sample aleatório: {len(images)} imagens (seed={seed})")
    elif limit > 0:
        images = images[:limit]
        print(f"  Limitado a {limit} imagens (primeiras em ordem)")

    # Match images with CSV data
    all_matched = [(path, iid) for path, iid in images if iid in ground_truth]
    with_gt = [(path, iid) for path, iid in all_matched if ground_truth[iid]["has_ground_truth"]]
    without_gt = [(path, iid) for path, iid in all_matched if not ground_truth[iid]["has_ground_truth"]]
    not_in_csv = [(path, iid) for path, iid in images if iid not in ground_truth]

    print(f"  {len(with_gt)} imagens COM ground truth (benchmark)")
    print(f"  {len(without_gt)} imagens SEM chave (descoberta)")
    if not_in_csv:
        print(f"  {len(not_in_csv)} imagens fora do CSV (ignoradas)")

    # Process all images that are in CSV
    matched = all_matched
    print(f"\nProcessando {len(matched)} imagens...\n")

    # Run benchmark
    results = []
    stats = {
        "total": 0,
        "match": 0,
        "mismatch": 0,
        "no_key": 0,
        "error": 0,
        "by_method": {},
        "times": [],
        "qr_success": 0,
        "ocr_success": 0,
        "review_needed": 0,
    }

    start_total = time.time()

    for i, (img_path, invoice_id) in enumerate(matched):
        gt = ground_truth[invoice_id]
        gt_key = gt["access_key_44"]
        stats["total"] += 1

        # Progress
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - start_total
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = (len(matched) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(matched)}] {rate:.1f} img/s, ~{remaining:.0f}s restantes")

        # Process — wrap with SIGALRM to cap per-image runtime.
        # B6 full 1137 (bd9o63g0t) hung at #1001 with 100% CPU after 6h
        # (cumulative memory/state in paddle's server_det path). Per-image
        # cap turns any future hang into a logged error + continue.
        error_msg = None
        image_start = time.monotonic()
        try:
            image = cv2.imread(img_path)
            if image is None:
                error_msg = "cv2.imread retornou None"
                result = None
            else:
                expected_cnpj = gt.get("establishment_doc", "") if cnpj_validation else None
                previous_handler = signal.signal(signal.SIGALRM, _alarm_handler)
                signal.alarm(per_image_timeout)
                try:
                    result = extractor.process(image, expected_cnpj=expected_cnpj)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous_handler)
        except _ImageTimeout:
            error_msg = f"per-image timeout {per_image_timeout}s"
            result = None
            print(f"\n[TIMEOUT] {invoice_id} excedeu {per_image_timeout}s — pulando")
        except Exception as e:
            error_msg = type(e).__name__
            result = None

        # Evaluate
        has_gt = gt.get("has_ground_truth", False)

        if result is None:
            stats["error"] += 1
            row = {
                "invoice_id": invoice_id,
                "has_ground_truth": has_gt,
                "ground_truth": gt_key,
                "extracted_key": "",
                "match": False,
                "method": "error",
                "confidence": 0.0,
                "processing_time_ms": int((time.monotonic() - image_start) * 1000),
                "qr_attempted": False,
                "qr_success": False,
                "ocr_attempted": False,
                "ocr_success": False,
                "checksum_valid": False,
                "requires_review": True,
                "review_reason": error_msg,
                "image_quality": 0.0,
                "blur_score": 0.0,
                "contrast_score": 0.0,
                "status": gt["invoice_status"],
                "error": error_msg,
                "paddle_attempted": False,
                "paddle_success": False,
                "paddle_error": "",
                "success": False,
            }
        else:
            extracted = result.access_key or ""
            is_match = (extracted == gt_key) if has_gt else False
            method = result.method.value

            if has_gt:
                if is_match:
                    stats["match"] += 1
                elif extracted:
                    stats["mismatch"] += 1
                else:
                    stats["no_key"] += 1
            else:
                # No ground truth — track discovery
                if extracted and result.checksum_valid:
                    stats["discovered"] = stats.get("discovered", 0) + 1
                else:
                    stats["not_discovered"] = stats.get("not_discovered", 0) + 1

            stats["by_method"][method] = stats["by_method"].get(method, 0) + 1
            stats["times"].append(result.processing_time_ms)

            if result.qr_success:
                stats["qr_success"] += 1
            if result.ocr_success:
                stats["ocr_success"] += 1
            if result.requires_review:
                stats["review_needed"] += 1

            row = {
                "invoice_id": invoice_id,
                "has_ground_truth": has_gt,
                "ground_truth": gt_key,
                "extracted_key": extracted,
                "match": is_match,
                "method": method,
                "confidence": round(result.confidence, 4),
                "processing_time_ms": result.processing_time_ms,
                "qr_attempted": result.qr_attempted,
                "qr_success": result.qr_success,
                "ocr_attempted": result.ocr_attempted,
                "ocr_success": result.ocr_success,
                "checksum_valid": result.checksum_valid,
                "requires_review": result.requires_review,
                "review_reason": result.review_reason or "",
                "image_quality": round(result.image_quality, 4),
                "blur_score": round(result.blur_score, 4),
                "contrast_score": round(result.contrast_score, 4),
                "status": gt["invoice_status"],
                "paddle_attempted": result.paddle_attempted,
                "paddle_success": result.paddle_success,
                "paddle_error": result.paddle_error or "",
                "success": result.success,
                "error": "",
            }

        results.append(row)

        # Chunked save: flush partial CSV every 50 imgs to the requested private path, so that a
        # process hang/kill mid-loop preserves work-in-progress (B6 full 1137
        # ran 6h, hung at #1001, lost everything because the original code
        # only wrote at end of loop).
        if len(results) % 50 == 0:
            _save_private_csv(partial_path, results)

    total_time = time.time() - start_total

    # Persist results exclusively to the requested path.
    saved_paths: list[str] = []

    if results:
        _save_private_csv(output_path, results)
        partial_path.unlink(missing_ok=True)
        saved_paths.append(str(output_path))


    # Print summary
    total = stats["total"]
    if total == 0:
        print("\nNenhuma imagem processada.")
        return

    # Count images with ground truth
    gt_total = sum(1 for r in results if r["has_ground_truth"])
    no_gt_total = total - gt_total

    print("\n" + "=" * 70)
    print("RESULTADOS")
    print("=" * 70)

    print(f"\n  Total processadas:    {total}")
    print(f"  Erro processamento:   {stats['error']} ({stats['error']/total*100:.1f}%)")

    if gt_total > 0:
        def pct(n: int) -> str:
            return f"{n} ({n/gt_total*100:.1f}%)"
        print(f"\n  --- BENCHMARK (com ground truth: {gt_total} imagens) ---")
        print(f"  Acerto (match):       {pct(stats['match'])}")
        print(f"  Chave errada:         {pct(stats['mismatch'])}")
        print(f"  Nenhuma chave:        {pct(stats['no_key'])}")

    if no_gt_total > 0:
        discovered = stats.get("discovered", 0)
        not_discovered = stats.get("not_discovered", 0)
        print(f"\n  --- DESCOBERTA (sem ground truth: {no_gt_total} imagens) ---")
        print(f"  Chave encontrada (valida): {discovered} ({discovered/no_gt_total*100:.1f}%)")
        print(f"  Nao encontrada:            {not_discovered} ({not_discovered/no_gt_total*100:.1f}%)")

    print("\n  --- GERAL ---")
    print(f"  QR code sucesso:      {stats['qr_success']} ({stats['qr_success']/total*100:.1f}%)")
    print(f"  OCR sucesso:          {stats['ocr_success']} ({stats['ocr_success']/total*100:.1f}%)")
    print(f"  Requer revisao:       {stats['review_needed']} ({stats['review_needed']/total*100:.1f}%)")

    print("\n  Metodo de extracao:")
    for method, count in sorted(stats["by_method"].items(), key=lambda x: -x[1]):
        print(f"    {method:20s}: {count:4d} ({count/total*100:.1f}%)")

    if stats["times"]:
        times = stats["times"]
        print(f"\n  Tempo medio:          {sum(times)/len(times):.0f} ms")
        print(f"  Tempo mediano:        {sorted(times)[len(times)//2]:.0f} ms")
        print(f"  Tempo max:            {max(times):.0f} ms")
        print(f"  Tempo min:            {min(times):.0f} ms")

    print(f"\n  Tempo total:          {total_time:.1f}s ({total/total_time:.1f} img/s)")
    if saved_paths:
        for p in saved_paths:
            print(f"  Resultados salvos:    {p}")
    else:
        print("  [WARN] Nenhum CSV foi gravado.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark do pipeline OCR")
    parser.add_argument("--limit", type=int, default=0, help="Limitar a N imagens (0=todas)")
    parser.add_argument("--output", default="benchmark_results.csv", help="Arquivo de saida")
    parser.add_argument("--csv-dir", default="examples/synthetic-invoices", help="Diretorio com os chunks")
    parser.add_argument("--no-cnpj-validation", dest="cnpj_validation",
                        action="store_false",
                        help="Desativar CNPJ-cross validation (default: ON)")
    parser.set_defaults(cnpj_validation=True)
    parser.add_argument("--tesseract-lang", default="por",
                        help="Tesseract lang (e.g. 'por', 'nfe', 'por+nfe')")
    parser.add_argument("--sample", type=int, default=0,
                        help="Random seeded sample size (overrides --limit; reproducible via --seed)")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for --sample")
    parser.add_argument("--invoice-ids", default=None,
                        help="File with invoice_ids (one per line) to restrict benchmark to")
    parser.add_argument("--per-image-timeout", type=int, default=600,
                        help="Best-effort SIGALRM (native inference may exceed this; default 600s)")
    parser.add_argument("--cross-engine-threshold", type=float, default=None,
                        help="B8: run Paddle for cross-validation when "
                             "Tesseract emits Mod-11-valid key with "
                             "confidence <= T. Pass 0.75 to enable gated "
                             "override (matches all 14 hits, +0.8s/img). "
                             "Pass 1.0 for always-on (matches A baseline).")
    parser.add_argument("--ocr-only", action="store_true",help="Disable QR decoding to evaluate OCR models independently")
    parser.add_argument("--paddle", action="store_true", help="Enable local PaddleOCR fallback",
)
    args = parser.parse_args()

    run_benchmark(
        csv_dir=os.path.join(project_root, args.csv_dir),
        limit=args.limit,
        output_file=args.output,
        cnpj_validation=args.cnpj_validation,
        tesseract_lang=args.tesseract_lang,
        sample=args.sample,
        seed=args.seed,
        invoice_ids_file=args.invoice_ids,
        per_image_timeout=args.per_image_timeout,
        cross_engine_threshold=args.cross_engine_threshold,
        use_qr=not args.ocr_only,
        use_paddle=args.paddle,
    )
