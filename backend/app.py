from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

try:
    from backend.analyzer import analyze_image
except ImportError:
    from analyzer import analyze_image


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

app = FastAPI(title="RGB Personality Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.middleware("http")
async def disable_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path

    if path == "/" or path.startswith("/static/") or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

    return response


@app.get("/", include_in_schema=False)
def root():
    index_path = FRONTEND_DIR / "index.html"

    if index_path.exists():
        return FileResponse(
            index_path,
            media_type="text/html",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    return {
        "message": "RGB Personality Analyzer API is running",
        "health": "/api/health",
        "analyze": "/api/analyze",
        "analyze_zip": "/api/analyze-zip",
        "frontend_dir": str(FRONTEND_DIR),
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        result = analyze_image(image)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": f"Failed to analyze image: {str(e)}"},
        )




TEST_RESULT_COLUMNS = ["O_test", "C_test", "E_test", "A_test", "N_test"]

_TEST_COLUMN_ALIASES = {
    "photo_name": {
        "photo_name", "filename", "file_name", "image_name", "image", "photo", "name",
        "фото", "название", "название_фото", "имя", "файл", "имя_файла",
    },
    "O_test": {"o", "o_test", "openness", "openess", "открытость", "о"},
    "C_test": {"c", "c_test", "conscientiousness", "добросовестность", "с"},
    "E_test": {"e", "e_test", "extraversion", "экстраверсия", "е"},
    "A_test": {"a", "a_test", "agreeableness", "доброжелательность", "а"},
    "N_test": {"n", "n_test", "neuroticism", "нейротизм", "н"},
}


def _normalize_header(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def _canonical_test_column(header):
    normalized = _normalize_header(header)

    for canonical, aliases in _TEST_COLUMN_ALIASES.items():
        if normalized in aliases:
            return canonical

    return None


def _parse_float(value):
    if value is None:
        return None

    text = str(value).strip().replace("%", "").replace(",", ".")

    if text == "":
        return None

    try:
        return float(text)
    except ValueError:
        return None


def _photo_key(value):
    return Path(str(value).strip()).stem.casefold()


def _decode_csv_bytes(content):
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    return content.decode("utf-8", errors="ignore")


def _read_tests_from_zip(archive):
    tests = {}

    csv_names = [
        name for name in archive.namelist()
        if not name.endswith("/")
        and "__MACOSX" not in Path(name).parts
        and Path(name).suffix.lower() == ".csv"
    ]

    if not csv_names:
        return tests

    csv_name = sorted(csv_names)[0]
    text = _decode_csv_bytes(archive.read(csv_name))
    lines = [line for line in text.replace("\r", "").split("\n") if line.strip()]

    if not lines:
        return tests

    if lines[0].strip().lower().startswith("sep="):
        delimiter = lines[0].strip().split("=", 1)[1][:1] or ";"
        lines = lines[1:]
    else:
        first_line = lines[0]
        delimiter = ";" if first_line.count(";") >= first_line.count(",") else ","

    if not lines:
        return tests

    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)

    if not reader.fieldnames:
        return tests

    field_map = {}
    fallback_photo_field = reader.fieldnames[0]

    for field in reader.fieldnames:
        canonical = _canonical_test_column(field)
        if canonical:
            field_map[field] = canonical

    photo_field = next((field for field, canonical in field_map.items() if canonical == "photo_name"), fallback_photo_field)

    for source_row in reader:
        key = _photo_key(source_row.get(photo_field, ""))

        if not key:
            continue

        parsed = {}

        for source_field, canonical in field_map.items():
            if canonical == "photo_name":
                continue

            value = _parse_float(source_row.get(source_field))

            if value is not None:
                parsed[canonical] = value

        if parsed:
            tests[key] = parsed

    return tests


def _csv_number(value):
    if value == "" or value is None:
        return ""
    try:
        return f"{float(value):.1f}".replace(".", ",")
    except Exception:
        return str(value)


@app.post("/api/analyze-zip")
async def analyze_zip(file: UploadFile = File(...)):
    try:
        content = await file.read()
        rows = []

        fieldnames = [
            "photo_name",
            "mean_r",
            "mean_g",
            "mean_b",
            "std_r",
            "std_g",
            "std_b",
            "brightness",
            "contrast",
            "saturation",
            "dark_pixel_ratio",
            "bright_pixel_ratio",
            "dominant_channel",
            "O_model",
            "C_model",
            "E_model",
            "A_model",
            "N_model",
            "O_test",
            "C_test",
            "E_test",
            "A_test",
            "N_test",
        ]

        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            tests_by_photo = _read_tests_from_zip(archive)

            for name in sorted(archive.namelist()):
                path = Path(name)

                if name.endswith("/") or "__MACOSX" in path.parts:
                    continue

                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                row = {field: "" for field in fieldnames}
                row["photo_name"] = path.stem

                try:
                    with archive.open(name) as image_file:
                        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
                        result = analyze_image(image)
                        stats = result["rgb_statistics"]
                        scores = result["personality_scores"]
                        test_values = tests_by_photo.get(_photo_key(path.name), {})

                        row = {
                            "photo_name": path.stem,
                            "mean_r": _csv_number(stats["mean_r"]),
                            "mean_g": _csv_number(stats["mean_g"]),
                            "mean_b": _csv_number(stats["mean_b"]),
                            "std_r": _csv_number(stats["std_r"]),
                            "std_g": _csv_number(stats["std_g"]),
                            "std_b": _csv_number(stats["std_b"]),
                            "brightness": _csv_number(stats["brightness"]),
                            "contrast": _csv_number(stats["contrast"]),
                            "saturation": _csv_number(stats["saturation"]),
                            "dark_pixel_ratio": _csv_number(stats["dark_pixel_ratio"]),
                            "bright_pixel_ratio": _csv_number(stats["bright_pixel_ratio"]),
                            "dominant_channel": stats["dominant_channel"],
                            "O_model": _csv_number(scores["openness"]),
                            "C_model": _csv_number(scores["conscientiousness"]),
                            "E_model": _csv_number(scores["extraversion"]),
                            "A_model": _csv_number(scores["agreeableness"]),
                            "N_model": _csv_number(scores["neuroticism"]),
                            "O_test": _csv_number(test_values.get("O_test")),
                            "C_test": _csv_number(test_values.get("C_test")),
                            "E_test": _csv_number(test_values.get("E_test")),
                            "A_test": _csv_number(test_values.get("A_test")),
                            "N_test": _csv_number(test_values.get("N_test")),
                        }
                except Exception:
                    pass

                rows.append(row)

        output = io.StringIO()
        output.write("sep=;\n")
        writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

        response = StreamingResponse(
            io.BytesIO(output.getvalue().encode("utf-8-sig")),
            media_type="text/csv; charset=utf-8",
        )
        response.headers["Content-Disposition"] = 'attachment; filename="personality_scores.csv"'
        return response

    except zipfile.BadZipFile:
        return JSONResponse(status_code=400, content={"error": "Файл не является корректным ZIP-архивом."})
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Ошибка анализа ZIP-архива: {str(e)}"})


@app.get("/__debug/static", include_in_schema=False)
def debug_static():
    files = {}
    for name in ["index.html", "styles.css", "app.js"]:
        path = FRONTEND_DIR / name
        files[name] = {
            "exists": path.exists(),
            "path": str(path),
            "first_160_chars": path.read_text(encoding="utf-8", errors="ignore")[:160] if path.exists() else None,
        }

    return {"selected_frontend_dir": str(FRONTEND_DIR), "files": files}
