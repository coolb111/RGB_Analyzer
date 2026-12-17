"""FastAPI entry point for the RGB Analyzer frontend and current API."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .service import router

PROJECT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_DIR / 'frontend' / 'dist'

app = FastAPI(title='RGB Avatar Analyzer')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
if (FRONTEND_DIR / 'assets').is_dir():
    app.mount('/assets', StaticFiles(directory=FRONTEND_DIR / 'assets'), name='assets')


@app.middleware('http')
async def disable_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == '/':
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.get('/', include_in_schema=False)
def root():
    index_path = FRONTEND_DIR / 'index.html'
    if index_path.exists():
        return FileResponse(index_path, media_type='text/html')
    return {'message': 'Соберите интерфейс командой npm run build в frontend.', 'health': '/api/health'}


@app.get('/favicon.ico', include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get('/api/health')
def health_check():
    return {'status': 'ok'}


app.include_router(router)
