import uuid
from pathlib import Path
from flask import Blueprint, current_app, jsonify, render_template, request
from .validators import APIError, language, validate_audio
bp = Blueprint('web',__name__)
def manager(): return current_app.extensions['jobs']
@bp.get('/')
def index(): return render_template('index.html',max_duration=manager().config['max_duration'],max_upload_mb=manager().config['max_upload_mb'])
@bp.get('/about')
def about(): return render_template('about.html')
@bp.get('/analysis')
def analysis(): return render_template('analysis.html',max_duration=manager().config['max_duration'],max_upload_mb=manager().config['max_upload_mb'])
@bp.post('/api/analyze')
def analyze():
    input_language = language(request.form.get('input_language','auto'), allow_auto=True)
    output_language = language(request.form.get('output_language','fr'))
    upload = request.files.get('audio')
    if not upload or not upload.filename: raise APIError('An audio file is required')
    path = manager().root/'uploads'/uuid.uuid4().hex
    try:
        upload.save(path)
        validate_audio(path,upload.filename,manager().config['max_duration'])
        job = manager().submit(path,input_language,output_language)
    except Exception:
        path.unlink(missing_ok=True); raise
    return jsonify(id=job,state='pending'),202
@bp.get('/api/jobs/<job>')
def status(job): return jsonify(manager().status(job))
@bp.get('/api/results/<job>')
def result(job):
    item = manager().get(job)
    if item['state']!='completed': raise APIError('Result is not available',409)
    return jsonify(item['result'])
@bp.post('/api/caption/<job>')
def caption(job):
    data = request.get_json(silent=True)
    if not isinstance(data,dict): raise APIError('Expected a JSON object')
    manager().caption(job,language(data.get('output_language')))
    return jsonify(id=job,state='pending'),202
@bp.delete('/api/jobs/<job>')
def delete(job):
    manager().delete(job); return '',204
@bp.get('/api/models')
def models():
    with manager().lock: return jsonify(manager().models)
@bp.get('/api/health')
def health():
    alive=manager().engine.process.is_alive()
    return jsonify(status='ok' if alive else 'unavailable',worker_alive=alive),200 if alive else 503
