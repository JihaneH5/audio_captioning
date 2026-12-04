import atexit, os
from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from config import ROOT, load_config
from api.routes import bp
from api.jobs import JobManager
from api.validators import APIError

def create_app(config=None, manager_factory=JobManager):
    cfg = config or load_config()
    app = Flask(__name__,template_folder=str(ROOT/'templates'),static_folder=str(ROOT/'static'))
    # Allow multipart lookbehind beyond a 64 KiB read chunk; files still stream.
    app.config.update(MAX_CONTENT_LENGTH=cfg['max_upload_mb']*1024*1024,MAX_FORM_MEMORY_SIZE=512*1024)
    app.extensions['jobs']=manager_factory(cfg)
    atexit.register(app.extensions['jobs'].close)
    app.register_blueprint(bp)
    @app.errorhandler(APIError)
    def api_error(error): return jsonify(error={'message':error.message}),error.status
    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(error):
        return jsonify(error={'message':f"Upload exceeds the allowed request limits ({cfg['max_upload_mb']} MB maximum). Choose a smaller WAV/FLAC file and try again."}),413
    @app.errorhandler(HTTPException)
    def http_error(error): return jsonify(error={'message':error.description}),error.code
    @app.errorhandler(Exception)
    def internal_error(error):
        app.logger.error('Request failed: %s', type(error).__name__)
        return jsonify(error={'message':'Internal request failure'}),500
    @app.after_request
    def private(response):
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        return response
    return app

if __name__=='__main__':
    from waitress import serve
    serve(create_app(),host=os.getenv('CAPTION_HOST','127.0.0.1'),port=int(os.getenv('CAPTION_PORT','5000')),threads=4,channel_timeout=120)
