import io, time
import numpy as np
import soundfile as sf
import pytest
from app import create_app

def wav():
    stream=io.BytesIO();sf.write(stream,np.zeros(1600),16000,format='WAV');stream.seek(0);return stream

@pytest.fixture
def client(cfg):
    app=create_app(cfg);app.testing=True
    with app.test_client() as client: yield client,app.extensions['jobs']
    app.extensions['jobs'].close()

def test_pages_and_errors(client):
    c,jobs=client
    for route in ('/','/about','/analysis','/api/health','/api/models'):assert c.get(route).status_code==200
    assert c.get('/api/jobs/absent').status_code==404
    assert c.post('/api/analyze').status_code==400
    assert c.post('/api/analyze',data={'audio':(wav(),'a.mp3')}).status_code==415
    assert c.post('/api/analyze',data={'audio':(io.BytesIO(b'broken'),'a.wav')}).status_code==400
    assert c.post('/api/analyze',data={'input_language':'xx','audio':(wav(),'a.wav')}).status_code==400
    assert not list((jobs.root/'uploads').iterdir())

def test_real_process_lifecycle(client):
    c,jobs=client
    response=c.post('/api/analyze',data={'audio':(wav(),'../../private.wav'),'input_language':'en','output_language':'fr'})
    assert response.status_code==202;job=response.json['id']
    deadline=time.monotonic()+25
    while time.monotonic()<deadline:
        state=c.get('/api/jobs/'+job).json
        if state['state'] in ('completed','failed'):break
        time.sleep(.1)
    assert state['state']=='completed',state
    result=c.get('/api/results/'+job).json
    assert result['generation']=='factual_fallback'
    assert c.post('/api/caption/'+job,json={'output_language':'xx'}).status_code==400
    assert c.post('/api/caption/'+job,json=[]).status_code==400
    assert c.post('/api/caption/'+job,json={'output_language':'en'}).status_code==202
    deadline=time.monotonic()+10
    while time.monotonic()<deadline and c.get('/api/jobs/'+job).json['state']!='completed':time.sleep(.1)
    assert c.get('/api/results/'+job).json['output_language']=='en'
    assert c.delete('/api/jobs/'+job).status_code==204
    assert c.get('/api/results/'+job).status_code==404
    assert not list((jobs.root/'uploads').iterdir())

def test_queue_capacity(client,tmp_path):
    c,manager=client;manager.config['queue_capacity']=1
    path=tmp_path/'audio.wav';path.write_bytes(wav().read())
    with manager.lock:
        manager.submit(path,'en','en')
        from api.validators import APIError
        with pytest.raises(APIError) as error:manager.submit(path,'en','en')
        assert error.value.status==429


def test_upload_size_limit(client):
    c,manager=client
    c.application.config['MAX_CONTENT_LENGTH']=100
    response=c.post('/api/analyze',data={'audio':(wav(),'large.wav')})
    assert response.status_code==413
    assert 'error' in response.json


def test_audio_larger_than_multipart_chunk_is_accepted(client):
    """A real WAV spanning multiple parser chunks must not hit the form-field cap."""
    c,manager=client
    stream=io.BytesIO()
    sf.write(stream,np.zeros(16000*10,dtype=np.float32),16000,format='WAV')
    assert 64*1024 < stream.tell() < manager.config['max_upload_mb']*1024*1024
    stream.seek(0)
    response=c.post('/api/analyze',data={'input_language':'fr','output_language':'en','audio':(stream,'ten-seconds.wav')})
    assert response.status_code==202,response.json


def test_oversized_text_field_is_rejected(client):
    c,manager=client
    response=c.post('/api/analyze',data={'input_language':'x'*(1024*1024),'audio':(wav(),'small.wav')})
    assert response.status_code==413
    assert 'error' in response.json
    assert not list((manager.root/'uploads').iterdir())


def test_audio_chunk_ending_in_cr_is_accepted(client):
    """Valid PCM can end a parser chunk in CR, leaving multipart lookbehind bytes."""
    from werkzeug.test import EnvironBuilder
    c,manager=client
    stream=io.BytesIO()
    sf.write(stream,np.zeros(16000*10,dtype=np.float32),16000,format='WAV')
    stream.seek(0)
    builder=EnvironBuilder(method='POST',data={'audio':(stream,'boundary.wav'),'input_language':'en','output_language':'en'})
    environ=builder.get_environ()
    payload=bytearray(environ['wsgi.input'].read())
    payload[65535]=13  # Modify one PCM byte, not a header or multipart delimiter.
    response=c.post('/api/analyze',data=bytes(payload),content_type=environ['CONTENT_TYPE'])
    builder.close()
    assert response.status_code==202,response.json
