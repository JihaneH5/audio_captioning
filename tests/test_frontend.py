"""Template wiring and backend limits; no model predictions are fabricated."""
from html.parser import HTMLParser
from pathlib import Path
import re
from flask import Flask,render_template

ROOT=Path(__file__).resolve().parents[1]
class IDs(HTMLParser):
    def __init__(self):super().__init__();self.ids=[]
    def handle_starttag(self,tag,attrs):
        self.ids.extend(v for k,v in attrs if k=='id')

def test_frontend_control_contract():
    app=Flask(__name__,template_folder=str(ROOT/'templates'))
    with app.test_request_context('/'):
        page=render_template('index.html',max_duration=90,max_upload_mb=12)
    parser=IDs();parser.feed(page)
    assert len(parser.ids)==len(set(parser.ids))
    script=(ROOT/'static/js/app.js').read_text(encoding='utf-8')
    for element in re.findall(r"\$\('([^']+)'\)",script):assert element in parser.ids
    assert 'Up to 90 seconds' in page and '12 MB' in page
    assert '"maxDuration": 90' in page
    assert '_runtime/' not in page and '<sc-if' not in page and '<sc-for' not in page
    assert 'CLAPCap' not in page and 'emotion2vec' not in page and 'YAMNet' not in page
    assert 'audio-recorder.js' in page


def test_test_interface_is_english_only():
    template=(ROOT/'templates/index.html').read_text(encoding='utf-8')
    script=(ROOT/'static/js/app.js').read_text(encoding='utf-8')
    assert 'id="input-language"' not in template
    assert 'id="output-language"' not in template
    assert 'FR / EN' not in template
    assert "data.append('input_language','auto')" in script
    assert "data.append('output_language','en')" in script
    assert "output_language:'en'" in script


def test_unified_caption_keeps_model_sections():
    template=(ROOT/'templates/index.html').read_text(encoding='utf-8')
    assert 'id="advanced-analysis"' not in template
    assert template.index('id="caption"') < template.index('id="transcript"')
    for section in ('transcript', 'context', 'tone', 'emotion', 'voice', 'sound-list', 'timeline'):
        assert 'id="'+section+'"' in template
