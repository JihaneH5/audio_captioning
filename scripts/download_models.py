"""Print explicit model acquisition steps; never download private team checkpoints."""
if __name__=='__main__':
    print('Install Ollama separately, then run: ollama pull qwen2.5:3b')
    print('Request BEATs/WavLM/Wav2Vec2 exports and their SHA-256 manifests from the model contributor.')
    print('See docs/integration_guide.md; no weights are bundled or silently downloaded.')
