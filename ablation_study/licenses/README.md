# Attribution and redistribution

The selected audio is public, licensed source material. See each `components` entry in `../manifest.json` for the exact source ID, URL, original SHA-256, author attribution and license.

- LibriSpeech test-clean: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Source: https://www.openslr.org/12 . Corpus creators: Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. Retain the included original LICENSE, README and speaker metadata. Aligned book transcripts are source annotations, not predictions.
- ESC-10 subset: CC BY 3.0, https://creativecommons.org/licenses/by/3.0/ . Corpus creator: Karol J. Piczak. The included upstream LICENSE gives per-clip Freesound authors and original licenses. Only entries marked CC0 or CC-BY were selected. No noncommercial-licensed source was selected. The full upstream LICENSE also lists unselected clips; their inclusion in that text does not mean their audio is redistributed here.
- FSD50K ground-truth source IDs are used locally for exclusion screening. The downloaded metadata archive is not included. Source: https://zenodo.org/records/4060432 . Its SHA-256 and exclusion count are recorded in dataset_provenance.json.

Changes to source audio: resampling to mono 16 kHz, PCM16 encoding, deterministic source selection, tiling/truncation and RMS-controlled mixing where specified, and common peak gain. Component attribution and licenses continue to apply to mixtures. No claim of endorsement by source authors is made. Do not remove individual component attribution when redistributing recordings.

Reconstruction code and annotations distinguish original dataset labels from constructed reference captions. Mixture perceptual audibility and constructed captions still require human verification.
