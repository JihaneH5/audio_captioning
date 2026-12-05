"""Hand-calculable software fixtures; never exported as experimental results."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze import distance, rouge, bootstrap, detect
import numpy as np


def test_word_error_and_lcs():
    assert distance('the dog barks'.split(), 'the cat barks loudly'.split()) == 2
    assert distance([], ['hello']) == 1
    assert rouge(['a', 'b', 'c'], ['a', 'c']) == .8
    assert rouge([], ['a']) == 0


def test_bootstrap_reproducible_and_missing():
    assert bootstrap([1, 1, 1]) == (1, 1)
    assert bootstrap([1, 2, 3]) == bootstrap([1, 2, 3])
    assert all(np.isnan(x) for x in bootstrap([1, np.nan]))
    lo, hi = bootstrap([-1, 0, 1])
    assert lo <= 0 <= hi


def test_sound_matching_boundaries():
    assert detect('a dog barking in rain') == {'dog', 'rain'}
    assert detect('training the underdog') == set()
    assert detect('clock_tick and sea_waves') == {'clock_tick', 'sea_waves'}
