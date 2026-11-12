# Copyright (c) 2026 The pymovements Project Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Validate the GAN sample generator against the sampling code of SP-EyeGAN.

These tests download ``sp_eyegan/model/eventGAN.py`` at the commit of the published weights (see
``REFERENCE``) and run it side by side with the generator, which downloads those weights. The
download is pinned to a git commit and verified against an MD5 checksum, and a failed download
fails the tests instead of skipping them.

The original ``eventGAN.load_model`` calls ``load_weights``, which cannot read the checkpoints on
Keras 3, so it is the one method replaced: it copies the weights of the generator's networks.
Everything else runs unmodified. The networks are compared exactly on the same latent vectors.
Both implementations draw their own random numbers, so a scanpath is compared by what it must
guarantee, not sample by sample: each event gets its duration in samples, and each saccade ends
within the amplitude tolerance of the next fixation's location.
"""
import importlib.util

import numpy as np
import polars as pl
import pytest

import pymovements as pm
from pymovements import WebSource
from pymovements.synthetic import GANSampleGenerator

# The generator redefines the required sampling_rate field of its base class with a default,
# which pylint does not see, so it asks for the argument in every constructor call.
# pylint: disable=no-value-for-parameter

tensorflow = pytest.importorskip('tensorflow')

pytestmark = [
    pytest.mark.network,
    pytest.mark.filterwarnings(
        'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
    ),
]

REFERENCE = WebSource(
    url=(
        'https://raw.githubusercontent.com/aeye-lab/sp-eyegan/'
        'd33ce0c1264a86a7dfd8eb641c85cd6fdbabd21b/sp_eyegan/model/eventGAN.py'
    ),
    filename='sp_eyegan_event_gan.py',
    md5='a4e1e5aef7cec9aaf9b2812ebd930f2d',
)

#: The configuration of the published networks, the defaults of ``train_event_model.py``. The
#: discriminator is built by the original code but not used for sampling.
MODEL_CONFIGS = {
    network: {
        'gen_kernel_sizes': [window, 8, 4, 2],
        'gen_filter_sizes': [16, 8, 4, 2],
        'dis_kernel_sizes': [8, 16, 32],
        'dis_fiter_sizes': [32, 64, 128],
        'dis_dropout': 0.3,
        'window_size': window,
        'channels': 2,
        'batch_size': 256,
        'random_size': 32,
        'relu_in_last': False,
    }
    for network, window in (('fixation', 100), ('saccade', 30))
}

#: The paths name the networks the replaced ``load_model`` copies. The durations are taken from
#: the events, so the distributions they would be drawn from stay unset.
GAN_CONFIG = {
    'random_size': 32,
    'channels': 2,
    'mean_sacc_len': None,
    'std_sacc_len': None,
    'mean_fix_len': None,
    'std_fix_len': None,
    'fixation_path': 'fixation',
    'saccade_path': 'saccade',
}

#: Three fixations of 200 ms with saccades of 40 and 30 ms between them, in ms and degrees.
FIXATION_DURATIONS = [200, 200, 200]
SACCADE_DURATIONS = [40, 30]
LOCATIONS = [[0.0, 0.0], [5.0, 3.0], [-1.0, 2.0]]


def _import_module_from_file(module_name, filepath):
    """Import a downloaded reference implementation as a module."""
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name='generator', scope='session')
def fixture_generator(tmp_path_factory):
    """Return a generator whose networks hold the published weights.

    The networks are loaded on the first run, which downloads the weights into the cache of a
    temporary home.
    """
    home = tmp_path_factory.mktemp('home')
    generator = GANSampleGenerator()
    with pytest.MonkeyPatch.context() as monkeypatch:
        for variable in ('HOME', 'USERPROFILE'):
            monkeypatch.setenv(variable, str(home))
        generator.generate(events=_scanpath_events(), seed=0)
    return generator


@pytest.fixture(name='reference', scope='session')
def fixture_reference(tmp_path_factory, generator):
    """Return the original ``dataGenerator`` with the weights of the generator's networks."""
    filepath = REFERENCE.download(tmp_path_factory.mktemp('sp_eyegan_reference'), verbose=False)
    module = _import_module_from_file('sp_eyegan_event_gan', filepath)

    def load_model(self, model_path):
        self.generator.set_weights(generator.networks[model_path].get_weights())

    module.eventGAN.load_model = load_model
    return module.dataGenerator(GAN_CONFIG, MODEL_CONFIGS['fixation'], MODEL_CONFIGS['saccade'])


@pytest.fixture(name='original_scanpath', scope='session')
def fixture_original_scanpath(reference):
    """Return the x and y positions and the event types of the original for the same events."""
    tensorflow.keras.utils.set_random_seed(1)
    return reference.sample_scanpath(
        x_fix_locations=[location[0] for location in LOCATIONS],
        y_fix_locations=[location[1] for location in LOCATIONS],
        fixation_durations=FIXATION_DURATIONS,
        saccade_durations=SACCADE_DURATIONS,
        return_event_type=True,
    )


@pytest.fixture(name='scanpaths', scope='session')
def fixture_scanpaths(generator, original_scanpath):
    """Return the positions of both implementations for the same events, sample by sample.

    The original starts with the first location itself, before the first fixation's samples, so
    that position is left out.
    """
    x, y, _ = original_scanpath
    gaze = generator.generate(events=_scanpath_events(), seed=1)
    return {
        'original': np.column_stack([x, y])[1:],
        'pymovements': np.array(gaze.samples['position'].to_list(), dtype=float),
    }


def _scanpath_events():
    """Return the fixations at ``LOCATIONS`` with the saccades between them, in ms."""
    return pm.Events(
        pl.DataFrame({
            'name': ['fixation', 'saccade', 'fixation', 'saccade', 'fixation'],
            'onset': [0.0, 200.0, 240.0, 440.0, 470.0],
            'duration': [200.0, 40.0, 200.0, 30.0, 200.0],
            'location': [LOCATIONS[0], None, LOCATIONS[1], None, LOCATIONS[2]],
        }),
        time_unit='ms',
    )


@pytest.mark.parametrize(
    ('network', 'model'),
    [
        pytest.param('fixation', 'fix_model', id='fixation'),
        pytest.param('saccade', 'sac_model', id='saccade'),
    ],
)
def test_network_equals_the_original(generator, reference, network, model):
    """The same weights give the same windows in the original architecture."""
    latent = np.random.default_rng(1).standard_normal((500, 32)).astype(np.float32)

    original = getattr(reference, model).generator(latent, training=False).numpy()
    windows = generator.networks[network](latent, training=False).numpy()

    np.testing.assert_array_equal(windows, original)


def test_original_gives_each_event_its_duration_in_samples(original_scanpath):
    """The original marks its first sample, the first location itself, as a fixation too."""
    _, _, event_types = original_scanpath

    assert event_types == [1] * 201 + [0] * 40 + [1] * 200 + [0] * 30 + [1] * 200


@pytest.mark.parametrize('implementation', ['original', 'pymovements'])
def test_scanpath_has_a_sample_per_millisecond(scanpaths, implementation):
    positions = scanpaths[implementation]

    assert positions.shape == (670, 2)


@pytest.mark.parametrize(
    ('end', 'location'),
    [
        pytest.param(239, [5.0, 3.0], id='first_saccade'),
        pytest.param(469, [-1.0, 2.0], id='second_saccade'),
    ],
)
@pytest.mark.parametrize('implementation', ['original', 'pymovements'])
def test_saccade_ends_within_the_tolerance_of_the_next_location(
        scanpaths, implementation, end, location,
):
    positions = scanpaths[implementation]

    assert np.linalg.norm(positions[end] - location) < 0.1
