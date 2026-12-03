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
"""Test how the GAN sample generator loads its networks and downloads the published weights.

Only the tests marked ``network`` download the published weights.
"""
import importlib.metadata
import io
import sys

import numpy as np
import pytest

from pymovements.synthetic import GANSampleGenerator

# The generator redefines the required sampling_rate field of its base class with a default,
# which pylint does not see, so it asks for the argument in every constructor call.
# pylint: disable=no-value-for-parameter

pytestmark = pytest.mark.filterwarnings(
    'ignore:Synthetic gaze generation is experimental:pymovements.ExperimentalWarning',
)

#: The checkpoint keys of the moving mean of the first batch normalisation and the first kernel.
MOVING_MEAN = 'layer_with_weights-1/moving_mean/.ATTRIBUTES/VARIABLE_VALUE'
FIRST_KERNEL = 'layer_with_weights-0/kernel/.ATTRIBUTES/VARIABLE_VALUE'

#: The generator rejects Python 3.14 or newer before it imports TensorFlow, since the extra does
#: not install it there, so the errors of the import are only reached on older versions.
BEFORE_PYTHON_3_14 = pytest.mark.skipif(
    sys.version_info >= (3, 14), reason='the generator rejects Python 3.14 or newer first',
)


def _without_a_moving_mean(values):
    return {key: value for key, value in values.items() if key != MOVING_MEAN}


def _with_a_transposed_kernel(values):
    return {**values, FIRST_KERNEL: values[FIRST_KERNEL].T.copy()}


@BEFORE_PYTHON_3_14
def test_generate_without_tensorflow_names_the_extra(make_fixations, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'tensorflow', None)
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(ImportError) as excinfo:
        generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in (
            "Missing optional dependency 'tensorflow'", "pip install 'pymovements[tensorflow]'",
    ):
        assert msg_substring in msg


@BEFORE_PYTHON_3_14
@pytest.mark.usefixtures('tensorflow')
def test_generate_with_an_outdated_tensorflow_names_the_extra(
        make_fixations, monkeypatch, tmp_path,
):
    version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, 'version',
        lambda name: '2.20.0' if name == 'tensorflow' else version(name),
    )
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(ImportError) as excinfo:
        generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in (
            "'tensorflow>=2.21'", "'2.20.0' is installed",
            "pip install --upgrade 'pymovements[tensorflow]'",
    ):
        assert msg_substring in msg


def test_generate_on_python_3_14_names_the_python_version(
        make_fixations, monkeypatch, tmp_path,
):
    """The extra does not install TensorFlow there, so the extra is not named as the fix."""
    monkeypatch.setattr(sys, 'version_info', (3, 14, 0))
    generator = GANSampleGenerator(weights=tmp_path)

    with pytest.raises(ImportError) as excinfo:
        generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in ('Python 3.14 or newer', 'Python 3.13 or older'):
        assert msg_substring in msg


def test_networks_hold_the_checkpoint_values(make_fixations, weights, checkpoint_values):
    generator = GANSampleGenerator(weights=weights)
    generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    for network, checkpoint in (
            (generator.networks['fixation'], checkpoint_values['fixation_model_text']),
            (generator.networks['saccade'], checkpoint_values['saccade_model_text']),
    ):
        layers = [layer for layer in network.layers if layer.weights]
        assert len(layers) == 7
        for index, layer in enumerate(layers):
            for variable in layer.weights:
                leaf = variable.path.split('/')[-1]
                np.testing.assert_array_equal(
                    variable.numpy(),
                    checkpoint[f'layer_with_weights-{index}/{leaf}/.ATTRIBUTES/VARIABLE_VALUE'],
                )


def test_networks_do_not_change_the_hyperparameters(make_fixations, weights):
    generator = GANSampleGenerator(weights=weights)
    generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    assert type(generator)(**generator.to_dict()) == generator


def test_repr_shows_the_hyperparameters_only_after_a_run(make_fixations, weights):
    generator = GANSampleGenerator(weights=weights)
    generator.generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    assert repr(generator) == (
        f'GANSampleGenerator(sampling_rate=1000.0, weights={str(weights)!r}, '
        'saccade_candidates=1000, amplitude_tolerance=0.1, max_attempts=10)'
    )


def test_networks_are_loaded_once_for_the_same_weights(make_fixations, weights):
    generator = GANSampleGenerator(weights=weights)
    events = make_fixations([100], [[0.0, 0.0]])

    generator.generate(events=events, seed=1)
    networks = generator.networks
    generator.generate(events=events, seed=1)

    assert generator.networks is networks


def test_changed_weights_are_loaded_on_the_next_run(
        make_fixations, positions_of, weights, still_weights,
):
    """The record names the weights of the run, so the networks must hold them."""
    generator = GANSampleGenerator(weights=weights)
    events = make_fixations([100], [[1.0, 2.0]])
    generator.generate(events=events, seed=1)

    generator.weights = str(still_weights)
    gaze = generator.generate(events=events, seed=1)

    assert gaze.metadata['synthetic']['hyperparameters']['weights'] == str(still_weights)
    np.testing.assert_array_equal(positions_of(gaze), np.tile([1.0, 2.0], (100, 1)))


def test_missing_checkpoint_file_raises_error(
        make_fixations, make_checkpoints, checkpoint_values, tmp_path,
):
    weights = make_checkpoints(
        tmp_path / 'partial', {'fixation_model_text': checkpoint_values['fixation_model_text']},
    )

    with pytest.raises(FileNotFoundError) as excinfo:
        GANSampleGenerator(weights=weights).generate(
            events=make_fixations([100], [[0.0, 0.0]]), seed=1,
        )

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in ('saccade_model_text.index', str(weights), 'weights=None'):
        assert msg_substring in msg


@pytest.mark.parametrize(
    ('change', 'msg_substrings'),
    [
        pytest.param(
            _without_a_moving_mean,
            ('fixation_model_text', MOVING_MEAN, 'missing'),
            id='missing_variable',
        ),
        pytest.param(
            _with_a_transposed_kernel,
            ('fixation_model_text', FIRST_KERNEL, '(32, 1600)', '(1600, 32)'),
            id='wrong_shape',
        ),
    ],
)
def test_unfitting_checkpoint_raises_error(
        make_fixations, make_checkpoints, checkpoint_values, tmp_path, change, msg_substrings,
):
    weights = make_checkpoints(
        tmp_path / 'unfitting',
        {
            'fixation_model_text': change(checkpoint_values['fixation_model_text']),
            'saccade_model_text': checkpoint_values['saccade_model_text'],
        },
    )

    with pytest.raises(ValueError) as excinfo:
        GANSampleGenerator(weights=weights).generate(
            events=make_fixations([100], [[0.0, 0.0]]), seed=1,
        )

    msg, = excinfo.value.args
    assert msg.startswith("generator 'gan': ")
    for msg_substring in msg_substrings:
        assert msg_substring in msg


@pytest.mark.usefixtures('tensorflow', 'cache')
def test_failed_checksum_of_a_download_raises_error(make_fixations, monkeypatch):
    def respond_with_junk(request):  # pylint: disable=unused-argument
        response = io.BytesIO(b'not a checkpoint')
        response.headers = {}
        return response

    monkeypatch.setattr('urllib.request.urlopen', respond_with_junk)

    with pytest.raises(RuntimeError) as excinfo:
        GANSampleGenerator().generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    msg, = excinfo.value.args
    assert 'fixation_model_text' in msg


@pytest.mark.usefixtures('tensorflow')
@pytest.mark.parametrize(
    ('platform', 'variables', 'cache'),
    [
        pytest.param('linux', {'XDG_CACHE_HOME': 'xdg'}, 'xdg', id='xdg_cache_home'),
        pytest.param(
            'win32', {'XDG_CACHE_HOME': 'xdg', 'LOCALAPPDATA': 'local'}, 'xdg',
            id='xdg_cache_home_on_windows',
        ),
        pytest.param('win32', {'LOCALAPPDATA': 'local'}, 'local', id='local_app_data_on_windows'),
        pytest.param('darwin', {}, 'home/Library/Caches', id='library_caches_on_macos'),
        pytest.param('linux', {'LOCALAPPDATA': 'local'}, 'home/.cache', id='home_cache_elsewhere'),
    ],
)
def test_published_weights_are_downloaded_to_the_user_cache(
        make_fixations, monkeypatch, tmp_path, platform, variables, cache,
):
    """The download fails its checksum, but leaves the file where it went."""
    def respond_with_junk(request):  # pylint: disable=unused-argument
        response = io.BytesIO(b'not a checkpoint')
        response.headers = {}
        return response

    monkeypatch.setattr('urllib.request.urlopen', respond_with_junk)
    monkeypatch.setattr(sys, 'platform', platform)
    for variable in ('XDG_CACHE_HOME', 'LOCALAPPDATA'):
        monkeypatch.delenv(variable, raising=False)
    for variable in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(variable, str(tmp_path / 'home'))
    for variable, value in variables.items():
        monkeypatch.setenv(variable, str(tmp_path / value))

    with pytest.raises(RuntimeError):
        GANSampleGenerator().generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    downloads = tmp_path / cache / 'pymovements' / 'synthetic' / 'sp-eyegan'
    assert [path.name for path in downloads.glob('*/*')] == [
        'fixation_model_text.data-00000-of-00001',
    ]


@pytest.mark.network
@pytest.mark.usefixtures('tensorflow')
def test_published_weights_are_downloaded_once_and_move_like_a_fixation(
        make_fixations, positions_of, cache, monkeypatch,
):
    """The trained network gives a median speed of a few deg/s, the untrained one about 100."""
    events = make_fixations([20_000], [[0.0, 0.0]])
    gaze = GANSampleGenerator().generate(events=events, seed=1)

    def no_request(request):
        raise AssertionError(f'requested {request.full_url} again')

    monkeypatch.setattr('urllib.request.urlopen', no_request)
    again = GANSampleGenerator().generate(events=events, seed=1)

    downloads = cache / 'pymovements' / 'synthetic' / 'sp-eyegan'
    assert sorted(path.name for path in downloads.glob('*/*')) == [
        'fixation_model_text.data-00000-of-00001', 'fixation_model_text.index',
        'saccade_model_text.data-00000-of-00001', 'saccade_model_text.index',
    ]
    assert again.samples.equals(gaze.samples)

    speed = np.linalg.norm(np.diff(positions_of(gaze), axis=0), axis=1) * 1000.0
    assert 3.0 < np.median(speed) < 7.0


@pytest.mark.network
@pytest.mark.usefixtures('tensorflow', 'cache')
def test_provenance_records_the_published_weights(make_fixations):
    """A replay on a version that downloads other weights can be told apart by the record."""
    gaze = GANSampleGenerator().generate(events=make_fixations([100], [[0.0, 0.0]]), seed=1)

    assert gaze.metadata['synthetic']['published_weights'] == {
        'commit': 'd33ce0c1264a86a7dfd8eb641c85cd6fdbabd21b',
        'md5': {
            'fixation_model_text.data-00000-of-00001': 'd03bd2cdf92d9817f141d2c11170195d',
            'fixation_model_text.index': '2f734329eecd6b7eef4ecd3220e43f77',
            'saccade_model_text.data-00000-of-00001': '76695ca0257c05f14ba3c4a1cb478765',
            'saccade_model_text.index': '7d3a593f4e1a936800e89c1b3e45c3b4',
        },
    }


@pytest.mark.network
@pytest.mark.usefixtures('tensorflow', 'cache')
def test_published_saccade_ends_within_the_tolerance_of_the_next_location(
        make_located_events, positions_of,
):
    events = make_located_events(
        ('fixation', 0, 200, [0.0, 0.0]),
        ('fixation', 240, 200, [5.0, 3.0]),
        ('fixation', 470, 200, [-1.0, 2.0]),
    )

    positions = positions_of(GANSampleGenerator().generate(events=events, seed=1))

    assert np.linalg.norm(positions[239] - [5.0, 3.0]) < 0.1
    assert np.linalg.norm(positions[469] - [-1.0, 2.0]) < 0.1
