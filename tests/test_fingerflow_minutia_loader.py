from os.path import join

import numpy as np
import pytest

from flx.data.dataset import Identifier
from flx.data.fingerflow_minutia_loader import (
    FingerFlowMinutiaMapLoader,
    FingerFlowMinutiaMapLoaderCustomNaming,
    read_mnt_file,
)
from flx.setup.config import INPUT_SIZE

# x, y, angle, class, direction_confidence
MINUTIAE = [
    (100.0, 150.0, 0.0, 0, 0.93),
    (200.0, 250.0, np.pi / 3, 1, 0.0),
    (30.0, 350.0, 2 * np.pi - np.pi / 3, 5, 0.12),
]
WIDTH = 292
HEIGHT = 392


def _write_mnt_file(path: str, n_columns: int, minutiae: list = MINUTIAE) -> None:
    with open(path, "w") as file:
        file.write(f"{len(minutiae)}\n")
        file.write(f"{WIDTH} {HEIGHT}\n")
        for minutia in minutiae:
            file.write(" ".join(str(v) for v in minutia[:n_columns]) + "\n")


@pytest.mark.parametrize("n_columns", [3, 4, 5])
def test_read_mnt_file(tmp_path, n_columns: int):
    path = join(tmp_path, "1_1.mnt")
    _write_mnt_file(path, n_columns)
    locs, oris, size = read_mnt_file(path)
    assert size == (WIDTH, HEIGHT)
    assert locs == pytest.approx(np.array([m[:2] for m in MINUTIAE]))
    assert oris == pytest.approx(np.array([m[2] for m in MINUTIAE]))


def test_read_mnt_file_without_minutiae(tmp_path):
    path = join(tmp_path, "1_1.mnt")
    _write_mnt_file(path, 5, minutiae=[])
    locs, oris, size = read_mnt_file(path)
    assert size == (WIDTH, HEIGHT)
    assert locs.shape == (0, 2)
    assert oris.shape == (0,)


# The .mnt file of MINUTIAE as scripts/extract_minutiae.py writes it
# (write_mnt_file in flx/preparation/minutiae_extraction.py): the number of
# minutiae, the size of the prepared image, a line per minutia, and last the
# comment line that says how the image was prepared
COMMENT_LINE = (
    f"# source {WIDTH}x{HEIGHT} at 500 ppi (manifest), ridges dark (argument), "
    f"prepared {WIDTH}x{HEIGHT}\n"
)
EXTRACTED = (
    "3\n"
    f"{WIDTH} {HEIGHT}\n"
    "100.0000 150.0000 0.000000 0 0.9300\n"
    "200.0000 250.0000 1.047198 1 0.0000\n"
    "30.0000 350.0000 5.235988 5 0.1200\n"
) + COMMENT_LINE
# x, y and angle as the lines of EXTRACTED hold them
WRITTEN = [(100.0, 150.0, 0.0), (200.0, 250.0, 1.047198), (30.0, 350.0, 5.235988)]


def _announcing(announced: int, comment: str = COMMENT_LINE) -> str:
    """EXTRACTED with another number on its first line, and another comment line or none ("")."""
    return EXTRACTED.replace("3\n", f"{announced}\n", 1).replace(COMMENT_LINE, comment)


def _read(tmp_path, text: str) -> tuple:
    """read_mnt_file of a .mnt file with the text."""
    path = join(tmp_path, "1_1.mnt")
    with open(path, "w") as file:
        file.write(text)
    return read_mnt_file(path)


def _assert_read_as(found: tuple, minutiae: list) -> None:
    """
    What read_mnt_file returned is the minutiae (x, y, angle) of a file of
    WIDTH x HEIGHT pixels, bit for bit, in the types and shapes of a
    well-formed file with minutiae: float32 arrays of (N, 2) and (N,).
    """
    locs, oris, size = found
    assert size == (WIDTH, HEIGHT)
    assert locs.dtype == np.float32 and locs.shape == (len(minutiae), 2)
    assert oris.dtype == np.float32 and oris.shape == (len(minutiae),)
    expected = np.array(minutiae, dtype=np.float32)
    assert locs.tobytes() == np.ascontiguousarray(expected[:, :2]).tobytes()
    assert oris.tobytes() == np.ascontiguousarray(expected[:, 2]).tobytes()


NO_COMMENT = ""
WITH_AND_WITHOUT_COMMENT = pytest.mark.parametrize(
    "comment", [COMMENT_LINE, NO_COMMENT], ids=["with the comment line", "without it"]
)


@WITH_AND_WITHOUT_COMMENT
def test_a_file_that_holds_the_announced_minutiae_gives_all_of_them(tmp_path, comment):
    _assert_read_as(_read(tmp_path, _announcing(3, comment)), WRITTEN)


@pytest.mark.parametrize("announced", [4, 50])
@pytest.mark.parametrize(
    "comment",
    [
        COMMENT_LINE,
        "# by another tool, with more than three words\n",
        "  #indented, and no space after the mark\n",
    ],
    ids=["of the extraction", "of another tool", "indented"],
)
def test_a_short_file_with_a_comment_line_gives_the_minutiae_before_that_line(
    tmp_path, announced, comment
):
    # The first line announces more minutiae than the file holds, so the
    # comment line stands where the next minutia is looked for. It is never
    # read as a minutia: the minutiae end there.
    text = _announcing(announced, comment)
    assert text.splitlines()[2 + len(WRITTEN)] == comment.rstrip("\n")  # control
    _assert_read_as(_read(tmp_path, text), WRITTEN)


def test_a_short_file_whose_comment_line_follows_the_header_gives_no_minutiae(tmp_path):
    locs, oris, size = _read(tmp_path, f"2\n{WIDTH} {HEIGHT}\n" + COMMENT_LINE)
    assert size == (WIDTH, HEIGHT)
    assert len(locs) == len(oris) == 0


@pytest.mark.parametrize("announced", [4, 50])
def test_a_short_file_without_a_comment_line_gives_the_minutiae_it_holds(tmp_path, announced):
    _assert_read_as(_read(tmp_path, _announcing(announced, NO_COMMENT)), WRITTEN)


@WITH_AND_WITHOUT_COMMENT
def test_a_file_with_more_minutiae_than_announced_gives_the_announced_number(tmp_path, comment):
    # The first line is the number of minutiae: what follows them is not read
    _assert_read_as(_read(tmp_path, _announcing(2, comment)), WRITTEN[:2])


@pytest.mark.parametrize(
    "text, size",
    [
        ("", (0, 0)),
        ("7\n", (0, 0)),
        (f"0\n{WIDTH} {HEIGHT}\n", (WIDTH, HEIGHT)),
        (f"0\n{WIDTH} {HEIGHT}\n" + COMMENT_LINE, (WIDTH, HEIGHT)),
    ],
    ids=["0 bytes", "one line", "the header 0", "the header 0 and the comment line"],
)
def test_a_file_without_minutiae_gives_empty_arrays_of_64_bits(tmp_path, text, size):
    # The arrays that SampleTableMinutiaMapLoader returns for a row without
    # minutiae as well: the trainings with and without a table are compared
    # bit for bit. The last file is the one of the extraction for an image
    # without minutiae.
    locs, oris, found_size = _read(tmp_path, text)
    assert found_size == size
    assert locs.dtype == np.float64 and locs.shape == (0, 2)
    assert oris.dtype == np.float64 and oris.shape == (0,)


def _default_naming_loader(root_dir: str) -> tuple[FingerFlowMinutiaMapLoader, Identifier]:
    _write_mnt_file(join(root_dir, "1_1.mnt"), 5)
    return FingerFlowMinutiaMapLoader(root_dir), Identifier(0, 0)


def _custom_naming_loader(
    root_dir: str,
) -> tuple[FingerFlowMinutiaMapLoaderCustomNaming, Identifier]:
    _write_mnt_file(join(root_dir, "finger7.mnt"), 5)
    loader = FingerFlowMinutiaMapLoaderCustomNaming(
        root_dir, lambda _, filename: Identifier(int(filename[6:]), 0)
    )
    return loader, Identifier(7, 0)


def _assert_loads_minutiae(loader, identifier: Identifier) -> None:
    assert list(loader.ids) == [identifier]

    # The image is padded to a square and resized to the input size. All minutiae
    # are kept, also those with a low direction confidence.
    locs, oris = loader.get_minutiae(identifier)
    scale = INPUT_SIZE / HEIGHT
    expected = [((m[0] + (HEIGHT - WIDTH) / 2) * scale, m[1] * scale) for m in MINUTIAE]
    assert locs == pytest.approx(np.array(expected), abs=0.1)
    assert oris == pytest.approx(np.array([m[2] for m in MINUTIAE]))

    minutia_map, weight = loader.get(identifier)
    assert minutia_map.shape == (6, 128, 128)
    assert weight == 1.0
    # The k-th layer is the direction k * 60 degrees
    for (x, y), layer in zip(expected, [0, 1, 5]):
        peak_y, peak_x = np.unravel_index(int(minutia_map[layer].argmax()), (128, 128))
        assert abs(peak_x - x * 128 / INPUT_SIZE) <= 1
        assert abs(peak_y - y * 128 / INPUT_SIZE) <= 1
        assert minutia_map[:, peak_y, peak_x].argmax() == layer


@pytest.mark.parametrize("make_loader", [_default_naming_loader, _custom_naming_loader])
def test_fingerflow_minutia_map_loader(tmp_path, make_loader):
    loader, identifier = make_loader(str(tmp_path))
    _assert_loads_minutiae(loader, identifier)


def test_fingerflow_minutia_map_loader_without_extra_columns(tmp_path):
    _write_mnt_file(join(tmp_path, "1_1.mnt"), 3)
    _assert_loads_minutiae(FingerFlowMinutiaMapLoader(str(tmp_path)), Identifier(0, 0))


def test_a_training_without_a_table_gets_the_minutiae_of_a_short_file_with_the_comment_line(
    tmp_path,
):
    # scripts/train_500k.py reads the .mnt files of --minutiae_dir with this
    # loader. Five minutiae are announced, three are there, then the comment.
    with open(join(tmp_path, "1_1.mnt"), "w") as file:
        file.write(_announcing(5))
    _assert_loads_minutiae(FingerFlowMinutiaMapLoader(str(tmp_path)), Identifier(0, 0))


def test_sample_without_minutiae_does_not_count_in_the_map_loss(tmp_path):
    import torch

    from flx.models.deep_print_loss import _compute_minutia_map_loss

    # A file as extract_minutiae.py writes it when it finds no minutiae, an
    # empty file, and a file with minutiae
    _write_mnt_file(join(tmp_path, "1_1.mnt"), 5, minutiae=[])
    open(join(tmp_path, "1_2.mnt"), "w").close()
    _write_mnt_file(join(tmp_path, "1_3.mnt"), 5)
    loader = FingerFlowMinutiaMapLoader(str(tmp_path))

    with_minutiae, weight = loader.get(Identifier(0, 2))
    assert weight == 1.0
    samples = [(with_minutiae, weight)]
    for impression in (0, 1):
        minutia_map, weight = loader.get(Identifier(0, impression))
        assert weight == 0.0
        assert minutia_map.shape == with_minutiae.shape
        assert minutia_map.dtype == with_minutiae.dtype
        assert not minutia_map.any()
        samples.append((minutia_map, weight))

    # All three in one batch: only the sample with minutiae has a gradient
    maps, weights = torch.utils.data.default_collate(samples)
    predicted = torch.rand(3, 6, 128, 128, requires_grad=True)
    loss, n_with_map = _compute_minutia_map_loss(predicted, maps, weights)
    assert n_with_map == 1
    loss.backward()
    gradient = predicted.grad.reshape(3, -1).abs().sum(dim=1)
    assert gradient[0] > 0 and gradient[1] == 0 and gradient[2] == 0
