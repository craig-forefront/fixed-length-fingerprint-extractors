"""
Tests for read_mnt_file of scripts/compare_minutiae_outputs.py, which reads the
.mnt files that the script compares. The files are written as text, in the
format of scripts/extract_minutiae.py.
"""

import importlib.util
from os.path import dirname, join

import numpy as np
import pytest

SCRIPTS_DIR = join(dirname(dirname(__file__)), "scripts")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, join(SCRIPTS_DIR, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare_minutiae_outputs = _load_script("compare_minutiae_outputs")

WIDTH = 292
HEIGHT = 392
# The .mnt file of three minutiae as scripts/extract_minutiae.py writes it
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
NO_COMMENT = ""


def _announcing(announced: int, comment: str = COMMENT_LINE) -> str:
    """EXTRACTED with another number on its first line, and another comment line or none ("")."""
    return EXTRACTED.replace("3\n", f"{announced}\n", 1).replace(COMMENT_LINE, comment)


def _read(tmp_path, text: str) -> tuple:
    """read_mnt_file of the comparison script for a .mnt file with the text."""
    path = join(tmp_path, "1_1.mnt")
    with open(path, "w") as file:
        file.write(text)
    return compare_minutiae_outputs.read_mnt_file(path)


def _assert_read_as(found: tuple, minutiae: list) -> None:
    """
    What read_mnt_file returned is the minutiae (x, y, angle) of a file of
    WIDTH x HEIGHT pixels, bit for bit, as float32 arrays of (N, 2) and (N,).
    """
    locs, oris, size = found
    assert size == (WIDTH, HEIGHT)
    assert locs.dtype == np.float32 and locs.shape == (len(minutiae), 2)
    assert oris.dtype == np.float32 and oris.shape == (len(minutiae),)
    expected = np.array(minutiae, dtype=np.float32)
    assert locs.tobytes() == np.ascontiguousarray(expected[:, :2]).tobytes()
    assert oris.tobytes() == np.ascontiguousarray(expected[:, 2]).tobytes()


@pytest.mark.parametrize(
    "comment", [COMMENT_LINE, NO_COMMENT], ids=["with the comment line", "without it"]
)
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
    # comment line stands where the next minutia is looked for. It ends the
    # minutiae and is never read as one, as in read_mnt_file of the training
    # (flx/data/fingerflow_minutia_loader.py).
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


def test_a_short_file_with_the_comment_line_is_compared_with_the_minutiae_it_holds(tmp_path):
    # The file of extract_minutiae.py announces five minutiae, holds three and
    # ends with the comment line. The other holds the same three, without it.
    original_dir = tmp_path / "original"
    updated_dir = tmp_path / "updated"
    original_dir.mkdir()
    updated_dir.mkdir()
    (original_dir / "1_1.mnt").write_text(_announcing(3, NO_COMMENT))
    (updated_dir / "1_1.mnt").write_text(_announcing(5))
    (result,) = compare_minutiae_outputs.compare_directories(
        str(original_dir), str(updated_dir), dist_thresh=16.0, ori_thresh=np.pi / 6
    )
    assert result["count_original"] == result["count_updated"] == result["count_matched"] == 3
    assert result["f1"] == 1.0
