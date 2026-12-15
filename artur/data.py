"""Read a grayscale TIFF or the corresponding stack inside a sequence ZIP."""

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageSequence


def read_member(archive: ZipFile, name: str) -> bytes:
    members = [p for p in archive.namelist() if Path(p).name == name]
    if len(members) != 1:
        raise ValueError(
            f"{archive.filename}: expected one {name}, found {len(members)}"
        )
    return archive.read(members[0])


def frames(path: Path) -> Iterator[np.ndarray]:
    """Keep 16-bit intensities and the original frame order. No labels needed."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            source = BytesIO(read_member(archive, "stack.tif"))
    else:
        source = path
    with Image.open(source) as stack:
        for i, page in enumerate(ImageSequence.Iterator(stack)):
            image = np.asarray(page)
            if image.ndim != 2 or not np.issubdtype(image.dtype, np.number):
                raise ValueError(f"{path}, frame {i}: expected a grayscale image")
            yield image
