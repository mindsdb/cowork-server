"""Read skill ZIP members with bounded decompressed output on Python 3.12–3.13."""

import bz2
import io
import lzma
import zipfile
from binascii import crc32
from contextlib import ExitStack
from copy import copy


LZMA_DICTIONARY_MAX_BYTES = 16 * 1024 * 1024


class SkillTooLargeError(ValueError):
    """A skill upload exceeded a size limit on its contents or decoder."""


def _lzma_reader(compressed, file_size: int) -> lzma.LZMAFile:
    # ZIP method 14 prefixes its raw LZMA1 stream with two version bytes, a
    # little-endian property length and the filter properties (APPNOTE 5.8.8).
    header = compressed.read(4)
    if len(header) != 4 or int.from_bytes(header[2:], "little") != 5:
        raise zipfile.BadZipFile("Invalid LZMA properties in ZIP member")
    try:
        options = lzma._decode_filter_properties(lzma.FILTER_LZMA1, compressed.read(5))
        # A reference can never reach further back than all bytes in this
        # member. Keep legal large dictionaries without allocating unused space.
        options["dict_size"] = max(4096, min(options["dict_size"], file_size))
        if options["dict_size"] > LZMA_DICTIONARY_MAX_BYTES:
            raise SkillTooLargeError(
                f"This skill archive exceeds the {LZMA_DICTIONARY_MAX_BYTES // (1024 * 1024)} MiB "
                "LZMA dictionary limit. Repack it with a smaller dictionary or Deflate."
            )
        return lzma.LZMAFile(compressed, format=lzma.FORMAT_RAW, filters=[options])
    except lzma.LZMAError as exc:
        raise zipfile.BadZipFile("Invalid LZMA properties in ZIP member") from exc


class _CheckedMember(io.RawIOBase):
    def __init__(self, decoded, info: zipfile.ZipInfo, resources: ExitStack):
        self.decoded = decoded
        self.remaining = info.file_size
        self.expected_crc = info.CRC
        self.crc = 0
        self.resources = resources

    def readable(self):
        return True

    def readinto(self, buffer):
        if not buffer:
            return 0
        # Unlike ZipExtFile's BZIP2/LZMA codecs, BZ2File and LZMAFile pass
        # this output bound into the underlying decoder. Stop at the declared
        # size, including for ZIP LZMA streams that omit the optional end mark.
        count = min(len(buffer), self.remaining, 1024 * 1024)
        try:
            data = self.decoded.read(count)
        except (EOFError, lzma.LZMAError) as exc:
            raise zipfile.BadZipFile("Invalid compressed ZIP member") from exc
        except OSError as exc:
            if exc.errno is not None:
                raise
            raise zipfile.BadZipFile("Invalid compressed ZIP member") from exc
        if len(data) != count:
            raise zipfile.BadZipFile("Truncated ZIP member")
        self.remaining -= count
        self.crc = crc32(data, self.crc)
        if self.remaining == 0 and self.crc != self.expected_crc:
            raise zipfile.BadZipFile("Bad CRC-32 for ZIP member")
        buffer[:count] = data
        return count

    def close(self):
        try:
            self.resources.close()
        finally:
            super().close()


class SkillArchive(zipfile.ZipFile):
    """ZipFile's extraction and filename checks with streaming BZIP2 and LZMA."""

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        info = self.getinfo(name) if isinstance(name, str) and mode == "r" else name
        if mode != "r" or info.compress_type not in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            return super().open(name, mode, pwd, force_zip64=force_zip64)

        # Open the original member's compressed extent through ZipFile so it
        # still validates the local header, name, flags and archive boundaries.
        # The outer reader checks the CRC of the decoded data.
        compressed_info = copy(info)
        compressed_info.compress_type = zipfile.ZIP_STORED
        compressed_info.file_size = info.compress_size
        compressed_info.CRC = None
        with ExitStack() as resources:
            compressed = resources.enter_context(super().open(compressed_info, pwd=pwd))
            if info.compress_type == zipfile.ZIP_BZIP2:
                decoded = bz2.BZ2File(compressed)
            else:
                decoded = _lzma_reader(compressed, info.file_size)
            resources.enter_context(decoded)
            return _CheckedMember(decoded, info, resources.pop_all())
