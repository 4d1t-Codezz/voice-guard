"""Read single files out of a big .zip on a web server without downloading all of it.

Web servers that support "Range" requests let us ask for just bytes N..M of a file.
A zip keeps a table of contents (the "central directory") at its end, so we:
  1. fetch the last few MB to read the table of contents,
  2. fetch only the byte ranges of the files we want (neighbours are merged into one request).

This is how we use parts of the 7.6 GB ASVspoof and 8.2 GB In-the-Wild archives
while downloading only a few GB.
"""
import io
import os
import struct
import sys
import time
import urllib.request
import zipfile
import zlib


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file whose bytes come from HTTP range requests."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
            self.final_url = r.url

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def get(self, start, end):
        """Bytes [start, end) with retries."""
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.final_url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start:
                    raise IOError(f"short read {len(data)} != {end - start}")
                return data
            except Exception as e:  # network hiccup: wait and retry
                if attempt == 5:
                    raise
                time.sleep(2 + attempt * 3)
                print("retry", e, file=sys.stderr)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self.get(self.pos, self.pos + n)
        self.pos += n
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


class TailCachedFile(HTTPRangeFile):
    """Caches the last `tail` bytes so reading the table of contents is one request."""

    def __init__(self, url, tail=64 * 1024 * 1024):
        super().__init__(url)
        self.tail_start = max(0, self.size - tail)
        self.tail = None

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if self.pos >= self.tail_start:
            if self.tail is None:
                self.tail = self.get(self.tail_start, self.size)
            o = self.pos - self.tail_start
            data = self.tail[o : o + n]
            self.pos += n
            return data
        return super().read(n)


def open_remote_zip(url):
    f = TailCachedFile(url)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16)), f


def _decode_member(buf, base, info):
    """Given bytes starting at `base`, return the uncompressed bytes of `info`."""
    o = info.header_offset - base
    sig, = struct.unpack("<I", buf[o : o + 4])
    assert sig == 0x04034B50, "bad local header"
    name_len, extra_len = struct.unpack("<HH", buf[o + 26 : o + 30])
    start = o + 30 + name_len + extra_len
    comp = buf[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp, -15)
    raise ValueError(f"unsupported compression {info.compress_type}")


def fetch_members(url, names, out_dir, strip_prefix="", max_gap=96 * 1024, max_chunk=32 * 1024 * 1024, threads=4):
    """Download only `names` from the remote zip into out_dir. Skips files already present.
    Neighbouring files (less than `max_gap` apart) are fetched in one request; requests run
    in a few parallel threads (network waiting, not CPU work)."""
    from concurrent.futures import ThreadPoolExecutor

    zf, raw = open_remote_zip(url)
    infos = {i.filename: i for i in zf.infolist()}
    todo = []
    for n in names:
        rel = n[len(strip_prefix):] if n.startswith(strip_prefix) else n
        dst = os.path.join(out_dir, rel)
        if not os.path.exists(dst):
            todo.append((infos[n], dst))
    todo.sort(key=lambda t: t[0].header_offset)
    print(f"{len(todo)} files to fetch ({len(names) - len(todo)} already here)", flush=True)
    groups, cur = [], []
    for info, dst in todo:
        end = info.header_offset + 30 + len(info.filename.encode()) + 1024 + info.compress_size
        if cur and (info.header_offset - cur_end > max_gap or end - cur_start > max_chunk):
            groups.append((cur_start, cur_end, cur))
            cur = []
        if not cur:
            cur_start = info.header_offset
            cur_end = end
        cur.append((info, dst))
        cur_end = max(cur_end, end)
    if cur:
        groups.append((cur_start, cur_end, cur))
    state = dict(got=0, done=0)
    t0 = time.time()

    def work(g):
        s, e, items = g
        e = min(e, raw.size)
        buf = raw.get(s, e)
        for info, dst in items:
            data = _decode_member(buf, s, info)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".part"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, dst)
        return len(buf)

    with ThreadPoolExecutor(threads) as ex:
        for n in ex.map(work, groups):
            state["got"] += n
            state["done"] += 1
            if state["done"] % 200 == 0 or state["done"] == len(groups):
                rate = state["got"] / max(1e-6, time.time() - t0) / 1e6
                print(f"request {state['done']}/{len(groups)}  {state['got'] / 1e9:.2f} GB  {rate:.1f} MB/s", flush=True)
    return state["got"]


if __name__ == "__main__":
    # list a remote zip:  python remote_zip.py URL [pattern]
    zf, raw = open_remote_zip(sys.argv[1])
    pat = sys.argv[2] if len(sys.argv) > 2 else ""
    infos = [i for i in zf.infolist() if pat in i.filename]
    print(f"archive {raw.size / 1e9:.2f} GB, {len(zf.infolist())} entries, {len(infos)} match")
    for i in infos[:40]:
        print(i.filename, i.file_size, i.compress_type)
