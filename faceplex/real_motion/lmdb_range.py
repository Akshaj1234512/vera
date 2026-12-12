"""Read selected keys from the pinned, read-only UniLS-Talk LMDB over HTTP ranges."""

from bisect import bisect_right
from struct import unpack_from
from urllib.request import Request, urlopen


PAGE_SIZE = 4096
HEADER_SIZE = 16
BRANCH, LEAF, OVERFLOW, META = 1, 2, 4, 8


class RangeLMDB:
    """Point lookup for the release's little-endian LMDB v1 with a byte-keyed main DB."""

    def __init__(self, url: str, size: int, byte_limit: int):
        self.url = url
        self.size = size
        self.byte_limit = byte_limit
        self.transferred = 0
        self.pages = {}

        metadata = self._read(0, 2 * PAGE_SIZE)
        commits = []
        for number in (0, 1):
            page = metadata[number * PAGE_SIZE : (number + 1) * PAGE_SIZE]
            page_id, _, flags = unpack_from("<QHH", page)
            magic, version = unpack_from("<II", page, HEADER_SIZE)
            page_size = unpack_from("<I", page, 40)[0]
            if (page_id, flags, magic, version, page_size) != (number, META, 0xBEEFC0DE, 1, PAGE_SIZE):
                raise ValueError("Unsupported LMDB metadata layout")
            db_flags = unpack_from("<H", page, 92)[0]
            root, last, transaction = unpack_from("<QQQ", page, 128)
            if db_flags == 0 and 2 <= root <= last < size // PAGE_SIZE:
                commits.append((transaction, root, last))
        if not commits:
            raise ValueError("No valid main LMDB snapshot")
        _, self.root, self.last = max(commits)

    def _read(self, offset: int, length: int) -> bytes:
        if length <= 0 or offset < 0 or offset + length > self.size:
            raise ValueError("Byte range outside the pinned LMDB file")
        if self.transferred + length > self.byte_limit:
            raise ValueError("LMDB download budget exceeded")
        end = offset + length - 1
        request = Request(f"{self.url}?download=true&start={offset}&end={end}",
                          headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
        self.transferred += length
        with urlopen(request, timeout=30) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{self.size}":
                raise ValueError("Host did not return the exact requested range")
            data = response.read(length)
        if len(data) != length:
            raise ValueError("Truncated LMDB range")
        return data

    def _page(self, number: int) -> bytes:
        if not 2 <= number <= self.last:
            raise ValueError("LMDB page outside the selected snapshot")
        if number not in self.pages:
            self.pages[number] = self._read(number * PAGE_SIZE, PAGE_SIZE)
        return self.pages[number]

    def get(self, key: str) -> bytes:
        wanted = key.encode("ascii")
        number = self.root
        for _ in range(16):
            page = self._page(number)
            page_id, _, flags, lower, _ = unpack_from("<Q4H", page)
            if page_id != number or flags not in (BRANCH, LEAF) or not HEADER_SIZE < lower <= PAGE_SIZE:
                raise ValueError("Unsupported LMDB B-tree page")
            count = (lower - HEADER_SIZE) // 2
            keys, nodes = [], []
            for offset in unpack_from(f"<{count}H", page, HEADER_SIZE):
                low, high, node_flags, key_size = unpack_from("<4H", page, offset)
                value_offset = offset + 8 + key_size
                if value_offset > PAGE_SIZE:
                    raise ValueError("LMDB key outside its page")
                keys.append(page[offset + 8 : value_offset])
                nodes.append((low | (high << 16), node_flags, value_offset))
            index = bisect_right(keys, wanted) - 1
            if index < 0:
                break
            length, node_flags, value_offset = nodes[index]
            if flags == BRANCH:
                number = length | (node_flags << 32)
                continue
            if keys[index] != wanted:
                break
            if node_flags == 0 and value_offset + length <= PAGE_SIZE:
                return page[value_offset : value_offset + length]
            if node_flags == 1:
                overflow = unpack_from("<Q", page, value_offset)[0]
                if not 2 <= overflow <= self.last or overflow * PAGE_SIZE + HEADER_SIZE + length > (self.last + 1) * PAGE_SIZE:
                    raise ValueError("Overflow record outside the selected LMDB snapshot")
                record = self._read(overflow * PAGE_SIZE, HEADER_SIZE + length)
                page_id, _, flags, page_count = unpack_from("<QHHI", record)
                if page_id != overflow or flags != OVERFLOW or HEADER_SIZE + length > page_count * PAGE_SIZE:
                    raise ValueError("Invalid LMDB overflow record")
                return record[HEADER_SIZE:]
            raise ValueError("Unsupported LMDB leaf node")
        raise KeyError(key)
