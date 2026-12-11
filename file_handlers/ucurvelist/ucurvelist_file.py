"""MHR UCLS 43 path containers with both native index tables preserved."""
import struct
from dataclasses import dataclass, field
from utils.format_version import LayoutCandidate, VersionMatch, resolve_layout


@dataclass
class UCurveListFile:
    version: int = 43
    paths: list[str] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)
    lookup: list[int] = field(default_factory=list)
    version_match: VersionMatch | None = field(default=None, compare=False, repr=False)

    def read(self, data):
        if len(data) < 8: raise ValueError('Truncated UCLS header')
        declared = struct.unpack_from('<I', data, 4)[0]
        candidate = LayoutCandidate(43, 43, ('MHRise',))
        resolved = resolve_layout('UCLS', declared, {43: candidate}, (candidate,),
                                  lambda _: UCurveListFile()._read_layout(data))
        self.__dict__.update(resolved.value.__dict__)
        self.version_match = resolved.match
        return self

    def _read_layout(self, data):
        if len(data) < 48: raise ValueError('Truncated UCLS header')
        magic, self.version, count, reserved, first, last, table, zero = struct.unpack_from('<4I4Q', data)
        if magic != 0x736c6375 or reserved or zero: raise ValueError('Invalid UCLS header')
        if first+count*4 > len(data) or last+count*8 != len(data) or table+count*8 > len(data):
            raise ValueError('UCLS table exceeds file boundary')
        self.ids = list(struct.unpack_from('<'+'I'*count, data, first))
        self.lookup = list(struct.unpack_from('<'+'Q'*count, data, last))
        self.paths = []
        for index in range(count):
            offset = struct.unpack_from('<Q', data, table+index*8)[0]
            if offset < 48 or offset % 2 or offset + 2 > last: raise ValueError('Invalid UCLS resource path offset')
            end = offset
            while end+2 <= len(data) and data[end:end+2] != b'\0\0': end += 2
            if end+2 > len(data): raise ValueError('Unterminated UCLS resource path')
            self.paths.append(data[offset:end].decode('utf-16le'))
        return self

    def write(self):
        if len(self.ids) != len(self.paths) or len(self.lookup) != len(self.paths):
            raise ValueError('UCLS index tables and paths must have equal counts')
        first = 48; table = first+len(self.paths)*4; table += -table%16
        output = bytearray(table+8*len(self.paths))
        for index, path in enumerate(self.paths):
            if '\0' in path: raise ValueError('NUL in UCLS resource path')
            struct.pack_into('<Q', output, table+index*8, len(output))
            output.extend(path.encode('utf-16le')+b'\0\0')
        output.extend(bytes(-len(output)%16)); last = len(output)
        output.extend(struct.pack('<'+'Q'*len(self.lookup), *self.lookup))
        struct.pack_into('<4I4Q', output, 0, 0x736c6375, self.version, len(self.paths), 0, first, last, table, 0)
        struct.pack_into('<'+'I'*len(self.ids), output, first, *self.ids)
        raw = bytes(output)
        if UCurveListFile().read(raw) != self: raise ValueError('UCLS semantic roundtrip mismatch')
        return raw
