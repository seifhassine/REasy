from abc import ABC, abstractmethod
from utils.binary_handler import BinaryHandler


class FileHandler(BinaryHandler):
    """RCOL offsets must be valid before a candidate layout can be accepted."""

    def read_wstring(self, null_terminated=True):
        if null_terminated:
            end = self.tell
            while end + 1 < len(self.data):
                if self.data[end:end + 2] == b'\0\0':
                    break
                end += 2
            else:
                raise ValueError(f'Unterminated RCOL string at {self.tell}')
        return super().read_wstring(null_terminated)

    def read_offset_wstring(self):
        offset = self.read_uint64()
        if offset == 0:
            return ''
        if offset + 2 > len(self.data) or offset % 2:
            raise ValueError(f'Invalid RCOL string offset {offset}')
        with self.seek_jump_back(offset):
            return self.read_wstring()

class BaseModel(ABC):
    def __init__(self):
        self.start_offset = 0
        
    def read(self, handler: FileHandler, offset: int = None) -> bool:
        if offset is not None:
            handler.seek(offset)
        self.start_offset = handler.tell
        return self.do_read(handler)
        
    def write(self, handler: FileHandler, offset: int = None) -> bool:
        if offset is not None:
            handler.seek(offset)
        self.start_offset = handler.tell
        return self.do_write(handler)
        
    @abstractmethod
    def do_read(self, handler: FileHandler) -> bool:
        pass
        
    @abstractmethod  
    def do_write(self, handler: FileHandler) -> bool:
        pass
