from __future__ import annotations
import collections, struct
from tinygrad.helpers import round_up, to_mv

class MMIOInterface:
  def __init__(self, addr:int, nbytes:int, fmt='B'): self.mv, self.addr, self.nbytes, self.fmt = to_mv(addr, nbytes).cast(fmt), addr, nbytes, fmt
  def __len__(self): return self.nbytes // struct.calcsize(self.fmt)
  def __getitem__(self, k): return (self.mv[k] if self.fmt == 'B' else self.mv[k].tolist()) if isinstance(k, slice) else self.mv[k]
  def __setitem__(self, k, v): self.mv[k] = v
  def view(self, offset:int=0, size:int|None=None, fmt=None) -> MMIOInterface:
    return MMIOInterface(self.addr+offset, (self.nbytes - offset) if size is None else size, fmt=fmt or self.fmt)

class BumpAllocator:
  def __init__(self, size:int, base:int=0, wrap:bool=True): self.size, self.ptr, self.base, self.wrap = size, 0, base, wrap
  def alloc(self, size:int, alignment:int=1) -> int:
    if round_up(self.ptr, alignment) + size > self.size:
      if not self.wrap: raise RuntimeError("Out of memory")
      self.ptr = 0
    self.ptr = (res:=round_up(self.ptr, alignment)) + size
    return res + self.base

class TLSFAllocator:
  """
  The allocator is based on the Two-Level Segregated Fit (TLSF) algorithm. The allocator maintains 2 level of buckets:
    * 1st level is determined by the most significant bit of the size.
    * 2nd level splits the covered memory of 1st level into @lv2_cnt entries.

  For each allocation request, the allocator searches for the smallest block that can fit the requested size.
  For each deallocation request, the allocator merges the block with its neighbors if they are free.
  """

  def __init__(self, size:int, base:int=0, block_size:int=16, lv2_cnt:int=16):
    self.size, self.base, self.block_size, self.l2_cnt = size, base, block_size, lv2_cnt.bit_length()
    self.storage:list = [collections.defaultdict(list) for _ in range(size.bit_length() + 1)]
    self.lv1_entries:list[int] = [0] * len(self.storage)

    # self.blocks is more like a linked list, where each entry is a contiguous block.
    self.blocks:dict[int, tuple[int, int|None, int|None, bool]] = {0: (size, None, None, True)} # size, next, prev, is_free
    if size > 0: self._set_free(0, size, True)

  def lv(self, size:int) -> tuple[int, int]: return (l1:=size.bit_length()), (size - (1 << (l1 - 1))) >> max(0, l1 - self.l2_cnt)

  def _set_free(self, start:int, size:int, free:bool):
    # Free blocks are kept in the bucket of their size, allocated ones are not.
    l1, l2 = self.lv(size)
    if free: self.storage[l1][l2].append(start)
    else: self.storage[l1][l2].remove(start)
    self.lv1_entries[l1] += 1 if free else -1
    self.blocks[start] = (size, start + size, self.blocks[start][2], free)
    return self

  def _split_block(self, start:int, size:int, new_size:int):
    # Splits an allocated block into two allocated blocks, the caller gives the unused one back with _set_free.
    _, nxt, prev, is_free = self.blocks[start]
    assert not is_free, "block must be allocated"
    self.blocks[start] = (new_size, start + new_size, prev, False)
    self.blocks[start + new_size] = (size - new_size, nxt, start, False)
    if nxt in self.blocks: self.blocks[nxt] = (self.blocks[nxt][0], self.blocks[nxt][1], start + new_size, self.blocks[nxt][3])
    return self

  def alloc(self, req_size:int, align:int=1) -> int:
    req_size = max(self.block_size, req_size) # at least block size.
    size = max(self.block_size, req_size + align - 1)

    # Round up the allocation size to the next bucket, so any entry there can fit the requested size.
    size = round_up(size, (1 << size.bit_length() - self.l2_cnt))

    # Search for the smallest block that can fit the requested size. Start with its bucket and go up until any block is found.
    size_l1, size_l2 = self.lv(size)
    for l1 in range(size_l1, len(self.storage)):
      if self.lv1_entries[l1] == 0: continue
      for l2 in range(size_l2 if l1 == size_l1 else 0, (1 << self.l2_cnt)):
        if len(self.storage[l1][l2]) > 0:
          # Block start address. Take the whole block, the unused parts are given back below.
          start = self.storage[l1][l2][0]
          nsize = self.blocks[start][0]
          assert nsize >= size, "block must be larger"
          self._set_free(start, nsize, False)

          # If request contains alignment, give back the unaligned head.
          if (new_start:=round_up(start, align)) != start:
            head_size = new_start - start
            self._split_block(start, nsize, head_size)._set_free(start, head_size, True)
            start, nsize = new_start, nsize - head_size

          # If the block is larger than the requested size, give back the tail.
          if nsize > req_size: self._split_block(start, nsize, req_size)._set_free(start + req_size, nsize - req_size, True)
          return start + self.base
    raise MemoryError(f"Can't allocate {req_size} bytes")

  def free(self, start:int):
    start -= self.base
    size, nxt, prev, _ = self.blocks[start]

    # Merge with the free neighbors. There is at most one on each side, since free blocks are always merged.
    if nxt in self.blocks and self.blocks[nxt][3]:
      self._set_free(nxt, nxt_size:=self.blocks[nxt][0], False)
      del self.blocks[nxt]
      size, nxt = size + nxt_size, nxt + nxt_size
    if prev is not None and self.blocks[prev][3]:
      self._set_free(prev, prev_size:=self.blocks[prev][0], False)
      del self.blocks[start]
      start, size = prev, size + prev_size

    if nxt in self.blocks: self.blocks[nxt] = (self.blocks[nxt][0], self.blocks[nxt][1], start, self.blocks[nxt][3])
    self._set_free(start, size, True)

# Memory Management
