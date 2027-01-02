# WIP: PCIe link and BAR bringup for Intel Arc Pro B70 behind Chestnut ASM2464 USB.
import time
from tinygrad.runtime.support.usb import USB3, CustomASM24Controller


def open_usb3(retries=8):
  devs = USB3.list_devices(0x3801, 0x0001) + USB3.list_devices(0xADD1, 0x0001)
  if not devs:
    raise RuntimeError("Chestnut USB device not found")
  last = None
  for _ in range(retries):
    try:
      return USB3(devs[0][0])
    except RuntimeError as e:
      last = e
      time.sleep(0.25)
  raise last


def open_ctrl():
  c = CustomASM24Controller.__new__(CustomASM24Controller)
  c.usb = open_usb3()
  return c


def link_up(u, gen=3, lanes_mask=0x00):
  def rd(a):
    return u.usb.control_read(0xE4, 1, value=a)[0]

  def wr(a, v):
    return u.usb.control_write(0xE5, value=a, index=v)

  def phy():
    return u.usb.control_read(0xE4, 1, value=0x4092, index=0x0100)[0]

  LTSSM, PERST, B403, B431, B430, HDDPC, CA81, CA06, E764, C659, B298 = (
    0xB450,
    0xB480,
    0xB403,
    0xB431,
    0xB430,
    0xC656,
    0xCA81,
    0xCA06,
    0xE764,
    0xC659,
    0xB298,
  )
  want_gen_width = gen | ((4 if lanes_mask == 0 else 2) << 4)
  p = phy()
  if rd(LTSSM) == 0x78 and p == want_gen_width and rd(B403) == (1 if gen == 3 else 0) and rd(B431) == lanes_mask:
    return p
  wr(PERST, 1)
  wr(B430, 0)
  wr(E764, 0)
  wr(C659, rd(C659) & ~1)
  wr(HDDPC, rd(HDDPC) & ~0x20)
  time.sleep(1.0)
  wr(PERST, 1)
  wr(B403, 1 if gen == 3 else 0)
  wr(B430, rd(B430) & ~1)
  wr(HDDPC, rd(HDDPC) | 0x20)
  time.sleep(0.2)
  wr(CA81, 0x0E)
  wr(CA06, 0x21)
  wr(B431, lanes_mask)
  wr(E764, 0x1C)
  wr(C659, rd(C659) | 1)
  wr(B298, rd(B298) | 0x10)
  wr(PERST, 0)
  for _ in range(500):
    if rd(LTSSM) == 0x78 and ((phy() >> 4) & 0xF) >= (want_gen_width >> 4):
      break
    time.sleep(0.02)
  else:
    raise RuntimeError(f"PCIe link did not train to target {want_gen_width:#04x} (LTSSM={rd(LTSSM):#x} PHY={phy():#04x})")
  time.sleep(0.4)
  return phy()


def enumerate_and_bars(u):
  def cfg(bus, dev, o, v=None, s=4, fn=0):
    return u.pcie_cfg_req(o, bus=bus, dev=dev, fn=fn, value=v, size=s)

  MAXBUS = 8
  for bus in range(3):
    hdr = (cfg(bus, 0, 0xC) >> 16) & 0xFF
    if hdr != 1:
      raise RuntimeError(f"bus {bus} dev 0: expected bridge, header {hdr:#x}")
    cfg(bus, 0, 0x18, bus | ((bus + 1) << 8) | (MAXBUS << 16))
  for dev, sec in ((1, 4), (2, 5)):
    cfg(3, dev, 0x18, 3 | (sec << 8) | (sec << 16))
  PREF_BASE, PREF_END = 32 << 30, (96 << 30) - 1
  for bus, dev in ((0, 0), (1, 0), (2, 0), (3, 1)):
    cfg(bus, dev, 0x20, 0xFFF0, 2)
    cfg(bus, dev, 0x22, 0x0000, 2)
    cfg(bus, dev, 0x24, ((PREF_BASE >> 16) & 0xFFF0) | 1, 2)
    cfg(bus, dev, 0x26, ((PREF_END >> 16) & 0xFFF0) | 1, 2)
    cfg(bus, dev, 0x28, PREF_BASE >> 32)
    cfg(bus, dev, 0x2C, PREF_END >> 32)
    cfg(bus, dev, 4, 0x0006, 2)
  GPU = (4, 0)
  cfg(*GPU, 4, 0x0000, 2)
  sizes = {}
  for bar in (0, 2):
    o = 0x10 + 4 * bar
    lo0, hi0 = cfg(*GPU, o), cfg(*GPU, o + 4)
    cfg(*GPU, o, 0xFFFFFFFF)
    cfg(*GPU, o + 4, 0xFFFFFFFF)
    lo, hi = cfg(*GPU, o) & ~0xF, cfg(*GPU, o + 4)
    sizes[bar] = (~((hi << 32) | lo) + 1) & 0xFFFFFFFFFFFFFFFF
    cfg(*GPU, o, lo0)
    cfg(*GPU, o + 4, hi0)
  if sizes.get(2) != (32 << 30):
    raise RuntimeError(f"BAR2 size wrong: {sizes.get(2, 0) >> 20} MB")
  for bar, a in ((0, 32 << 30), (2, 64 << 30)):
    o = 0x10 + 4 * bar
    cfg(*GPU, o, (a & 0xFFFFFFFF) | 0xC)
    cfg(*GPU, o + 4, a >> 32)
  cfg(*GPU, 4, 0x0006, 2)
  return sizes


def bringup_b70():
  u = open_ctrl()

  def rd(a):
    return u.usb.control_read(0xE4, 1, value=a)[0]

  def phy():
    return u.usb.control_read(0xE4, 1, value=0x4092, index=0x0100)[0]

  def wr(a, v):
    return u.usb.control_write(0xE5, value=a, index=v)

  p = phy()
  if not (rd(0xB450) == 0x78 and p == 0x43 and rd(0xB403) == 1 and rd(0xB431) == 0):
    # Sticky MCU lane state left by prior bringup prevents Gen3 x4 training.
    for v in (0, 1, 3, 0):
      wr(0xB481, v)
    wr(0xB298, rd(0xB298) & ~0x10)
    try:
      p = link_up(u, gen=3, lanes_mask=0x00)
    except Exception:
      u.usb.control_write(0xF3, value=0, timeout=5000)
      wr(0xC62F, 0x02)
      time.sleep(2)
      wr(0xC62F, 0x03)
      time.sleep(0.5)
      u.usb.control_write(0xF3, value=1, timeout=5000)
      time.sleep(3)
      for v in (0, 1, 3, 0):
        wr(0xB481, v)
      wr(0xB298, rd(0xB298) & ~0x10)
      try:
        p = link_up(u, gen=3, lanes_mask=0x00)
      except Exception:
        p = link_up(u, gen=3, lanes_mask=0x0C)
  sizes = enumerate_and_bars(u)
  gmd = int.from_bytes(bytes(u.pcie_mem_read((32 << 30) + 0xD8C, 4)), "little")
  if gmd != 0x05008000:
    raise RuntimeError(f"unexpected B70 GMD_ID {gmd:#010x}")
  return {"phy": p, "gen": p & 0xF, "width": (p >> 4) & 0xF, "bar_sizes": sizes, "gmd": gmd}


if __name__ == "__main__":
  print(bringup_b70())
