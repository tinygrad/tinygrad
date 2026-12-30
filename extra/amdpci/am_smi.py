#!/usr/bin/env python3

import time, mmap, sys, shutil, os, glob, subprocess, argparse, collections, ctypes, fcntl, pathlib
from tinygrad.helpers import DEBUG, NO_COLOR, colored, ansilen, wait_cond
from tinygrad.runtime.drivers.am import PCI_IDS, VERSION, VERSIONS, MP1, SMU_TABLE, VRAM_USED, ip_for, smu_for

def bold(s): return s if NO_COLOR else f"\033[1m{s}\033[0m"

def trim(s:str, length:int) -> str:
  if len(s) > length: return s[:length-3] + "..."
  return s

def pad(x:str, length:int) -> str:
  if len(x) < length: return x + " " * (length - len(x))
  return x

def color_temp(temp):
  if temp >= 87: return colored(f"{temp:>3}", "red")
  elif temp >= 80: return colored(f"{temp:>3}", "yellow")
  return f"{temp:>3}"

def color_voltage(voltage): return colored(f"{voltage/1000:>5.3f}V", "cyan")

def draw_bar(percentage, width=40, fill='|', empty=' ', opt_text='', color='cyan'):
  percentage = 0.0 if percentage != percentage else percentage  # NaN guard
  percentage = max(0.0, min(1.0, float(percentage)))
  filled_width = int(width * percentage)
  if not opt_text: opt_text = f'{percentage*100:.1f}%'

  bar = fill * filled_width + empty * (width - filled_width)
  if opt_text and len(opt_text) <= len(bar): bar = (bar[:-len(opt_text)] + opt_text)
  bar = colored(bar[:filled_width], color) + bar[filled_width:]
  return f'[{bar}]'

def same_line(strs:list[list[str]|None], split=8) -> list[str]:
  strs = [s for s in strs if s is not None]
  if len(strs) == 0: return []

  ret = []
  max_width_in_block = [max(ansilen(line) for line in block) for block in strs]
  max_height = max(len(block) for block in strs)
  for i in range(max_height):
    line = []
    for bid, block in enumerate(strs):
      if i < len(block): line.append(block[i] + (' ' * (split + max_width_in_block[bid] - ansilen(block[i])) if bid != len(strs) - 1 else ''))
      else: line.append(' ' * (split + max_width_in_block[bid]))
    ret.append(' '.join(line))
  return ret

class AMSMI:
  def __init__(self, pcibus):
    self.pcibus, self.sysfs = pcibus, pathlib.Path(f"/sys/bus/pci/devices/{pcibus}")
    arch = PCI_IDS[int((self.sysfs / "device").read_text(), 16)]
    self.mp_ver, self.smu = VERSIONS[arch]["mp"], smu_for(arch)
    self.pci_state = (self.sysfs / "power_state").read_text().strip()
    if self.pci_state != "D0": return

    self.vram, self.mmio = self.map_bar(0, 1 << 20), self.map_bar(5).cast('I') # the boot memory and the registers
    if (version:=self.mmio[ip_for(arch, "gc").regSCRATCH_REG7.addr[0]]) != VERSION: raise Exception(f"Unsupported AM version: {version:x}")
    self.vram_size = self.mmio[0xde3] << 20

  def map_bar(self, bar:int, size:int=0) -> memoryview:
    with open(self.sysfs / f"resource{bar}", "r+b", buffering=0) as f: return memoryview(mmap.mmap(f.fileno(), size))

  def read_metrics(self):
    match self.mp_ver:
      case (13,0,6): table_t, msg = self.smu.MetricsTableV0_t, self.smu.PPSMC_MSG_GetMetricsTable
      case (13,0,12): table_t, msg = self.smu.MetricsTable_t, self.smu.PPSMC_MSG_GetMetricsTable
      case _: table_t, msg = self.smu.SmuMetricsExternal_t, self.smu.PPSMC_MSG_TransferTableSmu2Dram
    resp, arg, msg_reg = [getattr(MP1, f"regMP1_SMN_C2PMSG_{i}").addr[0] for i in (90, 82, 66)]
    self.mmio[resp] = 0
    self.mmio[arg] = getattr(self.smu, "TABLE_SMU_METRICS", self.smu.SMU_TABLE_SMU_METRICS)
    self.mmio[msg_reg] = msg
    wait_cond(lambda: self.mmio[resp], value=1, msg=f"SMU msg {msg:#x} timeout")
    return table_t.from_buffer_copy(self.vram[SMU_TABLE:SMU_TABLE + ctypes.sizeof(table_t)])

class SMICtx:
  def __init__(self, dev_filter=None):
    self.dev_filter = dev_filter
    self.devs = []
    self.locks = []
    self.prev_shown = []
    self.prev_lines_cnt = 0
    self.prev_terminal_width = 0
    self.prev_terminal_height = 0
    self.prev_metrics = {}

    remove_parts = ["Advanced Micro Devices, Inc. [AMD/ATI]", "VGA compatible controller:", "Processing accelerators:"]
    lspci = subprocess.check_output(["lspci"]).decode("utf-8").splitlines()
    self.lspci = {l.split()[0]: l.split(" ", 1)[1] for l in lspci}
    for k,v in self.lspci.items():
      for part in remove_parts: self.lspci[k] = self.lspci[k].replace(part, "").strip().rstrip()

  def _smuq10_round(self, v:int) -> int:
    v = int(v)
    return (v + 512) >> 10  # SMUQ10_ROUND

  def _fmt_kb(self, kb:int) -> str:
    kb = int(kb)
    if kb < 1024: return f"{kb}KB"
    mb = kb / 1024.0
    if mb < 1024: return f"{mb:.1f}MB"
    gb = mb / 1024.0
    if gb < 1024: return f"{gb:.2f}GB"
    tb = gb / 1024.0
    return f"{tb:.2f}TB"

  def rescan_devs(self): # the bars are mapped anew: a boot may resize them
    self.devs, self.locks = [], []
    for path in sorted(glob.glob('/tmp/am_*.lock')):
      if self.dev_filter is not None and path[8:-5] != self.dev_filter: continue
      try:
        self.locks.append(open(path))
        fcntl.lockf(self.locks[-1], fcntl.LOCK_SH | fcntl.LOCK_NB) # fails while the driver boots the gpu
        self.devs.append(AMSMI(path[8:-5]))
      except Exception as e:
        if DEBUG >= 2: print(f"Failed to open AM device {path[8:-5]}: {e}")

  def collect(self): return {dev: dev.read_metrics() if dev.pci_state == "D0" else None for dev in self.devs}

  def _pick_nonzero_avg(self, vals) -> int:
    xs = [x for x in vals if x > 0]
    return int(sum(xs) / len(xs)) if xs else 0

  def get_gfx_activity(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return max(0, min(100, self._smuq10_round(metrics.SocketGfxBusy)))
      case _: return metrics.SmuMetrics.AverageGfxActivity

  def get_mem_activity(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return max(0, min(100, self._smuq10_round(metrics.DramBandwidthUtilization)))
      case _: return metrics.SmuMetrics.AverageUclkActivity

  def get_temps(self, dev, metrics, compact=False):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12):
        temps = {
          "Hotspot": self._smuq10_round(metrics.MaxSocketTemperature),
          "HBM": self._smuq10_round(metrics.MaxHbmTemperature),
          "VR": self._smuq10_round(metrics.MaxVrTemperature),
        }
        if compact: return {k: temps[k] for k in ("Hotspot", "HBM") if temps.get(k, 0) != 0}
        return {k: v for k, v in temps.items() if v != 0}
      case _:
        temps_keys = [(k, name) for k, name in dev.smu.TEMP_e.items()
                      if k < dev.smu.TEMP_COUNT and metrics.SmuMetrics.AvgTemperature[k] != 0]
        if compact: temps_keys = [(k, name) for k, name in temps_keys if k in (dev.smu.TEMP_HOTSPOT, dev.smu.TEMP_MEM)]
        return {name: metrics.SmuMetrics.AvgTemperature[k] for k, name in temps_keys}

  def get_voltage(self, dev, metrics, compact=False):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return {}
      case _:
        voltage_keys = [(k, name) for k, name in dev.smu.SVI_PLANE_e.items()
                        if k < dev.smu.SVI_PLANE_COUNT and metrics.SmuMetrics.AvgVoltage[k] != 0]
        return {name: metrics.SmuMetrics.AvgVoltage[k] for k, name in voltage_keys}

  def get_busy_threshold(self, dev):
    match dev.mp_ver:
      case (14, 0, 2): return 5
      case _: return 15

  def get_gfx_freq(self, dev, metrics):
    if metrics is None: return 0
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return self._smuq10_round(metrics.GfxclkFrequency[0])
      case _:
        return metrics.SmuMetrics.AverageGfxclkFrequencyPostDs if self.get_gfx_activity(dev, metrics) <= self.get_busy_threshold(dev) else \
               metrics.SmuMetrics.AverageGfxclkFrequencyPreDs

  def get_mem_freq(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return self._smuq10_round(metrics.UclkFrequency)
      case _:
        return metrics.SmuMetrics.AverageMemclkFrequencyPostDs if self.get_mem_activity(dev, metrics) <= self.get_busy_threshold(dev) else \
               metrics.SmuMetrics.AverageMemclkFrequencyPreDs

  def get_fckl_freq(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return self._smuq10_round(metrics.FclkFrequency)
      case _:
        return metrics.SmuMetrics.AverageFclkFrequencyPostDs if self.get_mem_activity(dev, metrics) <= self.get_busy_threshold(dev) else \
               metrics.SmuMetrics.AverageFclkFrequencyPreDs

  def get_fan_rpm_pwm(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12): return None, None
      case _: return metrics.SmuMetrics.AvgFanRpm, metrics.SmuMetrics.AvgFanPwm

  def get_power(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6): return self._smuq10_round(metrics.SocketPower), self._smuq10_round(metrics.MaxSocketPowerLimit)
      case (13,0,12): return self._smuq10_round(metrics.SocketPower), self._smuq10_round(metrics.SocketPowerLimit)
      case _: return metrics.SmuMetrics.AverageSocketPower, metrics.SmuMetrics.dGPU_W_MAX

  def get_throttle_info(self, dev, metrics):
    match dev.mp_ver:
      case (13,0,6)|(13,0,12):
        throttle_fields = [('ProchotResidencyAcc', 'Prochot'), ('PptResidencyAcc', 'PPT'),
                           ('SocketThmResidencyAcc', 'Socket Thm'), ('VrThmResidencyAcc', 'VR Thm'), ('HbmThmResidencyAcc', 'HBM Thm')]
        prev = self.prev_metrics.get(dev.pcibus)
        active = []
        if prev is not None:
          acc_delta = metrics.AccumulationCounter - prev.AccumulationCounter
          if acc_delta > 0:
            for field, name in throttle_fields:
              delta = getattr(metrics, field) - getattr(prev, field)
              if delta > 0 and (pct := min(100, (delta * 100 + acc_delta // 2) // acc_delta)) > 0: active.append((name, pct))
        return active
      case _:
        throttler_names = {getattr(dev.smu, a): a[len('THROTTLER_'):-len('_BIT')]
                           for a in dir(dev.smu) if a.startswith('THROTTLER_') and a.endswith('_BIT')}
        active = []
        for i, pct in enumerate(metrics.SmuMetrics.ThrottlingPercentage):
          if pct > 0: active.append((throttler_names.get(i, f"UNK_{i}"), int(pct)))
        return active

  def draw(self, once):
    terminal_width, terminal_height = shutil.get_terminal_size(fallback=(231, 24))
    shown = [(dev.pcibus, dev.pci_state) for dev in self.devs]
    if not once and (self.prev_terminal_width != terminal_width or self.prev_terminal_height != terminal_height or self.prev_shown != shown):
      os.system('clear')
    self.prev_shown = shown
    self.prev_terminal_width, self.prev_terminal_height = terminal_width, terminal_height

    padding = 8
    col_size = (terminal_width) // 2 - padding - 2
    activity_line_width = 50 if terminal_width > 170 else \
                         (30 if terminal_width > 130 else \
                         (16 if terminal_width > 92 else \
                         max(0, terminal_width - 77)))

    dev_metrics = self.collect()
    dev_content = []
    for dev, metrics in dev_metrics.items():
      if dev.pci_state != "D0":
        dev_content.append([f"{colored('(sleep)', 'yellow')} {bold(dev.pcibus)}: {trim(self.lspci[dev.pcibus[5:]], col_size - 20)}"] +
                           [pad(f"PCI State: {dev.pci_state}", col_size)])
        continue

      mem_used = dev.vram[VRAM_USED:VRAM_USED + 4].cast('I')[0] * 0x1000
      mem_total = dev.vram_size
      mem_fmt = f"{mem_used/1024**3:.1f}/{mem_total/1024**3:.1f}G"

      device_line = [f"{bold(dev.pcibus)} {trim(self.lspci[dev.pcibus[5:]], col_size - 20)}"] + [pad("", col_size)]
      activity_line = [f"GFX Activity {draw_bar(self.get_gfx_activity(dev, metrics) / 100, activity_line_width)}"] \
                    + [f"MEM Activity {draw_bar(self.get_mem_activity(dev, metrics) / 100, activity_line_width)}"] \
                    + [f"MEM Usage    {draw_bar(mem_used / mem_total, activity_line_width, opt_text=mem_fmt)}"] \

      throttle_info = self.get_throttle_info(dev, metrics)
      if throttle_info:
        throttle_text = colored(', '.join(f"{name} {pct}%" for name, pct in throttle_info), "red")
      else:
        throttle_text = colored("None", "green")
      activity_line += [f"Throttle     {throttle_text}" + " " * (activity_line_width + 2)]

      temps_data, temps_data_compact = self.get_temps(dev, metrics), self.get_temps(dev, metrics, compact=True)
      temps_table = ["=== Temps (°C) ==="] + [f"{name:<16}: {color_temp(val)}" for name, val in temps_data.items()]
      temps_table_compact = ["Temps (°C):" + '/'.join([f"{color_temp(val)} {name}" for name, val in temps_data_compact.items()])]

      fan_rpm, fan_pwm = self.get_fan_rpm_pwm(dev, metrics)
      power_table = ["=== Power ==="]
      power_table += ["Fan: N/A"] if fan_rpm is None or fan_pwm is None else [f"Fan Speed: {fan_rpm} RPM", f"Fan Power: {fan_pwm}%"]

      total_power, max_power = self.get_power(dev, metrics)
      if max_power > 0:
        power_line = [f"Power: " + draw_bar(total_power / max_power, 16, opt_text=f"{total_power}/{max_power}W")]
        power_line_compact = [f"Power:       " + draw_bar(total_power / max_power, activity_line_width, opt_text=f"{total_power}/{max_power}W")]
      else:
        power_line = ["Power: N/A"]
        power_line_compact = ["Power: N/A"]

      voltage_data = self.get_voltage(dev, metrics)
      voltage_table = None if not voltage_data else (["=== Voltages ==="] + [f"{name:<20}: {color_voltage(voltage)}" for name, voltage in voltage_data.items()])

      gfx_freq = self.get_gfx_freq(dev, metrics)
      mclk_freq = self.get_mem_freq(dev, metrics)
      fclk_freq = self.get_fckl_freq(dev, metrics)
      frequency_table = ["=== Frequencies ===", f"GFXCLK: {gfx_freq:>4} MHz", f"FCLK  : {fclk_freq:>4} MHz", f"MCLK  : {mclk_freq:>4} MHz"]

      if self.prev_terminal_width >= 231:
        power_table += power_line
        if voltage_table is not None: power_table += [""] + voltage_table
        activity_line += [""]
      elif self.prev_terminal_width >= 171:
        power_table += power_line + [""] + frequency_table
        activity_line += [""]
        frequency_table = None
      elif self.prev_terminal_width >= 121:
        temps_table = None
        activity_line += power_line_compact
      else:
        temps_table = None
        power_table = None
        frequency_table = None
        activity_line += power_line_compact

      dev_content.append(device_line + activity_line + same_line([temps_table, power_table, frequency_table]))

    self.prev_metrics = {dev.pcibus: m for dev, m in dev_metrics.items() if m is not None}

    raw_text = 'AM Monitor'.center(terminal_width) + "\n" + "=" * terminal_width + "\n\n"
    for i in range(0, len(dev_content), 2):
      if i + 1 < len(dev_content): raw_text += '\n'.join(same_line([dev_content[i], dev_content[i+1]], split=padding))
      else: raw_text += '\n'.join(dev_content[i])
      if i + 2 < len(dev_content): raw_text += "\n" + "=" * terminal_width + "\n\n"

    sys.stdout.write(f'\033[{self.prev_lines_cnt}A')
    sys.stdout.flush()
    print(raw_text)

    self.prev_lines_cnt = len(raw_text.splitlines()) + 2

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--list", action="store_true", help="Run once and exit")
  parser.add_argument("--pids", action="store_true", help="Print pids for all AM devices")
  parser.add_argument("--kill", action="store_true", help="Kill all pids associated with AM devices. Valid only with --pids")
  parser.add_argument("--dev", type=str, default=None, help="PCI bus ID of the AM device to monitor (e.g., 0000:01:00.0)")
  args = parser.parse_args()

  if args.pids:
    for dev in glob.glob('/tmp/am_*.lock'):
      if args.dev and not dev.endswith(f"{args.dev}.lock"):
        print(f"{dev[8:-5]}: skipping")
        continue

      try:
        if args.kill:
          stopped_pids = collections.defaultdict(int)
          while True:
            try: pid = subprocess.check_output(['sudo', 'lsof', '-t', dev]).decode('utf-8').split('\n')[0]
            except subprocess.CalledProcessError: break
            if stopped_pids[pid] > 0: time.sleep(0.1)
            if stopped_pids[pid] == 64:
              print(f"{dev[8:-5]}: can't stop process {pid}, exitting")
              exit(1)

            print(f"{dev[8:-5]}: killing process {pid}")
            os.system(f'sudo pkill -g -9 {pid}')
            stopped_pids[pid] += 1
        else:
          pid = subprocess.check_output(['sudo', 'lsof', dev]).decode('utf-8').strip().split('\n')[1].split()[1]
          print(f"{dev[8:-5]}: {pid}")
      except subprocess.CalledProcessError:
        print(f"{dev[8:-5]}: no process found")
    sys.exit(0)

  try:
    if not args.list: os.system('clear')
    smi_ctx = SMICtx(args.dev)
    while True:
      smi_ctx.rescan_devs()
      smi_ctx.draw(args.list)
      for lock in smi_ctx.locks: lock.close()
      if args.list: break
      time.sleep(1)
  except KeyboardInterrupt:
    print("Exiting...")
