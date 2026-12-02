"""Read macOS memory counters from `vm_stat` and `sysctl vm.swapusage` text (Chapter 10).

`vm_stat` prints a header with the page size, then one counter per line in pages:
    Mach Virtual Memory Statistics: (page size of 16384 bytes)
    Pages free:                               12345.
On Apple silicon the page is 16,384 bytes; on Intel Macs it was 4,096. A tool that assumes 4 KiB pages
reports free and inactive memory four times too small (a monitoring agent did exactly this; S-0140), so the
parser always reads the page size from the header.

The counters do not add up to "memory used" by a single agreed formula. This module reports the parts a
model user needs, each defined from the vm_stat manual (S-0137):
    wired       pages that cannot be paged out (on Apple silicon this includes the GPU's wired working set)
    compressor  pages occupied by the in-memory compressor pool
    anonymous   resident pages not backed by a file (application heaps, model buffers that are not mapped)
    file_backed resident pages backed by a file (includes memory-mapped model weights and the file cache)
    free, speculative, inactive, purgeable
and one derived figure:
    reclaimable = free + speculative + purgeable + inactive (an upper bound: vm_stat does not say how much
                  of the inactive list is file-backed and cheap to drop, and how much is anonymous and must be
                  compressed or swapped first)
    pressure_signal = compressor occupancy and swapouts since boot, the two counters that rise when the
                  machine is short of memory.
These are planning readings, not Apple's Memory Pressure graph, whose formula Apple does not publish (S-0139).
"""
from __future__ import annotations
import re
from dataclasses import dataclass

HEADER = re.compile(r"page size of (\d+) bytes")
LINE = re.compile(r'^"?([A-Za-z][^:"]*)"?:\s+(\d+)\.?\s*$')


@dataclass
class VMStat:
    page_size: int
    pages: dict

    def bytes(self, key: str) -> int:
        return self.pages.get(key, 0) * self.page_size

    def gb(self, key: str) -> float:
        return self.bytes(key) / 1e9

    @property
    def summary(self) -> dict:
        g = self.gb
        out = {
            "page_size": self.page_size,
            "free_gb": g("Pages free"),
            "active_gb": g("Pages active"),
            "inactive_gb": g("Pages inactive"),
            "speculative_gb": g("Pages speculative"),
            "wired_gb": g("Pages wired down"),
            "purgeable_gb": g("Pages purgeable"),
            "file_backed_gb": g("File-backed pages"),
            "anonymous_gb": g("Anonymous pages"),
            "compressor_gb": g("Pages occupied by compressor"),
            "stored_in_compressor_gb": g("Pages stored in compressor"),
            "swapouts_gb": g("Swapouts"),
        }
        out["reclaimable_gb"] = out["free_gb"] + out["speculative_gb"] + out["purgeable_gb"] + out["inactive_gb"]
        so = out["stored_in_compressor_gb"]; oc = out["compressor_gb"]
        out["compression_ratio"] = so / oc if oc else 0.0
        return out


def parse_vm_stat(text: str, assume_page_size: int | None = None) -> VMStat:
    """Parse vm_stat output. `assume_page_size` reproduces the 4 KiB bug when set; leave it None."""
    m = HEADER.search(text)
    ps = assume_page_size or (int(m.group(1)) if m else 4096)
    pages = {}
    for line in text.splitlines():
        mm = LINE.match(line.strip())
        if mm:
            pages[mm.group(1).strip()] = int(mm.group(2))
    return VMStat(ps, pages)


SWAP = re.compile(r"total = ([\d.]+)M\s+used = ([\d.]+)M\s+free = ([\d.]+)M")


def parse_swapusage(text: str) -> dict:
    """`sysctl vm.swapusage` -> MiB figures as printed (the tool prints mebibytes with an M suffix)."""
    m = SWAP.search(text)
    if not m:
        return {}
    t, u, f = (float(x) for x in m.groups())
    return {"total_mib": t, "used_mib": u, "free_mib": f}


def headroom_for_model(vm: VMStat, total_gb: float, model_need_gb: float, apps_gb: float) -> dict:
    """Will a model of `model_need_gb` load without forcing compression? A planning reading:
    the model can take reclaimable memory but not the wired or compressed parts, and the user's
    applications keep what they have (apps_gb is the anonymous memory the user intends to keep)."""
    s = vm.summary
    left = s["reclaimable_gb"] - model_need_gb
    return {"reclaimable_gb": s["reclaimable_gb"], "need_gb": model_need_gb, "left_gb": left,
            "verdict": "loads without pressure" if left >= 0 else "will compress or swap",
            "wired_share": s["wired_gb"] / total_gb}
