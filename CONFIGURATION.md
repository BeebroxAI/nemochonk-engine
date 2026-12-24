# Configuration of the machine

All figures in this repository come from this one machine. Read on 24 December 2026 while it ran the engine. "Unknown" means that the system does not report it.

## Computer

| | |
|---|---|
| Model | Bosgame BeyondMax Series, board AXB35-02, BIOS 3.11 (8 May 2026) |
| CPU | AMD Ryzen AI MAX+ 395, 16 cores, 32 threads, microcode `0x0b700037` |
| RAM | 128 GB, 123 GiB visible to Linux |
| System | Fedora 45, glibc 2.44, libstdc++ 16.2.1 |
| Kernel | `7.4.0-0.rc4.261125g4dce97c6c265.35.fc46.x86_64` (Fedora build) |
| CPU frequency | `amd-pstate-epp`, governor `powersave`, preference `balance_performance` |
| tuned | 2.28.0, profile `balanced` |

## Kernel options

```text
amdgpu.gttsize=110592 ttm.pages_limit=28311552 thunderbolt.clx=0 thunderbolt.host_reset=0 pcie_port_pm=off lockdown=none
```

| Option | Effect |
|---|---|
| `ttm.pages_limit=28311552` | the GPUs may use 108 GiB of RAM. Needed: Strix Halo holds about 99 GiB of the model |
| `amdgpu.gttsize=110592` | the same limit in MiB for `amdgpu`. The driver calls this option deprecated |
| `thunderbolt.clx=0` | the USB4 link never enters its low-power states |
| `thunderbolt.host_reset=0` | the USB4 controller is not reset at startup. The system disk is behind it |
| `pcie_port_pm=off` | PCIe ports stay powered |
| `lockdown=none` | not needed by the engine |

The user has `memlock unlimited` in `/etc/security/limits.d/`.

## R9700

Two Radeon AI PRO R9700 (Navi 48, `gfx1201`), PCI ID `1002:7551` revision `c0`, subsystem `1043:0626`, 32,624 MiB each.

| | R9700-0 (`c6:00.0`) | R9700-1 (`c9:00.0`) |
|---|---|---|
| Work | trunk, all caches, drafter, half of the output matrix, experts | router, half of the output matrix, experts |
| Link to the CPU | PCIe 4.0 x4, 63.0 Gb/s | PCIe 4.0 x4, 63.0 Gb/s |
| Port | `00:02.5`, at most x4 | `00:03.1`, at most x8 |

`lspci` and `current_link_speed` of the cards themselves show PCIe 5.0 x16. That is the link inside the card; the slower one is at the port.
Neither card is attached through USB4.

### Driver and firmware

| | |
|---|---|
| Kernel driver | `amdgpu` of the kernel above, signed by Fedora, not a DKMS build |
| Module options | `ppfeaturemask=0xfff7bfff`, `runpm=-1`, `aspm=-1`, `dpm=-1`, `uni_mes=1`, `cwsr_enable=1`, `pcie_p2p=Y` (all defaults) |
| Firmware packages | `amd-gpu-firmware` and `linux-firmware` 20261019-1.fc45 |
| VBIOS | `115-G287BP00-100` |
| SMU | `0x00685000` (104.80.0) |
| MES, MES KIQ | `0x97`, `0x97` |
| MEC, ME, PFP | `0xda2`, `0xc26`, `0xc94` |
| RLC | `0xbe7da0` |
| SDMA | `0x798e96` |
| SOS, IMU, DMCUB | `0x3a1214`, `0x0c302b00`, `0x0a005000` |
| System libraries | libdrm 2.4.134, Mesa 26.2.7. The engine uses neither |

### ROCm

The engine brings its own ROCm and does not use an installed one: ROCm 10.1.0 built from TheRock commit `b324869fb3116353ac7eec5e6926aa3d452ac987`
(CI run 36179538173), HIP 7.16.26385, clang 24.0.0git `d6f6cb691863e9258034ab48c1dfce21689d5606`.

### Power

| | Each R9700 |
|---|---|
| Power limit | 300 W, the default and the highest setting (lowest 210 W) |
| Performance level | `auto` |
| Highest clocks | 2,350 MHz GPU, 1,258 MHz memory |
| Runtime power saving | `auto`; idle at 15 to 18 W |
| Critical temperature | 110 °C |

No clock, voltage or fan setting was changed. Measured once a second with `power1_average` and the highest of the card's temperature sensors, idle moments between runs included:

| Load | GPU | Median W | 95% of samples below, W | Highest W | Highest °C |
|---|---|---:|---:|---:|---:|
| One chat | R9700-0 | 268 | 393 | 469 | 107 |
| One chat | R9700-1 | 169 | 318 | 449 | 90 |
| One chat | Strix Halo | 85 | 122 | 144 | 91 |
| Two chats | R9700-0 | 267 | 358 | 475 | 103 |
| Two chats | R9700-1 | 169 | 265 | 417 | 88 |
| Two chats | Strix Halo | 85 | 122 | 140 | 90 |

Single samples lie above the 300 W limit. Why is unknown, so allow for such peaks when choosing a power supply. At 107 °C R9700-0 is close to its critical temperature.

### Known messages

R9700-0 logged 10 `AMD-Vi: Event logged [IO_PAGE_FAULT …]` messages on 22 December at 10:32:10 and again on 23 December at 08:00:53. The cause is unknown.
None were logged between the start on 23 December at 08:14 and the reading on 24 December.

## Strix Halo

| | |
|---|---|
| GPU | `ca:00.0`, `1002:1586`, `gfx1151`, VBIOS `113-STRXLGEN-001` |
| Memory | 2,048 MiB reserved in the BIOS, up to 110,592 MiB of RAM |
| Firmware | SMU `0x0a640700` (100.7.0), MES `0x96`, DMCUB `0x09005700` |
| Performance level | `manual`, fabric clock held at its highest step of 2,000 MHz by the service `halogen-fabric-clock` |
| Highest clocks | 2,900 MHz GPU, 1,000 MHz memory |
| Runtime power saving | off (`on`) |

The kernel module `ec_su_axb35` controls the board's power mode and fans. The service `axb35-thermal-power` checks the temperature every 5 seconds:

- from 80 °C it selects the mode `balanced`, up to 60 °C `performance`. Its script gives 85 W and 120 W for them.
- the fans run at 40% from 25 °C, 50% from 40 °C, 60% from 50 °C and 80% above 60 °C.

In long prompts the socket draws about 116 W and reaches its fast power limit. Under prompts without a pause Strix Halo slows down after about 30 seconds.

## USB4

**USB4 connects only the system disk, not the GPUs.** The model files are on that disk. The engine reads it while loading; afterwards the model is in memory.

| | |
|---|---|
| Disk | KIOXIA Exceria Plus G3, firmware ELFA01.2, no DRAM of its own |
| Enclosure chip | ASMedia ASM2464PD (`1b21:2463`, USB4 ID `0xb8:0x2463`) |
| USB4 link | 2 lanes x 20 Gb/s, 40 Gb/s in each direction, two retimers (`0x1da0:0x8833`) |
| PCIe port | `00:01.1` |
| Disk's own link | PCIe 4.0 x4 between the enclosure chip and the disk |
| Authorization | security level `user`, IOMMU protection on, bolt 0.9.11, policy `iommu` |

### Power of the USB4 link

| | State |
|---|---|
| Low-power link states (CLx) | off (`thunderbolt.clx=0`) |
| Controller reset at startup | off (`thunderbolt.host_reset=0`) |
| PCIe port power saving | off (`pcie_port_pm=off`): `00:01.1`, `00:01.2`, `01:00.0`, `02:00.0` and the disk are set to `on` and active |
| USB4 router `0-0` and enclosure `0-2` | runtime power saving `auto` after 15 s; both were `suspended` when read |
| USB4 controllers `cc:00.5` and `cc:00.6` | runtime power saving `auto`; both were `active` when read |
| D3cold | allowed for the bridges and the disk, but not reached while they are set to `on` |
| PCIe ASPM | policy `default` |
| NVMe power states | `default_ps_max_latency_us=100000`, the default |
| Power over the cable | unknown: the system reports no USB-C or Power Delivery data |

This udev rule allows the enclosure early enough to start from it, only if the IOMMU protects the port:

```text
ACTION=="add", SUBSYSTEM=="thunderbolt", ATTR{vendor}=="0xb8", ATTR{device}=="0x2463", \
  ATTRS{iommu_dma_protection}=="1", ATTRS{security}=="user", ATTR{authorized}=="0", ATTR{authorized}="1"
```

### Known problem

The link to the disk has failed several times, and the system stops when it does.

- 21 December: lost 2 ms after the USB4 driver started. This boot did not have `host_reset=0`; later boots with the option do not show it.
- 23 December, 02:08: lost while the model loaded, with link and port power saving still allowed. All three options are set since then.
- 23 December, about 08:07: lost again **with** the three options. The disk was at 69 °C, which it had held for hours before. It has run without a failure since the power cycle at 08:14.

The cause is not proven, so these options lower the risk at most. The temperature of the enclosure chip cannot be read. Loading the model or checking its hashes heats the disk to about 70 °C.
The platform does not let Linux report PCIe errors (AER), so corrected errors would go unnoticed. An internal disk would take USB4 out of the path.
