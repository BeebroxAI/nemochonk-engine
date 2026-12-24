# Performance bounds

Hardware reference rates requiring local validation: R9700 613 GB/s per device, Strix Halo 228 GB/s. Aggregate streaming rate: 1454 GB/s.

NemoChonk native text decode reads approximately 11.831 GiB per token with uniform expert routing: 8.019 GiB non-expert trunk, 1.032 GiB output head and 2.780 GiB routed experts. Its aggregate bandwidth-only roof is 114.5 tok/s before attention, communication, launch and efficiency losses.

The layer-5 milestone is a correctness and data-flow test, not a token/s measurement. It uses one position-zero full-attention MoE block, R9700-0 for the trunk, both R9700s for resident experts and Strix Halo for the highest-ranked routed expert. Host-staged activation copies and unoptimized kernels are intentional first-milestone limitations.

Full-model native text weights are 154.149 GiB; the separate MTP block adds 6.074 GiB. No full-model memory claim is made while Halogen remains resident.
